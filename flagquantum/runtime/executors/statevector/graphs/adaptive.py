"""Admit repeated scalar updates to CUDA graph replay at the plan boundary."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from statistics import median
from threading import Lock

import torch

from flagquantum.compute.local.pytorch import (
    CUDAEvent,
    cuda_current_stream,
    cuda_free_bytes,
    cuda_stream_is_capturing,
    cuda_timing_event,
    current_cuda_device,
    record_cuda_event,
)
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.core.parameters import Parameter
from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot as aot
from flagquantum.simulation.statevector.triton.binding import Slots, parameter_slots
from flagquantum.simulation.statevector.triton.cost import (
    cuda_ampere_factor_costs,
    matches_cuda_model,
)

from .parameters import (
    CaptureDeclinedError,
    ParameterGraph,
    parameter_graph_profile,
    prepare_parameter_graph,
    short_matrix_program,
)

# H800 capture and host-to-graph savings in milliseconds, by state width.
# The admission horizon is the number of observed changes needed to pay
# for one capture if the stream continues for the same number of updates.
_COSTS = {25: (30.4, 6.04), 26: (34.6, 6.77), 27: (51.1, 7.30)}
# A100-SXM4-40GB medians in ms over six scalar circuit families per
# width. Savings compare eager scalar execution with binding plus replay.
_AMPERE_COSTS = {
    22: (18.24, 1.29),
    23: (21.42, 4.54),
    24: (18.13, 4.56),
    25: (19.54, 4.08),
    26: (23.15, 3.76),
    27: (40.02, 2.99),
}
_SHORT_MATRIX_COST = (50.0, 0.125)
_MAX_HISTORY = 16
_MAX_GRAPHS = 2
_Structure = tuple[tuple[str, tuple[int, ...], tuple[str, ...]], ...]
_Key = tuple[torch.device, int, str | None, _Structure]


@dataclass
class _Stream:
    previous: int
    slots: Slots = ()
    changes: int = 0
    graph: ParameterGraph | None = None
    declined: bool = False
    eager_ms: list[float] = field(default_factory=list)
    replay_ms: list[float] = field(default_factory=list)
    pending: tuple[CUDAEvent, CUDAEvent, bool] | None = None
    last_seen: int = 0
    memory_poll: int = 0
    matrix_context: int | None = None

    def ready(self, costs: tuple[float, float]) -> bool:
        if self.graph is not None:
            return True
        self.changes += 1
        setup, saving = costs
        # A quick ordinary execution cannot save more than its measured cost.
        if len(self.eager_ms) >= 3:
            saving = min(saving, median(self.eager_ms))
        return self.changes * saving >= setup

    def release(self) -> None:
        self.graph = None
        self.changes = 0
        self.memory_poll = 0
        self.matrix_context = None
        self.pending = None
        self.eager_ms.clear()
        self.replay_ms.clear()

    def collect(self) -> None:
        # Poll only completed samples. No device synchronization on the hot path.
        if self.pending is None:
            return
        start, end, replay = self.pending
        query: Callable[[], bool] = end.query
        if not query():
            return
        self.pending = None
        samples = self.replay_ms if replay else self.eager_ms
        elapsed_time: Callable[[CUDAEvent], float] = start.elapsed_time
        samples.append(elapsed_time(end))
        if (
            len(self.replay_ms) >= 3
            and len(self.eager_ms) >= 3
            and median(self.replay_ms) >= median(self.eager_ms)
        ):
            self.graph = None
            self.declined = True


_history: OrderedDict[_Key, _Stream] = OrderedDict()
_lock = Lock()
_attempt = 0


def _budget(n: int) -> int:
    # Private graph pool, warmup, owned output and contraction workspace.
    return 4 * (8 << n) + (1 << 30)


def _admit(entry: _Stream, program: CircuitIR, device: torch.device) -> bool:
    n = program.n_wires
    required = _budget(n) if entry.graph is None else 8 << n
    short = short_matrix_program(program)
    # Short graphs own their workspace and clone at most 512 KiB per result.
    # Query driver memory before capture and periodically during reuse to
    # avoid a blocking device query on every tiny output allocation.
    if entry.graph is None or not short or entry.memory_poll == 0:
        if cuda_free_bytes(device) < required:
            entry.release()
            return False
        entry.memory_poll = 32
    if short:
        entry.memory_poll -= 1
        if entry.graph is not None:
            return entry.matrix_context is not None and aot.matrix_replay_allowed(
                device, entry.matrix_context
            )
        widths = tuple(sorted({len(item.wires) for item in program.instructions}))
        if aot.small_matrix_aot_functions(device, widths) is None:
            return False
    elif aot.wide_matrix_aot_functions(device, ("matrix1",)) is None:
        return False
    if entry.graph is not None:
        return True
    graphs = [x for x in _history.values() if x.graph is not None]
    if len(graphs) >= _MAX_GRAPHS:
        # Protect active graphs against repeated recapture when several
        # circuits alternate. Only replace an inactive least-recently-used graph.
        if entry.last_seen - graphs[0].last_seen <= _MAX_HISTORY:
            return False
        graphs[0].release()
    try:
        entry.graph = prepare_parameter_graph(program, str(device))
        if short:
            entry.matrix_context = aot.matrix_context(device)
            if entry.matrix_context is None:
                entry.release()
                entry.declined = True
                return False
    except (ValueError, CaptureDeclinedError, torch.OutOfMemoryError):
        # Never retry a failed capture on every update. Other CUDA errors
        # must propagate, especially errors while ending stream capture.
        entry.declined = True
        return False
    return True


def _scalar_program(program: CircuitIR) -> CircuitIR | None:
    """Detach only validated, gradient-free scalar CPU runtime inputs."""
    updated = []
    for item in program.instructions:
        if item.metadata or item.matrix is not None:
            return None
        params = {}
        for key, value in item.params.items():
            if type(value) in (float, int):
                continue
            if (
                type(value) not in (torch.Tensor, torch.nn.Parameter)
                or value.requires_grad
                or value.device.type != "cpu"
                or value.ndim != 0
                or value.dtype != torch.float32
                or value.layout != torch.strided
            ):
                return None
            params[key] = value.item()
        updated.append(
            replace(item, params={**item.params, **params}) if params else item
        )
    if all(a is b for a, b in zip(updated, program.instructions, strict=True)):
        return program
    return replace(program, instructions=tuple(updated))


def _execute(
    entry: _Stream,
    program: CircuitIR,
    device: torch.device,
    values: tuple[float, ...],
    eager: Callable[[CircuitIR], torch.Tensor],
) -> torch.Tensor:
    n = program.n_wires
    entry.collect()
    # The fingerprint only controls admission. Every replay copies the
    # actual angles, and a collision simply takes the eager path.
    fingerprint = hash(values)
    if entry.declined or entry.previous == fingerprint:
        return eager(program)
    entry.previous = fingerprint
    if short_matrix_program(program):
        # A100 cold setup ~41 ms, saving ~0.13-0.25 ms per update.
        cost = _SHORT_MATRIX_COST
    else:
        costs = (
            _AMPERE_COSTS if cuda_ampere_factor_costs(device, n) is not None else _COSTS
        )
        cost = costs[n]
    if entry.ready(cost) and not _admit(entry, program, device):
        return eager(program)
    return _timed_run(entry, program, device, values, eager)


def _timed_run(
    entry: _Stream,
    program: CircuitIR,
    device: torch.device,
    values: tuple[float, ...],
    eager: Callable[[CircuitIR], torch.Tensor] | None,
) -> torch.Tensor:
    graph = entry.graph
    sample = (
        entry.pending is None and len(entry.replay_ms if graph else entry.eager_ms) < 3
    )
    if sample:
        stream = cuda_current_stream(device)
        start = cuda_timing_event()
        record_cuda_event(start, stream)
    if graph is None:
        assert eager is not None
        output = eager(program)
    else:
        output = graph.replay_scalars(values)
    if sample:
        end = cuda_timing_event()
        record_cuda_event(end, stream)
        entry.pending = (start, end, graph is not None)
    return output


def _target(
    program: CircuitIR, device: str, limit: int | None, replay_only: bool = False
) -> torch.device | None:
    target = torch.device(device)
    if target.index is None:
        target = current_cuda_device()
    n = program.n_wires
    if short_matrix_program(program):
        # A hit must have been captured on this device and still own its
        # CUDA context. A miss goes through full model selection in run_adaptive.
        supported = replay_only or matches_cuda_model(target, "NVIDIA A100-SXM4-40GB")
    else:
        supported = parameter_graph_profile(target, n) is not None
    if (
        not supported
        or program.dtype != "complex64"
        or program.measurements
        or cuda_stream_is_capturing(target)
        or torch.get_float32_matmul_precision() != "highest"
        or torch.is_autocast_enabled("cuda")
        or (limit is not None and limit < _budget(n))
    ):
        return None
    return target


def _key(
    program: CircuitIR, target: torch.device, structure: _Structure | None = None
) -> _Key:
    return (
        target,
        program.n_wires,
        os.environ.get("FQ_TRITON_AOT_DIRECTORY"),
        (
            structure
            if structure is not None
            else tuple(
                (i.name, i.wires, tuple(sorted(i.params))) for i in program.instructions
            )
        ),
    )


@dataclass(slots=True)
class NamedReplay:
    """Resolve a plan's slot sources under the history lock, without owning a graph."""

    structure: _Structure
    _slots: Slots | None = field(default=None, init=False)
    _sources: tuple[str | float, ...] = field(default=(), init=False)

    def __call__(
        self,
        program: CircuitIR,
        device: str,
        limit: int | None,
        inputs: Mapping[str, torch.Tensor | float],
    ) -> torch.Tensor | None:
        global _attempt
        if not _history:
            return None
        target = _target(program, device, limit, True)
        if target is None or not _lock.acquire(blocking=False):
            return None
        try:
            key = _key(program, target, self.structure)
            entry = _history.get(key)
            if entry is None or entry.graph is None:
                return None
            entry.collect()
            if entry.graph is None:
                return None
            # Graphs share wiring across plans, but names and constants are plan-local.
            if self._slots is not entry.slots:
                angles = (program.instructions[i].params[k] for i, k in entry.slots)
                self._sources = tuple(
                    v.name if isinstance(v, Parameter) else float(v) for v in angles
                )
                self._slots = entry.slots
            # Convert a shared tensor only once even when many gates use it.
            if len(self._sources) > len(inputs):
                scalars = {name: float(t) for name, t in inputs.items()}
                values = tuple(
                    scalars[v] if isinstance(v, str) else v for v in self._sources
                )
            else:
                values = tuple(
                    float(inputs[v]) if isinstance(v, str) else v for v in self._sources
                )
            fingerprint = hash(values)
            if entry.previous == fingerprint or not _admit(entry, program, target):
                return None
            _attempt += 1
            entry.last_seen = _attempt
            entry.previous = fingerprint
            _history.move_to_end(key)
            return _timed_run(entry, program, target, values, None)
        finally:
            _lock.release()


def run_adaptive(
    program: CircuitIR,
    device: str,
    limit: int | None,
    eager: Callable[[CircuitIR], torch.Tensor],
) -> torch.Tensor:
    """Try one bounded graph policy for eligible single-device scalar plans."""
    global _attempt
    target = _target(program, device, limit)
    if target is None:
        return eager(program)
    scalar = _scalar_program(program)
    if scalar is None:
        return eager(program)
    key = _key(scalar, target)
    # A concurrent caller should never wait for another thread's capture.
    if not _lock.acquire(blocking=False):
        return eager(program)
    try:
        entry = _history.get(key)
        if entry is None:
            try:
                slots = parameter_slots(scalar)
            except ValueError:
                return eager(program)
        else:
            slots = entry.slots
        values = tuple(float(scalar.instructions[i].params[k]) for i, k in slots)
        _attempt += 1
        if entry is None:
            if len(_history) >= _MAX_HISTORY:
                _history.popitem(last=False)
            _history[key] = _Stream(hash(values), slots=slots, last_seen=_attempt)
            return eager(scalar)
        entry.last_seen = _attempt
        _history.move_to_end(key)
        return _execute(entry, scalar, target, values, eager)
    finally:
        _lock.release()
