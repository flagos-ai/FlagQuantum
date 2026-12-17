"""Admit repeated scalar updates to H800 graph replay at the plan boundary."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from statistics import median
from threading import Lock

import torch

from flagquantum.compute.local.pytorch import cuda_stream_is_capturing
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.core.parameters import Parameter
from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot as aot
from flagquantum.simulation.statevector.triton_binding import Slots, parameter_slots
from flagquantum.simulation.statevector.triton_cost import cuda_wide_matrix_costs

from .triton_parameter_graph import (
    CaptureDeclinedError,
    ParameterGraph,
    prepare_parameter_graph,
)

# H800 capture and host-to-graph savings in milliseconds, by state width.
# The admission horizon is the number of observed changes needed to pay
# for one capture if the stream continues for the same number of updates.
_COSTS = {25: (30.4, 6.04), 26: (34.6, 6.77), 27: (51.1, 7.30)}
_MAX_HISTORY = 16
_MAX_GRAPHS = 2
_Key = tuple[
    torch.device,
    int,
    str | None,
    tuple[tuple[str, tuple[int, ...], tuple[str, ...]], ...],
]


@dataclass
class _Stream:
    previous: int
    slots: Slots = ()
    changes: int = 0
    graph: ParameterGraph | None = None
    declined: bool = False
    eager_ms: list[float] = field(default_factory=list)
    replay_ms: list[float] = field(default_factory=list)
    pending: tuple[torch.cuda.Event, torch.cuda.Event, bool] | None = None
    last_seen: int = 0

    def ready(self, width: int) -> bool:
        if self.graph is not None:
            return True
        self.changes += 1
        setup, saving = _COSTS[width]
        # A quick ordinary execution cannot save more than its measured cost.
        if len(self.eager_ms) >= 3:
            saving = min(saving, median(self.eager_ms))
        return self.changes * saving >= setup

    def release(self) -> None:
        self.graph = None
        self.changes = 0
        self.pending = None
        self.eager_ms.clear()
        self.replay_ms.clear()

    def collect(self) -> None:
        # Poll only completed samples. No device synchronization on the hot path.
        if self.pending is None:
            return
        start, end, replay = self.pending
        if not end.query():
            return
        self.pending = None
        samples = self.replay_ms if replay else self.eager_ms
        samples.append(start.elapsed_time(end))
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
    if torch.cuda.mem_get_info(device)[0] < required:
        entry.release()
        return False
    if aot.wide_matrix_aot_functions(device, ("matrix1",)) is None:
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
    except (ValueError, CaptureDeclinedError, torch.cuda.OutOfMemoryError):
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
    if entry.ready(n) and not _admit(entry, program, device):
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
        stream = torch.cuda.current_stream(device)
        start = torch.cuda.Event(enable_timing=True)
        start.record(stream)
    if graph is None:
        assert eager is not None
        output = eager(program)
    else:
        angles = torch.tensor(values, device=device, dtype=torch.float32)
        output = graph.replay(angles)
    if sample:
        end = torch.cuda.Event(enable_timing=True)
        end.record(stream)
        entry.pending = (start, end, graph is not None)
    return output


def _target(program: CircuitIR, device: str, limit: int | None) -> torch.device | None:
    target = torch.device(device)
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    n = program.n_wires
    profile = cuda_wide_matrix_costs(target, n)
    if (
        profile is None
        or not profile.full_factors
        or program.dtype != "complex64"
        or program.measurements
        or cuda_stream_is_capturing(target)
        or torch.get_float32_matmul_precision() != "highest"
        or torch.is_autocast_enabled("cuda")
        or (limit is not None and limit < _budget(n))
    ):
        return None
    return target


def _key(program: CircuitIR, target: torch.device) -> _Key:
    return (
        target,
        program.n_wires,
        os.environ.get("FQ_TRITON_AOT_DIRECTORY"),
        tuple((i.name, i.wires, tuple(sorted(i.params))) for i in program.instructions),
    )


def try_named_replay(
    program: CircuitIR,
    device: str,
    limit: int | None,
    inputs: Mapping[str, torch.Tensor],
) -> torch.Tensor | None:
    """Fill an active graph's slots directly from validated plain parameters."""
    global _attempt
    if not _history:
        return None
    target = _target(program, device, limit)
    if target is None or not _lock.acquire(blocking=False):
        return None
    try:
        key = _key(program, target)
        entry = _history.get(key)
        if entry is None or entry.graph is None:
            return None
        entry.collect()
        if entry.graph is None:
            return None
        by_name = {name: float(t.item()) for name, t in inputs.items()}
        angles = (program.instructions[i].params[k] for i, k in entry.slots)
        values = tuple(
            by_name[v.name] if isinstance(v, Parameter) else float(v) for v in angles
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
