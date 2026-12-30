"""Explicit CUDA graph preparation for repeated, static density circuits."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

import torch

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.core.operators.channels import KrausChannel
from flagquantum.simulation.density_matrix.dispatch import _local_density_launcher
from flagquantum.simulation.gate_matrix import gate_matrix
from flagquantum.simulation.matrices import gate_entry

from .evolution import (
    _channel_operators,
    _host_density,
    _is_dynamic_instruction,
)
from .local import _local_density


class _ReplayGraph(Protocol):
    def replay(self) -> None: ...


_Output = TypeVar("_Output")


def _capture(
    owner: torch.Stream, execute: Callable[[], _Output]
) -> tuple[_ReplayGraph, _Output]:
    """Warm up and capture on a side stream of the owning tensor backend."""
    backend = torch.get_device_module(owner.device)
    stream = backend.Stream(device=owner.device)
    stream.wait_stream(owner)
    with backend.stream(stream):
        execute()
    owner.wait_stream(stream)
    graph = backend.CUDAGraph()
    with backend.graph(graph, stream=stream):
        output = execute()
    return graph, output


_Step = tuple[bool, tuple[int, ...], tuple[torch.Tensor, ...]]


def _lift(matrix: torch.Tensor, second: bool) -> torch.Tensor:
    """Embed a single-qubit matrix in the ordered two-qubit basis."""
    eye = torch.eye(2, dtype=matrix.dtype, device=matrix.device)
    x, y = (eye, matrix) if second else (matrix, eye)
    return (x[..., :, None, :, None] * y[..., None, :, None, :]).reshape(-1, 4, 4)


def _combine(left: _Step, right: _Step) -> _Step | None:
    """Compose adjacent fixed maps in execution order without changing qubit order."""
    channel_a, wires_a, a = left
    channel_b, wires_b, b = right
    if not a or not b:
        return None
    if len(a) * len(b) <= 2:
        if len(wires_a) == 1 and len(wires_b) == 2 and wires_a[0] in wires_b:
            a = tuple(_lift(x, wires_a[0] == wires_b[1]) for x in a)
            wires_a = wires_b
        elif len(wires_b) == 1 and len(wires_a) == 2 and wires_b[0] in wires_a:
            b = tuple(_lift(y, wires_b[0] == wires_a[1]) for y in b)
            wires_b = wires_a
    if wires_a == wires_b and len(wires_a) <= 2:
        limit = 4 if len(wires_a) == 1 else 2
        if len(a) * len(b) <= limit:
            return channel_a or channel_b, wires_a, tuple(y @ x for y in b for x in a)
    if not channel_a and not channel_b and len(wires_a) == len(wires_b) == 1:
        # The batch axes broadcast independently of the two physical qubits.
        x, y = a[0], b[0]
        product = x[..., :, None, :, None] * y[..., None, :, None, :]
        return False, wires_a + wires_b, (product.reshape(-1, 4, 4),)
    return None


@dataclass(frozen=True)
class _Rotation:
    wire: tuple[int, ...]
    slot: int


@dataclass(frozen=True)
class _Prepared:
    kind: str
    wires: tuple[int, ...]
    coefficients: torch.Tensor


_Entry = _Step | _Rotation | _Prepared


def _uniform_density(entries: list[_Entry], n: int) -> float | None:
    """Recognize an initial product of identical-entry local density matrices."""
    if not n or len(entries) < n:
        return None
    columns = []
    seen: set[int] = set()
    for step in entries[:n]:
        if not isinstance(step, tuple):
            return None
        channel, wires, gates = step
        if channel or len(wires) != 1 or wires[0] in seen or gates[0].numel() != 4:
            return None
        seen.add(wires[0])
        columns.append(gates[0].reshape(2, 2)[:, 0])
    if seen != set(range(n)):
        return None
    local = torch.stack(columns).to(device="cpu", dtype=torch.complex128)
    if not torch.equal(local[:, 0], local[:, 1]) or not torch.isfinite(local).all():
        return None
    # Each local K |0><0| K† has four entries equal to |K[0,0]|².
    weights = local[:, 0].abs().square()
    if not torch.all((weights - 0.5).abs() <= torch.finfo(torch.float32).eps):
        return None
    return float(weights.prod())


def _parity_map(step: _Step) -> torch.Tensor | None:
    """Recognize the exact real population/coherence structure on the host."""
    channel, wires, ops = step
    if not channel or len(wires) != 1 or any(m.numel() != 4 for m in ops):
        return None
    matrices = torch.stack([m.reshape(2, 2) for m in ops]).to(
        device="cpu", dtype=torch.complex128
    )
    matrix = torch.einsum("kai,kbj->abij", matrices, matrices.conj()).reshape(4, 4)
    order = [0, 3, 1, 2]
    grouped = matrix[order][:, order]
    if grouped.imag.any() or grouped[:2, 2:].any() or grouped[2:, :2].any():
        return None
    return torch.stack((grouped[:2, :2].real, grouped[2:, 2:].real))


def _prepare_noise(entries: list[_Entry]) -> list[_Entry]:
    """Compose neighboring noise maps without expanding a Cartesian Kraus list."""
    result: list[_Entry] = []
    pos = 0
    while pos < len(entries):
        entry = entries[pos]
        if not isinstance(entry, tuple) or not entry[0]:
            result.append(entry)
            pos += 1
            continue
        product = _parity_map(entry)
        if product is None:
            result.append(entry)
            pos += 1
            continue
        end = pos + 1
        terms = len(entry[2])
        while end < len(entries):
            nxt = entries[end]
            if not isinstance(nxt, tuple) or nxt[1] != entry[1]:
                break
            matrix = _parity_map(nxt)
            if matrix is None:
                break
            product = matrix @ product
            terms *= len(nxt[2])
            end += 1
        if terms > 4:
            coeff = product.to(
                device=entry[2][0].device, dtype=entry[2][0].real.dtype
            ).contiguous()
            result.append(_Prepared("noise", entry[1], coeff))
        else:
            result.extend(entries[pos:end])
        pos = end
    return result


def _specialize(entry: _Entry) -> _Entry:
    if not isinstance(entry, tuple):
        return entry
    channel, wires, gates = entry
    if channel:
        parity = _parity_map(entry)
        if parity is None:
            return entry
        return _Prepared(
            "noise",
            wires,
            parity.to(device=gates[0].device, dtype=gates[0].real.dtype).contiguous(),
        )
    if len(wires) not in (1, 2) or gates[0].numel() != 4 ** len(wires):
        return entry
    matrix = gates[0].reshape(1 << len(wires), -1)
    host = matrix.cpu()
    if len(wires) == 2:
        if torch.equal(
            host, torch.eye(4, dtype=host.dtype, device="cpu")[[0, 1, 3, 2]]
        ):
            return _Prepared("cx", wires, matrix)
        if torch.equal(
            host,
            host.new_tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]]),
        ):
            return _Prepared("cz", wires, matrix)
    if torch.equal(host, host.diagonal().diag()):
        diagonal = matrix.diagonal().contiguous()
        if len(wires) == 1 and torch.all(
            host.diagonal().to(torch.complex128).abs().square() == 1
        ):
            return _Prepared("phase", wires, diagonal)
        return _Prepared("diag", wires, diagonal)
    return entry


def _monomial_blocks(entries: list[_Entry], n: int) -> list[_Entry]:
    """Compile uninterrupted fixed monomial runs. Everything else is a barrier."""
    from .monomial import compile_tables

    if n < 3:
        return entries
    result: list[_Entry] = []
    run: list[_Step] = []

    def flush() -> None:
        if len(run) >= 3:
            tables = compile_tables([(s[1], s[2][0]) for s in run], n)
            if tables:
                result.extend(
                    _Prepared(
                        kind, tuple(dict.fromkeys(w for s in run for w in s[1])), table
                    )
                    for kind, table in tables
                )
                run.clear()
                return
        result.extend(run)
        run.clear()

    for entry in entries:
        if (
            isinstance(entry, tuple)
            and not entry[0]
            and len(entry[1]) == 2
            and len(set(entry[1])) == 2
            and min(entry[1]) >= 0
            and max(entry[1]) < n
            and entry[2][0].numel() == 16
        ):
            run.append(entry)
        else:
            flush()
            result.append(entry)
    flush()
    return result


def _absorb_dense_inputs(entries: list[_Entry]) -> list[_Entry]:
    """Fold fixed one-qubit inputs into an already dense two-qubit operator."""
    pending: dict[int, int] = {}
    result: list[_Entry | None] = []
    for step in entries:
        if not isinstance(step, tuple):
            pending.clear()
        else:
            channel, wires, gates = step
            if not channel and len(wires) == 1:
                pending[wires[0]] = len(result)
            else:
                # Only commute across disjoint qubits. Leave diagonal and
                # permutation gates eligible for their own specializations.
                inputs = [pending.pop(w) for w in wires if w in pending]
                if (
                    inputs
                    and not channel
                    and len(wires) == 2
                    and gates[0].numel() == 16
                    and bool((gates[0] != 0).all())
                ):
                    for index in inputs:
                        prior = result[index]
                        assert isinstance(prior, tuple)
                        combined = _combine(prior, step)
                        if combined is not None:
                            result[index] = None
                            step = combined
        result.append(step)
    return [item for item in result if item is not None]


def _double_steps(entries: list[_Entry]) -> list[_Entry]:
    """Keep diagonal pairs separate and compose real one-qubit channels per block."""
    result: list[_Entry] = []
    for entry in _prepare_noise(_absorb_dense_inputs(entries)):
        if isinstance(entry, tuple) and result and isinstance(result[-1], tuple):
            prior = result[-1]
            if len(entry[1]) == 1 and prior[1] == entry[1]:
                merged = _combine(prior, entry)
                if merged is not None:
                    result[-1] = merged
                    continue
        result.append(entry)

    for i, step in enumerate(result):
        candidate = _specialize(step)
        if isinstance(candidate, _Prepared):
            # The single-precision CX kernel swaps one 64-bit word per element.
            if candidate.kind != "cx":
                result[i] = candidate
        elif (
            isinstance(step, tuple)
            and len(step[1]) == 1
            and all(op.numel() == 4 for op in step[2])
        ):
            ops = torch.stack([op.reshape(2, 2) for op in step[2]]).cpu()
            matrix = torch.einsum("kai,kbj->abij", ops, ops.conj()).reshape(4, 4)
            if not matrix.imag.any():
                coeff = matrix.real.contiguous().to(step[2][0].device)
                result[i] = _Prepared("real_map", step[1], coeff)
    return result


def _select_step(entry: _Entry, n: int) -> _Entry:
    """Avoid strided swaps and redundant full passes on large matrices."""
    if not isinstance(entry, tuple):
        return entry
    if n >= 12 and entry[0] and len(entry[2]) <= 2:
        return entry
    candidate = _specialize(entry)
    if n >= 12 and isinstance(candidate, _Prepared):
        # Pairs spanning low address bits break contiguous memory transactions.
        if candidate.kind in ("cx", "phase") and max(candidate.wires) >= n - 2:
            return entry
        if candidate.kind == "diag":
            return entry
    return candidate


def _fuse_steps(entries: list[_Entry]) -> list[_Entry]:
    """Delay single-qubit maps only across operations on disjoint qubits."""
    result: list[_Entry] = []
    pending: dict[int, _Step] = {}

    def emit(step: _Step) -> None:
        if result and isinstance(result[-1], tuple):
            merged = _combine(result[-1], step)
            if merged is not None:
                result[-1] = merged
                return
        result.append(step)

    def flush() -> None:
        for step in pending.values():
            emit(step)
        pending.clear()

    for entry in entries:
        if not isinstance(entry, tuple):
            flush()
            result.append(entry)
            continue
        wires = entry[1]
        if len(wires) == 1:
            wire = wires[0]
            previous = pending.pop(wire, None)
            if previous is not None:
                combined = _combine(previous, entry)
                if combined is None:
                    emit(previous)
                else:
                    entry = combined
            pending[wire] = entry
            continue
        for wire in wires:
            before = pending.pop(wire, None)
            if before is not None:
                merged = _combine(before, entry)
                if merged is None:
                    emit(before)
                else:
                    entry = merged
        emit(entry)
    flush()
    return result


def _rotation_matrices(
    angles: torch.Tensor, names: tuple[str, ...]
) -> list[torch.Tensor]:
    """Evaluate each consecutive group of like rotations in one batched call."""
    result: list[torch.Tensor] = []
    start = 0
    while start < len(names):
        name = names[start]
        end = start + 1
        while end < len(names) and names[end] == name:
            end += 1
        gate = gate_entry(name)
        if not callable(gate):
            raise ValueError(f"no rotation matrix for {name}")
        matrices = gate(angles[start:end].reshape(-1, 1))
        result.extend(matrices.reshape(end - start, angles.shape[1], 2, 2).unbind())
        start = end
    return result


@dataclass(frozen=True)
class _DensityReplay:
    graph: _ReplayGraph
    result: torch.Tensor
    owner: torch.Stream
    # Captured device pointers must outlive every replay.
    steps: tuple[_Entry, ...]
    angles: torch.Tensor | None
    return_cpu: bool

    def __call__(self, parameters: torch.Tensor | None = None) -> torch.Tensor:
        device = self.result.device
        if torch.get_device_module(device).current_stream(device) != self.owner:
            raise RuntimeError("density replay must run on its preparation stream")
        with torch.get_device_module(device).device(device):
            if self.angles is None:
                if parameters is not None:
                    raise ValueError("this replay has no parameter inputs")
            else:
                if (
                    not isinstance(parameters, torch.Tensor)
                    or parameters.dtype != self.angles.dtype
                    or parameters.requires_grad
                    or parameters.device != device
                ):
                    raise ValueError(
                        f"expected non-trainable {self.angles.dtype} angles on the replay device"
                    )
                if parameters.shape == (self.angles.shape[0],):
                    parameters = parameters[:, None]
                elif parameters.shape != self.angles.shape:
                    raise ValueError(
                        "expected angles of shape (count,) or (count, batch)"
                    )
                self.angles.copy_(parameters)
            self.graph.replay()
            if not self.return_cpu:
                return self.result.clone()
            return _host_density(self.result)


def _validate_static(
    ir: CircuitIR,
    device: torch.device | str,
    bsz: int,
    parameter_indices: Sequence[int],
    *,
    allow_double: bool = False,
) -> tuple[torch.device, dict[int, int], tuple[str, ...]]:
    if not isinstance(ir, CircuitIR):
        raise TypeError("density replay requires a CircuitIR")
    if ir.dtype != "complex64" and not (allow_double and ir.dtype == "complex128"):
        raise ValueError("density replay requires complex64 IR")
    target = torch.device(device)
    if target.type != "cuda" or bsz < 1:
        raise ValueError("density replay requires CUDA and a positive batch size")
    if any(_is_dynamic_instruction(i) or i.name == "classical_xor" for i in ir):
        raise ValueError("density replay requires a static circuit")
    indices = tuple(parameter_indices)
    if len(set(indices)) != len(indices) or any(
        type(i) is not int or i < 0 or i >= len(ir.instructions) for i in indices
    ):
        raise ValueError("parameter indices must be unique instruction positions")
    slots = {index: slot for slot, index in enumerate(indices)}
    names = tuple(ir.instructions[i].name for i in indices)
    for i in indices:
        item = ir.instructions[i]
        if (
            item.name not in ("rx", "ry", "rz")
            or item.matrix is not None
            or item.metadata.get("is_channel")
            or len(item.wires) != 1
        ):
            raise ValueError(
                "only native rx, ry and rz instructions accept replay angles"
            )
    return target, slots, names


def _freeze(
    ir: CircuitIR, target: torch.device, bsz: int, slots: dict[int, int]
) -> list[_Entry]:
    dtype = torch.complex128 if ir.dtype == "complex128" else torch.complex64
    steps: list[_Entry] = []
    for index, item in enumerate(ir):
        if index in slots:
            steps.append(_Rotation(item.wires, slots[index]))
            continue
        channel = bool(item.metadata.get("is_channel"))
        if channel:
            ops = _channel_operators(item)
            matrices = tuple(ops.kraus if isinstance(ops, KrausChannel) else ops)
        else:
            matrices = (gate_matrix(item, bsz=bsz, device=target, dtype=dtype),)
        if any(m.requires_grad for m in matrices):
            raise ValueError("density replay requires fixed, non-trainable matrices")
        frozen = tuple(m.to(device=target, dtype=dtype, copy=True) for m in matrices)
        width = 1 << len(item.wires)
        if not frozen or any(
            m.shape not in ((width, width), (1, width, width), (bsz, width, width))
            for m in frozen
        ):
            raise ValueError("invalid operator or batch shape in density replay")
        step = (channel, item.wires, frozen)
        steps.append(step)
    return steps


def prepare_density_replay(
    ir: CircuitIR,
    *,
    device: torch.device | str = "cuda",
    bsz: int = 1,
    return_cpu: bool = False,
    parameter_indices: Sequence[int] = (),
    fuse: bool = True,
) -> _DensityReplay:
    """Prepare a static circuit as a single-stream CUDA inference plan.

    The returned callable starts from zero on each run and returns an independent
    density matrix on CUDA or in pinned host memory with return_cpu=True.
    Set parameter_indices to the instruction positions of RX, RY or RZ gates
    to replace on every call. Pass CUDA angles in order (float32 for complex64, float64 for complex128), either
    one per position or one per position and batch row. All other gates are
    frozen. Set fuse=False to retain the original instruction boundaries.
    Preparation includes matrix construction, warmup and graph capture. Call outside capture
    and use the same CUDA stream for subsequent replays.
    """
    target, slots, names = _validate_static(
        ir, device, bsz, parameter_indices, allow_double=True
    )
    double = ir.dtype == "complex128"
    dtype = torch.complex128 if double else torch.complex64
    with torch.get_device_module(target).device(target):
        owner = torch.get_device_module(target).current_stream()
        target = owner.device
        angles = (
            torch.zeros(
                (len(slots), bsz),
                device=target,
                dtype=torch.float64 if double else torch.float32,
            )
            if slots
            else None
        )
        steps = _freeze(ir, target, bsz, slots)
        uniform = _uniform_density(steps, ir.n_wires) if fuse else None
        if uniform is not None:
            steps = steps[ir.n_wires :]
        launch = (
            _local_density_launcher("cuda", ir.dtype)
            if fuse and ir.n_wires <= 16 and bsz <= 65535
            else None
        )
        if launch is not None and double:
            steps = _double_steps(_monomial_blocks(steps, ir.n_wires))
        elif launch is not None:
            steps = [
                _select_step(step, ir.n_wires)
                for step in _fuse_steps(
                    _monomial_blocks(_prepare_noise(steps), ir.n_wires)
                )
            ]
        elif fuse:
            steps = _fuse_steps(steps)

        def execute() -> torch.Tensor:
            dim = 1 << ir.n_wires
            if uniform is not None:
                rho = torch.full((bsz, dim, dim), uniform, device=target, dtype=dtype)
            else:
                rho = torch.zeros((bsz, dim, dim), device=target, dtype=dtype)
                rho[:, 0, 0].fill_(1)
            rotations = _rotation_matrices(angles, names) if angles is not None else []
            for entry in steps:
                if isinstance(entry, _Prepared):
                    assert launch is not None
                    rho = rho.contiguous()
                    updated = launch(
                        rho,
                        (entry.coefficients,),
                        entry.wires,
                        reuse=True,
                        prepared=entry.kind,
                    )
                    if updated is None:
                        raise RuntimeError(
                            "prepared density map rejected private storage"
                        )
                    rho = updated
                    continue
                gates: tuple[torch.Tensor, ...]
                if isinstance(entry, _Rotation):
                    is_channel, wires, gates = (
                        False,
                        entry.wire,
                        (rotations[entry.slot],),
                    )
                else:
                    is_channel, wires, gates = entry
                rho = _local_density(
                    rho,
                    gates,
                    wires,
                    ir.n_wires,
                    channel=is_channel,
                    reuse=ir.n_wires >= 14,
                )
            return rho

        graph, result = _capture(owner, execute)

    return _DensityReplay(graph, result, owner, tuple(steps), angles, return_cpu)
