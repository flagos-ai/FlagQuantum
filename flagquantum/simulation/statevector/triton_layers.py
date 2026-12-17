"""Lower scalar diagonal and unary layers to bounded statevector passes."""

from __future__ import annotations

from functools import lru_cache
from itertools import groupby

import numpy as np
import torch

from flagquantum.core.ir.circuit import Instruction

from .triton_dense import _can_precompose, _embedded_matrix, _GateKey
from .triton_product import (
    _product_vector,
    materialize_product_prefix,
    prepare_product_tables,
)


def _matrix(gate: _GateKey) -> np.ndarray:
    name, wires, params = gate
    return _embedded_matrix(len(wires), (name, tuple(range(len(wires))), params))


def _phase_tables(n, wire, controls):
    # The target is absent from the compressed pair index. Splitting the
    # remaining bits bounds each table by 2**15 entries for n <= 31.
    factors = np.ones((n - 1, 2), dtype=np.complex128)
    for gate in controls:
        a, b = gate[1]
        other = b if a == wire else a
        factors[other - int(other > wire), 1] *= _matrix(gate)[3, 3]
    split = (n - 1) // 2
    return np.concatenate(
        (_product_vector(factors[-split:]), _product_vector(factors[:-split]))
    ).astype(np.complex64)


def _swap_map(n, swaps):
    sources = list(range(n))
    for _, (a, b), _ in swaps:
        sources[a], sources[b] = sources[b], sources[a]
    return _permutation_map(tuple(sources))


def _permutation_map(sources: tuple[int, ...]) -> np.ndarray:
    """Map each output wire to the input axis holding its amplitude bit."""
    n = len(sources)
    split = n // 2
    low = np.arange(1 << split, dtype=np.int32)
    high = np.arange(1 << (n - split), dtype=np.int32) << split
    output = np.zeros(len(low) + len(high), dtype=np.int32)
    for wire, source in enumerate(sources):
        bit = n - 1 - wire
        indices = low if bit < split else high
        start = 0 if bit < split else len(low)
        output[start : start + len(indices)] |= ((indices >> bit) & 1) << (
            n - 1 - source
        )
    return output


def _rotations(n, gates):
    # Independently compose each wire, then spread the three least significant
    # bits across groups for coalesced state loads.
    operators = {}
    for gate in gates:
        wire = gate[1][0]
        operators[wire] = (
            _matrix(gate) @ operators[wire] if wire in operators else _matrix(gate)
        )
    if len(operators) < 8:
        return None
    return _rotation_steps(n, operators)


def _rotation_steps(n: int, operators: dict[int, np.ndarray]):
    wires = sorted(operators)
    low = [w for w in wires if w >= n - 3]
    high = [w for w in wires if w < n - 3]
    sizes = [8] * (len(wires) // 8)
    remaining = len(wires) % 8
    if remaining:
        sizes.append(remaining)
    result = []
    for size in sizes:
        group = [low.pop()] if low else []
        while len(group) < size:
            group.append(high.pop() if high else low.pop())
        if size % 2:
            wire = group.pop()
            result.append(("matrix1", (_as_complex(operators[wire]),), (n - 1 - wire,)))
        if not group:
            continue
        matrices = tuple(
            _as_complex(np.kron(operators[a], operators[b]))
            for a, b in zip(group[::2], group[1::2], strict=True)
        )
        kind = ("matrix2", "factor-pair", "factor-triple", "factor-quad")[
            len(matrices) - 1
        ]
        result.append((kind, matrices, tuple(n - 1 - w for w in group)))
    return result


def _as_complex(matrix):
    return np.ascontiguousarray(matrix, dtype=np.complex64)


def _parity_terms(n, gates):
    """Fold edges within either half into lookup tables; retain up to 16 cut edges."""
    split = n // 2
    indices = [np.arange(1 << split), np.arange(1 << (n - split)) << split]
    tables = [np.ones(len(i), dtype=np.complex128) for i in indices]
    terms = np.zeros((16, 6), dtype=np.float32)
    terms[:, 2] = terms[:, 4] = 1
    row = 0
    for gate in gates:
        a, b = (n - 1 - w for w in gate[1])
        m = _matrix(gate)
        if (a < split) == (b < split):
            part = int(a >= split)
            i = indices[part]
            tables[part] *= np.where((((i >> a) ^ (i >> b)) & 1) != 0, m[1, 1], m[0, 0])
        else:
            if row == len(terms):
                return None
            terms[row] = (a, b, m[0, 0].real, m[0, 0].imag, m[1, 1].real, m[1, 1].imag)
            row += 1
    return np.concatenate(
        (
            terms.ravel(),
            np.array([split, 0], dtype=np.float32),
            _as_complex(np.concatenate(tables)).view(np.float32),
        )
    )


def _fanout(n: int, word: tuple[_GateKey, ...], control: int):
    """Factor shared-control gates into local bases and one diagonal pass."""
    identity = np.eye(2, dtype=np.complex128)
    h = _matrix(("h", (0,), ()))
    pending = {}
    before = {}
    phases = []
    steps = []

    def flush(rotation):
        steps.extend(_rotation_steps(n, before))
        if phases:
            steps.append(
                (
                    "phase-rotation",
                    (_phase_tables(n, control, phases), _as_complex(rotation)),
                    (n - 1 - control, (n - 1) // 2),
                )
            )
        else:
            steps.append(("matrix1", (_as_complex(rotation),), (n - 1 - control,)))
        before.clear()
        phases.clear()

    for gate in word:
        if len(steps) >= 256:
            return None
        name, wires, _ = gate
        if len(wires) == 1:
            wire = wires[0]
            if wire == control:
                flush(_matrix(gate))
            else:
                pending[wire] = _matrix(gate) @ pending.get(wire, identity)
            continue
        target = wires[1] if wires[0] == control else wires[0]
        if target in before:
            flush(identity)
        local = pending.pop(target, identity)
        if name == "cx":
            # CX = (I x H) CZ (I x H). Carry the exit H into the next layer.
            before[target] = h @ local
            pending[target] = h
            phases.append(("cz", wires, ()))
        else:
            before[target] = local
            phases.append(gate)
    if phases:
        flush(identity)
    steps.extend(_rotation_steps(n, pending))
    return steps, None


def _lower(n, word):
    steps = []
    mapping = list(range(n))
    swaps = []
    gates = []
    for name, wires, params in word:
        if name == "swap":
            a, b = wires
            mapping[a], mapping[b] = mapping[b], mapping[a]
            swaps.append((name, wires, params))
        else:
            gates.append((name, tuple(mapping[w] for w in wires), params))
    kinds = {name for name, wires, _ in gates if len(wires) == 2}
    if kinds and kinds <= {"cphase", "cz"}:
        # Diagonal gates commute. Consume each edge at the first unary
        # operation touching either endpoint, never across that operation.
        pending = {}
        for gate in gates:
            _, wires, _ = gate
            if len(wires) == 2:
                pending.setdefault(tuple(sorted(wires)), []).append(gate)
                continue
            wire = wires[0]
            controls = [
                item
                for edge in tuple(pending)
                if wire in edge
                for item in pending.pop(edge)
            ]
            if not controls or len(steps) >= 64:
                return None
            steps.append(
                (
                    "phase-rotation",
                    (_phase_tables(n, wire, controls), _as_complex(_matrix(gate))),
                    (n - 1 - wire, (n - 1) // 2),
                )
            )
        if pending or not steps:
            return None
    elif kinds == {"rzz"}:
        # Even levels contain commuting phases, odd levels contain unary gates.
        # Each wire advances monotonically, including when a pair joins levels.
        levels = [0] * n
        buckets = {}
        for gate in gates:
            wires = gate[1]
            level = max(levels[w] for w in wires)
            if level % 2 != int(len(wires) == 1):
                level += 1
            for w in wires:
                levels[w] = level
            buckets.setdefault(level, []).append(gate)
        ordered = (g for level in sorted(buckets) for g in buckets[level])
        for diagonal, run in groupby(ordered, key=lambda g: len(g[1]) == 2):
            group = tuple(run)
            if not diagonal:
                rotations = _rotations(n, group)
                if rotations is None:
                    return None
                steps.extend(rotations)
                continue
            if len(steps) >= 64:
                return None
            terms = _parity_terms(n, group)
            if terms is None:
                return None
            steps.append(("parity-phases", (terms,), ()))
    else:
        return None
    return steps, _swap_map(n, swaps) if swaps else None


@lru_cache(maxsize=4)
def _prepare(n, word, device, control=None):
    with torch.no_grad(), torch.inference_mode(False):
        plan = _lower(n, word) if control is None else _fanout(n, word, control)
        if plan is None:
            return None
        steps, permutation = plan

        def upload(array):
            return torch.from_numpy(array).to(device)

        return tuple(
            (kind, tuple(map(upload, arrays)), bits) for kind, arrays, bits in steps
        ), None if permutation is None else upload(permutation)


def try_layers(
    instructions: tuple[Instruction, ...], n: int, device: torch.device
) -> torch.Tensor | None:
    if not 22 <= n <= 30 or not 32 <= len(instructions) <= 1024:
        return None
    control = None
    pairs = [i for i in instructions if len(i.wires) == 2]
    if len(pairs) < 16 or not all(_can_precompose(i) for i in instructions):
        return None
    if n < 28 and all(i.name in ("cx", "cz", "cphase") for i in pairs):
        common = set(pairs[0].wires)
        for item in pairs:
            common.intersection_update(
                item.wires[:1] if item.name == "cx" else item.wires
            )
        if len(common) == 1 and len({w for item in pairs for w in item.wires}) >= 9:
            control = next(iter(common))
    cut = 0
    if control is None:
        if sum(i.name != "swap" for i in pairs) < 16 or any(
            i.name not in ("rzz", "cphase", "cz", "swap") for i in pairs
        ):
            return None
        cut = next(k for k, i in enumerate(instructions) if len(i.wires) == 2)
        if len({i.wires[0] for i in instructions[:cut]}) < 8:
            return None
    # Reserve two state buffers and space for the bounded phase tables.
    free, _ = torch.cuda.mem_get_info(device)
    reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if free + reusable < 2 * (8 << n) + (40 << 20):
        return None
    from ..kernels.triton.statevector import runtime_tile_aot as aot

    word = tuple(
        (i.name, i.wires, tuple(sorted(i.params.items()))) for i in instructions
    )
    prepared = _prepare(n, word[cut:], device, control)
    if prepared is None:
        return None
    steps, permutation = prepared
    functions = aot.wide_matrix_aot_functions(
        device, tuple(dict.fromkeys(k for k, _, _ in steps))
    )
    if functions is None:
        return None
    expansion = None
    if permutation is not None:
        expansion = aot.product_expansion_aot_function(device)
        if expansion is None:
            return None
    if control is not None:
        state = torch.zeros((1, 1 << n), device=device, dtype=torch.complex64)
        state[0, :1].fill_(1)
    else:
        prefix = prepare_product_tables(
            n, tuple((w[0], name, params) for name, w, params in word[:cut]), device
        )
        state = materialize_product_prefix(prefix, n, str(device))
    for kind, matrices, bits in steps:
        state = aot.launch_wide_matrix_aot(functions[kind], kind, state, matrices, bits)
    if expansion is not None:
        state = aot.launch_product_expansion_aot(expansion, state, permutation, n)
    return state
