"""Lower scalar diagonal and unary layers to bounded statevector passes."""

from __future__ import annotations

from functools import lru_cache
from itertools import groupby
from typing import TYPE_CHECKING

import torch

from ...kernels.triton.statevector.aot.catalog import WideArtifactKind

if TYPE_CHECKING:
    LayerStep = tuple[WideArtifactKind, tuple[torch.Tensor, ...], tuple[int, ...]]
    LayerPlan = tuple[list[LayerStep], torch.Tensor | None]

from flagquantum.core.ir.circuit import Instruction

from ...matrices import cphase_mat, rx_mat, rxx_mat, ry_mat, rz_mat, rzz_mat, u3_mat
from .cost import available_state_bytes
from .dense import _can_precompose, _embedded_matrix, _GateKey
from .product import _product_vector, materialize_product_prefix, prepare_product_tables


def _matrix(gate: _GateKey) -> torch.Tensor:
    name, wires, params = gate
    return _embedded_matrix(len(wires), (name, tuple(range(len(wires))), params))


def _operators(word: tuple[_GateKey, ...]) -> list[torch.Tensor]:
    """Batch repeated parameterized operators with the standard CPU builders."""
    builders = {
        "rx": rx_mat,
        "ry": ry_mat,
        "rz": rz_mat,
        "u3": u3_mat,
        "rxx": rxx_mat,
        "rzz": rzz_mat,
        "cphase": cphase_mat,
    }
    rows: dict[str, list[tuple[int | float, ...]]] = {}
    for name, _, params in word:
        if name in builders:
            values = dict(params)
            keys = ("theta", "phi", "lbd") if name == "u3" else ("theta",)
            rows.setdefault(name, []).append(tuple(values[k] for k in keys))
    batches = {
        name: iter(
            builders[name](torch.tensor(values, device="cpu", dtype=torch.float32)).to(
                torch.complex128
            )
        )
        for name, values in rows.items()
    }
    return [next(batches[g[0]]) if g[0] in batches else _matrix(g) for g in word]


def _phase_tables(n: int, qubit: int, controls: list[_GateKey]) -> torch.Tensor:
    # The target is absent from the compressed pair index. Splitting the
    # remaining bits bounds each table by 2**15 entries for n <= 31.

    factors = torch.ones((n - 1, 2), dtype=torch.complex128, device="cpu")
    for gate in controls:
        a, b = gate[1]
        other = b if a == qubit else a
        factors[other - int(other > qubit), 1] *= _matrix(gate)[3, 3]
    split = (n - 1) // 2
    return torch.cat(
        (_product_vector(factors[-split:]), _product_vector(factors[:-split]))
    ).to(torch.complex64)


def _swap_map(n: int, swaps: list[_GateKey]) -> torch.Tensor:
    sources = list(range(n))
    for _, (a, b), _ in swaps:
        sources[a], sources[b] = sources[b], sources[a]
    return _permutation_map(tuple(sources))


def _permutation_map(sources: tuple[int, ...]) -> torch.Tensor:
    """Map each output qubit to the input axis holding its amplitude bit."""
    n = len(sources)
    split = n // 2
    low = torch.arange(1 << split, dtype=torch.int32, device="cpu")
    high = torch.arange(1 << (n - split), dtype=torch.int32, device="cpu") << split
    output = torch.zeros(len(low) + len(high), dtype=torch.int32, device="cpu")
    for wire, source in enumerate(sources):
        bit = n - 1 - wire
        indices = low if bit < split else high
        start = 0 if bit < split else len(low)
        output[start : start + len(indices)] |= ((indices >> bit) & 1) << (
            n - 1 - source
        )
    return output


def _rotations(
    n: int, gates: tuple[_GateKey, ...], matrices: tuple[torch.Tensor, ...]
) -> list[LayerStep] | None:
    # Independently compose each qubit, then spread the three least significant
    # bits across groups for coalesced state loads.
    operators: dict[int, torch.Tensor] = {}
    for gate, op in zip(gates, matrices, strict=True):
        wire = gate[1][0]
        operators[wire] = op @ operators[wire] if wire in operators else op
    if len(operators) < 8:
        return None
    return _rotation_steps(n, operators)


def _rotation_steps(n: int, operators: dict[int, torch.Tensor]) -> list[LayerStep]:
    wires = sorted(operators)
    low = [w for w in wires if w >= n - 3]
    high = [w for w in wires if w < n - 3]
    sizes = [8] * (len(wires) // 8)
    remaining = len(wires) % 8
    if remaining:
        sizes.append(remaining)
    result: list[LayerStep] = []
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
            _as_complex(
                (
                    operators[a][:, None, :, None] * operators[b][None, :, None, :]
                ).reshape(4, 4)
            )
            for a, b in zip(group[::2], group[1::2], strict=True)
        )
        kind: WideArtifactKind = (
            "matrix2",
            "factor-pair",
            "factor-triple",
            "factor-quad",
        )[len(matrices) - 1]
        result.append((kind, matrices, tuple(n - 1 - w for w in group)))
    return result


def _as_complex(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.to(torch.complex64).contiguous()


@lru_cache(maxsize=128)
def _parity_index(width: int, edges: tuple[tuple[int, int], ...]) -> torch.Tensor:
    """Encode up to eight edge parities as a table index."""
    indices = torch.arange(1 << width, device="cpu")
    codes = torch.zeros(len(indices), dtype=torch.long, device="cpu")
    for a, b in edges:
        codes <<= 1
        codes |= ((indices >> a) ^ (indices >> b)) & 1
    return codes


def _parity_terms(
    n: int,
    gates: tuple[_GateKey, ...],
    matrices: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor | None:
    """Evaluate each block of local RZZ edges with one cached index lookup."""
    split = n // 2
    widths = (split, n - split)
    local: tuple[list[tuple[tuple[int, int], torch.Tensor]], ...] = ([], [])
    terms = torch.zeros((16, 6), dtype=torch.float32, device="cpu")
    terms[:, 2] = terms[:, 4] = 1
    row = 0
    if matrices is None:
        matrices = tuple(_operators(gates))
    for gate, m in zip(gates, matrices, strict=True):
        a, b = (n - 1 - w for w in gate[1])
        if (a < split) == (b < split):
            part = int(a >= split)
            shift = part * split
            local[part].append(((a - shift, b - shift), m.diagonal()[:2]))
        else:
            if row == len(terms):
                return None
            terms[row, 0], terms[row, 1] = a, b
            terms[row, 2:] = torch.view_as_real(m.diagonal()[:2]).flatten()
            row += 1
    tables = []
    for width, items in zip(widths, local, strict=True):
        table = torch.ones(1 << width, dtype=torch.complex128, device="cpu")
        for start in range(0, len(items), 8):
            edges, values = zip(*items[start : start + 8], strict=True)
            table *= _product_vector(values).index_select(
                0, _parity_index(width, edges)
            )
        tables.append(table)
    return torch.cat(
        (
            terms.ravel(),
            torch.tensor([split, 0], dtype=torch.float32, device="cpu"),
            _as_complex(torch.cat(tables)).view(torch.float32),
        )
    )


def _fanout_vectors(
    n: int, word: tuple[_GateKey, ...], control: int, limit: int = 7
) -> tuple[int, torch.Tensor]:
    """Expand one binary history per control mixer, shared by all its targets."""
    factors = torch.zeros((n, 1, 2), dtype=torch.complex128, device="cpu")
    factors[:, :, 0] = 1
    rank = 0
    projected = False
    stop = len(word)
    for index, ((_, wires, _), op) in enumerate(
        zip(word, _operators(word), strict=True)
    ):
        if len(wires) == 1:
            wire = wires[0]
            factors[wire] = factors[wire] @ op.T
            if wire == control:
                projected = False
            continue
        if not projected:
            rank = factors.shape[1]
            if rank >= 1 << limit:
                stop = index
                break
            factors = torch.cat((factors, factors), dim=1)
            factors[control, :rank, 1] = 0
            factors[control, rank:, 0] = 0
            projected = True
        target = wires[1] if wires[0] == control else wires[0]
        # CZ and controlled phase are symmetric, CX has control first.
        factors[target, rank:] = factors[target, rank:] @ op[2:, 2:].T

    return stop, factors


def _fanout_prefix(
    n: int,
    word: tuple[_GateKey, ...],
    control: int,
    limit: int = 7,
    *,
    device: torch.device | str = "cpu",
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Transfer compact half-products and build the large outer products locally."""
    stop, factors = _fanout_vectors(n, word, control, limit)

    def product(group: torch.Tensor) -> torch.Tensor:
        def half(rows: torch.Tensor) -> torch.Tensor:
            values = rows[0]
            for vector in rows[1:]:
                values = (values[:, :, None] * vector[:, None, :]).reshape(
                    len(values), -1
                )
            return _as_complex(values).to(device)

        if len(group) == 1:
            return half(group)
        center = len(group) // 2
        high, low = half(group[:center]), half(group[center:])
        return (high[:, :, None] * low[:, None, :]).reshape(len(high), -1)

    return stop, product(factors[: n // 2]), product(factors[n // 2 :])


@lru_cache(maxsize=4)
def _prepare_fanout(
    n: int, word: tuple[_GateKey, ...], control: int, device: torch.device
) -> tuple[int, torch.Tensor, torch.Tensor]:
    with torch.no_grad(), torch.inference_mode(False):
        return _fanout_prefix(n, word, control, device=device)


def _fanout(n: int, word: tuple[_GateKey, ...], control: int) -> LayerPlan | None:
    """Factor shared-control gates into local bases and one diagonal pass."""
    identity = torch.eye(2, dtype=torch.complex128, device="cpu")
    h = _matrix(("h", (0,), ()))
    pending: dict[int, torch.Tensor] = {}
    before: dict[int, torch.Tensor] = {}
    phases: list[_GateKey] = []
    steps: list[LayerStep] = []

    def flush(rotation: torch.Tensor) -> None:
        if n >= 25 and len(before) % 2 and len(before) < n:
            # One identity lane avoids a standalone single-qubit state pass.
            before[next(w for w in range(n) if w not in before)] = identity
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

    for gate, op in zip(word, _operators(word), strict=True):
        if len(steps) >= 256:
            return None
        name, wires, _ = gate
        if len(wires) == 1:
            wire = wires[0]
            if wire == control:
                flush(op)
            else:
                pending[wire] = op @ pending.get(wire, identity)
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


@lru_cache(maxsize=32)
def _parity_groups(
    n: int, qubits: tuple[tuple[int, ...], ...]
) -> tuple[tuple[bool, tuple[int, ...]], ...]:
    """Even levels contain commuting phases, odd levels contain unary gates."""
    levels = [0] * n
    buckets: dict[int, list[int]] = {}
    for index, operands in enumerate(qubits):
        level = max(levels[w] for w in operands)
        if level % 2 != int(len(operands) == 1):
            level += 1
        for w in operands:
            levels[w] = level
        buckets.setdefault(level, []).append(index)
    ordered = (i for level in sorted(buckets) for i in buckets[level])
    return tuple(
        (diagonal, tuple(run))
        for diagonal, run in groupby(ordered, key=lambda i: len(qubits[i]) == 2)
    )


def _lower(n: int, word: tuple[_GateKey, ...]) -> LayerPlan | None:
    steps: list[LayerStep] = []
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
        pending: dict[tuple[int, ...], list[_GateKey]] = {}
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
        ops = _operators(tuple(gates))
        for diagonal, indices in _parity_groups(n, tuple(g[1] for g in gates)):
            group = tuple(gates[i] for i in indices)
            matrices = tuple(ops[i] for i in indices)
            if not diagonal:
                rotations = _rotations(n, group, matrices)
                if rotations is None:
                    return None
                steps.extend(rotations)
                continue
            if len(steps) >= 64:
                return None
            terms = _parity_terms(n, group, matrices)
            if terms is None:
                return None
            steps.append(("parity-phases", (terms,), ()))
    else:
        return None
    return steps, _swap_map(n, swaps) if swaps else None


@lru_cache(maxsize=4)
def _prepare(
    n: int, word: tuple[_GateKey, ...], device: torch.device, control: int | None = None
) -> tuple[tuple[LayerStep, ...], torch.Tensor | None] | None:
    with torch.no_grad(), torch.inference_mode(False):
        plan = _lower(n, word) if control is None else _fanout(n, word, control)
        if plan is None:
            return None
        steps, permutation = plan

        # One blocking transfer publishes the immutable payload across streams.
        # Use float lanes for both complex matrices and real parity tables.
        arrays = [a for _, group, _ in steps for a in group]
        if not arrays:
            return (), (None if permutation is None else permutation.to(device))
        # Preserve 16-byte pointer alignment for AOT kernels following a table.
        lanes = [a.reshape(-1).view(torch.float32) for a in arrays]
        packed = torch.cat(
            [
                v if len(v) % 4 == 0 else torch.nn.functional.pad(v, (0, -len(v) % 4))
                for v in lanes
            ]
        )
        payload = packed.to(device)
        offset = 0

        def view(array: torch.Tensor) -> torch.Tensor:
            nonlocal offset
            size = array.nbytes // 4
            result = payload.narrow(0, offset, size)
            offset += (size + 3) & ~3
            if array.dtype == torch.complex64:
                result = result.view(torch.complex64)
            return result.reshape(array.shape)

        return tuple(
            (kind, tuple(map(view, group)), bits) for kind, group, bits in steps
        ), (None if permutation is None else permutation.to(device))


def try_layers(
    instructions: tuple[Instruction, ...], n: int, device: torch.device
) -> torch.Tensor | None:
    if not 22 <= n <= 30 or not 32 <= len(instructions) <= 1024:
        return None
    control = None
    pairs = [i for i in instructions if len(i.wires) == 2]
    if len(pairs) < 16:
        return None
    if n < 28 and all(i.name in ("cx", "cz", "cphase") for i in pairs):
        common = set(pairs[0].wires)
        for item in pairs:
            common.intersection_update(
                item.wires[:1] if item.name == "cx" else item.wires
            )
        if len(common) == 1 and len({w for item in pairs for w in item.wires}) >= 9:
            control = next(iter(common))
    if control is None and (
        sum(i.name != "swap" for i in pairs) < 16
        or any(i.name not in ("rzz", "cphase", "cz", "swap") for i in pairs)
    ):
        return None
    # Non-layered circuits proceed to the factor planner. Only scan scalar
    # operands here when the interaction pattern admits a layer schedule.
    if not all(map(_can_precompose, instructions)):
        return None
    cut = 0
    if control is None:
        cut = next(k for k, i in enumerate(instructions) if len(i.wires) == 2)
        if len({i.wires[0] for i in instructions[:cut]}) < 8:
            return None
    # Reserve two state buffers and space for the bounded phase tables.
    if available_state_bytes(device) < 2 * (8 << n) + (40 << 20):
        return None
    from ...kernels.triton.statevector import runtime_tile_aot as aot
    from ...kernels.triton.statevector.aot import launch as cuda_launch

    word = tuple(
        (i.name, i.wires, tuple(sorted(i.params.items()))) for i in instructions
    )
    factors = None
    if (
        control is not None
        and n >= 25
        and torch.get_float32_matmul_precision() == "highest"
    ):
        cut, left, right = _prepare_fanout(n, word, control, device)
        factors = (left, right)
    prepared = _prepare(n, word[cut:], device, control)
    if prepared is None:
        return None
    steps, permutation = prepared
    functions = aot.wide_matrix_aot_functions(
        device, tuple(dict.fromkeys(k for k, _, _ in steps)) or ("matrix1",)
    )
    if functions is None:
        return None
    expansion = None
    if permutation is not None:
        expansion = aot.product_expansion_aot_function(device)
        if expansion is None:
            return None
    if factors is not None:
        state = (factors[0].T @ factors[1]).reshape(1, -1)
    elif control is not None:
        state = torch.zeros((1, 1 << n), device=device, dtype=torch.complex64)
        state[0, :1].fill_(1)
    else:
        prefix = prepare_product_tables(
            n, tuple((w[0], name, params) for name, w, params in word[:cut]), device
        )
        state = materialize_product_prefix(prefix, n, str(device))
    for kind, matrices, bits in steps:
        state = cuda_launch.launch_wide_matrix_aot(
            functions[kind], kind, state, matrices, bits
        )
    if expansion is not None:
        assert permutation is not None
        state = cuda_launch.launch_product_expansion_aot(
            expansion, state, permutation, n
        )
    return state
