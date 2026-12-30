"""Exact backward support for local Pauli expectations on product inputs."""

from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cached_property
from math import isqrt
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction, ensure_circuit_ir
from flagquantum.simulation.gate_matrix import _PARAMETER_BATCH_WINDOW, gate_matrix
from flagquantum.simulation.tensor_network.local import (
    _build_tensor_network_plan,
    _initial_state_tensors,
)
from flagquantum.simulation.tensor_network.models import (
    CompiledTNNode,
    CompiledTNProgram,
    TensorNetworkContractionPlan,
    TensorNetworkExpectationPlan,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.observables import (
    _bind_expectation,
    _fixed_gate_matrix_like,
)

from .slice_replay import _EIGHT_RANK_LIMIT, _PACKED_REPLAY_LIMIT, _PREPARED_GRID_LIMIT
from .training_sweep import _GENERAL_NODE_LIMIT, _SWEEP_NODE_LIMIT

_Axes = tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]


_Factors = list[tuple[torch.Tensor, torch.Tensor]]
_LayoutKey = tuple[int, tuple[tuple[str, tuple[int, ...]], ...]]
_TraceRun = tuple[range, torch.Tensor, torch.Tensor]


_RotationGroups = tuple[tuple[int, ...], ...]


def _rotation_groups(key: _LayoutKey, order: tuple[int, ...]) -> _RotationGroups:
    """Group rows of the final producer order, retaining no device tensors."""
    groups: dict[str, list[int]] = {}
    for row, index in enumerate(order):
        groups.setdefault(key[1][index][0], []).append(row)
    return tuple(tuple(rows) for rows in groups.values())


def _rotation_batch(
    program: CircuitIR,
    order: tuple[int, ...],
    groups: _RotationGroups,
    device: torch.device,
    angles: torch.Tensor | None = None,
) -> torch.Tensor:
    ops = program.instructions
    if angles is None:
        angles = torch.stack([ops[i].params["theta"] for i in order])

    def matrices(row: int, values: torch.Tensor) -> torch.Tensor:
        return gate_matrix(
            replace(ops[order[row]], params={"theta": values}),
            bsz=len(values),
            device=device,
            dtype=torch.complex128,
        )

    if len(groups) == 1:
        return matrices(0, angles)
    # Apply each native rotation once per family. Restore the CX producer
    # order before splitting controls and targets, including singleton groups.
    rows = torch.tensor(
        [row for group in groups for row in group], device=device, dtype=torch.long
    )
    chunks = angles.index_select(0, rows).split_with_sizes(
        [len(group) for group in groups]
    )
    grouped = torch.cat(
        [matrices(group[0], part) for group, part in zip(groups, chunks, strict=True)]
    )
    return torch.empty_like(grouped).index_copy_(0, rows, grouped)


def _prepared_pairs(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    zero = b[:, :, 0]
    return (a[:, :, 0, None] * torch.stack((zero, zero.flip(1)), dim=1)).unsqueeze(1)


def _control_bonds(a: torch.Tensor) -> torch.Tensor:
    return torch.diag_embed(a.transpose(1, 2)).transpose(1, 2)


def _target_traces(b: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (b.transpose(1, 2) @ b.conj(), b.transpose(1, 2) @ b.flip(1).conj()), dim=-1
    )


def _cx_matrices(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # CX swaps the target output rows only for control output one.
    target = torch.stack((b, b.flip(1)), dim=1)
    return a[:, :, None, :, None] * target[:, :, :, None, :]


@dataclass(frozen=True)
class _RotationLayout:
    """Structural slots only. Parameter values and their graph belong to each call."""

    key: _LayoutKey
    template: CompiledTNProgram
    order: tuple[int, ...]
    paired: int

    @cached_property
    def rotations(self) -> _RotationGroups:
        return _rotation_groups(self.key, self.order)

    def bind(
        self,
        program: CircuitIR,
        device: torch.device,
        targets: set[int],
        pairs: list[_TraceRun],
        factors: _Factors | None = None,
    ) -> TensorNetworkContractionPlan:
        # Order rows as unpaired gates, controls and targets.
        matrices = _rotation_batch(program, self.order, self.rotations, device)
        single, a, b = matrices.split_with_sizes(
            (len(self.order) - 2 * self.paired, self.paired, self.paired)
        )
        if factors is not None:
            factors.append((a, b))
        initial, _ = _initial_state_tensors(
            program,
            bsz=1,
            n_qubits=program.n_wires,
            device=device,
            dtype=torch.complex128,
        )
        tensors = (
            *initial,
            *single.unsqueeze(1).unbind(),
            *_cx_matrices(a, b).unbind(),
        )
        ket = self.template.bind(tensors, program_cache={})
        start = len(tensors) - self.paired
        # Keep consecutive traced targets as views of the original batches.
        # Unbinding both full batches would require backward to materialize
        # zero cotangents for every unselected rotation.
        i = start
        while i < len(tensors):
            if ket.nodes[i].labels[1] not in targets:
                i += 1
                continue
            first = i
            i += 1
            while i < len(tensors) and ket.nodes[i].labels[1] in targets:
                i += 1
            span = slice(first - start, i - start)
            pairs.append((range(first, i), a[span], b[span]))
        return ket


_last_rotations: ContextVar[_RotationLayout | None] = ContextVar(
    "tn_cone_rotations", default=None
)


@dataclass(frozen=True)
class TrainingCone:
    """A per-call program retaining the original live angle tensors."""

    program: CircuitIR
    axes: _Axes
    device: torch.device
    omitted: tuple[torch.Tensor, ...]

    fuse_pairs: bool = False
    chain: bool = False
    grid_limit: int = _PREPARED_GRID_LIMIT
    cell_sweep: bool = False

    @cached_property
    def _layout_key(self) -> _LayoutKey:
        # The cone owns an immutable instruction sequence for the entire
        # training call. Values can change at each update, names and qubits
        # cannot. Never retain the angle tensors in the structural key.
        return self.program.n_wires, tuple(
            (op.name, op.wires) for op in self.program.instructions
        )

    def bind(self) -> TensorNetworkContractionPlan:
        return self._bind()

    def _grid(self) -> "_GridLayout | None":
        x, y, z = self.axes
        grid = _last_grid.get()
        if (
            grid is not None
            and self.fuse_pairs
            and not x
            and not y
            and grid.z == z
            and len(grid.slots) <= self.grid_limit
            and grid.limits == (_SWEEP_NODE_LIMIT, _PACKED_REPLAY_LIMIT)
            and _PARAMETER_BATCH_WINDOW.get() is None
            and grid.key == self._layout_key
        ):
            return grid
        return None

    def angle_batch(self, parameters: tuple[torch.Tensor, ...]) -> "_GridAngles | None":
        """Map unique live leaf angles to the caller's optimizer slots once."""
        grid = self._grid()
        if grid is None or not parameters:
            return None
        device = parameters[0].device
        if any(
            type(p) not in (torch.Tensor, torch.nn.Parameter)
            or p.ndim
            or p.device != device
            or p.dtype != torch.float64
            or p.layout != torch.strided
            or not p.is_leaf
            or not p.requires_grad
            for p in parameters
        ):
            return None
        slots = {id(p): i for i, p in enumerate(parameters)}
        ops = self.program.instructions
        ordered = tuple(ops[i].params["theta"] for i in grid.order)
        indices = [slots.get(id(p), -1) for p in ordered]
        # Shared angles need accumulation. Subsets, duplicate optimizer
        # slots and hooks retain the ordinary leaf-by-leaf pullback.
        if (
            len(slots) != len(parameters)
            or -1 in indices
            or len(set(indices)) != len(indices)
        ):
            return None
        return _GridAngles(
            grid,
            ordered,
            torch.tensor(indices, device=device, dtype=torch.long),
            all(id(p) in slots for p in self.omitted),
        )

    def bind_expectation(self) -> tuple[TensorNetworkExpectationPlan, int]:
        """Keep a conjugate prefix for packed replay and trace terminal targets."""
        x, y, z = self.axes
        grid = self._grid()
        if grid is not None:
            self._check_omitted()
            return grid.bind(self.program, self.device)
        pairs: list[_TraceRun] = []
        factors: _Factors = []
        ket = self._bind(pairs, factors)
        plan = _bind_expectation(ket, x=x, y=y, z=z, share_constants=True)
        count = len(ket.nodes)
        if self.cell_sweep and factors:
            # A missing link can leave a target idle from the first row.
            # Keep that gate intact for pair preparation on the zero inputs.
            first = count - len(factors[0][0]) + plan.n_qubits // 2
            pairs = [
                (range(max(first, run.start), run.stop), a[skip:], b[skip:])
                for run, a, b in pairs
                if run.stop > first
                for skip in (max(0, first - run.start),)
            ]
        if pairs:
            plan = _trace_targets(plan, count, pairs)
            # Dense grids can build a large diagonal boundary before
            # reaching the sweep limit. Expose crossing controls as soon
            # as they outgrow the general search, keeping shallow cones on
            # their original path. A failed grid match still permits rebinding.
            wide = len(plan.nodes) > _SWEEP_NODE_LIMIT
            dense = (
                bool(factors)
                and (len(plan.nodes) > _GENERAL_NODE_LIMIT or plan.n_qubits % 2 == 1)
                and 4 * len(factors[0][0]) >= 7 * plan.n_qubits
            )
            # Long chains benefit from the same binary crossing bonds.
            # Short shallow chains already have small intermediates.
            deep_chain = (
                self.chain and bool(factors) and len(factors[0][0]) >= 4 * plan.n_qubits
            )
            if (
                factors
                and (wide or dense or deep_chain or self.cell_sweep)
                and len(plan.nodes) <= self.grid_limit + 2 * plan.n_qubits
            ):
                folded, size = _split_grid(
                    plan,
                    count,
                    self.program,
                    *factors[0],
                    z if not x and not y else (),
                    chain=self.chain,
                    cell_sweep=self.cell_sweep,
                    prepared_limit=self.grid_limit,
                )
                if wide or folded is not plan:
                    return folded, size
            # Smaller folded cones also have a fixed order for their traced
            # targets. Rebind directly without constructing a temporary ket,
            # its conjugate, then replacing the traced pairs a second time.
            if (
                factors
                and z
                and not x
                and not y
                and len(plan.nodes) <= _SWEEP_NODE_LIMIT
            ):
                layout = _last_rotations.get()
                if layout is not None:
                    start = count - layout.paired
                    traced = [i - start for run, _, _ in pairs for i in run]
                    _last_grid.set(
                        _GridLayout.compile(plan, count, layout, z, 0, [], traced)
                    )
        return plan, count

    def _check_omitted(self) -> None:
        # Nonfinite angles do not define unitary gates. Never silently discard
        # them, including after an update to a parameter shared with a live gate.
        with torch.no_grad():
            if self.omitted and not bool(
                torch.isfinite(torch.stack(self.omitted)).all()
            ):
                raise ValueError("nonfinite rotation outside the observable support")

    def _bind(
        self, pairs: list[_TraceRun] | None = None, factors: _Factors | None = None
    ) -> TensorNetworkContractionPlan:
        self._check_omitted()
        key = None
        observed = {wire for axis in self.axes for wire in axis}
        if (
            self.fuse_pairs
            and pairs is not None
            and _PARAMETER_BATCH_WINDOW.get() is None
        ):
            key = self._layout_key
            cached = _last_rotations.get()
            if cached is not None and cached.key == key:
                targets = {
                    label
                    for wire, label in enumerate(cached.template.output_labels[1:])
                    if wire not in observed
                }
                return cached.bind(self.program, self.device, targets, pairs, factors)
        plan = _build_tensor_network_plan(
            self.program,
            bsz=1,
            device=self.device,
            dtype=torch.complex128,
            write_cache=False,
            training=True,
        )

        if not self.fuse_pairs:
            return plan
        targets = set()
        if pairs is not None:
            targets = {
                label
                for wire, label in enumerate(plan.output_labels[1:])
                if wire not in observed
            }
        return _merge_rotations(plan, targets, pairs, key, factors)


def _merge_rotations(
    plan: TensorNetworkContractionPlan,
    targets: set[int],
    pairs: list[_TraceRun] | None,
    key: _LayoutKey | None,
    factors: _Factors | None = None,
) -> TensorNetworkContractionPlan:
    """Absorb the two incoming rotations of each eligible CX in a single batch.

    The cone admits only native scalar rotations and standard CX gates. Each
    output bond has a single consumer. The initial states still carry the
    singleton batch dimension after the fused gates drop it.
    """
    nodes = plan.nodes
    rotations = {
        node.labels[-2]: i
        for i, node in enumerate(nodes)
        if node.tensor.shape == (1, 2, 2)
    }
    groups: list[tuple[int, int, int]] = []
    for i, node in enumerate(nodes):
        if node.tensor.shape != (2, 2, 2, 2):
            continue
        left, right = node.labels[-2:]
        if left in rotations and right in rotations:
            groups.append((rotations[left], rotations[right], i))
    if not groups:
        return plan
    a = torch.cat([nodes[i].tensor for i, _, _ in groups])
    b = torch.cat([nodes[j].tensor for _, j, _ in groups])
    matrices = _cx_matrices(a, b)
    removed = {index for group in groups for index in group}
    result = [node for i, node in enumerate(nodes) if i not in removed]
    for (i, j, k), matrix in zip(groups, matrices.unbind(), strict=True):
        gate = nodes[k]
        labels = (*gate.labels[:2], nodes[i].labels[-1], nodes[j].labels[-1])
        if pairs is not None and labels[1] in targets:
            pairs.append(
                (range(len(result), len(result) + 1), nodes[i].tensor, nodes[j].tensor)
            )
        result.append(TensorNetworkNode(matrix, labels, gate.name))
    merged = replace(plan, nodes=tuple(result), path=())
    if key is not None:
        width, ops = key
        # Every CX must have two rotation producers. Unmatched rotations
        # occupy the leading rows of the dense batch.
        if len(nodes) == width + len(ops) and len(groups) == sum(
            name == "cx" for name, _ in ops
        ):
            if factors is not None:
                factors.append((a, b))
            order = tuple(
                i - width for i in range(width, len(nodes)) if i not in removed
            )
            order += tuple(i - width for i, _, _ in groups) + tuple(
                j - width for _, j, _ in groups
            )
            _last_rotations.set(
                _RotationLayout(
                    key, CompiledTNProgram.compile(merged), order, len(groups)
                )
            )
            return replace(merged, program_cache={})
    return merged


def _trace_targets(
    plan: TensorNetworkExpectationPlan,
    count: int,
    pairs: list[_TraceRun],
) -> TensorNetworkExpectationPlan:
    """Replace the two CX target paths by a single binary parity bond.

    For control outputs c and d the target trace is B† X^(c xor d) B.
    Keep both matrix indices, including for nonunitary numerical inputs,
    so the gate pullback differentiates the complete contraction.
    """
    nodes = list(plan.nodes)
    identity = {node.labels[1]: i for i, node in enumerate(nodes) if i > 2 * count}
    bond = 1 + max(k for node in nodes for k in node.labels)
    indices = [i for run, _, _ in pairs for i in run]
    eye = nodes[identity[nodes[indices[0]].labels[1]]].tensor
    xor = torch.stack((eye, eye.flip(0)), dim=-1)
    if len(pairs) == 1:
        _, a, b = pairs[0]
    else:
        a = torch.cat([left for _, left, _ in pairs])
        b = torch.cat([right for _, _, right in pairs])
    controls = _control_bonds(a)
    # Store target axes in ket, bra, parity order.
    targets = _target_traces(b)
    for i, control, target in zip(
        indices, controls.unbind(), targets.unbind(), strict=True
    ):
        ket, bra = nodes[i], nodes[i + count]
        c, t, u, v = ket.labels
        d, s, w, x = bra.labels
        nodes[i] = TensorNetworkNode(control, (c, u, t), ket.name)
        nodes[i + count] = TensorNetworkNode(control.conj(), (d, w, s), bra.name)
        j = identity[t]
        nodes[j] = TensorNetworkNode(xor, (t, s, bond), nodes[j].name)
        nodes.append(TensorNetworkNode(target, (v, x, bond), "target:" + ket.name))
        bond += 1
    return replace(plan, nodes=tuple(nodes), path=())


def _bounded_grid(ir: CircuitIR, *, odd_rows: bool = False) -> bool:
    """Recognize alternating grids with optional interior CX links.

    The first full matching prepares the pairs. The final full matching
    fixes the folded observable. Interior matchings may omit links, but
    must retain the same orientation and ordering. Bound the number of
    layers before scoring the actual open bonds of the folded graph.
    """
    side = isqrt(ir.n_wires)
    sides = (7, 9, 11, 13, 15, 17) if odd_rows else (6, 8, 10, 12)
    if side * side != ir.n_wires or side not in sides:
        return False
    ops = ir.instructions
    pos = 0
    sparse = False
    for layer in range(12):
        for wire in range(ir.n_wires):
            if pos == len(ops) or ops[pos].wires != (wire,):
                return False
            pos += 1
        stride = side if layer % 2 else 1
        complete = True
        for line in range(side):
            first = line if layer % 2 else line * side
            for col in range((layer // 2) % 2, side - 1, 2):
                u = first + col * stride
                if (
                    pos < len(ops)
                    and ops[pos].name == "cx"
                    and ops[pos].wires == (u, u + stride)
                ):
                    pos += 1
                else:
                    complete = False
        if pos == len(ops):
            depth = layer + 1
            if odd_rows:
                # The unmatched site alternates between the ends of each
                # line. Keep all interior links for the six-layer sweep.
                return complete and not sparse and depth == 6
            # Keep the seven-layer limit even when interior links are absent.
            if side == 12:
                return complete and depth == 7
            return (
                complete
                and depth >= 7
                and (depth <= (10 if side <= 8 else 8) or sparse)
            )
        if not complete:
            if layer == 0:
                return False
            sparse = True
    return False


def _bounded_chain(ir: CircuitIR, *, vectors: bool = False) -> bool:
    """Recognize full rotation rows alternating even and odd CX matchings.

    The folded cone saves relatively few gates on an open chain, but a pair of
    open intervals can exchange vectors instead of dense matrices. Limit
    deeper even rows to this case and bound the packed replay schedule.
    """
    width = ir.n_wires
    if width % 2 or len(ir.instructions) > _SWEEP_NODE_LIMIT:
        return False
    gates = iter(ir.instructions)
    for layer in range(16 if vectors else 10):
        for wire in range(width):
            op = next(gates, None)
            if op is None:
                return wire == 0 and layer >= 6 and (layer <= 10 or layer % 2 == 0)
            if op.wires != (wire,):
                return False
        for wire in range(layer % 2, width - 1, 2):
            op = next(gates, None)
            if op is None or op.name != "cx" or op.wires != (wire, wire + 1):
                return False
    return next(gates, None) is None


def training_cone(source: Any, axes: _Axes, world_size: int) -> TrainingCone | None:
    """Cancel disjoint unitaries against their adjoints from output to input."""
    if (
        not hasattr(source, "to_ir")
        or getattr(source, "n_qubits", 0) < 32
        or source.bsz != 1
        or source.dtype != torch.complex128
        or getattr(source, "_inputs", None) is not None
        or getattr(source, "_parameter_bindings", None) is not None
        or _PARAMETER_BATCH_WINDOW.get() is not None
        or torch.compiler.is_compiling()
        or torch.are_deterministic_algorithms_enabled()
    ):
        return None
    ir = ensure_circuit_ir(source)
    active = {wire for axis in axes for wire in axis}
    global_z = not axes[0] and not axes[1] and len(active) == ir.n_wires
    if not active or min(active) < 0 or max(active) >= ir.n_wires:
        return None
    # Pull a Z product through the terminal CX network before computing
    # support. Conjugation by CX(c,t) maps Z_t to Z_c Z_t and fixes Z_c.
    # Two copies of Z_c cancel, which can disconnect entire spatial strips.
    stop = len(ir.instructions)
    folded = False
    if not axes[0] and not axes[1] and len(active) > 1:
        support = active.copy()
        for gate in reversed(ir.instructions):
            if (
                gate.name != "cx"
                or gate.matrix is not None
                or gate.metadata
                or gate.params
                or len(gate.wires) != 2
            ):
                break
            control, target = gate.wires
            if target in support:
                support.symmetric_difference_update((control,))
            stop -= 1
        if 0 < len(support) < len(active):
            folded = True
            axes = ((), (), tuple(sorted(support)))
            active = support
        else:
            stop = len(ir.instructions)
    kept: list[Instruction] = []
    omitted: list[torch.Tensor] = []
    device = torch.device(source.device)
    angle_device: torch.device | None = None
    rotations = 0
    for op in reversed(ir.instructions[:stop]):
        if op.metadata or op.matrix is not None:
            return None
        if op.name == "cx" and not op.params and len(op.wires) == 2:
            if not active.isdisjoint(op.wires):
                active.update(op.wires)
                kept.append(op)
            continue
        if (
            op.name not in ("rx", "ry", "rz")
            or len(op.wires) != 1
            or set(op.params) != {"theta"}
        ):
            return None
        angle = op.params["theta"]
        if (
            type(angle) not in (torch.Tensor, torch.nn.Parameter)
            or angle.ndim != 0
            or angle.layout != torch.strided
            or angle.dtype != torch.float64
            or (angle_device is not None and angle.device != angle_device)
            or angle.device.type != device.type
            or (device.index is not None and angle.device != device)
            or not angle.is_leaf
            or not angle.requires_grad
        ):
            return None
        angle_device = angle.device
        if op.wires[0] in active:
            kept.append(op)
            rotations += 1
        else:
            omitted.append(angle)
    # Each retained rotation contributes a distinct binary output bond.
    # A folded output can save work even when every input site survives.
    if rotations < max(2, (world_size - 1).bit_length()) or not omitted:
        return None
    cell_sweep = (
        folded
        and global_z
        and world_size in (2, 4, 8, 16)
        and len(active) == ir.n_wires
        and _bounded_grid(ir)
    )
    chain = False
    if folded and not cell_sweep and 5 * len(kept) > 4 * len(ir.instructions):
        chain = (
            device.type == "cuda"
            and len(active) == ir.n_wires
            and _bounded_chain(
                ir,
                vectors=world_size == 2
                and global_z
                and 64 <= ir.n_wires <= 128
                and ir.n_wires % 4 == 0,
            )
        )
        if not chain:
            return None
    elif not folded and (
        2 * len(kept) > len(ir.instructions) or len(active) == ir.n_wires
    ):
        return None
    index = {wire: i for i, wire in enumerate(sorted(active))}

    def remap(qubits: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(index[w] for w in qubits)

    program = CircuitIR(
        len(index),
        (
            tuple(reversed(kept))
            if len(index) == ir.n_wires
            else tuple(replace(op, wires=remap(op.wires)) for op in reversed(kept))
        ),
        dtype="complex128",
    )
    x, y, z = axes
    # A full first matching keeps the initial row uniform. Two matchings'
    # worth of CX gates amortize fusion for a single rotation family.
    # Keep the higher density threshold for mixed batches.
    width = ir.n_wires
    # Odd square grids leave the last site of each row unpaired.
    # Its rotation stays in the single-gate batch, never a prepared pair.
    odd_grid = (
        width % 2 == 1
        and global_z
        and world_size in (2, 4, 8, 16)
        and _bounded_grid(ir, odd_rows=True)
    )
    matched = width - isqrt(width) if odd_grid else width
    first = program.instructions[width : width + matched // 2]
    pairs = len(kept) - rotations
    fuse = (
        folded
        and len(index) == width
        and (width % 2 == 0 or odd_grid)
        and (
            4 * pairs >= 7 * width
            or (
                pairs >= width and len({op.name for op in kept if op.name != "cx"}) == 1
            )
        )
        and all(len(op.wires) == 1 for op in program.instructions[:width])
        and all(op.name == "cx" for op in first)
        and len({i for op in first for i in op.wires}) == matched
    )
    return TrainingCone(
        program,
        (remap(x), remap(y), remap(z)),
        device,
        tuple(omitted),
        fuse,
        chain,
        (
            _EIGHT_RANK_LIMIT
            if world_size == 8 and not chain and width > 576 and global_z
            else _PREPARED_GRID_LIMIT
        ),
        cell_sweep,
    )


def _split_grid(
    plan: TensorNetworkExpectationPlan,
    count: int,
    program: CircuitIR,
    a: torch.Tensor,
    b: torch.Tensor,
    z: tuple[int, ...] = (),
    *,
    chain: bool = False,
    cell_sweep: bool = False,
    prepared_limit: int = _PREPARED_GRID_LIMIT,
) -> tuple[TensorNetworkExpectationPlan, int]:
    """Expose binary control bonds across alternating two-column boundaries.

    For a row-pair sweep the second row can pass a single control bit
    into the next column instead of carrying both target legs. Use the
    original rotation batches to preserve derivatives even at zero angles.
    """
    side = plan.n_qubits if chain else isqrt(plan.n_qubits)
    if (chain and side % 2) or (not chain and side * side != plan.n_qubits):
        return plan, count
    start = count - len(a)
    edges = [op.wires for op in program.instructions if op.name == "cx"]
    indices = []
    boundary = []
    for i, (u, v) in enumerate(edges):
        if v == u + side:
            # Vertical links across 2x2 cells otherwise carry both target
            # legs into the next row pair. Traced targets are already split.
            if (
                cell_sweep
                and (u // side) % 2
                and len(plan.nodes[start + i].labels) == 4
            ):
                indices.append(i)
            continue
        if v != u + 1 or v % side == 0:
            return plan, count
        if (u % side) % 2 and len(plan.nodes[start + i].labels) == 4:
            row = u // side
            if chain or row % 2:
                indices.append(i)
            elif row < 6 or row >= side - 2:
                boundary.append(i)
    expanded = len(plan.nodes) + 2 * len(indices)
    # Keep the ordinary planner when even the split graph fits it.
    if side % 2 and expanded <= _GENERAL_NODE_LIMIT:
        return plan, count
    if not indices or expanded - 2 * plan.n_qubits > prepared_limit:
        return plan, count
    width = 0
    prepared: tuple[torch.Tensor, ...] = ()
    if chain and expanded - 2 * plan.n_qubits > _PACKED_REPLAY_LIMIT:
        return plan, count
    if chain or cell_sweep or expanded > _PACKED_REPLAY_LIMIT:
        # The cone starts in the computational zero state. Contract the
        # first matching against its two zero inputs in one batched call.
        width = plan.n_qubits
        pairs = width // 2
        if (
            edges[:pairs] != [(i, i + 1) for i in range(0, width, 2)]
            or start < width
            or any(
                plan.nodes[start + i].labels[2:]
                != (plan.nodes[2 * i].labels[-1], plan.nodes[2 * i + 1].labels[-1])
                for i in range(pairs)
            )
        ):
            return plan, count
        # Only extend grids that cannot fit the previous layout. Preserve
        # the existing boundary placement on smaller grids.
        grid_limit = (
            _PACKED_REPLAY_LIMIT
            if expanded - 2 * width <= _PACKED_REPLAY_LIMIT
            else prepared_limit
        )
        # The prepared sweep has spare slots after absorbing the zero
        # states. Expose both rows in the first three row pairs and the
        # last pair, where the sweep builds and closes its boundary.
        # In the interior extra splits inflate the saved forward tape.
        # Leave shallow cones on the ordinary one-row split.
        if (
            boundary
            and 4 * len(edges) >= 7 * width
            and expanded - 2 * width + 2 * len(boundary) <= grid_limit
        ):
            indices = sorted(indices + boundary)
        prepared = _prepared_pairs(a[:pairs], b[:pairs]).unbind()
    # L[c,u,m] = A[c,u] delta(c,m), R[t,v,m] = B[t xor m,v].
    # Avoid device index uploads during graph capture.
    aa, bb = a.unbind(), b.unbind()
    left = torch.stack([aa[i] for i in indices])
    right = torch.stack([bb[i] for i in indices])
    controls = _control_bonds(left)
    targets = torch.stack((right, right.flip(1)), dim=-1)
    bond = 1 + max(k for node in plan.nodes for k in node.labels)
    result: list[TensorNetworkNode] = []
    for offset in (0, count):
        first = offset + width
        if prepared:
            result.extend(plan.nodes[first : offset + start])
            batch = plan.nodes[offset].labels[0]
            for j, state in enumerate(prepared):
                gate = plan.nodes[offset + start + j]
                result.append(
                    TensorNetworkNode(
                        state.conj() if offset else state,
                        (batch, *gate.labels[:2]),
                        gate.name + ":prepared",
                    )
                )
            first = offset + start + len(prepared)
        for i, ctrl, target in zip(
            indices, controls.unbind(), targets.unbind(), strict=True
        ):
            j = offset + start + i
            result.extend(plan.nodes[first:j])
            node = plan.nodes[j]
            c, t, u, v = node.labels
            result.append(
                TensorNetworkNode(
                    ctrl.conj() if offset else ctrl, (c, u, bond), node.name
                )
            )
            result.append(
                TensorNetworkNode(
                    target.conj() if offset else target,
                    (t, v, bond),
                    node.name + ":crossing",
                )
            )
            bond += 1
            first = j + 1
        result.extend(plan.nodes[first : offset + count])
    folded = replace(plan, nodes=tuple(result) + plan.nodes[2 * count :], path=())
    size = count + len(indices) - width
    layout = _last_rotations.get()
    if layout is not None and z:
        traced = [i for i in range(len(a)) if len(plan.nodes[start + i].labels) == 3]
        _last_grid.set(
            _GridLayout.compile(folded, size, layout, z, len(prepared), indices, traced)
        )
    return folded, size


@dataclass(frozen=True)
class _GridLayout:
    """Bind final grid slots without building and discarding intermediate gates.

    Order the live angles by the way their CX is consumed. Each rotation
    appears in one batch, so the pullback never has to fill missing rows
    of an unbound matrix batch with zero cotangents.
    """

    key: _LayoutKey
    z: tuple[int, ...]
    limits: tuple[int, int]
    template: TensorNetworkExpectationPlan
    slots: tuple[CompiledTNNode, ...]
    order: tuple[int, ...]
    groups: tuple[int, ...]
    permutation: tuple[int, ...]
    initial: int
    observables: tuple[int, ...]

    @cached_property
    def rotations(self) -> _RotationGroups:
        return _rotation_groups(self.key, self.order)

    @property
    def real_rotations(self) -> bool:
        return len(self.rotations) == 1 and self.key[1][self.order[0]][0] == "ry"

    @classmethod
    def compile(
        cls,
        plan: TensorNetworkExpectationPlan,
        count: int,
        layout: _RotationLayout,
        z: tuple[int, ...],
        prepared: int,
        crossing: list[int],
        traced: list[int],
    ) -> "_GridLayout":
        single = len(layout.order) - 2 * layout.paired
        excluded = set(range(prepared)) | set(crossing) | set(traced)
        full = [i for i in range(layout.paired) if i not in excluded]
        # Both incoming rotations follow the same permutation of CX gates.
        sequence = [*range(prepared), *full, *traced, *crossing]
        order = layout.order[:single] + tuple(
            layout.order[base + i]
            for base in (single, single + layout.paired)
            for i in sequence
        )
        initial = 0 if prepared else plan.n_qubits
        offsets = {i: initial + single + j for j, i in enumerate(sequence)}
        permutation = list(range(initial + single))
        split = set(crossing)
        for i in range(layout.paired):
            permutation.append(offsets[i])
            if i in split:
                permutation.append(offsets[i] + len(crossing))
        observed = set(z)
        gates = tuple(
            2 if len(plan.nodes[2 * count + 1 + i].labels) == 3 else int(i in observed)
            for i in range(plan.n_qubits)
        )
        return cls(
            layout.key,
            z,
            (_SWEEP_NODE_LIMIT, _PACKED_REPLAY_LIMIT),
            replace(plan, nodes=()),
            tuple(CompiledTNNode(n.labels, n.name, n.metadata) for n in plan.nodes),
            order,
            (prepared, len(full), len(traced), len(crossing)),
            tuple(permutation),
            initial,
            gates,
        )

    def blocks(
        self,
        program: CircuitIR,
        device: torch.device,
        angles: torch.Tensor | None = None,
        *,
        packing: bool = False,
        rotations: tuple[torch.Tensor, torch.Tensor] | None = None,
        capture: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        # Keep RY batches real until the packed complex upload. No
        # imaginary derivative is needed for a real angle and RY matrix.
        if rotations is not None and angles is not None:
            identity, generators = rotations
            half = angles[:, None, None] / 2
            matrices = half.cos() * identity + half.sin() * generators
        elif packing and angles is not None and self.real_rotations:
            half = angles / 2
            c, s = half.cos(), half.sin()
            matrices = torch.stack((c, -s, s, c), dim=-1).view(-1, 2, 2)
        else:
            matrices = _rotation_batch(
                program, self.order, self.rotations, device, angles
            )
        pairs = sum(self.groups)
        single, a, b = matrices.split_with_sizes(
            (len(self.order) - 2 * pairs, pairs, pairs)
        )
        first, full, trace, cross = a.split_with_sizes(self.groups)
        second, other, target, right = b.split_with_sizes(self.groups)
        blocks = (
            single.unsqueeze(1),
            _prepared_pairs(first, second),
            _cx_matrices(full, other),
            _control_bonds(torch.cat((trace, cross))),
            torch.stack((right, right.flip(1)), dim=-1),
        )
        if capture:
            # A separate BLAS workspace per capture stream dwarfs these
            # two-by-two traces. Sum the two target rows directly.
            bra = torch.stack((target, target.flip(1)), dim=-1).conj()
            return blocks, (target[:, :, :, None, None] * bra[:, :, None]).sum(1)
        return blocks, _target_traces(target.to(torch.complex128))

    def bind(
        self,
        program: CircuitIR,
        device: torch.device,
        angles: torch.Tensor | None = None,
    ) -> tuple[TensorNetworkExpectationPlan, int]:
        blocks, targets = self.blocks(program, device, angles)
        matrices = blocks[0]
        initial: tuple[torch.Tensor, ...] = ()
        if self.initial:
            initial, _ = _initial_state_tensors(
                program,
                bsz=1,
                n_qubits=self.initial,
                device=device,
                dtype=torch.complex128,
            )
        parts = (*initial, *(x for block in blocks for x in block.unbind()))
        ket = [parts[i] for i in self.permutation]
        eye = torch.eye(2, device=device, dtype=matrices.dtype)
        gates = (
            eye,
            _fixed_gate_matrix_like("z", matrices),
            torch.stack((eye, eye.flip(0)), dim=-1),
        )
        tensors = (
            *ket,
            *(x.conj() for x in ket),
            eye.new_ones(1, 1),
            *(gates[i] for i in self.observables),
            *targets.unbind(),
        )
        nodes = tuple(
            TensorNetworkNode(x, n.labels, n.name, n.metadata)
            for x, n in zip(tensors, self.slots, strict=True)
        )
        return replace(self.template, nodes=nodes), len(ket)


_last_grid: ContextVar[_GridLayout | None] = ContextVar(
    "tn_training_grid", default=None
)


@dataclass(frozen=True)
class _GridAngles:
    # Only the current step owns a backward graph.

    grid: _GridLayout
    ordered: tuple[torch.Tensor, ...]
    indices: torch.Tensor
    omitted_in_optimizer: bool

    def gathered_angles(self, cone: TrainingCone, values: torch.Tensor) -> torch.Tensor:
        """Read a finite owner gather after the initial leaf checks."""
        if not self.omitted_in_optimizer:
            cone._check_omitted()
        return values.index_select(0, self.indices).requires_grad_()

    def angles(
        self, cone: TrainingCone, values: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        if any(getattr(p, "_backward_hooks", None) for p in self.ordered):
            return None
        cone._check_omitted()
        with torch.no_grad():
            angles = (
                torch.stack(self.ordered)
                if values is None
                else values.index_select(0, self.indices)
            )
        angles.requires_grad_()
        return angles

    def bind(
        self, cone: TrainingCone
    ) -> tuple[TensorNetworkExpectationPlan, int, torch.Tensor] | None:
        angles = self.angles(cone)
        if angles is None:
            return None
        plan, count = self.grid.bind(cone.program, cone.device, angles)
        return plan, count, angles
