"""Exact backward support for local Pauli expectations on product inputs."""

from dataclasses import dataclass, replace
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction, ensure_circuit_ir
from flagquantum.simulation.gate_matrix import _PARAMETER_BATCH_WINDOW
from flagquantum.simulation.tensor_network.local import _build_tensor_network_plan
from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkExpectationPlan,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.observables import _bind_expectation

_Axes = tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class TrainingCone:
    """A per-call program retaining the original live angle tensors."""

    program: CircuitIR
    axes: _Axes
    device: torch.device
    omitted: tuple[torch.Tensor, ...]

    fuse_pairs: bool = False

    def bind(self) -> TensorNetworkContractionPlan:
        return self._bind()

    def bind_expectation(self) -> tuple[TensorNetworkExpectationPlan, int]:
        """Keep a conjugate prefix for packed replay and trace terminal targets."""
        x, y, z = self.axes
        pairs: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        ket = self._bind(pairs)
        plan = _bind_expectation(ket, x=x, y=y, z=z, share_constants=True)
        count = len(ket.nodes)
        return _trace_targets(plan, count, pairs) if pairs else plan, count

    def _bind(
        self, pairs: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None
    ) -> TensorNetworkContractionPlan:
        # Nonfinite angles do not define unitary gates. Never silently discard
        # them, including after an update to a parameter shared with a live gate.
        with torch.no_grad():
            if self.omitted and not bool(
                torch.isfinite(torch.stack(self.omitted)).all()
            ):
                raise ValueError("nonfinite rotation outside the observable support")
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
            observed = {wire for axis in self.axes for wire in axis}
            targets = {
                label
                for wire, label in enumerate(plan.output_labels[1:])
                if wire not in observed
            }
        return _merge_rotations(plan, targets, pairs)


def _merge_rotations(
    plan: TensorNetworkContractionPlan,
    targets: set[int],
    pairs: list[tuple[int, torch.Tensor, torch.Tensor]] | None,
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
    # CX swaps the target output rows only for control output one.
    target = torch.stack((b, b.flip(1)), dim=1)
    matrices = a[:, :, None, :, None] * target[:, :, :, None, :]
    removed = {index for group in groups for index in group}
    result = [node for i, node in enumerate(nodes) if i not in removed]
    for (i, j, k), matrix in zip(groups, matrices.unbind(), strict=True):
        gate = nodes[k]
        labels = (*gate.labels[:2], nodes[i].labels[-1], nodes[j].labels[-1])
        if pairs is not None and labels[1] in targets:
            pairs.append((len(result), nodes[i].tensor, nodes[j].tensor))
        result.append(TensorNetworkNode(matrix, labels, gate.name))
    return replace(plan, nodes=tuple(result), path=())


def _trace_targets(
    plan: TensorNetworkExpectationPlan,
    count: int,
    pairs: list[tuple[int, torch.Tensor, torch.Tensor]],
) -> TensorNetworkExpectationPlan:
    """Replace the two CX target paths by a single binary parity bond.

    For control outputs c and d the target trace is B† X^(c xor d) B.
    Keep both matrix indices, including for nonunitary numerical inputs,
    so the gate pullback differentiates the complete contraction.
    """
    nodes = list(plan.nodes)
    identity = {node.labels[1]: i for i, node in enumerate(nodes) if i > 2 * count}
    bond = 1 + max(k for node in nodes for k in node.labels)
    eye = nodes[identity[nodes[pairs[0][0]].labels[1]]].tensor
    xor = torch.stack((eye, eye.flip(0)), dim=-1)
    a = torch.cat([left for _, left, _ in pairs])
    b = torch.cat([right for _, _, right in pairs])
    controls = torch.diag_embed(a.transpose(1, 2)).transpose(1, 2)
    # Store target axes in ket, bra, parity order.
    targets = torch.stack(
        (b.transpose(1, 2) @ b.conj(), b.transpose(1, 2) @ b.flip(1).conj()), dim=-1
    )
    for (i, _, _), control, target in zip(
        pairs, controls.unbind(), targets.unbind(), strict=True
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
    if folded:
        if 5 * len(kept) > 4 * len(ir.instructions):
            return None
    elif 2 * len(kept) > len(ir.instructions) or len(active) == ir.n_wires:
        return None
    index = {wire: i for i, wire in enumerate(sorted(active))}

    def remap(wires: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(index[w] for w in wires)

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
    # Target deep, densely paired networks. A full initial matching keeps
    # the first row uniform. Leave shallow or ragged cones unchanged.
    width = ir.n_wires
    first = program.instructions[width : width + width // 2]
    fuse = (
        folded
        and len(index) == width
        and width % 2 == 0
        and 4 * (len(kept) - rotations) >= 7 * width
        and all(len(op.wires) == 1 for op in program.instructions[:width])
        and all(op.name == "cx" for op in first)
        and len({i for op in first for i in op.wires}) == width
    )
    return TrainingCone(
        program, (remap(x), remap(y), remap(z)), device, tuple(omitted), fuse
    )
