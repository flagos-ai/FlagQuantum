"""Exact control-bond factorization for wide alternating CX layers."""

from dataclasses import replace

import torch

from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkNode,
)

from .slice_replay import _PACKED_REPLAY_LIMIT


def factor_cx_layers(
    plan: TensorNetworkContractionPlan,
) -> TensorNetworkContractionPlan:
    """Absorb two preceding one-site gates into a binary controlled-X bond.

    Only called on freshly built local plans. A singleton batch axis may
    be dropped on a gate because the input states still carry that label.
    The control's old output label becomes the private bond. The target's
    old output label disappears. No matrix values or views survive a step.
    """
    nodes = plan.nodes
    width = plan.n_qubits
    if (
        plan.bsz != 1
        or width < 2
        or len(nodes) <= width
        or 2 * len(nodes) + width + 1 <= 2048
        # Even perfect triples retain two of every three non-input nodes.
        or 3 * width + 1 + 4 * ((len(nodes) - width) // 3) > _PACKED_REPLAY_LIMIT
        or torch.compiler.is_compiling()
        or torch.are_deterministic_algorithms_enabled()
    ):
        return plan
    return _factor_layers(plan)


def _factor_layers(plan: TensorNetworkContractionPlan) -> TensorNetworkContractionPlan:
    nodes = plan.nodes
    width = plan.n_qubits
    if any(n.tensor.shape != (1, 2) for n in nodes[:width]):
        return plan
    pos = width
    groups: list[tuple[TensorNetworkNode, TensorNetworkNode, TensorNetworkNode]] = []
    other: list[TensorNetworkNode] = []
    layer = 0
    cx: torch.Tensor | None = None
    while pos < len(nodes):
        row = nodes[pos : pos + width]
        pos += width
        parity = layer % 2
        stop = pos + (width - parity) // 2
        if stop > len(nodes) or any(n.tensor.shape != (1, 2, 2) for n in row):
            return plan
        for wire, gate in zip(
            range(parity, width - 1, 2), nodes[pos:stop], strict=True
        ):
            a, b = row[wire], row[wire + 1]
            if cx is None:
                cx = gate.tensor
            if (
                gate.tensor is not cx
                or gate.labels[-2:] != (a.labels[-2], b.labels[-2])
                or cx.shape != (2, 2, 2, 2)
                or not gate.name.endswith(":cx")
            ):
                return plan
            groups.append((a, b, gate))
        if parity:
            other.append(row[0])
        if (width - parity) % 2:
            other.append(row[-1])
        pos = stop
        layer += 1
    if layer < 10 or cx is None or cx.requires_grad or cx.dtype != torch.complex128:
        return plan
    # Replay sees the factored ket and bra plus the observable.
    if 2 * (len(nodes) - len(groups)) + width + 1 > _PACKED_REPLAY_LIMIT:
        return plan
    # Custom matrices may share a gate name. Check the single fixed matrix
    # before using the two projectors and target permutations.
    if not torch.equal(
        cx.reshape(4, 4),
        cx.new_tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]),
    ):
        return plan
    a_stack = torch.cat([x.tensor for x, _, _ in groups])
    b_stack = torch.cat([y.tensor for _, y, _ in groups])
    # L[o,i,k] = A[o,i] delta(o,k), R[p,j,k] = B[p xor k,j].
    left = torch.diag_embed(a_stack.transpose(1, 2)).transpose(1, 2)
    right = torch.stack((b_stack, b_stack.flip(1)), dim=-1)
    result = list(nodes[:width]) + other
    for (x, y, z), control, target in zip(
        groups, left.unbind(), right.unbind(), strict=True
    ):
        bond = x.labels[-2]
        result.append(
            TensorNetworkNode(
                control, (z.labels[0], x.labels[-1], bond), "control:" + x.name
            )
        )
        result.append(
            TensorNetworkNode(
                target, (z.labels[1], y.labels[-1], bond), "target:" + y.name
            )
        )
    return replace(plan, nodes=tuple(result), path=())
