"""Independent real transfer matrix for increasing CNOT sweeps with a wrap gate."""

import torch


def ring_reference(
    angles: torch.Tensor, qubits: int, layers: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate Z on wire zero and its gradient without a dense state.

    Each step applies RY on every wire, then CNOTs from i to i+1 in
    ascending order and a final CNOT from the last wire back to zero.
    Double-layer transfer matrices have dimension 4**layers, independent
    of the number of qubits. Keep this oracle limited to shallow rings.
    """
    if angles.device.type != "cpu" or qubits < 2 or not 1 <= layers <= 4:
        raise ValueError("expected CPU angles for a ring with one to four layers")
    theta = angles.detach().reshape(layers, qubits).requires_grad_()
    # A bond stores the running XOR after this site in each layer.
    bits = ((torch.arange(2**layers)[:, None] >> torch.arange(layers)) & 1).T
    incoming = bits[:, :, None]
    outgoing = bits[:, None, :]
    # The first site emits x0. Only its final physical bit per layer is
    # modified by the wrap-around gate from the last site's outgoing bit.
    first = incoming ^ outgoing
    inputs = torch.cat(
        (
            outgoing.expand_as(first).unsqueeze(1),
            first.unsqueeze(1).expand(-1, qubits - 1, -1, -1),
        ),
        1,
    )
    outputs = torch.cat(
        (
            first.unsqueeze(1),
            outgoing.unsqueeze(1).expand(-1, qubits - 1, first.size(1), -1),
        ),
        1,
    )
    previous = torch.cat((torch.zeros_like(outputs[:1]), outputs[:-1]), 0)
    c = torch.cos(0.5 * theta)
    s = torch.sin(0.5 * theta)
    ry = torch.stack((c, -s, s, c), -1)
    weights = ry.gather(2, (2 * inputs + previous).flatten(2)).view_as(inputs).prod(0)
    # Contract the final physical bit with Z at site zero and identity elsewhere.
    matrices = []
    for bit in (0, 1):
        a = weights * (outputs[-1] == bit)
        matrices.append(
            torch.einsum("nij,nkl->nikjl", a, a).reshape(qubits, 4**layers, 4**layers)
        )
    sign = torch.ones(qubits, dtype=theta.dtype)
    sign[0] = -1
    blocks = matrices[0] + sign[:, None, None] * matrices[1]
    loss = torch.linalg.multi_dot(blocks.unbind()).trace()
    (grad,) = torch.autograd.grad(loss, theta)
    return loss.detach(), grad.flatten()
