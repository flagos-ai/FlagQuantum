"""Compare independent open-chain intervals with full statevector derivatives."""

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.simulation.tensor_network.chain_transfer import (
    ChainTransfer,
    transfer_pullback,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("depth,parts", [(6, 1), (8, 2), (10, 4), (10, 2), (10, 1)])
@pytest.mark.parametrize("seed", [0, 283])
def test_unequal_rotation_families_and_reordered_angles(
    depth: int, parts: int, seed: int
) -> None:
    n = 8
    device = torch.device("cpu")
    rng = torch.Generator().manual_seed(seed)
    family = torch.randint(3, (depth, n), generator=rng)
    angles = torch.randn((depth, n), dtype=torch.float64, generator=rng) * bool(seed)
    angles.requires_grad_()
    z = (*range(0, n, 2), n - 1)
    full = fq.Circuit(n, device="cpu", dtype=torch.complex128)
    reduced = fq.Circuit(n, device="cpu", dtype=torch.complex128)
    order = []
    values = []
    position = 0
    for layer in range(depth):
        for i in range(n):
            gate = int(family[layer, i])
            theta = angles[layer, i]
            (full.rx, full.ry, full.rz)[gate](i, theta=theta)
            if layer < depth - 1 or i in z:
                (reduced.rx, reduced.ry, reduced.rz)[gate](i, theta=theta)
                order.append(position)
                values.append(theta)
                position += 1
        for i in range(layer % 2, n - 1, 2):
            full.cx(i, i + 1)
            if layer < depth - 1:
                reduced.cx(i, i + 1)
                position += 1
    ir = ensure_circuit_ir(reduced)
    permutation = tuple(reversed(order))
    packed = torch.stack(list(reversed(values)))
    width = n // parts
    blocks = []
    for i in range(parts):
        transfer = ChainTransfer.build(
            ir, permutation, z, i * width, (i + 1) * width, device
        )
        assert transfer is not None
        assert transfer.transfer_count == (
            width // 4 if depth == 10 and width % 4 == 0 else width // 2
        )
        blocks.append(transfer.matrix(packed))
    # Each rank sees all matrices but differentiates only its own
    # interval. The scalar reduction must count the objective once.
    peers = torch.stack(blocks).detach()
    contributions = []
    for rank in range(parts):
        interval = ChainTransfer.build(
            ir, permutation, z, rank * width, (rank + 1) * width, device
        )
        assert interval is not None
        contributions.append(
            transfer_pullback(packed, interval.matrix(packed), peers, rank)
        )
    reduced_value = torch.stack(contributions).sum(0)
    result = blocks[0][0]
    for block in blocks[1:]:
        result = result @ block
    actual = result[0].real
    torch.testing.assert_close(reduced_value[0], actual, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(
        reduced_value[1:],
        torch.autograd.grad(actual, packed, retain_graph=True)[0],
        rtol=1e-10,
        atol=1e-12,
    )
    expected = full.expectation_ps(z=list(range(n))).real.sum()
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(
        torch.autograd.grad(actual, angles)[0],
        torch.autograd.grad(expected, angles)[0],
        rtol=1e-10,
        atol=1e-12,
    )
    assert ChainTransfer.build(ir, permutation, z[:-1], 0, n, device) is None
    assert ChainTransfer.build(ir, permutation, z, 1, n, device) is None
    assert ChainTransfer.build(ir, permutation[:-1], z, 0, n, device) is None
