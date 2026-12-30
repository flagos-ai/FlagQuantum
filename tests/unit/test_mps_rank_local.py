import pytest
import torch

from flagquantum.core.ir import Instruction
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.rank_local import apply_rank_local_mps_instruction

pytestmark = pytest.mark.unit


def _site(bit: int) -> torch.Tensor:
    tensor = torch.zeros((1, 1, 2, 1), dtype=torch.complex128)
    tensor[0, 0, bit, 0] = 1
    return tensor


def test_rank_local_instruction_path_applies_one_and_two_site_gates() -> None:
    (flipped,), split = apply_rank_local_mps_instruction(
        Instruction("x", (0,)),
        (_site(0),),
        MPSConfig(),
        bsz=1,
        device="cpu",
        dtype=torch.complex128,
    )
    torch.testing.assert_close(flipped, _site(1))
    assert split is None

    (left, right), split = apply_rank_local_mps_instruction(
        Instruction("cx", (0, 1)),
        (_site(1), _site(0)),
        MPSConfig(),
        bsz=1,
        device="cpu",
        dtype=torch.complex128,
    )
    state = torch.einsum("blsm,bmtr->blstr", left, right).reshape(1, 4)
    torch.testing.assert_close(
        state,
        torch.tensor([[0, 0, 0, 1]], dtype=torch.complex128),
    )
    assert split is not None
    assert split["discarded_weight"] == 0


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("bond", [1, 5])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("per_sample", [False, True])
def test_rank_local_contractions_and_gradients(
    batch: int, bond: int, reverse: bool, per_sample: bool
) -> None:
    from flagquantum.simulation.mps.rank_local import (
        apply_one_mps_tensor,
        apply_two_mps_tensors_with_info,
    )

    generator = torch.Generator().manual_seed(31)

    def value(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, dtype=torch.complex128, generator=generator, requires_grad=True
        )

    left = value(batch, 2, 3, bond).transpose(1, 2)
    right = value(batch, bond, 4, 2).transpose(2, 3)
    one = value(2, 2).T
    pair = value(batch, 4, 4) if per_sample else value(4, 4).T
    original = torch.einsum("pq,blqr->blpr", one, left)
    site = apply_one_mps_tensor(left, one)
    torch.testing.assert_close(site, original)
    theta = torch.einsum("blsm,bmtr->blstr", original, right)
    if reverse:
        theta = theta.transpose(2, 3)
    expected = torch.einsum(
        "bij,bljr->blir" if per_sample else "ij,bljr->blir",
        pair,
        theta.reshape(batch, 3, 4, 4),
    ).reshape(batch, 3, 2, 2, 4)
    if reverse:
        expected = expected.transpose(2, 3)
    a, b, _ = apply_two_mps_tensors_with_info(
        site, right, pair, MPSConfig(), reverse=reverse
    )
    actual = torch.einsum("blsm,bmtr->blstr", a, b)
    torch.testing.assert_close(actual, expected)
    inputs = (left, right, one, pair)
    probe = value(*actual.shape).detach()
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, probe),
        torch.autograd.grad(expected, inputs, probe),
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
def test_replay_projected_pair_uses_forward_subspace(
    reverse: bool, batch: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.simulation.mps import rank_local

    generator = torch.Generator().manual_seed(104)
    left = torch.randn(
        batch, 3, 2, 5, generator=generator, dtype=torch.complex128, requires_grad=True
    )
    right = torch.randn(
        batch, 5, 2, 4, generator=generator, dtype=torch.complex128, requires_grad=True
    )
    angle = torch.tensor(0.271, dtype=torch.float64, requires_grad=True)
    gate = Instruction("rxx", (1, 0) if reverse else (0, 1), params={"theta": angle})
    config = MPSConfig(max_bond=2, truncated_gradient="projected_stop_subspace")
    (basis, expected), info = apply_rank_local_mps_instruction(
        gate, (left, right), config, bsz=batch, device="cpu", dtype=left.dtype
    )
    assert info and info["method"] == "svd" and info["discarded_weight"] > 0

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("replay attempted a second split")

    monkeypatch.setattr(rank_local, "_split_pair_matrix", forbidden)
    retained, actual = rank_local.replay_projected_pair(
        gate, (left, right), basis, config
    )
    assert not retained.requires_grad and retained.data_ptr() == basis.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    seed = torch.randn(actual.shape, dtype=actual.dtype, generator=generator)
    inputs = (left, right, angle)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, seed),
        torch.autograd.grad(expected, inputs, seed),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    ("outer", "method"),
    [
        ((2, 3), "identity_left_gauge"),
        ((3, 2), "identity_right_gauge"),
        ((2, 2), "identity_left_gauge"),
    ],
)
@torch.no_grad()
def test_exact_gauges_preserve_reversed_gate(
    outer: tuple[int, int], method: str
) -> None:
    gen = torch.Generator().manual_seed(62)
    tensors = (
        torch.randn(1, outer[0], 2, 3, generator=gen, dtype=torch.complex128),
        torch.randn(1, 3, 2, outer[1], generator=gen, dtype=torch.complex128),
    )
    args = Instruction("cx", (1, 0)), tensors, MPSConfig(max_bond=4)
    (q, r), _ = apply_rank_local_mps_instruction(
        *args, bsz=1, device="cpu", dtype=torch.complex128
    )
    (a, b), info = apply_rank_local_mps_instruction(
        *args, bsz=1, device="cpu", dtype=torch.complex128, identity=True
    )
    assert info == dict(method=method, rank=4, original_rank=4, discarded_weight=0.0)
    torch.testing.assert_close(
        a.flatten(1, 2) @ b.flatten(2), q.flatten(1, 2) @ r.flatten(2)
    )
    basis = a if outer[0] <= outer[1] else b
    torch.testing.assert_close(basis.reshape(4, 4), torch.eye(4, dtype=basis.dtype))


def test_identity_gauge_rejects_truncation() -> None:
    with pytest.raises(ValueError, match="single exact"):
        apply_rank_local_mps_instruction(
            Instruction("cx", (0, 1)),
            (_site(0), _site(1)),
            MPSConfig(max_bond=1),
            bsz=1,
            device="cpu",
            dtype=torch.complex128,
            identity=True,
        )
