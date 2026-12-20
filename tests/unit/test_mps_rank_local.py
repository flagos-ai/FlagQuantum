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


@pytest.mark.parametrize(
    "batch,rows,middle,cols",
    [(1, 1, 2, 4), (3, 3, 7, 5), (4, 16, 8, 32), (2, 32, 64, 2)],
)
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_shard_contractions_preserve_gate_and_bond_order(
    batch: int, rows: int, middle: int, cols: int, shared: bool, device: str
) -> None:
    from flagquantum.simulation.mps.rank_local import (
        _apply_shard_gate,
        _contract_shard_pair,
    )

    generator = torch.Generator().manual_seed(94)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.complex64, generator=generator).to(device)

    # Exercise both strided site views and unresolved complex conjugation.
    left = sample(batch, rows, middle, 2).mT.conj()
    right = sample(batch, middle, cols, 2).mT
    one = sample(batch, 2, 2).mH
    two = sample(batch, 4, 4).mT
    if shared:
        one, two = one[0], two[0]
    first = _apply_shard_gate(left, one)
    pair = _contract_shard_pair(left, right, two)
    a, b = left.cpu().cdouble(), right.cpu().cdouble()
    ref_one = torch.einsum("bpq,blqr->blpr", one.cpu().cdouble().expand(batch, 2, 2), a)
    ref_pair = torch.einsum(
        "bpqij,blim,bmjr->blpqr",
        two.cpu().cdouble().expand(batch, 4, 4).reshape(batch, 2, 2, 2, 2),
        a,
        b,
    )
    torch.testing.assert_close(first.cpu().cdouble(), ref_one, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(
        pair.cpu().cdouble(), ref_pair.flatten(2, 3), rtol=4e-6, atol=1e-5
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("reverse", [False, True])
@torch.no_grad()
def test_cuda_small_shard_orientation(
    monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_SHARDED", "1")
    config = MPSConfig(max_bond=8)
    args = dict(bsz=1, device="cuda", dtype=torch.complex64)
    a, b = _site(1).to("cuda", torch.complex64), _site(0).to("cuda", torch.complex64)
    (x,), _ = apply_rank_local_mps_instruction(
        Instruction("x", (0,)), (a,), config, shard_one_site=True, **args
    )
    torch.testing.assert_close(x, b)
    (left, right), info = apply_rank_local_mps_instruction(
        Instruction("cx", (1, 0) if reverse else (0, 1)),
        (a, b),
        config,
        balanced=True,
        **args,
    )
    actual = (left.flatten(1, 2) @ right.flatten(2)).reshape(4)
    expected = torch.zeros_like(actual)
    expected[2 if reverse else 3] = 1
    torch.testing.assert_close(actual, expected)
    assert info is not None and info["discarded_weight"] == 0
