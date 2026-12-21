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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "count,allowed,half,prefix",
    [
        (5, True, False, 0),
        (13, True, False, 2),
        (12, False, False, 0),
        (5, True, True, 0),
        (13, True, True, 6),
        (12, True, True, 6),
        (6, True, True, 3),
        (12, False, True, 0),
    ],
)
@torch.no_grad()
def test_partial_projection_preserves_shard_order(
    monkeypatch: pytest.MonkeyPatch, count: int, allowed: bool, half: bool, prefix: int
) -> None:
    from flagquantum.simulation.mps import rank_local, wide_projection

    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setenv("FQ_MPS_WIDE_PROJECTION", "1")
    calls: list[int] = []
    project = wide_projection._project

    def record(
        matrix: torch.Tensor, cap: int, **options: bool
    ) -> wide_projection._WideSplit | None:
        calls.append(len(matrix))
        return project(matrix, cap, **options)

    monkeypatch.setattr(wide_projection, "_project", record)
    instructions = [Instruction("cx", (2 * i, 2 * i + 1)) for i in range(count)]
    generator = torch.Generator().manual_seed(527)

    def site() -> torch.Tensor:
        return torch.randn(
            1, 64, 2, 64, generator=generator, dtype=torch.complex64
        ).cuda()

    sites = [(site(), site()) for _ in instructions]
    config = MPSConfig(
        max_bond=64,
        allow_wide_projection=allowed,
        limit_shard_projection=True,
        half_shard_projection=half,
    )
    actual = rank_local._apply_rank_bucket(instructions, sites, config)
    assert calls == ([prefix] if prefix else [])
    assert len(actual) == count
    for i, (x, y) in enumerate(sites):
        left, right, info = actual[i]
        pair = x[0].cdouble().reshape(128, 64) @ y[0].cdouble().reshape(64, 128)
        pair = pair.reshape(64, 4, 64)[:, [0, 1, 3, 2]].reshape(128, 128)
        u, s, vh = torch.linalg.svd(pair, full_matrices=False, driver="gesvd")
        expected = (u[:, :64] * s[:64]) @ vh[:64]
        output = left.cdouble().reshape(128, 64) @ right.cdouble().reshape(64, 128)
        assert torch.linalg.norm(output - expected) < 1e-4 * torch.linalg.norm(pair)
        assert info["rank"] == 64
        assert info["discarded_weight"] == pytest.approx(
            s[64:].square().sum().item(), rel=1e-4
        )


def test_shared_cx_requires_native_operators_and_preserves_override() -> None:
    from flagquantum.simulation.mps.rank_local import _shard_gate_matrices

    left = _site(0)
    gates = [Instruction("cx", (0, 1)), Instruction("cx", (2, 3))]
    shared = _shard_gate_matrices(gates, left, None)
    assert shared.shape == (4, 4)
    identity = torch.eye(4, dtype=left.dtype)
    cx = identity[[0, 1, 3, 2]]
    torch.testing.assert_close(shared, cx)
    torch.testing.assert_close(
        _shard_gate_matrices(gates, left, identity), torch.stack([identity, cx])
    )
    gates[1] = Instruction("cx", (2, 3), matrix=identity)
    torch.testing.assert_close(
        _shard_gate_matrices(gates, left, None), torch.stack([cx, identity])
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_controlled_projection_rechecks_boundary_override(monkeypatch):
    from flagquantum.simulation.mps import rank_local

    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setenv("FQ_MPS_CONTROLLED_PROJECTION", "1")
    calls = []
    original = rank_local.try_controlled_projection

    def record(*args):
        result = original(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(rank_local, "try_controlled_projection", record)
    gates = [Instruction("cx", (0, 1)), Instruction("cx", (2, 3))]
    gen = torch.Generator().manual_seed(561)
    sites = [
        tuple(
            (torch.randn(1, *shape, generator=gen, dtype=torch.complex64) / 8).cuda()
            for shape in ((64, 2, 32), (32, 2, 64))
        )
        for _ in gates
    ]
    cfg = MPSConfig(max_bond=64)
    cx = torch.eye(4, dtype=torch.complex64, device="cuda")[[0, 1, 3, 2]]
    swap = torch.eye(4, dtype=torch.complex64, device="cuda")[[0, 2, 1, 3]]
    for override in (cx, swap, cx):
        results = rank_local._apply_rank_bucket(
            gates, sites, cfg, first_matrix=override
        )
        for (a, b, info), (left, right), op in zip(
            results, sites, (override, cx), strict=True
        ):
            m = left.flatten(1, 2).cdouble() @ right.flatten(2).cdouble()
            m = (op.cdouble() @ m.reshape(64, 4, 64)).reshape(128, 128)
            u, s, vh = torch.linalg.svd(m, full_matrices=False, driver="gesvd")
            expected = (u[:, :64] * s[:64]) @ vh[:64]
            actual = a.reshape(128, 64).cdouble() @ b.reshape(64, 128).cdouble()
            assert info["rank"] == 64
            assert (actual - expected).norm() / m.norm() < 1e-4
    assert calls == [True, False, True]
