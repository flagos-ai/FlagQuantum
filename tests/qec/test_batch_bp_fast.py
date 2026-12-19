"""Independent row-elimination oracle and optional fused CUDA checks."""

import importlib.util
import random

import pytest
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.decoders.belief_propagation import (
    _factor_graph,
    _ordered_statistics,
)
from flagquantum.qec.dem import DemError, DetectorErrorModel

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("seed", range(12))
def test_column_osd_exact_mechanisms(seed: int) -> None:
    rng = random.Random(seed)
    for d in range(1, 7):
        errors = []
        for _ in range(rng.randrange(1, 18)):
            checks = tuple(i for i in range(d) if rng.random() < 0.4)
            errors.append(DemError(0.1, checks, (0,)))
        graph = _factor_graph(DetectorErrorModel(d, 1, tuple(errors)))
        for syndrome in range(1 << d):
            post = [
                rng.choice([-2.0, -1.0, 0.0, 1.0, 1.0, 2.0, rng.random()])
                for _ in errors
            ]
            try:
                expected = _ordered_statistics(graph, syndrome, post)
            except CapabilityError:
                with pytest.raises(CapabilityError, match="no set"):
                    bp._column_osd(graph, syndrome, post)
            else:
                assert bp._column_osd(graph, syndrome, post) == expected


def test_dependent_columns_and_unused_high_bits() -> None:
    m = DetectorErrorModel(
        201,
        1,
        (
            DemError(0.1, (0, 200)),
            DemError(0.2, (0, 200)),
            DemError(0.1, (17,)),
            DemError(0.3, (), (0,)),
        ),
    )
    g = _factor_graph(m)
    for s in (0, 1 << 17, 1 + (1 << 200)):
        for post in ([0.0, 1.0, -1.0, -1.0], [-1.0, -2.0, 1.0, 2.0]):
            assert bp._column_osd(g, s, post) == _ordered_statistics(g, s, post)
    with pytest.raises(CapabilityError):
        bp._column_osd(g, 1, [0.0] * 4)


def test_explicit_cuda_only(monkeypatch: pytest.MonkeyPatch) -> None:
    m = DetectorErrorModel(1, 0)
    with pytest.raises(CapabilityError, match="CUDA"):
        bp.prepare_bp(m, kernel="native", fuse_checks=True)
    monkeypatch.setattr(bp, "find_spec", lambda name: None)
    with pytest.raises(CapabilityError, match="Triton"):
        bp.prepare_bp(m, kernel="native", device="cuda", fuse_checks=True)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="requires CUDA and Triton",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("degree", [0, 1, 3, 89, 129, 265])
def test_fused_update(dtype: torch.dtype, degree: int) -> None:
    errors = tuple(DemError(0.1, (1,)) for _ in range(degree))
    m = DetectorErrorModel(3, 0, errors)
    plan = bp.prepare_bp(
        m,
        kernel="native",
        device="cuda:0",
        precision=dtype,
        fuse_checks=True,
        max_iterations=2,
    )
    ref = bp.prepare_bp(m)
    values = torch.randn(
        (6, degree), generator=torch.Generator().manual_seed(57), dtype=dtype
    )
    values[0].fill_(100)
    values[1].fill_(-20)
    values[2, ::2] = 0
    signs = torch.ones_like(values)
    signs[::2] = -1
    expected = bp._exchange(
        ref, values.to(dtype=torch.float64, copy=True), signs.double()
    )
    actual = bp._exchange(plan, values.cuda(), signs.cuda())
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.cpu().double(),
        expected,
        rtol=0,
        atol=2e-5 if dtype == torch.float32 else 1e-10,
    )
    result = bp.decode(plan, torch.zeros((6, 3), dtype=torch.bool, device="cuda:0"))
    assert result.iterations.sum() == 0
