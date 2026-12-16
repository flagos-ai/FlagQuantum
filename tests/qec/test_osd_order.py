"""OSD pivot policies must agree on corrections, including exact ties."""

from importlib.util import find_spec
from pathlib import Path

import pytest
import torch

from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.decoders import _osd_cuda as gpu
from flagquantum.qec.decoders.belief_propagation import (
    _ordered_statistics,
    _OSDOrder,
)
from flagquantum.qec.dem import DemError, DetectorErrorModel

pytestmark = pytest.mark.unit
MODEL = DetectorErrorModel(
    1,
    2,
    (
        DemError(0.10, (0,), (0,)),
        DemError(0.11, (0,), (0, 1)),
        DemError(0.12, (0,), (1,)),
    ),
)
NATIVE = find_spec("flagquantum.qec.decoders._native_osd") is not None
CUDA = (
    torch.cuda.is_available()
    and Path(gpu.__file__).with_name("_osd_kernels.so").exists()
)


def test_default_and_validation() -> None:
    assert bp.prepare_bp(MODEL)._osd_order == "most_reliable_first"
    assert list(bp.prepare_bp(MODEL).decoder.decode([0]).observables) == [0]
    with pytest.raises(ValueError, match="pivot order"):
        bp.prepare_bp(MODEL, osd_order="invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "order,expected", [("most_reliable_first", [0]), ("least_reliable_first", [1])]
)
def test_private_order_and_retry(order: _OSDOrder, expected: list[int]) -> None:
    for workers in [0, 1] if NATIVE else [0]:
        plan = bp.prepare_bp(MODEL, osd_order=order, osd_workers=workers)
        for fallback in ("cpu_retry", "cpu_osd"):
            batch = bp.decode(plan, torch.tensor([[True], [False]]), fallback=fallback)
            assert batch.retried.tolist() == [True, False]
            private_expected = expected if fallback == "cpu_osd" else [0]
            assert batch.predictions[0].nonzero().flatten().tolist() == private_expected
            assert not batch.predictions[1].any()


@pytest.mark.parametrize("order", ["most_reliable_first", "least_reliable_first"])
@pytest.mark.parametrize(
    "backend",
    [
        "python",
        pytest.param(
            "native",
            marks=pytest.mark.skipif(not NATIVE, reason="native extension required"),
        ),
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not CUDA, reason="CUDA extension required")
        ),
    ],
)
def test_rank_deficiency_and_ties(order: _OSDOrder, backend: str) -> None:
    model = DetectorErrorModel(
        2,
        2,
        tuple(DemError(e.probability, (0, 1), e.observables) for e in MODEL.errors),
    )
    plan = bp.prepare_bp(
        model,
        osd_order=order,
        osd_workers=int(backend == "native"),
        device="cuda" if backend == "cuda" else "cpu",
        kernel="native" if backend == "cuda" else "reference",
    )
    post = torch.tensor(
        [[0.0, 0.0, 0.0], [-2.0, 2.0, -2.0], [1.0, -3.0, -2.0], [3.0, 2.0, 1.0]],
        dtype=torch.float64,
    )
    rows = torch.ones((4, 2), dtype=torch.bool)
    expected = [
        1,
        4,
        7 if order == "least_reliable_first" else 4,
        4 if order == "least_reliable_first" else 1,
    ]
    for i, values in enumerate(post.tolist()):
        assert _ordered_statistics(plan._graph, 3, values, order) == expected[i]
        assert bp._column_osd(plan._graph, 3, values, order) == expected[i]
    if backend == "python":
        return
    if backend == "native":
        assert plan._osd_solver is not None
        _, status, chosen = plan._osd_solver.batch(rows.numpy(), post.numpy(), 2, True)
    else:
        chosen, status = gpu.solve(plan, rows.cuda(), post.cuda())
    assert not status.any()
    assert chosen.tolist() == [
        [bool(mask & (1 << j)) for j in range(3)] for mask in expected
    ]
