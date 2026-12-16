"""Exact mechanism parity, row isolation and optional native OSD dispatch."""

import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

np = pytest.importorskip("numpy")

from flagquantum.errors import CapabilityError  # noqa: E402
from flagquantum.qec.decoders import _batch_bp as bp  # noqa: E402
from flagquantum.qec.decoders.belief_propagation import (  # noqa: E402
    _ordered_statistics,
)
from flagquantum.qec.dem import DemError, DetectorErrorModel  # noqa: E402

pytestmark = pytest.mark.unit
MODULE = "flagquantum.qec.decoders._native_osd"
built = pytest.mark.skipif(
    importlib.util.find_spec(MODULE) is None,
    reason="build the private OSD extension first",
)


def test_workers_are_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    model = DetectorErrorModel(1, 0)
    assert bp.prepare_bp(model)._osd_solver is None
    with pytest.raises(TypeError):
        bp.prepare_bp(model, osd_workers=True)
    for bad in (-1, 65):
        with pytest.raises(ValueError):
            bp.prepare_bp(model, osd_workers=bad)
    with pytest.raises(CapabilityError):
        bp.prepare_bp(model, osd_workers=1, osd=False)
    monkeypatch.setitem(sys.modules, MODULE, None)
    with pytest.raises(CapabilityError, match="build"):
        bp.prepare_bp(model, osd_workers=1)


@built
@pytest.mark.parametrize("d", [1, 7, 63, 64, 65, 127, 128, 129, 257])
def test_mechanisms_across_word_boundaries(d: int) -> None:
    rng = np.random.default_rng(d)
    errors = [DemError(0.1, (i,), (i % 3,)) for i in range(d)]
    errors.extend(
        DemError(0.2, tuple(rng.choice(d, min(d, 3), replace=False).tolist()), (1, 2))
        for _ in range(20)
    )
    errors.append(DemError(0.7, (), (2,)))
    p = bp.prepare_bp(DetectorErrorModel(d, 3, tuple(errors)), osd_workers=4)
    rows = rng.integers(0, 2, size=(12, d)).astype(bool)
    rows[0] = True
    post = rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0], size=(len(rows), len(errors)))
    post[0] = 1
    expected = []
    for row, values in zip(rows, post, strict=True):
        mask = sum(1 << int(k) for k in np.flatnonzero(row))
        expected.append(_ordered_statistics(p._graph, mask, values.tolist()))
    assert p._osd_solver is not None
    for workers in (1, 4, 16):
        obs, status, chosen = p._osd_solver.batch(rows, post, workers, True)
        assert not status.any()
        for i, answer in enumerate(expected):
            assert (
                int.from_bytes(
                    np.packbits(chosen[i], bitorder="little").tobytes(), "little"
                )
                == answer
            )
            ref = p.decoder._result(p._graph, answer, converged=False, iterations=1)
            assert np.flatnonzero(obs[i]).tolist() == list(ref.observables)


@built
def test_rank_deficient_and_malformed() -> None:
    p = bp.prepare_bp(DetectorErrorModel(2, 0, (DemError(0.2, (0, 1)),)), osd_workers=2)
    solver = p._osd_solver
    assert solver is not None
    bits = np.array([[1, 0], [1, 1], [0, 0], [0, 1]], dtype=bool)
    values = np.array([[1.0], [1.0], [np.nan], [1.0]])
    obs, status, selected = solver.batch(bits, values, 4, True)
    assert status.tolist() == [2, 0, 1, 2]
    assert selected.flatten().tolist() == [False, True, False, False]
    assert obs.shape == (4, 0)
    for invalid in (values.ravel(), values[:1], np.zeros((4, 2))):
        with pytest.raises(ValueError):
            solver.batch(bits, invalid, 1)
    with pytest.raises(ValueError):
        solver.batch(bits, values, 0)
    assert solver.batch(bits[:0], values[:0], 3)[0].shape == (0, 0)
    empty = bp.prepare_bp(
        DetectorErrorModel(1, 0), osd_workers=2, max_iterations=1, budget_bytes=320
    )
    with pytest.raises(CapabilityError, match="row 3.*no set"):
        bp.decode(
            empty,
            torch.tensor([[False], [False], [False], [True], [True]]),
            fallback="cpu_osd",
        )


@built
@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", torch.float64),
        *[
            pytest.param(
                "cuda:0",
                dt,
                marks=pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="requires CUDA"
                ),
            )
            for dt in (torch.float32, torch.float64)
        ],
    ],
)
def test_chunk_order_no_python_restart(
    device: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = DetectorErrorModel(
        1, 2, (DemError(0.1000000001, (0,)), DemError(0.1, (0,), (0, 1)))
    )
    p = bp.prepare_bp(
        m,
        device=device,
        kernel="native" if device != "cpu" else "reference",
        precision=dtype,
        max_iterations=1,
        osd_workers=4,
        budget_bytes=2048,
    )
    bits = torch.tensor([[False], [True], [True], [True], [False]] * 4, device=device)
    expected = bp.decode(p, bits, fallback="cpu_retry")

    def forbidden(*args: object) -> None:
        pytest.fail("unexpected Python OSD or scalar BP")

    monkeypatch.setattr(bp, "_column_osd", forbidden)
    monkeypatch.setattr(bp.BeliefPropagationDecoder, "decode", forbidden)
    got = bp.decode(p, bits, fallback="cpu_osd")
    assert got.osd_workers == 4 and got.valid.all()
    assert torch.equal(got.predictions, expected.predictions)
    assert torch.equal(got.retried, expected.retried)
    assert torch.equal(got.iterations, expected.iterations)
    assert torch.equal(got.converged, expected.converged)
    assert got.refined_count == (12 if dtype == torch.float32 else 0)


@built
def test_shared_topology_is_reentrant() -> None:
    m = DetectorErrorModel(3, 1, tuple(DemError(0.1, (i,), (0,)) for i in range(3)))
    solver = bp.prepare_bp(m, osd_workers=2)._osd_solver
    assert solver is not None

    def solve(seed: int) -> bool:
        rows = np.random.default_rng(seed).integers(0, 2, size=(128, 3)).astype(bool)
        out, status, _ = solver.batch(rows, np.ones_like(rows, dtype=float), 2)
        return not status.any() and np.array_equal(
            out[:, 0], np.logical_xor.reduce(rows, axis=1)
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert all(pool.map(solve, range(12)))
