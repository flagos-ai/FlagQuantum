"""Compare the reduced solve with an independent dense contraction and SVD."""

from dataclasses import replace

import pytest
import torch

from flagquantum.simulation.mps import controlled_projection as cp
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit


def _example(count, seed=56, width=64):
    rng = torch.Generator().manual_seed(seed)
    left = (
        torch.randn(count, width, 2, width // 2, dtype=torch.complex64, generator=rng)
        / 8
    )
    right = (
        torch.randn(count, width // 2, 2, width, dtype=torch.complex64, generator=rng)
        / 8
    )
    gate = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    return left, right, gate


def _reference(left, right, gate):
    pair = left.cdouble().flatten(1, 2) @ right.cdouble().flatten(2)
    n = left.shape[1]
    pair = pair.reshape(-1, n, 4, n)
    return (gate.cdouble().reshape(-1, 1, 4, 4) @ pair).reshape(-1, 2 * n, 2 * n)


def _check(a, b, gaps, pair):
    a, b = a.cpu().cdouble(), b.cpu().cdouble()
    s = torch.linalg.svdvals(pair.cpu())
    n = a.shape[-1]
    diagonal = torch.diag_embed(s[:, :n]).cdouble()
    torch.testing.assert_close(a @ b, pair.cpu(), atol=2e-7, rtol=2e-6)
    for gram in (a.mH @ a, b @ b.mH):
        torch.testing.assert_close(gram, diagonal, atol=2e-7, rtol=2e-6)
    torch.testing.assert_close(
        gaps.cpu(), s[:, n - 1] - s[:, n], atol=1e-10, rtol=1e-10
    )


def _evaluate(left, right, gate):
    p = cp._prepare(left, right, gate)
    return cp._finish(p, *torch.linalg.eigh(p.gram))


def test_complex_controlled_pair():
    left, right, gate = _example(2)
    phase = torch.diag(torch.tensor([1, 1j, -1, -1j], dtype=torch.complex64))
    gates = torch.stack((gate, phase @ gate))
    a, b, report = _evaluate(left, right, gates)
    assert report[:, 0].all()
    _check(a, b, report[:, 1], _reference(left, right, gates))


@pytest.mark.parametrize("invalid", ["swap", "zero", "nan", "dependent", "weak"])
def test_reject_unstable_or_noncontrolled(invalid):
    left, right, gate = _example(1)
    if invalid == "swap":
        gate = torch.eye(4, dtype=gate.dtype)[[0, 2, 1, 3]]
    elif invalid == "zero":
        right.zero_()
    elif invalid == "nan":
        left[0, 1, 1, 2] = float("nan")
    elif invalid == "dependent":
        left[..., 1] = left[..., 0]
    elif invalid == "weak":
        left[..., 1] *= 1e-7
    assert not _evaluate(left, right, gate)[2][0, 0]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("count", [1, 2, 5])
@torch.no_grad()
def test_graph_refresh_and_guards(count, monkeypatch):
    monkeypatch.setattr(cp, "_cache", cp._Cache())
    config = MPSConfig(max_bond=64)
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setenv("FQ_MPS_CONTROLLED_PROJECTION", "0")
    args = [x.cuda() for x in _example(count)]
    run = cp.try_controlled_projection
    assert run(*args, config) is None
    monkeypatch.setenv("FQ_MPS_CONTROLLED_PROJECTION", "1")
    for kw in (
        dict(max_bond=32),
        dict(limit_shard_projection=True),
        dict(allow_wide_projection=False),
        dict(svd_driver="gesvdj"),
        dict(cutoff=0.001),
    ):
        assert run(*args, replace(config, **kw)) is None
    with torch.enable_grad():
        assert run(*args, config) is None
    with torch.cuda.stream(torch.cuda.Stream()):
        assert run(*args, config) is None
    assert not cp._cache.entries
    saved = []
    for seed in (56, 57):
        inputs = _example(count, seed)
        left, right, gate = (x.cuda() for x in inputs)
        result = run(left, right, gate, config)
        assert result is not None
        saved.append((result, _reference(*inputs)))
        bad = gate.expand(count, -1, -1).clone()
        bad[-1, 0, 2] = 1e-8
        assert run(left, right, bad, config) is None
        assert run(left, right, gate.roll(2, 0), config) is None
        assert run(left, right * 0, gate, config) is None
    for result, pair in saved:
        a, b, records = zip(*result, strict=True)
        assert all(
            r["rank"] == 64
            and r["original_rank"] == 128
            and r["discarded_weight"] == 0.0
            for r in records
        )
        _check(
            torch.cat(a).flatten(1, 2),
            torch.cat(b).flatten(2),
            torch.tensor(
                [r["singular_value_gap"] for r in records], dtype=torch.float64
            ),
            pair,
        )


@pytest.mark.parametrize("width", [16, 32])
def test_smaller_reduction(width):
    inputs = _example(3, width=width)
    a, b, d = _evaluate(*inputs)
    assert d[:, 0].all()
    _check(a, b, d[:, 1], _reference(*inputs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_cache_separates_reduced_widths(monkeypatch):
    monkeypatch.setattr(cp, "_cache", cp._Cache())
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setenv("FQ_MPS_CONTROLLED_PROJECTION", "1")
    for seed, width in enumerate([16, 32, 64, 16, 32]):
        x = _example(2, seed, width)
        a, b, g = (t.cuda() for t in x)
        cfg = MPSConfig(max_bond=width)
        run = cp.try_controlled_projection
        if width < 64:
            monkeypatch.setenv("FQ_MPS_COMPACT_GATES", "0")
            assert run(a, b, g, cfg) is None
        monkeypatch.setenv("FQ_MPS_COMPACT_GATES", "1")
        assert run(a, b, g, replace(cfg, max_bond=width // 2)) is None
        assert run(a, b, g.roll(2, 0), cfg) is None
        result = run(a, b, g, cfg)
        assert result is not None
        lsites, rsites, info = zip(*result, strict=True)
        assert all(
            r["rank"] == width
            and r["original_rank"] == 2 * width
            and r["discarded_weight"] == 0
            for r in info
        )
        _check(
            torch.cat(lsites).flatten(1, 2),
            torch.cat(rsites).flatten(2),
            torch.tensor([r["singular_value_gap"] for r in info], dtype=torch.float64),
            _reference(*x),
        )
    assert len(cp._cache.entries) == 3
