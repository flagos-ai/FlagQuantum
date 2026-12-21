"""Warmup planning must match both forward paths and leave dispatch untouched."""

import pytest
import torch

from benchmarks.mps_mutable_forward import CAP16_PAIRS, capture, variants
from flagquantum.simulation.mps.dual_graph import DualGraph, _split_shapes, _trajectory

pytestmark = pytest.mark.unit


def test_compile_requires_shared_solver(tmp_path):
    with pytest.raises(ValueError, match="requires shared"):
        DualGraph(None, 16, parallel_compile=True)
    with pytest.raises(ValueError, match="requires shared"):
        capture(tmp_path / "run", parallel_compile=True)


@pytest.mark.parametrize("cap", [3, 8, 16])
@pytest.mark.parametrize("closure", [None, 6])
def test_shapes_include_routes_and_closure(cap, closure):
    wires = ((0,), (2, 7), (1, 0), (2, 3), (4, 5), (6, 7), (7, 0), (4, 1), (5, 6))
    _check_plan(8, wires, cap, closure)


def test_cap16_shapes():
    s, c = CAP16_PAIRS[0]
    wires = tuple(w for w, _ in variants(s, prefix=c)[0])
    shapes = _check_plan(c.wires, wires, c.cap, None)
    assert (32, 32) in shapes and (8, 32) in shapes and (32, 8) in shapes


def _check_plan(n, wires, cap, closure):
    seen = set()

    def solve(x, rank, **kwargs):
        b, m, k = x.shape
        seen.add((m, k))
        return x.new_empty(b, m, rank), x.new_empty(b, rank, k), x.real.new_empty(b, 3)

    zero = torch.empty(1, 2, 1, device="meta", dtype=torch.complex128)
    gates = [(w, zero.new_empty(2 ** len(w), 2 ** len(w))) for w in wires]
    for product in (False, True):
        _trajectory(n, gates, cap, zero, solve, product, closure, group_bonds=True)
    assert _split_shapes(n, wires, cap, closure) == seen
    return seen


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@torch.no_grad()
def test_parallel_compile_and_replay():
    import flagquantum as fq
    from flagquantum.simulation.kernels.triton.mps.jacobi import _warm_tiles

    source, case = CAP16_PAIRS[0]
    circuits = []
    for gates in variants(source, prefix=case):
        c = fq.Circuit(case.wires, device=torch.device("cuda:0"), dtype=torch.complex128)
        for w, m in gates:
            c.any(*w, matrix=m.cdouble().cuda(), name="prebuilt")
        circuits.append(c)
    _warm_tiles.cache_clear()
    plans = [
        DualGraph(
            circuits[0],
            16,
            group_bonds=True,
            shared_jacobi=True,
            screen_tails=True,
            parallel_compile=flag,
        )
        for flag in (True, False, True)
    ]
    assert _warm_tiles.cache_info().hits == _warm_tiles.cache_info().misses == 1
    for c in circuits:
        x, report = plans[0](c)
        assert report.reason == "accepted"
        for other in plans[1:]:
            y, other_report = other(c)
            assert other_report == report
            assert y.truncation_records == x.truncation_records
            assert all(
                torch.equal(a, b) for a, b in zip(x.tensors, y.tensors, strict=True)
            )
