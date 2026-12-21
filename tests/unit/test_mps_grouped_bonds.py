"""Check grouped adjacent bonds, including updates and mixed routing."""

import pytest
import torch

from benchmarks.mps_forward_parity import Case, dense, flatten, gates_for
from flagquantum.simulation.mps.dual_graph import _adjacent_end, _trajectory

pytestmark = pytest.mark.unit


def test_group_stops_at_dependency_or_layout_change():
    z = torch.ones(1, 2, 1, dtype=torch.complex128)
    sites = [z] * 10
    gates = [(w, None) for w in [(4, 5), (2, 3), (6, 7), (5, 6), (9, 8), (0, 9), (0,)]]
    assert _adjacent_end(sites, gates, 0, None) == 3
    assert _adjacent_end(sites, gates, 0, 2) == 2
    assert _adjacent_end(sites, gates, 1, 1) == 1
    for start in [4, 5, 6]:
        assert _adjacent_end(sites, gates, start, None) == start
    sites[6] = z.expand(2, 2, 1)
    assert _adjacent_end(sites, gates, 0, None) == 2


@pytest.mark.parametrize("screen", [False, True])
@pytest.mark.parametrize("cap", [3, 8])
def test_grouped_trajectory_reports(cap, screen):
    z = torch.tensor([1, 0], dtype=torch.complex128).reshape(1, 2, 1)
    rng = torch.Generator().manual_seed(810)
    wires = [
        (0, 1),
        (4, 5),
        (2, 3),
        (1, 2),
        (3, 4),
        (0, 1),
        (2, 3),
        (4, 5),
        (0, 5),
        (3, 2),
        (1,),
    ]
    gates = []
    for w in wires:
        x = torch.randn((2 ** len(w),) * 2, dtype=z.dtype, generator=rng)
        gates.append((w, torch.linalg.qr(x).Q))
    launches = []

    def split(x, rank, *, device_report, independent_bonds=False):
        assert independent_bonds == (len(x) > 1)
        assert device_report == ("screened" if screen else "routing")
        launches.append(len(x))
        u, s, v = torch.linalg.svd(x, full_matrices=False)
        root = s[:, :rank].sqrt()
        info = x.real.new_ones(len(x), 3)
        info[:, 2] = s[:, rank:].square().sum(-1)
        return (
            u[:, :, :rank] * root[:, None, :],
            v[:, :rank, :] * root[:, :, None],
            info,
        )

    def run(group):
        free = set(range(6))
        result = _trajectory(
            6,
            gates,
            cap,
            z,
            split,
            True,
            12,
            start=10,
            untouched=free,
            screen=screen,
            group_bonds=group,
        )
        assert not free
        return result

    old, status, layout = run(False)
    launches.clear()
    new, info, splits = run(True)
    assert sum(launches) == len(splits) and launches[0] == 2 and layout == splits
    assert splits[2][-1]
    torch.testing.assert_close(status, info, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(flatten(old), flatten(new), atol=1e-10, rtol=1e-10)
    if cap == 8:
        torch.testing.assert_close(
            flatten(new), dense(6, gates), atol=1e-10, rtol=1e-10
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Jacobi")
@pytest.mark.parametrize("shape,rank", [((8, 16), 5), ((16, 8), 7), ((16, 16), 8)])
@pytest.mark.parametrize("screen", [False, True])
@torch.no_grad()
def test_device_rows_identical_to_separate_splits(shape, rank, screen):
    from flagquantum.simulation.mps.svd_dispatch import _jacobi_launcher

    solve = _jacobi_launcher("complex128", roundoff=not screen)
    x = torch.randn((7, *shape), device="cuda", dtype=torch.complex128)
    x[2].zero_()
    x[3].copy_(torch.eye(*shape, dtype=x.dtype, device=x.device))
    report = "screened" if screen else "routing"
    assert solve(x, rank, device_report=report) is None
    grouped = solve(x, rank, device_report=report, independent_bonds=True)
    assert grouped is not None
    single = [solve(t, rank, device_report=report) for t in x.split(1)]
    for batch, rows in zip(grouped, zip(*single, strict=True), strict=True):
        assert torch.equal(batch, torch.cat(rows))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@torch.no_grad()
def test_grouped_replay_refresh(monkeypatch):
    import flagquantum as fq
    import flagquantum.simulation.mps.dual_graph as dg

    launches = []
    original = dg._jacobi_launcher

    def launcher(*args, **kwargs):
        fn = original(*args, **kwargs)

        def run(x, rank, **options):
            if options.get("independent_bonds"):
                launches.append(len(x))
            return fn(x, rank, **options)

        return run

    monkeypatch.setattr(dg, "_jacobi_launcher", launcher)

    def make(g):
        circuit = fq.Circuit(10, device=torch.device("cuda:0"), dtype=torch.complex128)
        for wires, m in g:
            circuit.any(*wires, matrix=m.cdouble().cuda(), name="prebuilt")
        return circuit

    first = gates_for(Case("brickwork", 10, 5, 8, 832))
    second = gates_for(Case("brickwork", 10, 5, 8, 833))
    plan = dg.DualGraph(
        make(first), 8, screen_tails=True, overlap_probe=True, group_bonds=True
    )
    assert 5 in launches
    for gates in [first, second, first]:
        out, report = plan(make(gates))
        assert report.reason == "accepted"
        torch.testing.assert_close(
            flatten([x[0].cpu() for x in out.tensors]),
            dense(10, gates),
            rtol=1e-10,
            atol=1e-10,
        )
