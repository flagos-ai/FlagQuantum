"""Independent checks for the experimental host-precision retry."""

import pytest
import torch

from benchmarks.mps_forward_parity import dense, flatten
from flagquantum.simulation.mps import precision_prefix as p

pytestmark = pytest.mark.unit
pytest.importorskip("mpmath")


@pytest.mark.parametrize("n", [4, 5, 6])
@torch.no_grad()
def test_reverse_and_rectangular(n):
    rng = torch.Generator().manual_seed(2 * n)
    gates = []
    for i in range(4):
        for w in ((i % n,), (n - 1, 0), (1, n - 2)):
            m = torch.randn((2 ** len(w),) * 2, dtype=torch.complex128, generator=rng)
            gates.append((w, torch.linalg.qr(m).Q))
    state, end, d = p.run_precision_prefix(n, gates, 2 ** (n // 2))
    assert end == 6 and d == 96
    assert state.local_swap_count == 4 * 2 * ((n - 2) + (n - 4))
    torch.testing.assert_close(
        flatten([a[0] for a in state.tensors]), dense(n, gates), atol=1e-11, rtol=1e-11
    )


@torch.no_grad()
def test_tiny_and_cutoff(monkeypatch):
    gate = torch.eye(4, dtype=torch.complex128)
    gate[3, 0] = 1e-20
    gates = [((0, 3), gate)]
    state, _, _ = p.run_precision_prefix(4, gates, 3)
    assert flatten([t[0] for t in state.tensors])[9].item() == pytest.approx(
        1e-20, abs=0, rel=1e-12
    )
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "roundoff")
    with pytest.raises(ValueError, match="numerical floor"):
        p.run_precision_prefix(4, gates, 3)


@torch.no_grad()
def test_retries_do_not_mix_prefixes(monkeypatch):
    gates = [
        ((0, 1), torch.eye(4, dtype=torch.complex128)),
        ((1,), torch.eye(2, dtype=torch.complex128)),
    ] * 4
    seen = []

    def compare(a, b):
        seen.append((a, b))
        return len(seen) == 2

    monkeypatch.setattr(p, "_run", lambda n, g, cap, end, d, target: (end, d))
    monkeypatch.setattr(p, "_agree", compare)
    assert p.run_precision_prefix(3, gates, 2)[1:] == (5, 96)
    assert seen == [((3, 48), (3, 96)), ((5, 48), (5, 96))]
    monkeypatch.setattr(p, "_agree", lambda a, b: False)
    with pytest.raises(RuntimeError, match="converge"):
        p.run_precision_prefix(3, gates, 2)


def test_invalid_gate():
    gate = torch.eye(4, dtype=torch.complex128)
    with pytest.raises(ValueError, match="no-grad"):
        p.run_precision_prefix(3, [((0, 1), gate)], 2)
    with torch.no_grad():
        for w in [(0, 0), (-1, 0), (0, 3), (0,)]:
            with pytest.raises(ValueError, match="static"):
                p.run_precision_prefix(3, [(w, gate)], 2)


@torch.no_grad()
def test_capped_prefix_preserves_records():
    from benchmarks.mps_balanced_reference import checked_sites
    from benchmarks.mps_forward_parity import fidelity, inner
    from benchmarks.mps_frozen_inputs import trial_gates
    from benchmarks.mps_precision_prefix import CASES

    source, case = CASES[0]
    gates = trial_gates(source)
    state, _, _ = p.run_precision_prefix(case.wires, gates, case.cap)
    records = state.truncation_records
    assert records and all(
        r.kept_rank == case.cap and r.original_rank > case.cap and r.cutoff == 0
        for r in records
    )
    assert state.truncation_errors == [
        r.discarded_weight for r in records if r.discarded_weight > 0
    ]
    sites = [t[0] for t in state.tensors]
    ref = checked_sites(case, gates)
    assert abs(1 - fidelity(sites, ref)) < 1e-8
    assert abs(inner(sites, sites).real - inner(ref, ref).real) < 1e-7


def test_failed_capture_cannot_pass(tmp_path, monkeypatch):
    from benchmarks import mps_precision_prefix as bench

    source, case = bench.CASES[0]
    monkeypatch.setattr(bench, "CASES", ((source, case),))
    data = dict(
        case=case.name,
        gate_sha256=bench.gate_digest(bench.trial_gates(source)),
        error="nonconvergent",
    )
    f = tmp_path / (case.name + ".pt")
    torch.save(data, f)
    assert not bench.audit(tmp_path)["passed"]
    data["gate_sha256"] = "wrong"
    torch.save(data, f)
    with pytest.raises(ValueError, match="identity"):
        bench.audit(tmp_path)
