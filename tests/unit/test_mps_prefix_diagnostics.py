"""Fail closed on incomplete or mismatched prefix captures."""

import pytest
import torch

from benchmarks import mps_prefix_diagnostics as diag
from benchmarks import mps_prefix_restart as restart

pytestmark = pytest.mark.unit


def product(bit=0):
    a = torch.eye(2, dtype=torch.complex128)
    return [a[bit].reshape(1, 2, 1), a[0].reshape(1, 2, 1)]


def test_nonmonotone():
    rows = [dict(index=1, passed=False), dict(index=2, passed=True)]
    summary = diag._summarize(rows)
    assert summary["first"] == 1 and summary["failures"] == 1 and summary["final_pass"]
    rows.insert(0, dict(index=0, error="unsupported"))
    summary = diag._summarize(rows)
    assert summary["first"] is None and summary["missing"] == [0]


def test_validate_refs():
    case = diag.Case("random", 2, 1, 2)
    low = {1: product()}
    diag._validate_refs(case, low, low, 1)
    with pytest.raises(ValueError, match="Unresolved"):
        diag._validate_refs(case, low, {1: product(1)}, 1)
    with pytest.raises(ValueError, match="Incomplete"):
        diag._validate_refs(case, low, low, 2)
    with pytest.raises(ValueError, match="shape"):
        diag._check([x.cfloat() for x in product()], case)
    with pytest.raises(ValueError, match="boundary"):
        diag._check([product()[0], product()[1].repeat(1, 1, 2)], case)


@pytest.fixture
def example(tmp_path, monkeypatch):
    case = diag.Case("random", 2, 1, 2)
    gates = [
        ((0,), torch.eye(2, dtype=torch.complex64)),
        ((0, 1), torch.eye(4, dtype=torch.complex64)),
    ]
    for module in (diag, restart):
        monkeypatch.setattr(module, "CASES", ((case, case),))
        monkeypatch.setattr(module, "trial_gates", lambda _: gates)
    common = dict(name=case.name, digest=diag.gate_digest(gates))
    for d in diag.precisions(case):
        torch.save(
            dict(**common, digits=d, sites={1: product(), 2: product()}),
            tmp_path / f"{case.name}-{d}.pt",
        )
    env = dict(gpu="test", torch_version="v1", cuquantum="v2")
    raw = dict(
        **common,
        **env,
        errors={},
        outputs={
            i: {k: product(int(i == 2 and k == "gesvd")) for k in diag.DRIVERS}
            for i in (1, 2)
        },
    )
    path = tmp_path / (case.name + ".pt")
    torch.save(raw, path)
    return path, raw, env


@pytest.mark.parametrize("invalid", ["digest", "coverage", "method", "dtype"])
def test_reject_bad_capture(example, invalid):
    path, raw, _ = example
    if invalid == "digest":
        raw["digest"] = "invalid"
    elif invalid == "coverage":
        del raw["outputs"][1]
    elif invalid == "method":
        del raw["outputs"][1]["gesvd"]
    else:
        raw["outputs"][1]["gesvd"][0] = product()[0].cfloat()
    torch.save(raw, path)
    with pytest.raises(ValueError):
        diag.audit(path.parent, path.parent)


def test_restart(example, tmp_path):
    pytest.importorskip("mpmath")
    path, raw, _ = example
    rows = restart.local_replay(tmp_path, tmp_path)
    assert len(rows) == 1 and rows[0]["driver"] == "gesvd" and rows[0]["index"] == 2
    # The synthetic recorded output is deliberately wrong for this identity gate.
    assert rows[0]["reference"]["passed"] and rows[0]["observed"]["passed"]
    assert not rows[0]["replay_vs_original"]["passed"]
    del raw["outputs"][1]["gesvd"]
    raw["errors"][1] = {"gesvd": "unsupported"}
    torch.save(raw, path)
    with pytest.raises(ValueError, match="Incomplete prefix"):
        restart.local_replay(tmp_path, tmp_path)


@pytest.mark.parametrize("digits", [None, 50])
def test_restart_entangled_state(digits):
    from benchmarks.mps_balanced_reference import capped_sites
    from benchmarks.mps_forward_parity import fidelity, inner

    if digits:
        pytest.importorskip("mpmath")
    case = diag.Case("random", 4, 3, 4)
    rng = torch.Generator().manual_seed(921)
    gates = [
        (w, torch.linalg.qr(torch.randn(4, 4, dtype=torch.complex128, generator=rng)).Q)
        for w in [(0, 3), (1, 2), (3, 1)]
    ]
    before = capped_sites(case, gates[:2], digits=digits)
    expected = capped_sites(case, gates, digits=digits)
    actual = capped_sites(case, gates[2:], digits=digits, initial=before)
    assert abs(1 - fidelity(expected, actual)) < 1e-11
    assert abs(inner(actual, actual).real - 1) < 1e-11
    with pytest.raises(ValueError, match="site count"):
        capped_sites(case, gates[2:], initial=before[:-1])
    with pytest.raises(ValueError, match="Invalid initial site"):
        capped_sites(case, gates[2:], initial=[before[0].cfloat(), *before[1:]])


def test_screen_global_phase_and_norm():
    state = product()
    assert not diag._screen(state, [state[0] * 1j, state[1]])["alert"]
    assert diag._screen(state, product(1))["alert"]
    scaled = diag._screen(state, [state[0] * 1.00002, state[1]])
    assert scaled["infidelity"] < 1e-12 and scaled["alert"]
    assert torch.equal(state[0], product()[0])
