"""Independent reference and ranking contract for MPS forward comparisons."""

from dataclasses import asdict

import pytest
import torch

import flagquantum as fq
from benchmarks.mps_forward_parity import (
    SUITE,
    Case,
    dense,
    expanded,
    fidelity,
    flatten,
    gates_for,
    qualifies,
    requires_unit_fidelity,
    summary,
)
from flagquantum.simulation.mps import run_mps

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


@pytest.mark.parametrize(
    "family", ["ghz", "qft", "qaoa", "tfim", "swap", "random", "brickwork"]
)
@torch.no_grad()
def test_gate_order_and_reference(family: str, monkeypatch: pytest.MonkeyPatch) -> None:
    case = Case(family, 6, 3, 8)
    gates = gates_for(case)
    ref = dense(6, gates)
    c = fq.Circuit(6, dtype=torch.complex128)
    for wires, gate in gates:
        c.any(*wires, matrix=gate.to(torch.complex128), name="prebuilt")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    actual = run_mps(c, max_bond=8)
    torch.testing.assert_close(
        actual.to_statevector().flatten(), ref, atol=1e-9, rtol=1e-9
    )
    if family in {"ghz", "brickwork"}:
        sites = expanded(6, gates, torch.device("cpu"))
        torch.testing.assert_close(flatten(sites), ref, atol=1e-12, rtol=1e-12)
        assert fidelity(sites, sites) == pytest.approx(1.0)


def test_reference_limits() -> None:
    with pytest.raises(ValueError, match="Dense reference"):
        dense(13, [])
    with pytest.raises(ValueError, match="adjacent"):
        expanded(20, [((0, 3), torch.eye(4))], torch.device("cpu"))
    with pytest.raises(ValueError, match="norm"):
        fidelity([torch.zeros(1, 2, 1)], [torch.zeros(1, 2, 1)])


@pytest.mark.parametrize("key", ["norm2", "reference", "strict"])
def test_inaccurate_results_are_not_ranked(key: str) -> None:
    item = dict(norm2=0.75, reference=0.79, strict=1.0)
    metrics = {"gesvd": item, "fq": item.copy()}
    assert qualifies(metrics, "fq", SUITE[-2])
    assert not qualifies(metrics, "fq", SUITE[0])
    assert not qualifies(metrics, "fq", SUITE[-3])
    metrics["fq"][key] -= 0.01
    assert not qualifies(metrics, "fq", SUITE[-2])
    assert not qualifies({}, "fq", SUITE[-2])


def test_no_geomean_for_selected_successes() -> None:
    records = [dict(case=asdict(c), speedup=2.0) for c in SUITE]
    assert summary(records)["target_met"]
    assert summary(records[:-1])["geomean"] is None
    assert summary(records + [records[-1]])["geomean"] is None
    records[-1]["speedup"] = None
    assert not summary(records)["complete"]


def test_regression_gate() -> None:
    from copy import deepcopy

    from benchmarks.mps_forward_parity import regression

    item = dict(norm2=1.0, reference=1.0, strict=1.0)
    baseline = dict(
        schema="v1",
        device="test",
        torch_version="test",
        cuquantum_version="test",
        flags={},
        fidelity_tolerance=1e-5,
        norm_squared_tolerance=1e-4,
        results=[
            dict(
                case=asdict(c),
                speedup=2.0,
                metrics={"gesvd": item, "fq": item},
                samples_ms={"fq": [100] * 5},
            )
            for c in SUITE
        ],
    )
    current = deepcopy(baseline)
    current["results"][0]["samples_ms"]["fq"] = [105] * 5
    assert regression(current, baseline)["passed"]
    assert not regression(current, baseline)["same_device_verified"]
    current["device_token"] = "f" * 64
    assert not regression(current, baseline)["same_device_verified"]
    for invalid in ("", "unknown", 1, "g" * 64):
        with pytest.raises(ValueError, match="device token"):
            regression(current, dict(baseline, device_token=invalid))
    with pytest.raises(ValueError, match="physical device"):
        regression(current, dict(baseline, device_token="a" * 64))
    baseline["device_token"] = current["device_token"]
    assert regression(current, baseline)["same_device_verified"]
    current["results"][0]["samples_ms"]["fq"] = [106] * 5
    assert regression(current, baseline)["failed"] == [SUITE[0].name]
    current["device"] = "different"
    with pytest.raises(ValueError, match="device"):
        regression(current, baseline)


@torch.no_grad()
def test_forward_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from flagquantum.simulation.mps.forward_plan import cap_may_bind

    gates = [SimpleNamespace(wires=w) for w in [(0,), (0, 1), (2, 3), (1, 2)]]
    assert not cap_may_bind(gates[:-1], (1, 1, 1), 2)
    assert cap_may_bind(gates, (1, 1, 1), 2)
    assert not cap_may_bind(gates, (1, 1, 1), 4)
    assert cap_may_bind([SimpleNamespace(wires=(3, 0))], (1, 1, 1), 2)
    assert cap_may_bind([SimpleNamespace(wires=(1, 2, 3))], (1, 1, 1), 4)
    for depth in [1, 5]:
        c = fq.Circuit(6, dtype=torch.complex128)
        for wires, gate in gates_for(Case("brickwork", 6, depth, 2)):
            c.any(*wires, matrix=gate.to(torch.complex128), name="prebuilt")
        monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
        ref = run_mps(c, max_bond=2)
        monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "auto")
        actual = run_mps(c, max_bond=2)
        assert actual._cap_may_bind
        torch.testing.assert_close(actual.to_statevector(), ref.to_statevector())


def test_stress_results_cannot_replace_core() -> None:
    from benchmarks.mps_forward_parity import STRESS, regression

    stress = [dict(case=asdict(c), speedup=2.0) for c in STRESS]
    assert summary(stress, STRESS)["target_met"]
    assert not summary(stress)["complete"]
    assert not summary(stress[:-1], STRESS)["complete"]
    stress[-1]["speedup"] = None
    assert summary(stress, STRESS)["geomean"] is None
    report = dict(
        schema="v1",
        device="test",
        torch_version="test",
        cuquantum_version="test",
        flags={},
        fidelity_tolerance=1e-5,
        norm_squared_tolerance=1e-4,
    )
    with pytest.raises(ValueError, match="suite mismatch"):
        regression(dict(report, suite="stress"), report)


@pytest.mark.parametrize("pair", [(0, 4), (4, 0), (0, 5), (5, 0)])
@torch.no_grad()
def test_capped_remote_matches_explicit_center_route(
    monkeypatch: pytest.MonkeyPatch, pair: tuple[int, int]
) -> None:
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "auto")
    gates = gates_for(Case("brickwork", 6, 5, 2, 777))
    swap = torch.eye(4, dtype=torch.complex128)[[0, 2, 1, 3]]
    cx = torch.eye(4, dtype=torch.complex128)[[0, 1, 3, 2]]
    # Both distances meet on bond 2. Undo the routing swaps after CX.
    sites = [0, 1, 3] if max(pair) == 4 else [0, 1, 4, 3]
    swaps = [((i, i + 1), swap) for i in sites]
    center = (2, 3) if pair[0] == 0 else (3, 2)
    results = []
    for suffix in ([(pair, cx)], [*swaps, (center, cx), *reversed(swaps)]):
        circuit = fq.Circuit(6, dtype=torch.complex128)
        for wires, gate in gates + suffix:
            circuit.any(*wires, matrix=gate.to(torch.complex128), name="prebuilt")
        results.append(run_mps(circuit, max_bond=2))
    assert results[0].local_swap_count == 2 * len(sites)
    torch.testing.assert_close(
        results[0].to_statevector(), results[1].to_statevector(), atol=1e-10, rtol=1e-10
    )


@pytest.mark.parametrize("depth", [9, 10])
def test_cx_representability_requires_independent_accuracy(depth):
    case = Case("brickwork", 4096, depth, 32)
    assert requires_unit_fidelity(case)
    assert not requires_unit_fidelity(Case("brickwork", 4096, depth, 31))
    assert not requires_unit_fidelity(Case("random", 4096, depth, 32))
    # Two solvers can agree with each other and still lose normalization.
    metrics = dict(norm2=1.00038, reference=0.999999996, strict=1.0)
    assert not qualifies({"gesvd": metrics, "fq": metrics}, "fq", case)


@pytest.mark.parametrize("cap", [2, 3, 4])
@torch.no_grad()
def test_default_capped_forward_matches_independent_svd(
    monkeypatch: pytest.MonkeyPatch, cap: int
) -> None:
    from benchmarks.mps_balanced_reference import balanced_sites

    case = Case("brickwork", 8, 10, cap, 302)
    gates = gates_for(case)
    expected = flatten(balanced_sites(case, gates))
    circuit = fq.Circuit(case.wires, dtype=torch.complex128)
    for wires, gate in gates:
        circuit.any(*wires, matrix=gate.cdouble(), name="prebuilt")
    monkeypatch.delenv("FQ_MPS_BALANCED_SVD", raising=False)
    monkeypatch.delenv("FQ_MPS_FIXED_RANK_QR", raising=False)
    actual = run_mps(circuit, max_bond=cap).to_statevector().flatten()
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "0")
    legacy = run_mps(circuit, max_bond=cap).to_statevector().flatten()
    assert not torch.allclose(legacy, expected)


def test_default_balance_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.simulation.mps.models import MPSConfig
    from flagquantum.simulation.mps.state import _balanced_forward

    monkeypatch.delenv("FQ_MPS_BALANCED_SVD", raising=False)
    monkeypatch.delenv("FQ_MPS_FIXED_RANK_QR", raising=False)
    capped = MPSConfig(max_bond=4)
    with torch.enable_grad():
        assert not _balanced_forward(capped)
    with torch.no_grad():
        assert _balanced_forward(capped)
        assert not _balanced_forward(capped, False)
        assert not _balanced_forward(MPSConfig())
        assert not _balanced_forward(MPSConfig(max_bond=4, cutoff=1e-7))
        monkeypatch.setenv("FQ_MPS_FIXED_RANK_QR", "1")
        assert not _balanced_forward(capped)


@torch.no_grad()
def test_default_full_rank_keeps_exact_split(monkeypatch: pytest.MonkeyPatch) -> None:
    circuit = fq.Circuit(4, dtype=torch.complex128)
    circuit.ry(0, theta=0.3).cx(0, 1)
    monkeypatch.delenv("FQ_MPS_BALANCED_SVD", raising=False)
    actual = run_mps(circuit, max_bond=2)
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "0")
    expected = run_mps(circuit, max_bond=2)
    for a, b in zip(actual.tensors, expected.tensors, strict=True):
        torch.testing.assert_close(a, b)


def test_capped_evaluation_excludes_common_scale_drift(monkeypatch):
    """Even unanimous solver agreement cannot substitute for the reference."""
    from types import SimpleNamespace

    from benchmarks import mps_forward_parity as parity
    from benchmarks.mps_balanced_reference import balanced_sites

    case = Case("brickwork", 6, 6, 2)
    gates = gates_for(case)
    sites = balanced_sites(case, gates)
    sites[0] = sites[0] * 1.01
    original = torch.device

    class CpuTorch:
        cuda = SimpleNamespace(
            synchronize=lambda *_: None,
            reset_peak_memory_stats=lambda *_: None,
            memory_allocated=lambda *_: 0,
            max_memory_allocated=lambda *_: 0,
        )

        def device(self, name):
            return original("cpu")

        def __getattr__(self, name):
            return getattr(torch, name)

    monkeypatch.setattr(parity, "torch", CpuTorch())
    monkeypatch.setattr(parity, "stamp", lambda: 0.0)
    monkeypatch.setattr(
        parity,
        "fq",
        SimpleNamespace(
            Circuit=lambda *a, **kw: SimpleNamespace(any=lambda *a, **kw: None)
        ),
    )
    monkeypatch.setattr(
        parity,
        "run_mps",
        lambda *a, **kw: SimpleNamespace(
            tensors=[s[None] for s in sites],
            max_bond=2,
            triton_two_site_regions=0,
            eager_two_site_regions=0,
            spatial_two_site_bucket_count=0,
            spatial_one_site_bucket_count=0,
            spatial_one_site_bucketed_gate_count=0,
            triton_one_site_regions=0,
            local_swap_count=0,
            saved_routing_swaps=0,
            grouped_swap_count=0,
            grouped_adjacent_count=0,
            controlled_expansion_count=0,
            structural_rank_count=0,
            cycle_rank_count=0,
        ),
    )

    def fake_cuq(case, operands, name, check):
        assert check
        return 1.0, sites

    monkeypatch.setattr(parity, "run_cuquantum", fake_cuq)
    result = parity.evaluate(case, gates, 5, check_capped=True)
    assert (
        result["qualified"] == []
        and result["samples_ms"] == {}
        and result["speedup"] is None
    )
    assert not result["errors"]
    assert result["metrics"]["fq"]["capped"] == pytest.approx(1)


@pytest.mark.parametrize("explicit_execution", [True, False])
def test_network_state_device_selection(monkeypatch, explicit_execution):
    import sys
    from types import SimpleNamespace

    from benchmarks import mps_forward_parity as parity

    events = []

    class State:
        def __init__(self, extents, **kwargs):
            assert extents == [2] * 4
            assert kwargs["config"].max_extent == 2
            assert kwargs["config"].algorithm == "gesvd"
            assert kwargs["options"].blocking == "auto"
            if explicit_execution:
                assert kwargs["execution"].device_id == 0
                assert not hasattr(kwargs["options"], "device_id")
            else:
                assert "execution" not in kwargs
                assert kwargs["options"].device_id == 0

        def set_initial_mps(self, sites):
            assert [tuple(site.shape) for site in sites] == [
                (2, 2),
                (2, 2, 2),
                (2, 2, 2),
                (2, 2),
            ]
            events.append("initial")

        def compute_output_state(self):
            events.append("compute")
            return []

        def free(self):
            events.append("free")

    api = SimpleNamespace(NetworkOptions=SimpleNamespace)
    if explicit_execution:
        api.ExecutionCUDA = SimpleNamespace
    monkeypatch.setitem(sys.modules, "cuquantum", SimpleNamespace(tensornet=api))
    monkeypatch.setitem(
        sys.modules,
        "cuquantum.tensornet.experimental",
        SimpleNamespace(MPSConfig=SimpleNamespace, NetworkState=State),
    )
    monkeypatch.setattr(parity, "stamp", lambda: 0.0)
    parity.run_cuquantum(Case("ghz", 4, 1, 2), [], "gesvd", False)
    assert events == ["compute", "free"]
    events.clear()
    sites = [
        torch.zeros(1, 2, 2),
        torch.zeros(2, 2, 2),
        torch.zeros(2, 2, 2),
        torch.zeros(2, 2, 1),
    ]
    parity.run_cuquantum(Case("ghz", 4, 1, 2), [], "gesvd", False, initial=sites)
    assert events == ["initial", "compute", "free"]


def test_cycle_comparison_requires_a_structural_proof() -> None:
    from benchmarks.mps_forward_parity import cycle_stop

    for n in (7, 8, 10, 12):
        case = Case("qaoa", n, 3, 6, 177)
        gates = gates_for(case)
        assert cycle_stop(case, gates) == 2 * n
        assert cycle_stop(case, gates[: 2 * n - 1]) is None
        assert cycle_stop(Case("qaoa", n, 3, 4, 177), gates) is None
        assert cycle_stop(Case("qaoa", n, 3, 64, 177), gates) is None
        assert cycle_stop(case, gates[: n + 1] + gates[:1] + gates[n + 1 :]) is None
        gates[n][1][1, 0] = 1e-20
        assert cycle_stop(case, gates) is None
