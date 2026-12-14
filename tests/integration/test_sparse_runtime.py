"""Budgeting, integrity and workflow coverage for sparse memory studies."""

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from flagquantum.errors import ValidationError
from flagquantum.qec.dem.model import DemError, DetectorErrorModel
from flagquantum.runtime._sparse_memory import _batch, _summarize
from flagquantum.runtime.unified import SparsePlan, UnifiedRuntime
from tests.integration.test_unified_runtime import request

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "options",
    [
        {"distance": 8},
        {"balance_interval": 12},
        {"balance_interval": "auto"},
        {"balance": True, "balance_interval": "fast"},
        {"balance": True, "balance_interval": True},
        {"balance": True, "balance_interval": 7},
        {"balance": True, "balance_interval": 65},
        {"adaptive": True},
        {"adaptive": 1, "autotune": True},
        {"tuning_cache": "missing-opt-in"},
        {"tuning_cache": " ", "autotune": True},
        {"rounds": 8},
        {"batch_size": 0},
        {"batch_size": 257},
        {"batch_size": True},
        {"shots": 0},
        {"workspace_mib": 0},
        {"seed": 2**31 - 1},
    ],
)
def test_invalid_plan(options: dict) -> None:
    with pytest.raises(ValidationError):
        SparsePlan(**options).validate()


def test_batch_respects_budget_and_device_headroom() -> None:
    model = DetectorErrorModel(
        200, 1, tuple(DemError(0.01, (i,), ()) for i in range(200))
    )
    plan = SparsePlan(workspace_mib=1)
    size, estimate, budget = _batch(plan, model, None)
    assert 1 < size < 64 and estimate <= budget == 2**20
    limited, estimate, budget = _batch(plan, model, 2**20)
    assert limited < size and estimate <= budget == 2**19
    assert _batch(replace(plan, batch_size=3), model, None)[0] == 3
    with pytest.raises(ValidationError, match="workspace"):
        _batch(replace(plan, batch_size=size + 1), model, None)
    with pytest.raises(ValidationError, match="workspace"):
        _batch(plan, model, 1)


def test_coverage_rejects_duplicates_and_partial_tail() -> None:
    plan = SparsePlan(shots=65)
    rows = torch.zeros((2, 68), dtype=torch.int32)
    rows[:, 1] = torch.tensor([64, 1])
    for coverage in ([0, 1], [2, 1], [1, 0], [1, 2]):
        rows[:, 0] = torch.tensor(coverage)
        with pytest.raises(ArithmeticError):
            _summarize(rows, plan)
    rows[:, 0] = 1
    rows[1, 1] = 0
    with pytest.raises(ArithmeticError):
        _summarize(rows, plan)


@pytest.mark.parametrize("distance", [9, 11])
def test_large_sparse_workflow(distance: int) -> None:
    pytest.importorskip("stim")
    request_args = request()
    result = UnifiedRuntime("cpu").run(
        **request_args,
        sparse=SparsePlan(distance=distance, rounds=5, shots=17, workspace_mib=16),
    )
    assert result is not None
    report = result.report
    assert report["surface_memory"]["shots"] == 67
    assert report["verification"]["fidelity"] == pytest.approx(1, abs=1e-6)
    study = report["sparse_memory"]
    assert study["distribution_semantics"] == "local"
    assert set(study["bases"]) == {"x", "z"}
    for data in study["bases"].values():
        (placement,) = data["placements"]
        assert placement["shots"] == data["shots"] == 17
        assert 1 <= placement["batch_size"] < 17
        assert placement["estimated_workspace_bytes"] <= 16 * 2**20
        assert data["detectors"] == 5 * (distance**2 - 1)
        assert data["sha256"] == hashlib.sha256(data["circuit"].encode()).hexdigest()


def test_block_factory_preserves_seeded_streams() -> None:
    pytest.importorskip("stim")
    from flagquantum.qec.adapters.stim import compile_stim_sampler, stim_block_factory

    text = "R 0\nX_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    open_block = stim_block_factory(text)
    for seed in (23, 25, 23):
        with (
            open_block(seed) as actual,
            compile_stim_sampler(text, seed=seed) as expected,
        ):
            a, b = actual.sample(shots=64), expected.sample(shots=64)
            assert torch.equal(a.detectors, b.detectors)
            assert torch.equal(a.observables, b.observables)


def test_per_rank_budget_and_local_shot_cap() -> None:
    model = DetectorErrorModel(
        200, 1, tuple(DemError(0.01, (i,), ()) for i in range(200))
    )
    plan = SparsePlan(workspace_mib=64)
    assert _batch(plan, model, None)[0] == 256
    assert _batch(plan, model, None, local_shots=65)[0] == 65
    _, required, _ = _batch(replace(plan, batch_size=128), model, None)
    assert _batch(plan, model, 2 * required) == (128, required, required)
    assert _batch(plan, model, 2 * required - 1)[0] == 127
    with pytest.raises(ValidationError, match="workspace"):
        _batch(replace(plan, batch_size=128), model, 2 * required - 1)


def test_auto_grouping_preserves_block_receipts() -> None:
    pytest.importorskip("stim")
    from examples.qec.sparse_scaling import fingerprint
    from flagquantum.runtime.distributed import init_torch_distributed
    from flagquantum.runtime.unified import run_sparse

    ctx = init_torch_distributed(device="cpu")
    plan = SparsePlan(distance=3, rounds=2, shots=513)
    ref = run_sparse(replace(plan, batch_size=32), ctx)
    for limit, calls, peak in (
        (None, 3, 256),
        (256, 3, 256),
        (128, 5, 128),
        (65, 5, 128),
        (64, 9, 64),
    ):
        r = run_sparse(replace(plan, batch_size=limit), ctx)
        assert fingerprint(r) == fingerprint(ref)
        for basis in ("x", "z"):
            placement = r["bases"][basis]["placements"][0]
            assert placement["batch_size"] == (limit or 256)
            assert placement["batch_mode"] == (
                "automatic" if limit is None else "explicit"
            )
            assert placement["decoder_calls"] == calls
            assert placement["largest_input_batch"] == peak
            assert placement["free_device_bytes"] is None
            assert placement["estimated_workspace_bytes"] <= placement["budget_bytes"]


def test_tuning_budget_and_throughput_cutoff() -> None:
    from flagquantum.runtime._sparse_memory import _select_batch

    trials = [(64, 101, 5), (128, 100, 10), (192, 95, 20), (256, 85, 30)]
    assert _select_batch(trials, 20) == 128
    assert _select_batch(trials, 30) == 256
    assert _select_batch([(64, 100, -1), (128, 95, -1)], 10) == 64
    with pytest.raises(ValidationError, match="peaks"):
        _select_batch(trials, 4)
    with pytest.raises(ValidationError):
        SparsePlan(autotune=True, batch_size=128).validate()
    with pytest.raises(ValidationError):
        SparsePlan(autotune=1).validate()


def test_prepared_tuning_preserves_results_and_reuses_measurements() -> None:
    pytest.importorskip("stim")
    from examples.qec.sparse_scaling import fingerprint, measure
    from flagquantum.runtime.distributed import init_torch_distributed
    from flagquantum.runtime.unified import prepare_sparse, run_sparse

    ctx = init_torch_distributed(device="cpu")
    plan = SparsePlan(distance=3, rounds=2, shots=193, autotune=True)
    with pytest.raises(ValueError, match="reuse-circuits"):
        measure(plan, "cpu", 2)
    execute = prepare_sparse(plan)
    first, second = execute(ctx), execute(ctx)
    baseline = run_sparse(replace(plan, autotune=False), ctx)
    assert fingerprint(first) == fingerprint(second) == fingerprint(baseline)
    short = run_sparse(replace(plan, shots=64), ctx)
    for basis in ("x", "z"):
        a, b, c = (
            run["bases"][basis]["placements"][0] for run in (first, second, short)
        )
        assert a["tuning_seconds"] == b["calibration_seconds"] > 0
        assert b["tuning_seconds"] == 0
        assert a["tuning_trials"] == b["tuning_trials"]
        assert a["batch_mode"] == b["batch_mode"] == "tuned"
        assert [t["batch_size"] for t in a["tuning_trials"]] == [64, 128, 192, 193]
        assert all(t["peak_extra_bytes"] is None for t in a["tuning_trials"])
        assert a["batch_size"] == b["batch_size"]
        assert c["batch_mode"] == "automatic" and not c["tuning_trials"]


def test_disk_tuning_identity_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("stim")
    from flagquantum.runtime import _sparse_cache
    from flagquantum.runtime.distributed import init_torch_distributed
    from flagquantum.runtime.unified import CircuitPauli, run_sparse

    ctx = init_torch_distributed(device="cpu")
    plan = SparsePlan(
        distance=3, rounds=2, shots=129, autotune=True, tuning_cache=str(tmp_path)
    )

    def sources(request: SparsePlan) -> list[str]:
        report = run_sparse(request, ctx)
        return sorted(
            data["placements"][0]["tuning_source"] for data in report["bases"].values()
        )

    assert sources(plan) == ["probe"] * 2
    assert sources(plan) == ["disk"] * 2
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 2
    files[0].write_text("{")
    assert sources(plan) == ["disk", "probe"]
    assert sources(plan) == ["disk"] * 2
    for changed in (
        replace(plan, seed=9),
        replace(plan, workspace_mib=32),
        replace(plan, noise=CircuitPauli(0.01, 0.03, 0.01, 0.05)),
    ):
        assert sources(changed) == ["probe"] * 2
    with monkeypatch.context() as patch:
        patch.setattr(_sparse_cache, "__version__", "changed")
        assert sources(plan) == ["probe"] * 2
    identity = _sparse_cache._environment(ctx.device)
    monkeypatch.setattr(
        _sparse_cache, "_environment", lambda device: dict(identity, model="changed")
    )
    assert sources(plan) == ["probe"] * 2
    assert sources(replace(plan, tuning_cache=str(files[0]))) == ["write_failed"] * 2


def test_tuning_cache_rejects_invalid_records(tmp_path: Path) -> None:
    from flagquantum.runtime import _sparse_cache as disk

    path = tmp_path / "data.json"
    for row in ((128, 5, 0), (64, 0, 0), (64, 2**63, 0), (64, 1, -1), (64, True, 0)):
        assert disk.save(path, (10, [row]))
        assert disk.load(path, [64], True) is None
    assert disk.save(path, (10, [(64, 1, 100)]))
    assert disk.load(path, [64], True) == (10, [(64, 1, 100)])
    path.write_bytes(path.read_bytes().replace(b"100", b"101"))
    assert disk.load(path, [64], True) is None
    path.write_bytes(b" " * 4097)
    assert disk.load(path, [64], True) is None


def test_feedback_threshold_and_stable_recovery() -> None:
    from flagquantum.runtime._sparse_memory import _Feedback

    state = _Feedback(128, 128, 128, 1024)
    state.observe(151, 64, 200, 128)
    assert state.slow == 1
    state.observe(150, 64, 200, 128)
    assert state.slow == 0
    assert state.constrain(256, 0, 1, 512) == 64
    assert state.constrain(1024, 0, 1, 512) == 64
    assert state.constrain(256, 0, 1, 512) == 64
    assert [state.constrain(1024, 0, 1, 512) for _ in range(3)] == [64, 64, 128]
    assert state.shrinks == state.recoveries == 1
    with pytest.raises(ValidationError, match="live workspace"):
        state.constrain(10, 10, 1, 0)


def test_dynamic_groups_keep_seeded_tail_and_repair_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("stim")
    from examples.qec.sparse_scaling import fingerprint
    from flagquantum.runtime import _sparse_memory as sparse
    from flagquantum.runtime.distributed import init_torch_distributed

    ctx = init_torch_distributed(device="cpu")
    plan = SparsePlan(
        distance=3, rounds=2, shots=1537, autotune=True, tuning_cache=str(tmp_path)
    )

    # Make the stale entry prefer 64, then prefer 128 after verification.
    def probe(model, device, data, limit):
        return [(64, 1, -1), (128, 10**9, -1), (192, 10**9, -1), (256, 10**9, -1)]

    monkeypatch.setattr(sparse, "_probe", probe)
    ref = sparse.run_sparse(plan, ctx)
    active = replace(plan, adaptive=True)

    def refresh(model, device, data, limit):
        return [
            (64, 2 * 10**9, -1),
            (128, 10**9, -1),
            (192, 2 * 10**9, -1),
            (256, 2 * 10**9, -1),
        ]

    monkeypatch.setattr(sparse, "_probe", refresh)
    changed = sparse.run_sparse(active, ctx)

    def unexpected(*args):
        pytest.fail("unexpected reprobe")

    monkeypatch.setattr(sparse, "_probe", unexpected)
    warm = sparse.run_sparse(active, ctx)
    readings = 0

    def pressure(device):
        nonlocal readings
        readings += 1
        return 4 * 2**20 if readings == 3 else None

    monkeypatch.setattr(sparse, "_free_bytes", pressure)
    constrained = sparse.run_sparse(active, ctx)
    for run in (changed, warm, constrained):
        assert fingerprint(run) == fingerprint(ref)
    for basis in ("z", "x"):
        p = changed["bases"][basis]["placements"][0]
        assert p["initial_batch_size"] == 64 and p["batch_size"] == 128
        assert p["refresh_seconds"] > 0 and not p["refresh_write_failed"]
        q = warm["bases"][basis]["placements"][0]
        assert q["initial_batch_size"] == 128 and q["tuning_source"] == "disk"
        assert q["refresh_seconds"] == 0
    p = constrained["bases"]["z"]["placements"][0]
    assert p["pressure_reductions"] == p["pressure_recoveries"] == 1
    assert p["minimum_batch_size"] < p["batch_size"] == 128


def test_balanced_tail_cutoff_and_outlier_bound() -> None:
    from flagquantum.runtime._sparse_balance import _assign_tail

    with pytest.raises(ValidationError):
        SparsePlan(balance=1).validate()
    with pytest.raises(RuntimeError, match="pilot"):
        _assign_tail(24, 64, 0, [-1, 1])
    assert _assign_tail(24, 29, 1, [100, 115]) == [1, 0, 1, 0, 1]
    assert _assign_tail(24, 64, 0, [1, 1000]).count(0) == 32
    for offset in (0, 1):
        owners = _assign_tail(36, 96, offset, [3, 2, 6])
        assert [owners.count(rank) for rank in range(3)] == [20, 30, 10]


def test_relative_speed_cadence_and_bounds() -> None:
    from flagquantum.runtime._sparse_balance import _Cadence

    SparsePlan(balance=True, balance_interval="auto").validate()
    state = _Cadence()
    equal = [100, 100, 100]
    assert state.update([], equal) == "initial" and state.width == 12
    # Slowing every worker equally does not change the assignment.
    assert state.update(equal, [200, 200, 200]) == "hold"
    assert state.update(equal, equal) == "extend" and state.width == 24
    for _ in range(6):
        state.update(equal, equal)
    assert state.width == 32
    # Crossing the 15% assignment threshold is sufficient to reset.
    assert state.update(equal, [116, 100, 100]) == "change" and state.width == 8
    assert state.update([200, 100, 100], [250, 100, 100]) == "skew"
    assert state.update([200, 100, 100], [251, 100, 100]) == "change"
    assert state.update([200, 100, 100], [100, 200, 100]) == "change"
    for _ in range(6):
        assert state.update([200, 100, 100], [200, 100, 100]) == "skew"
    assert state.width == 8 and state.stable == 0
    assert state.update(equal, equal) == "hold"
    assert state.update(equal, equal) == "extend" and state.width == 16
