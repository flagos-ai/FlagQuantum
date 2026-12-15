"""Check the experimental entry point and bounded decoder work on CPU."""

import pytest
import torch

from flagquantum.qec.codes import RotatedSurfaceCode
from flagquantum.qec.dem.model import DemError, DetectorErrorModel
from flagquantum.runtime import unified

pytestmark = pytest.mark.integration


def test_public_memory_inputs() -> None:
    from flagquantum.runtime.workflow import Workflow, WorkflowResult

    assert unified.Workflow is Workflow and unified.WorkflowResult is WorkflowResult
    for rounds, basis in ((1, "z"), (2, "y")):
        with pytest.raises(ValueError, match="basis"):
            unified.compile_pauli_memory(
                RotatedSurfaceCode(3), rounds, basis, unified.CircuitPauli()
            )


def test_cached_batch_avoids_fault_search(monkeypatch: pytest.MonkeyPatch) -> None:
    model = DetectorErrorModel(
        2, 1, (DemError(0.09, (0,), ()), DemError(0.01, (0, 1), (0,)))
    )
    decoder = unified.CorrelatedDecoder(model, cache_size=2)
    rows = torch.tensor([[1, 0], [1, 1]]).repeat(256, 1)
    expected = decoder.decode(rows)
    assert decoder.cached_records == 2

    def unexpected(*args: object) -> None:
        pytest.fail("warm syndromes repeated the search")

    monkeypatch.setattr(decoder._index, "pairs", unexpected)
    monkeypatch.setattr(decoder._index, "triples", unexpected)
    monkeypatch.setattr(decoder._osd, "decode", unexpected)
    assert torch.equal(decoder.decode(rows), expected)
    assert decoder.cache_hits == len(rows)


def test_sparse_scaling_checks_baseline() -> None:
    from copy import deepcopy

    from examples.qec.sparse_scaling import compare, measure

    pytest.importorskip("stim")
    base = measure(unified.SparsePlan(distance=3, rounds=2, shots=128), "cpu", 2)
    assert base is not None and base["cuda_peaks_by_repeat"] is None
    assert not base["scalability_claim_allowed"]
    assert base["shots_per_second"] == pytest.approx(256 / base["median_seconds"])
    for elapsed, stage in zip(
        base["seconds"], base["slowest_rank_stages"], strict=True
    ):
        assert stage["rank"] == 0
        assert stage["seconds"]["communication_and_wait"] == 0
        assert all(value >= 0 for value in stage["seconds"].values())
        assert sum(stage["seconds"].values()) == pytest.approx(elapsed)
    row = deepcopy(base)
    row.update(world_size=2, seconds=[t / 2 for t in base["seconds"]])
    assert compare(base, row) == {"speedup": 2, "efficiency": 1}
    with pytest.raises(ValueError, match="different decoder"):
        compare(base, dict(row, native_enabled=not base["native_enabled"]))
    row["fingerprint"]["x"]["prediction_sha256"] = "different"
    with pytest.raises(ValueError, match="fingerprint"):
        compare(base, row)


def test_sparse_scaling_requires_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("stim")
    from examples.qec.sparse_scaling import measure

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="visible GPU"):
        measure(unified.SparsePlan(), "cuda", 2)


def test_prepared_study_keeps_seeded_outputs_and_separates_setup() -> None:
    pytest.importorskip("stim")
    from examples.qec.sparse_scaling import compare, measure

    plan = unified.SparsePlan(distance=3, rounds=2, shots=129)
    cold = measure(plan, "cpu", 2)
    warm = measure(plan, "cpu", 2, reuse_circuits=True)
    assert cold is not None and warm is not None
    assert cold["fingerprint"] == warm["fingerprint"]
    assert cold["preparation_seconds"] == 0 < warm["preparation_seconds"]
    assert all(row["seconds"]["compile"] == 0 for row in warm["slowest_rank_stages"])
    with pytest.raises(ValueError, match="preparation modes"):
        compare(cold, dict(warm, world_size=2))


def test_workflow_entry_points() -> None:
    from flagquantum.experimental import workflows

    for name in workflows.__all__:
        assert getattr(workflows, name) is not None
    for name in unified.__all__:
        assert getattr(workflows, name) is getattr(unified, name)
    with pytest.raises(AttributeError):
        getattr(workflows, "_check_target")
