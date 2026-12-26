"""Scientific aggregation preserves the frozen corpus and refuses missing data."""

import copy
import gzip
import json
from pathlib import Path

import pytest

from benchmarks.module_execution_matrix import aggregate_process_trials

pytestmark = pytest.mark.benchmark_contract
ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "artifacts/validation/module_snapshot_cpu_20261102"


def summaries():
    return {
        phase: [
            json.loads(
                gzip.decompress(
                    (EVIDENCE / phase / f"trial-{trial}.json.gz").read_bytes()
                )
            )
            for trial in range(3)
        ]
        for phase in ("before", "after")
    }


def test_existing_frozen_trials_regenerate_without_changing_budgets_or_samples():
    assert aggregate_process_trials(summaries()) == json.loads(
        (EVIDENCE / "aggregate.json").read_text()
    )


def test_aggregation_accepts_the_opt_in_auto_route():
    payload = summaries()
    for phase in ("before", "after"):
        for trial in payload[phase]:
            for case in trial["cases"]:
                for measurement in list(case["measurements"]):
                    if measurement["route"] != "jax_module":
                        continue
                    case["measurements"].append(
                        {**copy.deepcopy(measurement), "route": "auto_module"}
                    )
    aggregate = aggregate_process_trials(payload)
    assert any(point["route"] == "auto_module" for point in aggregate["points"])
    assert any("auto_module" in context for context in aggregate["contexts"])


@pytest.mark.parametrize("damage", ("case", "demand", "sample", "failure"))
def test_incomplete_or_corrupted_trial_cannot_disappear_from_the_report(damage):
    payload = copy.deepcopy(summaries())
    case = payload["after"][1]["cases"][0]
    if damage == "case":
        payload["after"][1]["cases"].pop()
    elif damage == "demand":
        case["measurements"].pop()
    elif damage == "sample":
        case["measurements"][0]["seconds_per_call"][0] = float("nan")
    else:
        case["status"] = "timeout"
    with pytest.raises(ValueError):
        aggregate_process_trials(payload)
