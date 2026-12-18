"""Pinned calibration, circuit schedule, paired injection and replay."""

import json
import math
import re

import pytest

from examples.qec.device_sweep import SNAPSHOT
from examples.qec.extract_pittsburgh import SHA256, extract
from flagquantum.qec.adapters.stim import compile_stim_sampler
from flagquantum.qec.execution.device_memory import _idle, device_memory
from flagquantum.runtime.device_benchmark import evaluate_device

pytestmark = pytest.mark.integration


def test_pinned_properties_and_thermal_contractions() -> None:
    snapshot = json.loads(SNAPSHOT.read_text())
    assert snapshot["sha256"] == SHA256
    with pytest.raises(ValueError, match="checksum"):
        extract(b"modified")
    q = snapshot["qubits"][0]
    assert q["readout_error"] == (0.00341796875 + 0.0146484375) / 2
    x, y, z = [float(line.split("(")[1].split(")")[0]) for line in _idle(q, 2584, 0)]
    assert (1 - 2 * x) * (1 - 2 * y) == pytest.approx(math.exp(-2.584 / q["t1_us"]))
    assert (1 - 2 * y) * (1 - 2 * z) == pytest.approx(math.exp(-2.584 / q["t2_us"]))
    with pytest.raises(ValueError, match="T2"):
        _idle(dict(q, t2_us=3 * q["t1_us"]), 2584, 0)


@pytest.mark.parametrize("distance", [3, 5])
def test_connected_layout_and_independent_control(distance: int) -> None:
    pytest.importorskip("stim")
    snapshot = json.loads(SNAPSHOT.read_text())
    paired = device_memory(snapshot, distance, burst=0.01)
    independent = device_memory(snapshot, distance, burst=0.01, independent=True)
    assert (
        independent.reference
        == paired.reference
        == device_memory(snapshot, distance).experiment
    )
    assert paired.experiment.count("CORRELATED_ERROR(0.01) X0 X2") == 3
    assert independent.experiment == paired.experiment.replace(
        "CORRELATED_ERROR(0.01) X0 X2", "X_ERROR(0.01) 0 2"
    )
    order = paired.physical_order
    for a, b in re.findall(r"^CZ (\d+) (\d+)$", paired.reference, re.M):
        assert abs(order[int(a)] - order[int(b)]) == 1
    assert paired.reference.count("DEPOLARIZE2") == 6 * (distance - 1)
    assert paired.reference.count("DEPOLARIZE1") == 12 * (distance - 1)
    assert paired.reference.count("M(") == 3 * (distance - 1) + distance
    ideal = "\n".join(
        re.sub(r"^M\([^)]+\)", "M", line)
        for line in paired.reference.splitlines()
        if "ERROR" not in line and "DEPOLARIZE" not in line
    )
    with compile_stim_sampler(ideal, seed=42) as sampler:
        sample = sampler.sample(shots=32)
        assert not sample.detectors.any() and not sample.observables.any()


def test_reject_missing_coupling_and_invalid_injection() -> None:
    snapshot = json.loads(SNAPSHOT.read_text())
    snapshot["cz"].pop(0)
    with pytest.raises(ValueError, match="CZ"):
        device_memory(snapshot, 3)
    with pytest.raises(ValueError, match="burst"):
        device_memory(snapshot, 3, burst=float("nan"))
    with pytest.raises(ValueError, match="independent"):
        device_memory(snapshot, 3, independent=True)


def test_paired_circuit_training_and_policy() -> None:
    pytest.importorskip("stim")
    snapshot = json.loads(SNAPSHOT.read_text())
    result = evaluate_device(
        snapshot,
        5,
        burst=0.01,
        seed=41,
        steps=3,
        validation_shots=4,
        shots=33,
        cells=18,
    )
    report = result.report
    assert not result.enabled
    assert report["physical_order"] == [0, 2, 4, 6, 8, 1, 3, 5, 7]
    assert report["training_seed"] == 42 and report["validation_seed"] == 43
    assert report["cutoff"] == 0.05 / 18
    assert report["injection"] == "correlated"
    text = device_memory(snapshot, 5, burst=0.01).experiment
    with compile_stim_sampler(text, seed=44) as sampler:
        test = sampler.sample(shots=33)
    assert (
        int((result.decode(test.detectors) != test.observables).sum())
        == report["selected_failures"]
    )
