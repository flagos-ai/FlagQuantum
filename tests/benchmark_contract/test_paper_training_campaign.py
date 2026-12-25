"""Contract checks for the paper's end-to-end variational training campaign."""

from __future__ import annotations

from typing import Any

import pytest

np = pytest.importorskip("numpy")

from benchmarks import paper_training_campaign as campaign  # noqa: E402

pytestmark = [pytest.mark.benchmark_contract]


def test_default_campaign_is_pytorch_first() -> None:
    assert campaign.DEFAULT_ENGINES == ("flagquantum_torch", "cudaq")


def test_reference_gradient_matches_central_difference() -> None:
    parameters = campaign.initial_parameters(3, 1, 29).astype(np.float64)
    _, gradient = campaign.reference_value_and_grad(3, 1, parameters)
    step = 1e-6
    finite_difference = np.zeros_like(gradient)
    for layer in range(1):
        for wire in range(3):
            for index in range(3):
                plus = parameters.copy()
                minus = parameters.copy()
                plus[layer, wire, index] += step
                minus[layer, wire, index] -= step
                finite_difference[layer, wire, index] = (
                    campaign.reference_value(3, 1, plus)
                    - campaign.reference_value(3, 1, minus)
                ) / (2.0 * step)
    np.testing.assert_allclose(gradient, finite_difference, atol=2e-8, rtol=0.0)


def _worker_payload(
    *,
    initial_value: float,
    initial_gradient: list[float],
    losses: list[float],
    step_seconds: list[float],
    initialization: float,
) -> dict[str, Any]:
    cumulative = np.cumsum(step_seconds).tolist()
    return {
        "initial_value": initial_value,
        "initial_gradient": initial_gradient,
        "losses": losses,
        "step_wall_seconds": step_seconds,
        "cumulative_wall_seconds": cumulative,
        "total_wall_seconds": float(cumulative[-1]),
        "initialization_seconds_outside_steps": initialization,
    }


def test_correctness_gate_and_warm_cold_timing_boundaries() -> None:
    steps = [0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2, 0.2]
    losses = [2.0, 1.5, 1.2, 1.1, 1.0, 0.95, 0.9, 0.85, 0.8, 0.75]
    payload = _worker_payload(
        initial_value=2.0,
        initial_gradient=[0.5, -0.25],
        losses=losses,
        step_seconds=steps,
        initialization=3.0,
    )
    metrics = campaign._evaluate_case(
        result=payload,
        reference_value=2.0004,
        reference_gradient=np.asarray([0.5002, -0.25]),
        ground_energy=0.25,
        target_gap_fraction=0.5,
        loss_atol=5e-4,
        gradient_atol=1e-3,
    )
    assert metrics["correctness"]["passed"] is True
    assert metrics["steps_to_target"] == 4
    assert metrics["seconds_to_target"] == pytest.approx(0.4)
    assert metrics["initialization_seconds_outside_steps"] == pytest.approx(3.0)
    assert metrics["cold_start_seconds_to_target"] == pytest.approx(3.4)
    assert metrics["median_steady_step_seconds"] == pytest.approx(0.2)

    failed = campaign._evaluate_case(
        result=payload,
        reference_value=2.0,
        reference_gradient=np.asarray([0.5, 0.25]),
        ground_energy=0.25,
        target_gap_fraction=0.5,
        loss_atol=5e-4,
        gradient_atol=1e-3,
    )
    assert failed["correctness"]["passed"] is False


def test_failure_ledgers_retain_runs_and_correctness_verdicts() -> None:
    entries = [
        {
            "case": "ok",
            "status": "completed",
            "metrics": {"correctness": {"passed": True}},
        },
        {
            "case": "wrong",
            "status": "completed",
            "metrics": {"correctness": {"passed": False}},
        },
        {"case": "timeout", "status": "timeout"},
    ]
    assert campaign._failure_ledgers(entries) == {
        "failures_retained": ["timeout"],
        "correctness_failures": ["wrong"],
    }


def test_protocol_records_engine_specific_precision() -> None:
    workload = campaign.workload_spec(
        wires=(8, 12),
        layers=2,
        steps=80,
        learning_rate=0.05,
        seeds=(11, 29, 47),
        target_gap_fraction=0.1,
        precision_profile="fp32",
    )
    precision = workload["precision"]
    assert precision["flagquantum_parameters"] == "float32"
    assert precision["flagquantum_simulator"] == "complex64"
    assert precision["jax_native_parameters"] == "float32"
    assert precision["jax_native_simulator"] == "complex64"
    assert precision["cudaq_parameters"] == "float64_python_abi"
    assert precision["cudaq_target"] == "nvidia"
    assert precision["cudaq_target_option"] == "fp32"
    assert precision["cudaq_simulator"] == "complex64"


def test_protocol_records_matched_double_precision() -> None:
    workload = campaign.workload_spec(
        wires=(8, 12),
        layers=2,
        steps=80,
        learning_rate=0.05,
        seeds=(11, 29, 47),
        target_gap_fraction=0.1,
        precision_profile="fp64",
    )
    precision = workload["precision"]
    assert precision == {
        "precision_profile": "fp64",
        "real_dtype": "float64",
        "complex_dtype": "complex128",
        "flagquantum_parameters": "float64",
        "flagquantum_simulator": "complex128",
        "jax_native_parameters": "float64",
        "jax_native_simulator": "complex128",
        "cudaq_parameters": "float64_python_abi",
        "cudaq_target": "nvidia",
        "cudaq_target_option": "fp64",
        "cudaq_simulator": "complex128",
    }
