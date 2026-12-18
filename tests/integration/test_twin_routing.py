"""Offline route selection under two synthetic device calibrations."""

from __future__ import annotations

import pytest

import flagquantum as fq
from flagquantum.compiler import CouplingMap
from flagquantum.compute.remote.package import (
    CloudBackendProfile,
    validate_deployment_package,
)
from flagquantum.core.runtime_config import get_runtime_config, runtime_config
from flagquantum.runtime.workflow import Workflow
from flagquantum.twin import QPUDigitalTwin

pytestmark = pytest.mark.integration


def _twin(left: float, right: float) -> QPUDigitalTwin:
    chip = {
        "calibration_time": "2026-08-14 10:30:00",
        "basis_gates": ["h", "x", "rx", "ry", "rz", "cz"],
        "qubits_info": {
            f"Q{i}": {"T1": 40.0, "T2": 60.0, "fidelity": 1.0, "length": 6.4e-8}
            for i in range(3)
        },
        "couplers_info": {
            f"C{i}": {"qubits_index": [i, i + 1], "fidelity": value, "length": 2.24e-7}
            for i, value in enumerate((left, right))
        },
    }
    return fq.twin.from_quafu_chip_info(chip, target="quafu:fixture", qubits=(0, 1, 2))


def _backend(*basis: str) -> CloudBackendProfile:
    return CloudBackendProfile(
        provider="quafu",
        name="fixture",
        n_qubits=3,
        coupling_map=CouplingMap.line(3),
        basis_gates=basis,
    )


def test_calibration_can_outweigh_gate_count_and_change_the_winner() -> None:
    source = fq.Circuit(3).h(0).cx(0, 2).h(2).cx(1, 2).h(2)
    workflow = Workflow(source, fq.Z(0))
    original = get_runtime_config()
    for left, right, expected in (
        (0.95, 0.99, "sabre"),
        (0.99, 0.95, "restore_after_each_gate"),
    ):
        twin = _twin(left, right)
        result = workflow.run(backend=_backend("h", "cz"), twin=twin, twin_routing=True)
        assert get_runtime_config() == original
        assert result.selected_route is not None
        assert result.selected_route.strategy == expected
        assert {item.strategy for item in result.route_scores} == {
            "restore_after_each_gate",
            "persistent_layout",
            "sabre",
        }
        assert (
            result.route_scores[0].total_variation
            < result.route_scores[1].total_variation
        )
        if expected == "sabre":
            assert result.route_scores[0].gate_count > result.route_scores[1].gate_count
        package = validate_deployment_package(result.package)
        assert package.metadata["routing_plan"]["strategy"] == expected
        assert package.metadata["twin_snapshot_identity"] == twin.snapshot.identity
        assert (
            package.metadata["deployment_artifact_sha256"]
            == result.selected_route.artifact_sha256
        )
        assert len(package.ir.instructions) == result.selected_route.gate_count
        assert {op.name for op in package.ir.instructions} == {"h", "cz"}
        assert result.fidelity == pytest.approx(1.0, abs=1e-6)
        assert len(result.verification) == 4
        with runtime_config(complex_dtype="complex128"):
            assert result.prediction == twin.predict(fq.Circuit.from_ir(package.ir))
        assert result.prediction is not None
        assert (
            result.prediction.total_variation_from_ideal
            == result.selected_route.total_variation
        )


def test_same_physical_program_breaks_ties_in_declared_order() -> None:
    circuit = fq.Circuit(3).ry(0, fq.Parameter("theta")).cx(0, 1)
    result = Workflow(circuit, fq.Z(0)).run(
        initial={"theta": 0.2},
        steps=3,
        backend=_backend(),
        twin=_twin(0.95, 0.99),
        twin_routing=True,
        methods=["statevector"],
    )
    assert result.training is not None and result.training.n_steps == 3
    assert len({item.total_variation for item in result.route_scores}) == 1
    assert result.selected_route is not None
    assert result.selected_route.strategy == "restore_after_each_gate"
    assert result.energy == pytest.approx(float(result.training.energy), abs=1e-6)


def test_opt_in_requires_a_calibrated_target_and_never_falls_back() -> None:
    workflow = Workflow(fq.Circuit(3).h(0).cx(0, 2), fq.Z(0))
    plain = workflow.run(backend=_backend(), methods=["statevector"])
    assert plain.selected_route is None and not plain.route_scores
    with pytest.raises(ValueError, match="coupling map"):
        workflow.run(backend=_backend(), twin_routing=True)
    twin = _twin(0.95, 0.99)
    with pytest.raises(ValueError, match="coupling map"):
        workflow.run(
            backend=CloudBackendProfile(provider="quafu", name="fixture", n_qubits=3),
            twin=twin,
            twin_routing=True,
        )
    with pytest.raises(ValueError, match="target CZ basis"):
        workflow.run(backend=_backend("h", "cx"), twin=twin, twin_routing=True)
