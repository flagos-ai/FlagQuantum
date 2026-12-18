from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

#: The exported program's instruction order. A deployment binds the trained
#: angles into the circuit it exports, so the QASM a provider would receive is
#: part of what this capability delivers rather than a rendering detail.
_QASM_LINES = (
    "OPENQASM 2.0;",
    'include "qelib1.inc";',
    "qreg q[2];",
    "creg c[2];",
    "cx q[0], q[1];",
    "measure q[0] -> c[0];",
    "measure q[1] -> c[1];",
)


def _run() -> str:
    root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.training.train_parameterized_circuit_then_deploy",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def _value(stdout: str, label: str) -> float:
    line = next(line for line in stdout.splitlines() if line.startswith(label))
    return float(line.split(":", 1)[1].strip())


def _reported_angles(stdout: str) -> tuple[list[float], list[float]]:
    line = next(
        line for line in stdout.splitlines() if line.startswith("optimized_parameters:")
    )
    parameters = [float(value) for value in ast.literal_eval(line.split(":", 1)[1])]
    exported = [
        float(value) for value in re.findall(r"r[xyz]\(([^()]+)\) q\[\d\];", stdout)
    ]
    return parameters, exported


def test_train_then_deploy_user_example_runs_end_to_end() -> None:
    stdout = _run()

    assert "optimized_parameters:" in stdout
    assert "deployment_counts:" in stdout
    assert "THEORETICAL EXACT DIAGONALIZATION:" in stdout
    assert "Ground state energy: -1.2" in stdout


def test_the_trained_circuit_reaches_the_exact_ground_state() -> None:
    """The example is scored against a diagonalization, not against itself.

    A two-qubit Hamiltonian can be diagonalized exactly, so the run reports
    the full spectrum beside the energy it trained to. That is what makes the
    training result evidence rather than a loss curve: the target is computed
    independently of the optimizer that approached it.
    """

    stdout = _run()

    assert "Full spectrum: [-1.2, -0.8, 0.8, 1.2]" in stdout

    training = _value(stdout, "training_energy")
    assert training == pytest.approx(-1.2, abs=1e-4), training

    gap_line = next(
        line for line in stdout.splitlines() if "Gap to ground state" in line
    )
    gap = abs(float(gap_line.split(":")[1].strip()))
    assert gap < 1e-6, gap_line


def test_the_deployed_package_agrees_with_the_trained_circuit() -> None:
    """A deployment that changed the answer would be the failure to catch.

    The package binds the trained parameters and is executed through the
    deployment path, so its sampled estimate has to land on the energy the
    training reached. The counts come from a finite number of shots, so the
    estimate is compared to a tolerance while the agreement is the claim.
    """

    stdout = _run()

    training = _value(stdout, "training_energy")
    assert _value(stdout, "compiled_state_fidelity") == pytest.approx(1, abs=1e-6)
    for method in ("statevector", "mps", "tensor_network", "density_matrix"):
        energy = _value(stdout, f"compiled_{method}_energy")
        assert energy == pytest.approx(training, abs=1e-6)
    deployed = _value(stdout, "deployment_energy_estimate")
    assert deployed == pytest.approx(training, abs=1e-4), (training, deployed)

    # The sampled distribution is concentrated on one basis state here, and
    # the shot total is what the estimate was formed from.
    counts_line = next(
        line for line in stdout.splitlines() if line.startswith("deployment_counts:")
    )
    shots = sum(int(value) for value in re.findall(r":\s*(\d+)", counts_line))
    assert shots == 1024, counts_line


def test_the_exported_program_carries_the_trained_angles() -> None:
    """An exported program with untrained angles would deploy a different model."""

    stdout = _run()

    for line in _QASM_LINES:
        assert line in stdout, line

    # Each rotation in the export must carry one of the optimized parameters,
    # so the angles are read from both places and compared rather than pinned.
    parameters, exported = _reported_angles(stdout)
    assert len(exported) == len(parameters), (exported, parameters)
    assert exported == pytest.approx(parameters, abs=1e-6)


@pytest.mark.parametrize("small_angle", [7.816013749106787e-6, -2.5e-8])
def test_the_angle_readback_retains_small_exported_parameters(
    small_angle: float,
) -> None:
    from examples.training.train_parameterized_circuit_then_deploy import (
        PARAMETERS,
        circuit_template,
    )
    from flagquantum.compiler import CouplingMap
    from flagquantum.compute.remote.package import CloudBackendProfile
    from flagquantum.runtime.planner.deployment import create_deployment_package

    parameters = [3.1416854858398438, -3.141693115234375, small_angle]
    circuit = circuit_template().bind_parameters(
        dict(zip(PARAMETERS, parameters, strict=True))
    )
    backend = CloudBackendProfile(
        provider="local",
        name="small-angle-readback",
        n_qubits=2,
        coupling_map=CouplingMap.line(2),
        is_simulator=True,
    )
    package = create_deployment_package(circuit, backend=backend, shots=1024)
    stdout = f"optimized_parameters: {parameters}\n{package.qasm}"

    reported, exported = _reported_angles(stdout)

    assert reported == parameters
    assert exported == parameters


def test_preflight_rejects_wrong_phase_even_with_identical_energy() -> None:
    import torch

    import flagquantum as fq
    from flagquantum.compute.remote.package import CloudBackendProfile
    from flagquantum.runtime import create_deployment_package
    from flagquantum.runtime.workflow import verify_compiled_vqe

    # Bell states with opposite relative phases have equal ZZ energy and counts.
    bound = fq.Circuit(2).h(0).cx(0, 1)
    opposite = fq.Circuit(2).h(0).cx(0, 1).z(0)
    observable = fq.Z(0) @ fq.Z(1)
    backend = CloudBackendProfile.simulator(2, provider="local")
    package = create_deployment_package(opposite, backend=backend, shots=1024)
    with pytest.raises(ValueError, match="Compiled state differs"):
        verify_compiled_vqe(bound, package, observable, torch.tensor(1.0))

    valid = create_deployment_package(bound, backend=backend, shots=1024)
    with pytest.raises(ValueError, match="final VQE energy"):
        verify_compiled_vqe(bound, valid, observable, torch.tensor(-1.0))


def test_ansatz_preserves_the_parameter_binding_contract() -> None:
    import torch

    from examples.training import train_parameterized_circuit_then_deploy as example

    values = torch.tensor([0.2, -0.1, 0.3], requires_grad=True)
    bound = example.ansatz(values)
    assert bound.n_qubits == 2
    with pytest.raises(ValueError):
        example.ansatz(values[:2])
