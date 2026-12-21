"""Triton-TLE statevector correctness on the locked Ascend stack."""

from __future__ import annotations

import os
from typing import Any

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

LAYERED_QUBIT_COUNTS = (4, 8, 12, 16)
LAYERS = 2
STATE_TOLERANCE = 2e-5
PROBABILITY_TOLERANCE = 2e-5
REPLAY_TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def runtime() -> tuple[Any, Any]:
    if (
        os.environ.get("FLAGQUANTUM_TEST_ASCEND") != "1"
        and os.environ.get("FLAGQUANTUM_TEST_ASCEND_910C") != "1"
    ):
        pytest.skip("requires the documented Ascend Torch-FL stack")
    pytest.importorskip("torch_fl")
    import torch

    import flagquantum as fq

    if not torch.flagos.is_available():
        pytest.fail("torch_fl did not expose an available Ascend device")
    return torch, fq


def _layered_angles(torch: Any, n_qubits: int) -> Any:
    generator = torch.Generator().manual_seed(20261219 + n_qubits * 97 + LAYERS)
    return (
        torch.rand(
            (LAYERS, n_qubits, 3),
            generator=generator,
            dtype=torch.float32,
        )
        * 1.4
        - 0.7
    )


def _layered_circuit(
    torch: Any,
    fq: Any,
    n_qubits: int,
    angles: Any,
    *,
    device: str,
    dtype: Any,
) -> Any:
    circuit = fq.Circuit(n_qubits, bsz=1, device=device, dtype=dtype)
    for layer in range(LAYERS):
        for qubit in range(n_qubits):
            circuit.rx(qubit, angles[layer, qubit, 0])
            circuit.ry(qubit, angles[layer, qubit, 1])
            circuit.rz(qubit, angles[layer, qubit, 2])
        circuit.x(layer % n_qubits)
        circuit.y((layer + 1) % n_qubits)
        for qubit in range(n_qubits - 1):
            circuit.cx(qubit, qubit + 1)
        circuit.swap(0, n_qubits - 1)
        circuit.rzz(0, n_qubits - 1, angles[layer, 0, 0] * 0.25)
    return circuit


def _bell_circuit(fq: Any, *, device: str, dtype: Any) -> Any:
    return fq.Circuit(2, bsz=1, device=device, dtype=dtype).h(0).cx(0, 1)


def _assert_candidate_contract(
    torch: Any,
    result: Any,
    *,
    n_qubits: int,
    device: Any,
) -> Any:
    state = result.statevector()
    assert state.device == device
    assert state.dtype == torch.complex64
    assert state.shape == (1, 1 << n_qubits)
    runtime = result.runtime
    assert runtime.get("backend") == "triton"
    assert runtime.get("device") == "flagos:0"
    assert runtime.get("simulation_engine") == "triton_tle_statevector"
    assert runtime.get("compiler_distribution") == "flagtree"
    assert runtime.get("compiler_target") == "ascend"
    assert not result.compatibility.get("fallback_used", False)
    return state


def _assert_case(runtime: tuple[Any, Any], n_qubits: int, *, bell: bool) -> None:
    torch, fq = runtime
    device = torch.device("flagos:0")
    if bell:
        reference_circuit = _bell_circuit(fq, device="cpu", dtype=torch.complex128)
        candidate_circuit = _bell_circuit(fq, device="flagos:0", dtype=torch.complex64)
    else:
        angles_cpu = _layered_angles(torch, n_qubits)
        reference_angles = angles_cpu.to(dtype=torch.float64)
        device_angles = angles_cpu.to(device=device, dtype=torch.float32)
        reference_circuit = _layered_circuit(
            torch,
            fq,
            n_qubits,
            reference_angles,
            device="cpu",
            dtype=torch.complex128,
        )
        candidate_circuit = _layered_circuit(
            torch,
            fq,
            n_qubits,
            device_angles,
            device="flagos:0",
            dtype=torch.complex64,
        )

    reference_result = fq.run(
        reference_circuit,
        options=fq.ExecutionOptions(
            backend="torch",
            device="cpu",
            method="statevector",
            batch_size=1,
            precision="complex128",
            allow_backend_fallback=False,
        ),
    )
    reference = reference_result.statevector().detach().cpu()
    options = fq.ExecutionOptions(
        backend="triton",
        device="flagos:0",
        method="statevector",
        batch_size=1,
        precision="complex64",
        allow_backend_fallback=False,
    )
    result = fq.run(candidate_circuit, options=options)
    torch.flagos.synchronize(device)
    state = _assert_candidate_contract(torch, result, n_qubits=n_qubits, device=device)
    actual = state.detach().cpu().to(torch.complex128)

    repeated_result = fq.run(candidate_circuit, options=options)
    torch.flagos.synchronize(device)
    repeated_state = _assert_candidate_contract(
        torch, repeated_result, n_qubits=n_qubits, device=device
    )
    repeated = repeated_state.detach().cpu().to(torch.complex128)

    finite = bool(
        torch.isfinite(actual.real).all().item()
        and torch.isfinite(actual.imag).all().item()
    )
    assert finite, "Ascend statevector contains a non-finite amplitude"
    state_error = float((actual - reference).abs().max().item())
    actual_probabilities = actual.real.square() + actual.imag.square()
    reference_probabilities = reference.real.square() + reference.imag.square()
    probability_error = float(
        (actual_probabilities - reference_probabilities).abs().max().item()
    )
    replay_error = float((actual - repeated).abs().max().item())
    assert state_error < STATE_TOLERANCE
    assert probability_error < PROBABILITY_TOLERANCE
    assert replay_error < REPLAY_TOLERANCE
    print(
        "ascend_tle_statevector "
        f"n_qubits={n_qubits} "
        f"layers={0 if bell else LAYERS} "
        f"max_abs_error={state_error:.3e} "
        f"probability_max_abs_error={probability_error:.3e} "
        f"replay_max_abs_diff={replay_error:.3e}",
        flush=True,
    )


def test_triton_tle_bell_statevector_matches_cpu_reference(
    runtime: tuple[Any, Any],
) -> None:
    _assert_case(runtime, 2, bell=True)


@pytest.mark.parametrize("n_qubits", LAYERED_QUBIT_COUNTS)
def test_triton_tle_layered_statevector_matches_cpu_reference(
    runtime: tuple[Any, Any], n_qubits: int
) -> None:
    _assert_case(runtime, n_qubits, bell=False)
