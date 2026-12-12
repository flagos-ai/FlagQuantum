"""Preflight and package preparation for detached Quafu submissions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from flagquantum.compute.remote.package import CloudBackendProfile, DeploymentPackage
from flagquantum.compute.remote.qpu.execution import validate_quafu_output
from flagquantum.compute.remote.qpu.quafu import _service_options, _validate_quafu_shots
from flagquantum.core.ir.circuit import CircuitIR, ensure_circuit_ir
from flagquantum.core.measurement import OutputRequest
from flagquantum.errors import CapabilityError

from .deployment import create_deployment_package

if TYPE_CHECKING:
    from flagquantum.circuit import Circuit


def _prepare_quafu_package(
    ir: CircuitIR,
    *,
    target: str,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    shots: int | None,
    compiler: str | None,
    target_qubits: Sequence[int] | None,
    name: str | None,
) -> tuple[DeploymentPackage, tuple[int, ...], str | None]:
    """Validate a detached job and seal its package before provider submission."""

    output = validate_quafu_output(ir, outputs)
    if output.kind != "counts":
        raise CapabilityError(
            "Detached Quafu jobs support full-register counts; use fq.run for expectations"
        )
    _validate_quafu_shots(target, shots)
    assert isinstance(shots, int)
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("name must be a non-empty string")
    package_options: dict[str, Any] = {}
    if compiler is None:
        if ir.metadata.get("execution_target"):
            raise ValueError("service compilation requires an unbound logical circuit")
        options = _service_options(
            ir.n_wires, () if target_qubits is None else target_qubits
        )
        package_options = {
            "backend": CloudBackendProfile(
                provider="quafu",
                name=target.partition(":")[2].strip(),
                n_qubits=ir.n_wires,
            ),
            "optimize": False,
            "metadata": {
                "provider_options": options,
                "compilation_location": "service",
                "service_compiler": "qiskit",
            },
        }
        mapping = tuple(options["target_qubits"])
    else:
        from flagquantum._api import compile

        ir = compile(ir, compiler=compiler, target=target, target_qubits=target_qubits)
        mapping = tuple(
            ir.metadata.get("execution_target", {}).get("target_qubits", ())
        )
    package = create_deployment_package(
        ir,
        shots=shots,
        name=name.strip() if name else "flagquantum_job",
        **package_options,
    )
    return package, mapping, output.name


def prepare_quafu_collection(
    program: Sequence[Circuit | CircuitIR],
    *,
    target: str,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    shots: int | None,
    name: str | None,
) -> tuple[list[DeploymentPackage], str | None]:
    """Seal every member of a nonempty logical collection before submission."""
    circuits = tuple(ensure_circuit_ir(item) for item in program)
    if len({item.n_wires for item in circuits}) != 1:
        raise CapabilityError("Quafu collections currently require same-width circuits")
    if not target.partition(":")[2].strip():
        raise ValueError("target must name a Quafu backend")
    prepared = [
        _prepare_quafu_package(
            item,
            target=target,
            outputs=outputs,
            shots=shots,
            compiler=None,
            target_qubits=None,
            name=name,
        )
        for item in circuits
    ]
    return [item[0] for item in prepared], prepared[0][2]
