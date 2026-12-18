"""VQE training and bounded local deployment checks for static circuits."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import MappingProxyType

import torch

from flagquantum._api import run
from flagquantum.algorithms.optimization.vqe import VQEResult, run_vqe
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian
from flagquantum.circuit import Circuit
from flagquantum.compute.remote.package import (
    CloudBackendProfile,
    DeploymentPackage,
    validate_deployment_package,
)
from flagquantum.core.measurement import expectation
from flagquantum.core.operators.observable import Observable
from flagquantum.core.runtime_config import runtime_config
from flagquantum.errors import ValidationError
from flagquantum.twin._routing import calibrated_cz_program
from flagquantum.twin.model import QPUDigitalTwin
from flagquantum.twin.prediction import TwinPrediction

from ._workflow_training import ShardedFit, train_shards
from .distributed.backend_policy import _local_replay_after_training
from .distributed.context import TorchDistributedContext
from .options import ExecutionOptions
from .planner.deployment import create_deployment_package
from .results import ExecutionResult

_METHODS = ("statevector", "mps", "tensor_network", "density_matrix")
_ROUTES = ("restore_after_each_gate", "persistent_layout", "sabre")


@dataclass(frozen=True)
class RouteScore:
    """Offline Z-basis prediction for one specific deployment artifact."""

    strategy: str
    total_variation: float
    gate_count: int
    artifact_sha256: str


@dataclass(frozen=True)
class WorkflowResult:
    """One local run, including the exact package checked before submission."""

    training: VQEResult | None
    package: DeploymentPackage
    energy: float
    fidelity: float
    verification: Mapping[str, ExecutionResult]
    prediction: TwinPrediction | None
    route_scores: tuple[RouteScore, ...] = ()

    @property
    def selected_route(self) -> RouteScore | None:
        """Return the winning score only when Twin routing was requested."""
        return self.route_scores[0] if self.route_scores else None


def _rank_routes(candidates: list[WorkflowResult]) -> WorkflowResult:
    """Keep the verified winner and a stable ranking of all deployment digests."""

    def score(result: WorkflowResult) -> RouteScore:
        assert result.prediction is not None
        return RouteScore(
            result.package.metadata["routing_plan"]["strategy"],
            result.prediction.total_variation_from_ideal,
            len(result.package.ir.instructions),
            result.package.metadata["deployment_artifact_sha256"],
        )

    ranked = sorted(
        ((score(item), item) for item in candidates),
        key=lambda pair: (pair[0].total_variation, pair[0].gate_count),
    )
    return replace(ranked[0][1], route_scores=tuple(item[0] for item in ranked))


def _check_request(
    circuit: Circuit, methods: Sequence[str], twin: QPUDigitalTwin | None
) -> None:
    if (
        not methods
        or len(set(methods)) != len(methods)
        or any(m not in _METHODS for m in methods)
    ):
        raise ValidationError(f"Choose distinct replay methods from {_METHODS}")
    if circuit.bsz != 1 or str(circuit.device).split(":")[0] != "cpu":
        raise ValidationError("Workflow requires one CPU circuit")
    if circuit.circuit_param["inputs"] is not None:
        raise ValidationError("Deployment cannot preserve a custom initial state")
    # Full-state overlap and density replay allocate exponentially large tensors.
    limit = 10 if twin is not None or "density_matrix" in methods else 20
    if circuit.n_qubits > limit:
        raise ValidationError(
            f"Local workflow verification supports at most {limit} qubits"
        )


def _check_target(
    backend: CloudBackendProfile, twin: QPUDigitalTwin, width: int
) -> None:
    snapshot = twin.snapshot
    if (snapshot.provider, snapshot.backend_name) != (backend.provider, backend.name):
        raise ValidationError(
            "Twin provider and backend must match the deployment target"
        )
    if snapshot.physical_qubits != tuple(range(width)):
        raise ValidationError(
            "Local replay requires an identity physical qubit mapping"
        )


def _execute(circuit: Circuit, observable: Observable, method: str) -> ExecutionResult:
    options = ExecutionOptions(
        method=method,
        device="cpu",
        backend="torch",
        precision=str(circuit.dtype).removeprefix("torch."),
        allow_backend_fallback=False,
        allow_approximate=False,
    )
    result = run(circuit, options=options, outputs=expectation(observable))
    if result.runtime["mode"] != method or result.compatibility.get("fallback_used"):
        raise ValidationError(f"Requested {method} replay did not run")
    return result


@torch.no_grad()
def verify_compiled_vqe(
    bound: Circuit,
    package: DeploymentPackage,
    observable: Observable,
    training_energy: torch.Tensor | None = None,
    *,
    methods: Sequence[str] = _METHODS,
) -> tuple[float, float, Mapping[str, ExecutionResult]]:
    """Compare one prepared state up to global phase and check each energy.

    The reference is a single CPU statevector. Only the package gates are
    replayed, without terminal shot sampling. No remote job is submitted.
    """
    _check_request(bound, methods, None)
    validate_deployment_package(package)
    if package.n_qubits != bound.n_qubits:
        raise ValidationError("Deployment width differs from the bound circuit")
    if bound.is_parameterized():
        raise ValidationError("Bind all circuit parameters before verification")
    reference = _execute(bound, observable, "statevector")
    energy = float(reference.expectation().reshape(()))
    if training_energy is not None and not math.isclose(
        energy, float(training_energy), abs_tol=1e-6, rel_tol=0
    ):
        raise ValidationError("Bound circuit energy differs from the final VQE energy")

    compiled = Circuit.from_ir(package.ir, device="cpu")
    source = Circuit.from_ir(bound.to_ir(), device="cpu").state().reshape(-1)
    candidate = compiled.state().reshape(-1)
    # Normalize in double precision so complex64 roundoff cannot inflate fidelity.
    source = source.to(torch.complex128)
    candidate = candidate.to(torch.complex128)
    norm_product = torch.linalg.vector_norm(source) * torch.linalg.vector_norm(
        candidate
    )
    fidelity = float((torch.vdot(source, candidate).abs() / norm_product).square())
    if not math.isclose(fidelity, 1.0, abs_tol=1e-6, rel_tol=0):
        raise ValidationError("Compiled state differs from the bound circuit")

    replays = {}
    for method in methods:
        result = _execute(compiled, observable, method)
        value = float(result.expectation().reshape(()))
        if not math.isfinite(value) or not math.isclose(
            value, energy, abs_tol=1e-6, rel_tol=0
        ):
            raise ValidationError(
                f"Compiled {method} energy differs from the bound circuit"
            )
        replays[method] = result
    return energy, min(fidelity, 1.0), MappingProxyType(replays)


@dataclass(frozen=True)
class Workflow:
    """Train a named VQE template or verify an already bound circuit locally.

    Examples:
        >>> import flagquantum as fq
        >>> from flagquantum.runtime.workflow import Workflow
        >>> circuit = fq.Circuit(2).ry(0, fq.Parameter("theta")).cx(0, 1)
        >>> result = Workflow(circuit, fq.Z(0)).run(initial={"theta": 0.2}, steps=5)
        >>> abs(result.fidelity - 1) < 1e-6
        True
    """

    circuit: Circuit
    observable: Observable

    def train_sharded(
        self,
        context: TorchDistributedContext,
        *,
        initial: Mapping[str, float],
        steps: int = 100,
        lr: float = 0.05,
    ) -> ShardedFit:
        """Train on every rank. After group teardown pass fit to run on rank zero."""
        return train_shards(self.circuit, self.observable, context, initial, steps, lr)

    def run(
        self,
        *,
        initial: Mapping[str, float] | None = None,
        fit: ShardedFit | None = None,
        steps: int = 100,
        lr: float = 0.05,
        backend: CloudBackendProfile | None = None,
        methods: Sequence[str] = _METHODS,
        twin: QPUDigitalTwin | None = None,
        twin_routing: bool = False,
        optimize: bool = True,
        shots: int = 1024,
        name: str = "verified_vqe",
        training_device: torch.device | None = None,
    ) -> WorkflowResult:
        """Bind, compile and check a package. Training uses run_vqe's Adam optimizer.

        Pass fit from train_sharded on rank zero after closing the group to
        skip local optimization and verify the final distributed energy.
        training_device places local VQE only. Verification stays on CPU.
        A supplied twin predicts the compiled circuit offline after ideal
        verification. Its calibration must describe the same physical qubits.
        With twin_routing=True, compare three restored-layout CZ programs
        by predicted Z-basis total variation, then gate count and route order.
        All candidates must pass. No hardware job is submitted.
        """
        methods = tuple(methods)
        _check_request(self.circuit, methods, twin)
        width = self.circuit.n_qubits
        target = backend or CloudBackendProfile.simulator(width)
        if target.n_qubits < width:
            raise ValidationError("Deployment backend is too small for this circuit")
        if twin is not None:
            _check_target(target, twin, width)
        if type(twin_routing) is not bool:
            raise ValidationError("twin_routing must be a boolean")
        if twin_routing and (
            twin is None
            or target.coupling_map is None
            or target.coupling_map.n_qubits != width
        ):
            raise ValidationError(
                "Twin routing requires a twin and a circuit-width coupling map"
            )
        if type(shots) is not int or shots <= 0:
            raise ValidationError("shots must be a positive integer")
        names = self.circuit.parameter_names
        training = None
        bound = self.circuit
        metadata: dict[str, object] = {}
        if fit is not None:
            if initial is not None:
                raise ValidationError("Use either fit or initial parameters")
            if fit.report.rank != 0:
                raise ValidationError("Only rank zero may replay a sharded fit")
            bound = fit.bind(self.circuit, self.observable)
            training = VQEResult(
                parameters=torch.tensor(
                    fit.values,
                    dtype=(
                        torch.float64
                        if bound.dtype == torch.complex128
                        else torch.float32
                    ),
                ),
                energy=torch.tensor(fit.energy, dtype=torch.float64),
                history=fit.report.losses,
            )
            metadata["sharded_training"] = {
                "backend": fit.backend,
                "device": fit.device,
                "world_size": fit.report.world_size,
                "steps": fit.report.completed_steps,
                "template_hash": fit.template_hash,
            }
        elif names:
            if initial is None or set(initial) != set(names):
                raise ValidationError(f"Supply initial values for exactly {names}")
            if type(steps) is not int or steps <= 0 or not math.isfinite(lr) or lr <= 0:
                raise ValidationError(
                    "VQE requires positive steps and a finite positive lr"
                )
            values = torch.tensor([initial[key] for key in names], dtype=torch.float32)
            if not torch.isfinite(values).all():
                raise ValidationError("Initial parameters must be finite")

            template = self.circuit
            if training_device is not None and training_device.type != "cpu":
                template = Circuit.from_ir(
                    self.circuit.to_ir(),
                    device=training_device,
                    dtype=self.circuit.dtype,
                )
                values = values.to(training_device)

            def bind(parameters: torch.Tensor) -> Circuit:
                return template.bind_parameters(
                    dict(zip(names, parameters, strict=True))
                )

            training = run_vqe(
                bind,
                values,
                Hamiltonian.from_observable(self.observable),
                steps=steps,
                lr=lr,
            )
            if (
                training.parameters.device != values.device
                or training.energy.device != values.device
            ):
                raise ValidationError("Local VQE did not retain the training device")
            bound = self.circuit.bind_parameters(
                dict(zip(names, training.parameters.cpu(), strict=True))
            )
        elif initial is not None:
            raise ValidationError("A bound circuit takes no initial parameters")
        if training is not None:
            metadata.update(
                {
                    "parameter_names": list(names),
                    "optimized_parameters": training.parameters.tolist(),
                    "training_energy": float(training.energy),
                }
            )

        if twin_routing:
            assert twin is not None
            metadata["twin_snapshot_identity"] = twin.snapshot.identity
        routes = _ROUTES if twin_routing else (_ROUTES[0],)
        candidates: list[WorkflowResult] = []
        for strategy in routes:
            program = bound.to_ir()
            if twin_routing:
                assert twin is not None
                routed = Circuit.from_ir(
                    bound.to_ir(), device="cpu", dtype=torch.complex128
                ).compile(
                    coupling_map=target.coupling_map,
                    routing_strategy=strategy,
                    optimize=optimize,
                )
                program = calibrated_cz_program(
                    routed.to_ir(), twin, target.basis_gates
                )

            package = create_deployment_package(
                program,
                backend=target,
                optimize=optimize and not twin_routing,
                routing_strategy=strategy,
                name=name,
                shots=shots,
                metadata=metadata,
            )
            if twin_routing and (
                not package.metadata["routing_reused"]
                or package.metadata["routing_plan"]["strategy"] != strategy
            ):
                raise ValidationError(
                    "Deployment changed the requested routing strategy"
                )
            with _local_replay_after_training() if fit is not None else nullcontext():
                energy, fidelity, replays = verify_compiled_vqe(
                    bound,
                    package,
                    self.observable,
                    None if training is None else training.energy,
                    methods=methods,
                )
            prediction = None
            if twin_routing:
                assert twin is not None
                # Deep CZ expansions need double precision for both thermal
                # channel construction and density-matrix propagation.
                with runtime_config(complex_dtype="complex128"):
                    prediction = twin.predict(Circuit.from_ir(package.ir, device="cpu"))
            elif twin is not None:
                prediction = twin.predict(Circuit.from_ir(package.ir, device="cpu"))
            candidate = WorkflowResult(
                training, package, energy, fidelity, replays, prediction
            )
            if not twin_routing:
                return candidate
            candidates.append(candidate)

        return _rank_routes(candidates)
