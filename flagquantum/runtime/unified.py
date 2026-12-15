"""Offline VQE deployment and surface-memory evaluation from one run request."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from typing import Any

import torch.distributed as dist

from flagquantum.compute.local import get_platform_runtime
from flagquantum.compute.remote.package import CloudBackendProfile
from flagquantum.errors import ValidationError
from flagquantum.qec.codes import RotatedSurfaceCode
from flagquantum.qec.execution.circuit_pauli import (
    CircuitPauli,
    CorrelatedDecoder,
    compile_pauli_memory,
    run_circuit_pauli,
)
from flagquantum.qec.execution.logical_vqe import logical_replay
from flagquantum.qec.execution.twin_noise import memory_noise
from flagquantum.twin.model import QPUDigitalTwin

from ._memory_policy import MemoryPlan, run_memory
from ._sparse_memory import SparsePlan, prepare_sparse, run_sparse
from ._workflow_training import _agree, _local_stage
from .distributed.backend_policy import _local_replay_after_training
from .distributed.context import (
    TorchDistributedContext,
    destroy_torch_distributed,
    init_torch_distributed,
)
from .workflow import Workflow, WorkflowResult, _check_target

__all__ = (
    "CircuitPauli",
    "MemoryPlan",
    "SparsePlan",
    "UnifiedRuntime",
    "UnifiedResult",
    "Workflow",
    "WorkflowResult",
    "CorrelatedDecoder",
    "compile_pauli_memory",
    "run_circuit_pauli",
    "run_sparse",
    "prepare_sparse",
)


@dataclass(frozen=True)
class UnifiedResult:
    deployment: WorkflowResult
    report: dict[str, Any]


def _check_twins(route: QPUDigitalTwin, memory: QPUDigitalTwin) -> None:
    for twin in (route, memory):
        if twin.noise_model.identity != twin.snapshot.noise_model_identity:
            raise ValidationError("frozen Twin was modified")
    a, b = route.snapshot, memory.snapshot
    if (a.provider, a.backend_name, a.captured_at) != (
        b.provider,
        b.backend_name,
        b.captured_at,
    ):
        raise ValidationError("use two views of the same backend and calibration time")
    first = route.noise_model.device_profile
    second = memory.noise_model.device_profile
    assert first is not None and second is not None
    if (
        a.physical_qubits != b.physical_qubits[: len(a.physical_qubits)]
        or first.time_unit != second.time_unit
        or any(
            first.calibration_for(i) != second.calibration_for(i)
            for i in range(len(a.physical_qubits))
        )
    ):
        raise ValidationError(
            "Twin views require matching leading physical wires and calibrations"
        )


@dataclass(frozen=True)
class UnifiedRuntime:
    """Own a torchrun group through training and memory sampling, then replay locally.

    Pass a CPU workflow template. The surface-memory study shares calibration
    with deployment and runs independently of the VQE observable. Only rank
    zero returns a deployment. No remote provider job is sent.
    """

    device: str = "auto"

    @contextmanager
    def _group(self) -> Iterator[TorchDistributedContext]:
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValidationError("device must be auto, cpu or cuda")
        if self.device == "cuda" and not get_platform_runtime("cuda").is_available():
            raise ValidationError("CUDA requested but unavailable")
        if dist.is_initialized():
            raise ValidationError(
                "unified replay requires ownership of the training process group"
            )
        ctx = init_torch_distributed(
            device=None if self.device == "auto" else self.device, timeout_seconds=180
        )
        try:
            yield ctx
        finally:
            if ctx.initialized_by_flagquantum:
                destroy_torch_distributed()

    @contextmanager
    def session(self) -> Iterator[UnifiedRuntime]:
        """Reuse one owned group for sequential runs in matching order on all ranks."""
        if isinstance(self, _ResidentRuntime):
            raise ValidationError("Cannot nest runtime sessions")
        with self._group() as ctx:
            active = _ResidentRuntime(self.device, ctx)
            try:
                yield active
            finally:
                active.close()

    def run(
        self,
        workflow: Workflow,
        *,
        initial: Mapping[str, float],
        backend: CloudBackendProfile,
        twin: QPUDigitalTwin,
        memory_twin: QPUDigitalTwin,
        memory: MemoryPlan,
        sparse: SparsePlan | None = None,
        logical: bool = False,
        circuit_pauli: CircuitPauli | None = None,
        steps: int = 100,
        lr: float = 0.05,
    ) -> UnifiedResult | None:
        start = time.perf_counter()
        fit = None
        resident = isinstance(self, _ResidentRuntime)
        with self._group() as ctx:
            if ctx.world_size > 1:
                _agree(
                    (
                        backend.provider,
                        backend.name,
                        backend.n_qubits,
                        backend.basis_gates,
                        workflow.circuit.n_qubits,
                        (
                            None
                            if backend.coupling_map is None
                            else (
                                backend.coupling_map.n_qubits,
                                backend.coupling_map.edges,
                            )
                        ),
                        twin.snapshot.identity,
                        memory_twin.snapshot.identity,
                        twin.noise_model.identity,
                        memory_twin.noise_model.identity,
                        asdict(memory),
                        None if sparse is None else asdict(sparse),
                        logical,
                        None if circuit_pauli is None else asdict(circuit_pauli),
                    ),
                    ctx,
                )
            if (
                backend.coupling_map is None
                or backend.coupling_map.n_qubits != workflow.circuit.n_qubits
            ):
                raise ValidationError(
                    "Twin routing requires a circuit-width coupling map"
                )
            _check_target(backend, twin, workflow.circuit.n_qubits)
            _check_twins(twin, memory_twin)
            if circuit_pauli is not None and memory.shots > 65536:
                raise ValidationError(
                    "circuit Pauli study supports up to 65536 shots per basis"
                )
            memory.validate(ctx.world_size)
            if sparse is not None:
                sparse.validate()
            training_start = time.perf_counter()
            if ctx.world_size > 1:
                fit = workflow.train_sharded(ctx, initial=initial, steps=steps, lr=lr)
            sharded_seconds = (
                time.perf_counter() - training_start if fit is not None else 0.0
            )
            memory_start = time.perf_counter()
            qec = run_memory(memory, memory_twin, ctx)
            qec["elapsed_seconds"] = time.perf_counter() - memory_start
            sparse_result = run_sparse(sparse, ctx) if sparse is not None else None
        with (
            _local_stage(ctx, "resident replay") if resident else nullcontext(),
            (
                _local_replay_after_training(resident=True)
                if resident and ctx.rank == 0 and fit is not None
                else nullcontext()
            ),
        ):
            if ctx.rank != 0:
                return None
            local_start = time.perf_counter()
            result = workflow.run(
                initial=initial if fit is None else None,
                fit=fit,
                steps=steps,
                lr=lr,
                backend=backend,
                twin=twin,
                twin_routing=True,
                training_device=ctx.device if fit is None else None,
            )
            workflow_seconds = sharded_seconds + time.perf_counter() - local_start
            winner = result.selected_route
            assert (
                winner is not None
                and result.training is not None
                and result.prediction is not None
            )
            report: dict[str, Any] = {
                "schema": "flagquantum.unified.offline.v1",
                "target": f"{backend.provider}:{backend.name}",
                "captured_at": twin.snapshot.captured_at,
                "placement": {
                    "requested": self.device,
                    "training_and_decoder": str(ctx.device),
                    "world_size": ctx.world_size,
                    "collective": ctx.backend if ctx.world_size > 1 else None,
                    "verification": "cpu",
                    "sampling": "cpu",
                },
                "training": {
                    "steps": steps,
                    "lr": lr,
                    "sharded": fit is not None,
                    "initial": dict(initial),
                    "parameters": dict(
                        zip(
                            result.package.metadata["parameter_names"],
                            result.package.metadata["optimized_parameters"],
                            strict=True,
                        )
                    ),
                    "energy": float(result.training.energy),
                    "first_loss": result.training.history[0],
                },
                "deployment": {
                    "route": winner.strategy,
                    "artifact_sha256": winner.artifact_sha256,
                    "qasm_sha256": hashlib.sha256(
                        result.package.qasm.encode()
                    ).hexdigest(),
                    "gates": winner.gate_count,
                    "snapshot": twin.snapshot.identity,
                    "predicted_total_variation": result.prediction.total_variation_from_ideal,
                    "candidates": [asdict(r) for r in result.route_scores],
                },
                "verification": {
                    "energy": result.energy,
                    "fidelity": result.fidelity,
                    "energies": {
                        k: float(v.expectation().reshape(()))
                        for k, v in result.verification.items()
                    },
                },
                "workflow_seconds": workflow_seconds,
                "surface_memory": qec,
                "elapsed_seconds": time.perf_counter() - start,
            }
            if sparse_result is not None:
                report["sparse_memory"] = sparse_result
            if logical:
                replay_start = time.perf_counter()
                patch = RotatedSurfaceCode(memory.distance)
                noise = memory_noise(
                    memory_twin.noise_model, patch, round_seconds=memory.round_seconds
                )
                bound = workflow.circuit.bind_parameters(
                    report["training"]["parameters"]
                )
                study = logical_replay(
                    bound.to_ir(),
                    workflow.observable,
                    energy=result.energy,
                    distance=memory.distance,
                    data_rates=noise.data_flip_per_qubit,
                    check_rates=noise.measurement_flip_per_check[
                        : patch.num_ancilla_qubits // 2
                    ],
                    shots=memory.shots,
                    seed=memory.seed + 2 * ctx.world_size,
                )
                study["elapsed_seconds"] = time.perf_counter() - replay_start
                report["logical_vqe"] = study
                report["elapsed_seconds"] = time.perf_counter() - start
            if circuit_pauli is not None:
                probe_start = time.perf_counter()
                probe = run_circuit_pauli(
                    distance=memory.distance,
                    rounds=memory.rounds,
                    shots=memory.shots,
                    seed=memory.seed + 2 * ctx.world_size + 1,
                    noise=circuit_pauli,
                    device=str(ctx.device),
                )
                probe["elapsed_seconds"] = time.perf_counter() - probe_start
                report["circuit_pauli"] = probe
                report["elapsed_seconds"] = time.perf_counter() - start
            json.dumps(report, allow_nan=False)
            return UnifiedResult(result, report)


class _ResidentRuntime(UnifiedRuntime):
    """A session borrows the group's lifetime from the enclosing context."""

    def __init__(self, device: str, ctx: TorchDistributedContext) -> None:
        super().__init__(device)
        self._ctx: TorchDistributedContext | None = ctx

    def close(self) -> None:
        self._ctx = None

    @contextmanager
    def _group(self) -> Iterator[TorchDistributedContext]:
        if self._ctx is None:
            raise ValidationError("Runtime session is closed")
        yield self._ctx
