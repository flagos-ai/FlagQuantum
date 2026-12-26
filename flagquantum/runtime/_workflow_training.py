"""Transfer named parameters from a distributed training group to local replay."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist

from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian
from flagquantum.circuit import Circuit
from flagquantum.core.operators.observable import Observable
from flagquantum.errors import ValidationError

from .distributed.context import TorchDistributedContext
from .distributed.scope_state import _group_global_rank
from .executors.statevector.training import (
    ShardedTrainingResult,
    train_distributed_statevector,
)


def _z_qubit(observable: Observable) -> int:
    terms = Hamiltonian.from_observable(observable).terms
    if (
        len(terms) != 1
        or len(terms[0].ops) != 1
        or terms[0].ops[0][1] != "z"
        or terms[0].coefficient != 1
    ):
        raise ValidationError(
            "Sharded training requires a single unit-weight Z observable"
        )
    return terms[0].ops[0][0]


@dataclass(frozen=True)
class ShardedFit:
    """CPU scalar handoff plus the rank's actual training and communication record."""

    template_hash: str
    observable_qubit: int
    names: tuple[str, ...]
    values: tuple[float, ...]
    energy: float
    backend: str
    device: str
    report: ShardedTrainingResult

    def bind(self, template: Circuit, observable: Observable) -> Circuit:
        """Bind without allocating a statevector, including circuits beyond replay limits."""
        if (
            template.to_ir().content_hash != self.template_hash
            or template.parameter_names != self.names
        ):
            raise ValidationError("Sharded fit belongs to a different circuit template")
        if _z_qubit(observable) != self.observable_qubit:
            raise ValidationError("Sharded fit belongs to a different observable")
        return template.bind_parameters(dict(zip(self.names, self.values, strict=True)))


def _agree(payload: object, context: TorchDistributedContext) -> None:
    """Compare fixed-size digests on the training device before divergent work."""
    encoded = json.dumps(payload, sort_keys=True).encode()
    digest = torch.tensor(list(hashlib.sha256(encoded).digest()), dtype=torch.int32).to(
        context.device
    )
    reference = digest.clone()
    group = context.process_group
    dist.broadcast(
        reference,
        src=_group_global_rank(group, 0),
        group=group,
    )
    mismatch = (reference != digest).any().to(torch.int32).reshape(1)
    dist.all_reduce(mismatch, op=dist.ReduceOp.MAX, group=group)
    if mismatch.item():
        raise ValidationError(
            "Sharded workflow inputs or updated parameters differ across ranks"
        )


@contextmanager
def _local_stage(
    ctx: TorchDistributedContext, stage: str
) -> Iterator[dict[str, object]]:
    """Agree on local work before peers enter the next collective.

    The body must contain no collectives. Use a distinct failure marker so a
    rank with a local exception participates in exactly the same agreement.
    """
    facts: dict[str, object] = {}
    try:
        yield facts
    except Exception:
        if ctx.world_size > 1:
            try:
                _agree((stage, None), ctx)
            except ValidationError:
                # Keep the original exception and traceback on the failing rank.
                pass
        raise
    if ctx.world_size > 1:
        try:
            _agree((stage, facts), ctx)
        except ValidationError as exc:
            raise ValidationError(f"{stage} failed or differed across ranks") from exc


def train_shards(
    template: Circuit,
    observable: Observable,
    context: TorchDistributedContext,
    initial: Mapping[str, float],
    steps: int,
    lr: float,
) -> ShardedFit:
    """Run the existing owner-sharded Adam trainer on the caller's default group."""
    if not dist.is_initialized() or not context.initialized or context.world_size < 2:
        raise ValidationError(
            "Sharded training requires a live multi-rank process group"
        )
    group = context.process_group
    active_rank = dist.get_rank() if group is None else dist.get_rank(group)
    active_world_size = (
        dist.get_world_size() if group is None else dist.get_world_size(group)
    )
    active_backend = dist.get_backend() if group is None else dist.get_backend(group)
    if (context.rank, context.world_size, context.backend) != (
        active_rank,
        active_world_size,
        str(active_backend).strip().lower().split(":", 1)[-1],
    ):
        raise ValidationError("Training context does not match the active group")
    device = context.device
    if {"cpu": "gloo", "cuda": "nccl", "flagos": "flagos"}.get(
        device.type
    ) != context.backend:
        raise ValidationError(
            "Training device does not match the communication backend"
        )
    if device.type != "cpu" and device.index != context.local_rank:
        raise ValidationError("Training device must match LOCAL_RANK")

    ir = template.to_ir()
    names = template.parameter_names
    # Coordinate local validation failures as well as mismatched valid inputs.
    # No rank may begin the training collectives while a peer rejects its job.
    try:
        qubit = _z_qubit(observable)
        fingerprint = ir.content_hash
        request = (
            fingerprint,
            qubit,
            dict(initial),
            steps,
            lr,
            template.circuit_param["inputs"] is not None,
        )
        json.dumps(request, sort_keys=True)
    except (TypeError, ValueError, RuntimeError):
        _agree(None, context)
        raise
    _agree(request, context)
    if not 0 <= qubit < template.n_qubits:
        raise ValidationError("Observable qubit is outside the circuit")
    if template.bsz != 1 or template.circuit_param["inputs"] is not None:
        raise ValidationError("Sharded training requires one zero-initialized circuit")
    if not names or set(initial) != set(names):
        raise ValidationError(f"Supply initial values for exactly {names}")
    if type(steps) is not int or steps <= 0 or not math.isfinite(lr) or lr <= 0:
        raise ValidationError(
            "Training requires positive steps and a finite positive lr"
        )
    dtype = torch.float64 if template.dtype == torch.complex128 else torch.float32
    values = torch.tensor([initial[n] for n in names], dtype=dtype, device="cpu")
    if values.ndim != 1 or not torch.isfinite(values).all():
        raise ValidationError("Initial parameters must be finite scalars")
    params = {
        n: v.to(device, copy=True).requires_grad_()
        for n, v in zip(names, values, strict=True)
    }
    circuit = Circuit.from_ir(ir, device=device).bind_parameters(params)
    leaves = {
        id(v)
        for op in circuit.to_ir().instructions
        for v in op.params.values()
        if isinstance(v, torch.Tensor) and v.requires_grad
    }
    if leaves != {id(v) for v in params.values()}:
        raise ValidationError("Sharded training requires directly bound scalar angles")
    report = train_distributed_statevector(
        circuit,
        steps=steps,
        observable_qubit=qubit,
        optimizer="adam",
        lr=lr,
        process_group=group,
    )
    # The final recorded loss precedes the final Adam update. Evaluate the
    # updated parameters on the same shards before returning any values.
    energy = Hamiltonian.from_observable(observable).expectation(
        circuit, differentiation="adjoint"
    )
    if energy.device != device or report.world_size != context.world_size:
        raise ValidationError("Sharded training did not retain the requested placement")
    final = tuple(float(p.detach().cpu()) for p in params.values())
    _agree(final, context)
    value = float(energy.detach().cpu())
    if not all(math.isfinite(item) for item in (*final, value)):
        raise ValidationError("Non-finite sharded result")
    return ShardedFit(
        fingerprint,
        qubit,
        names,
        final,
        value,
        context.backend,
        str(device),
        report,
    )
