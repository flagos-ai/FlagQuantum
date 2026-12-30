"""One immutable preparation per worker and device family. Never cache a live distributed sweep."""

from __future__ import annotations

import json
import os
import weakref
from dataclasses import dataclass
from threading import local
from typing import TYPE_CHECKING

import torch

from flagquantum.compute.local.pytorch import (
    cuda_current_stream as cuda_current_stream,
)
from flagquantum.compute.local.pytorch import (
    cuda_stream_is_capturing as cuda_stream_is_capturing,
)
from flagquantum.core.runtime_config import get_runtime_config as get_runtime_config

from ...environment import DEFAULT_CUT_FULL_GRAPH, get_bool

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR, Instruction

    from ...forward_sweep import _ShardedForwardSweep
    from ...layout import PersistentStatevectorLayoutPlan
    from ...models import DistributedStatevectorPlan, StatevectorTraceReport
    from .layers import LayerCache


@dataclass(frozen=True)
class LiteralInputs:
    """Recognize the same frozen gate sequence without retaining its IR."""

    source: weakref.ReferenceType[CircuitIR]
    angles: tuple[float | int | None, ...]
    gates: tuple[weakref.ReferenceType[Instruction], ...]

    @classmethod
    def capture(cls, ir: CircuitIR) -> LiteralInputs | None:
        from flagquantum.core.ir.circuit import CircuitIR, Instruction

        if type(ir) is not CircuitIR or not ir.instructions:
            return None
        angles: list[float | int | None] = []
        for gate in ir.instructions:
            if (
                type(gate) is not Instruction
                or type(gate.params) is not dict
                or type(gate.metadata) is not dict
                or gate.metadata
                or gate.matrix is not None
            ):
                return None
            if not gate.params:
                angles.append(None)
                continue
            angle = gate.params.get("theta")
            if (
                len(gate.params) != 1
                or type(next(iter(gate.params))) is not str
                or type(angle) not in (float, int)
            ):
                return None
            angles.append(angle)
        return cls(
            weakref.ref(ir), tuple(angles), tuple(map(weakref.ref, ir.instructions))
        )

    def matches(self, ir: CircuitIR) -> bool:
        # Dictionary contents remain mutable. Identity distinguishes signed
        # zero, rejects tensors and avoids invoking user-defined equality.
        if self.source() is not ir:
            # Lowering may rewrap a shared sequence in a short-lived IR.
            # Check every frozen instruction by identity without keeping
            # its mutable dictionaries alive or trusting recycled IDs.
            from flagquantum.core.ir.circuit import CircuitIR

            if type(ir) is not CircuitIR or len(ir.instructions) != len(self.gates):
                return False
            for gate, ref in zip(ir.instructions, self.gates, strict=True):
                if ref() is not gate:
                    return False
        for gate, angle in zip(ir.instructions, self.angles, strict=True):
            if gate.metadata:
                return False
            if angle is None:
                if gate.params:
                    return False
            elif (
                len(gate.params) != 1
                or type(next(iter(gate.params))) is not str
                or gate.params.get("theta") is not angle
            ):
                return False
        return True


@dataclass(frozen=True)
class PreparedForward:
    ir: CircuitIR
    mapping: tuple[int, ...]
    layout: PersistentStatevectorLayoutPlan | None
    plan: DistributedStatevectorPlan
    validation: StatevectorTraceReport
    matrices: tuple[torch.Tensor, ...]
    layers: LayerCache
    product_prefix: bool = False
    literals: LiteralInputs | None = None
    pipeline_axis_changed: bool = False

    @classmethod
    def capture(cls, sweep: _ShardedForwardSweep, source: CircuitIR) -> PreparedForward:
        """Keep prepared data separate from the caller's mutable gate inputs."""
        return cls(
            sweep.ir,
            sweep.logical_to_physical,
            sweep.persistent_plan,
            sweep.plan,
            sweep.validation,
            sweep.matrices,
            sweep.layers,
            sweep.product_prefix,
            None if sweep.product_plan else LiteralInputs.capture(source),
            pipeline_axis_changed=sweep.pipeline_axis_changed,
        )


@dataclass(frozen=True)
class CPUPreparation:
    """Keep only read-only inputs, without IR, amplitudes or transport state."""

    key: tuple[object, ...]
    plan: DistributedStatevectorPlan
    validation: StatevectorTraceReport
    matrices: tuple[torch.Tensor, ...]

    def changed_indices(self, key: tuple[object, ...]) -> tuple[int, ...]:
        """Refresh whole gate families to release all views of prior batches."""
        if self.key[1:] != key[1:]:
            return ()
        old, new = self.key[0], key[0]
        assert isinstance(old, tuple) and isinstance(new, tuple)
        if old[:-1] != new[:-1]:
            return ()
        # The caller already checked the same frozen plan, so gate names
        # and physical qubit order match. Compare signed literal values.
        changed = {
            gate[0]
            for previous, gate in zip(old[-1], new[-1], strict=True)
            if previous != gate
        }
        indices = tuple(i for i, gate in enumerate(new[-1]) if gate[0] in changed)
        return indices if len(indices) < len(self.matrices) else ()


class _Recent(local):
    cpu: CPUPreparation | None = None
    entry: tuple[tuple[object, ...], PreparedForward] | None = None


recent = _Recent()


def cached_ir(circuit_or_ir: object) -> CircuitIR | None:
    """Recover a validated immutable IR from the current preparation only."""
    if recent.entry is None:
        return None
    prepared = recent.entry[1]
    literals = prepared.literals if isinstance(prepared, PreparedForward) else None
    if literals is not None and get_bool("FQ_STATEVECTOR_PLAN_CACHE", True):
        from flagquantum.circuit import Circuit

        source = literals.source()
        if source is not None and (
            circuit_or_ir is source
            or (type(circuit_or_ir) is Circuit and circuit_or_ir.to_ir() is source)
        ):
            return source
    if not get_bool("FQ_STATEVECTOR_CUT_FULL_GRAPH", DEFAULT_CUT_FULL_GRAPH):
        return None
    snapshot = recent.entry[1].layers.cut_snapshot
    if snapshot is None:
        return None
    return snapshot.validated_structure(circuit_or_ir)


def static_program_key(ir: CircuitIR) -> tuple[object, ...] | None:
    """Key only literal gates. Mutable tensor values must be read on each run."""
    if ir.observables or ir.measurements or len(ir.instructions) > 4096:
        return None
    gates = []
    for item in ir.instructions:
        if item.metadata or item.matrix is not None or len(item.wires) > 2:
            return None
        params = []
        for name, value in item.params.items():
            if type(value) not in (float, int):
                return None
            params.append((name, repr(value)))
        gates.append((item.name, item.wires, tuple(params)))
    try:
        metadata = json.dumps(ir.metadata, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        return None
    return ir.n_wires, ir.shape, ir.dtype, ir.version, metadata, tuple(gates)


def cpu_preparation_key(
    ir: CircuitIR,
    device: torch.device,
    dtype: torch.dtype,
    world_size: int,
    local_world_size: int,
) -> tuple[object, ...] | None:
    """Cache only eager literal programs with the built-in gate registry."""
    from flagquantum.simulation import matrices
    from flagquantum.simulation.gate_matrix import _PARAMETER_BATCH_WINDOW

    if (
        world_size <= 1
        or device.type != "cpu"
        or dtype not in (torch.complex64, torch.complex128)
        or not ir.instructions
        or _PARAMETER_BATCH_WINDOW.get() is not None
        or torch.is_autocast_enabled("cpu")
        or torch._C._are_functorch_transforms_active()
        or torch.utils._python_dispatch._get_current_dispatch_mode() is not None
        or "GATE_MAT_DICT" in vars(matrices)
        or not get_bool("FQ_STATEVECTOR_PLAN_CACHE", True)
    ):
        return None
    program = static_program_key(ir)
    if program is None:
        return None
    return (
        program,
        device,
        dtype,
        world_size,
        local_world_size,
        get_runtime_config(),
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        torch.get_default_dtype(),
    )


def preparation_key(
    ir: CircuitIR,
    device: torch.device,
    dtype: torch.dtype,
    world_size: int,
    local_world_size: int,
    persistent: bool,
    qubit_layout: str,
    *,
    checked_program: tuple[object, ...] | None = None,
) -> tuple[object, ...] | None:
    if (
        world_size <= 1
        or device.type != "cuda"
        or dtype not in (torch.complex64, torch.complex128)
        or qubit_layout != "canonical"
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or os.getenv("FQ_STATEVECTOR_PLAN_CACHE", "1").strip().lower()
        in {"0", "false", "off", "no"}
        or cuda_stream_is_capturing(device)
    ):
        return None
    if checked_program is None and recent.entry is not None:
        prior, prepared = recent.entry
        literals = prepared.literals if isinstance(prepared, PreparedForward) else None
        previous = prior[0]
        if (
            literals is not None
            and isinstance(previous, tuple)
            and not ir.observables
            and not ir.measurements
            and previous[:4] == (ir.n_wires, ir.shape, ir.dtype, ir.version)
            and literals.matches(ir)
        ):
            try:
                if (
                    json.dumps(ir.metadata, sort_keys=True, allow_nan=False)
                    == previous[4]
                ):
                    checked_program = previous
            except (TypeError, ValueError, OverflowError):
                return None
    program = checked_program if checked_program is not None else static_program_key(ir)
    if program is None:
        return None
    from ..communication.hierarchical import (
        configured_cross_dtype,
        configured_cross_scale,
        configured_dynamic_int8,
        configured_dynamic_int8_block_size,
    )

    configured = configured_cross_dtype(dtype)
    cross_dtype = str(configured).removeprefix("torch.")
    cross_scale = str(configured_cross_scale(configured))

    # Only stream-local reads of the matrices are allowed. Replay storage is private
    # to this stream and never doubles as a returned shard.
    return (
        program,
        dtype,
        world_size,
        local_world_size,
        persistent,
        get_runtime_config(),
        torch.is_inference_mode_enabled(),
        torch.get_default_dtype(),
        cuda_current_stream(device),
        # Layout choice precedes replay and changes the prepared program.
        (world_size, local_world_size) == (8, 4)
        and ir.n_wires in (30, 32)
        and get_bool("FQ_STATEVECTOR_JOINT_PIPELINE", True)
        and get_bool("FQ_STATEVECTOR_SECTOR_COPY", True),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", True),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_PIPELINE", True),
        get_bool("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", False),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", True),
        cross_dtype,
        cross_scale,
        configured_dynamic_int8(),
        str(configured_dynamic_int8_block_size()),
        os.getenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", "int8").strip().lower(),
    )
