"""Single-GPU statevector execution through the FlagTree Triton compiler."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module

import torch

from flagquantum.compute.local import resolve_platform_device
from flagquantum.core.ir import CircuitIR
from flagquantum.core.operator_schema import OPERATOR_SCHEMAS
from flagquantum.errors import CapabilityError
from flagquantum.simulation.kernels.catalog.statevector_gates import GATE_KERNELS
from flagquantum.simulation.kernels.provenance import triton_compiler_provenance
from flagquantum.simulation.kernels.triton import FLAT_LOCAL_MAX_AMPLITUDES
from flagquantum.simulation.kernels.triton.statevector._validation import (
    MAX_GRID_BATCH,
    validate_angle_value,
)

from ...options_resolver import ResolvedExecutionOptions


def _require_compiler() -> None:
    owner, _, _, status = triton_compiler_provenance()
    if owner != "flagtree" or status != "resolved":
        raise CapabilityError("backend='flagtree' requires FlagTree to provide triton")


def _checked_gates(
    program: CircuitIR, batch_size: int
) -> list[tuple[str, tuple[int, ...], list[float | list[float] | torch.Tensor]]]:
    gates = []
    for gate in program.instructions:
        if (
            gate.name not in GATE_KERNELS
            or gate.matrix is not None
            or gate.metadata.get("is_dynamic")
            or gate.metadata.get("is_channel")
        ):
            raise CapabilityError(f"unsupported gate for flagtree: {gate.name!r}")
        angles: list[float | list[float] | torch.Tensor] = []
        for key in OPERATOR_SCHEMAS[gate.name].parameters:
            value = gate.params[key]
            try:
                if isinstance(value, (tuple, list)):
                    if len(value) not in (1, batch_size):
                        raise ValueError("expected one angle or one per batch row")
                    if any(isinstance(item, torch.Tensor) for item in value):
                        raise TypeError("nested tensors are unsupported")
                    angles.append(
                        [
                            float(validate_angle_value(item, batch_size))
                            for item in value
                        ]
                    )
                else:
                    if isinstance(value, torch.Tensor) and value.requires_grad:
                        raise ValueError("gradient-tracked angles are unsupported")
                    angles.append(validate_angle_value(value, batch_size))
            except (TypeError, ValueError, OverflowError) as exc:
                raise CapabilityError(
                    f"flagtree gate {gate.name!r} parameter {key!r}: {exc}"
                ) from exc
        bits = tuple(program.n_wires - 1 - wire for wire in gate.wires)
        gates.append((gate.name, bits, angles))
    return gates


def validate_flagtree_request(
    program: CircuitIR,
    options: ResolvedExecutionOptions,
    *,
    world_size: int,
    noisy: bool,
) -> None:
    if (
        world_size != 1
        or options.device.split(":")[0] != "cuda"
        or options.mode not in {"auto", "statevector"}
    ):
        raise CapabilityError(
            "flagtree requires a single CUDA-interface GPU and statevector mode"
        )
    if (
        program.dtype != "complex64"
        or options.precision != "complex64"
        or options.require_gradients
    ):
        raise CapabilityError("flagtree supports forward complex64 execution only")
    if (
        program.measurements
        or program.observables
        or options.shots is not None
        or options.target not in {"state", "auto"}
        or noisy
    ):
        raise CapabilityError(
            "flagtree returns the final state from a noiseless zero-state circuit"
        )
    if options.batch_size * (1 << program.n_wires) > FLAT_LOCAL_MAX_AMPLITUDES:
        raise CapabilityError(
            "flagtree state exceeds the local gate kernel address limit"
        )
    _checked_gates(program, options.batch_size)
    _require_compiler()
    resolve_platform_device(options.device)


def execute_flagtree_statevector(
    program: CircuitIR, *, device: str, batch_size: int
) -> torch.Tensor:
    # A saved plan may be run in a different compiler environment.
    _require_compiler()
    from flagquantum.simulation.kernels.triton.statevector.initialization import (
        initialize_basis_state,
    )

    selected = torch.device(device)
    with torch.get_device_module(selected).device(selected):
        gates = []
        operators: dict[str, Callable[..., torch.Tensor]] = {}
        for name, bits, angles in _checked_gates(program, batch_size):
            if name not in operators:
                module = import_module(
                    f"flagquantum.simulation.kernels.triton.statevector.{GATE_KERNELS[name].module}"
                )
                operators[name] = getattr(module, f"apply_{name}_inplace")
            params = tuple(
                torch.as_tensor(value, dtype=torch.float32, device=selected)
                if isinstance(value, (list, torch.Tensor))
                else value
                for value in angles
            )
            gates.append((operators[name], bits, params))
        state = torch.empty(
            (batch_size, 1 << program.n_wires), device=selected, dtype=torch.complex64
        )
        for start in range(0, batch_size, MAX_GRID_BATCH):
            chunk = (
                state[start : start + MAX_GRID_BATCH]
                if batch_size > MAX_GRID_BATCH
                else state
            )
            initialize_basis_state(chunk)
            for operator, bits, params in gates:
                if batch_size > MAX_GRID_BATCH:
                    params = tuple(
                        p[start : start + len(chunk)]
                        if isinstance(p, torch.Tensor) and p.numel() > 1
                        else p
                        for p in params
                    )
                operator(chunk, *bits, *params)
    return state
