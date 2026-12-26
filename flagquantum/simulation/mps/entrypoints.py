"""Stable matrix-product-state execution entry points."""

from __future__ import annotations

import os
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, ensure_circuit_ir

from ..kernels.triton.mps.qr_validation import _run_with_native_qr_retry
from .local import run_local_mps
from .models import MPSAdaptiveRunResult, MPSConfig, TruncatedGradient
from .noisy import run_local_noisy_mps_trajectory
from .state import MPSState
from .training_policy import mps_svd_driver

_TRUNCATED_GRADIENT_POLICIES = frozenset({"refuse", "projected_stop_subspace"})


def _config(
    *,
    device: torch.device | str,
    max_bond: int | None,
    cutoff: float,
    dense_observable_qubits: int,
    truncated_gradient: TruncatedGradient,
) -> MPSConfig:
    resolved_device = torch.device(device)
    return MPSConfig(
        max_bond=max_bond,
        cutoff=cutoff,
        dense_observable_qubits=dense_observable_qubits,
        svd_driver=mps_svd_driver(resolved_device),
        truncated_gradient=truncated_gradient,
    )


def run_mps(
    circuit_or_ir: Any,
    *,
    bsz: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    fuse_single_qubit: bool = True,
    dense_observable_qubits: int = 12,
    truncated_gradient: TruncatedGradient = "refuse",
) -> MPSState:
    """Execute FlagQuantum IR with the native MPS backend.

    ``truncated_gradient`` governs what a backward pass may do when a bond split
    discarded weight. The default refuses, because the frozen-subspace rule the
    split applies is not the derivative of the forward map once it truncates;
    ``"projected_stop_subspace"`` authorizes that approximation explicitly.
    """

    if truncated_gradient not in _TRUNCATED_GRADIENT_POLICIES:
        raise ValueError(
            "truncated_gradient must be 'refuse' or 'projected_stop_subspace', "
            f"got {truncated_gradient!r}"
        )

    dense_state: torch.Tensor | None = None
    zero_device: torch.device | str = device
    zero_bsz = bsz
    zero_dtype = dtype
    if hasattr(circuit_or_ir, "to_ir"):
        ir = ensure_circuit_ir(circuit_or_ir)
        if getattr(circuit_or_ir, "_inputs", None) is not None:
            dense_state = circuit_or_ir.initial_state()
        else:
            zero_device = getattr(circuit_or_ir, "device", device)
            zero_bsz = getattr(circuit_or_ir, "bsz", bsz)
            zero_dtype = getattr(circuit_or_ir, "dtype", dtype)
    elif isinstance(circuit_or_ir, CircuitIR):
        ir = ensure_circuit_ir(circuit_or_ir)
    else:
        raise TypeError("run_mps expects a Circuit or CircuitIR.")

    def initial_mps() -> MPSState:
        if dense_state is not None:
            return MPSState.from_statevector(
                dense_state,
                ir.n_wires,
                config=_config(
                    device=dense_state.device,
                    max_bond=max_bond,
                    cutoff=cutoff,
                    dense_observable_qubits=dense_observable_qubits,
                    truncated_gradient=truncated_gradient,
                ),
            )
        return MPSState.zero(
            ir.n_wires,
            bsz=zero_bsz,
            device=zero_device,
            dtype=zero_dtype,
            config=_config(
                device=zero_device,
                max_bond=max_bond,
                cutoff=cutoff,
                dense_observable_qubits=dense_observable_qubits,
                truncated_gradient=truncated_gradient,
            ),
        )

    binding_source = getattr(circuit_or_ir, "_parameter_bindings", None)
    parameter_bindings = None if binding_source is None else binding_source.values()
    program_cache = getattr(circuit_or_ir, "_backend_programs", None)
    spatial_bucket = os.getenv("FQ_MPS_SPATIAL_BUCKET", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }

    def run_forward() -> MPSState:
        return run_local_mps(
            ir,
            initial_mps(),
            parameter_bindings=parameter_bindings,
            program_cache=program_cache,
            fuse_single_qubit=fuse_single_qubit,
            spatial_bucket=spatial_bucket,
        )

    return _run_with_native_qr_retry(
        run_forward,
        run_forward,
        defer=(
            not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
        ),
    )


def run_mps_adaptive(
    circuit_or_ir: Any,
    *,
    global_error_budget: float = 0.0,
    initial_max_bond: int | None = 1,
    max_bond_cap: int | None = None,
    cutoff: float = 0.0,
    growth_factor: float = 2.0,
    bsz: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    truncated_gradient: TruncatedGradient = "refuse",
) -> MPSAdaptiveRunResult:
    """Run MPS with one adaptive rerun driven by observed truncation hotspots."""

    initial = run_mps(
        circuit_or_ir,
        bsz=bsz,
        device=device,
        dtype=dtype,
        max_bond=initial_max_bond,
        cutoff=cutoff,
        truncated_gradient=truncated_gradient,
    )
    initial_plan = initial.adaptive_bond_plan(
        global_error_budget=global_error_budget,
        growth_factor=growth_factor,
    )
    if initial_plan.budget_satisfied:
        return MPSAdaptiveRunResult(
            state=initial,
            initial_state=initial,
            initial_plan=initial_plan,
            final_plan=initial_plan,
            refinement_plan=initial.local_refinement_plan(
                global_error_budget=global_error_budget,
                growth_factor=growth_factor,
            ),
            rerun=False,
        )

    suggested = initial_plan.suggested_max_bond
    if max_bond_cap is not None:
        suggested = min(int(max_bond_cap), int(suggested))
    if initial_max_bond is not None and suggested <= int(initial_max_bond):
        suggested = int(initial_max_bond)

    final = run_mps(
        circuit_or_ir,
        bsz=bsz,
        device=device,
        dtype=dtype,
        max_bond=suggested,
        cutoff=cutoff,
    )
    final_plan = final.adaptive_bond_plan(
        global_error_budget=global_error_budget,
        growth_factor=growth_factor,
    )
    return MPSAdaptiveRunResult(
        state=final,
        initial_state=initial,
        initial_plan=initial_plan,
        final_plan=final_plan,
        refinement_plan=initial.local_refinement_plan(
            global_error_budget=global_error_budget,
            growth_factor=growth_factor,
        ),
        rerun=True,
    )


def execute_lowered_noisy_mps_trajectory(
    lowered: CircuitIR,
    *,
    source: Any,
    generator: torch.Generator | None = None,
    bsz: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
) -> MPSState:
    """Execute one lowered trajectory without Runtime lifecycle policy."""

    config = MPSConfig(max_bond=max_bond, cutoff=cutoff)
    if (
        hasattr(source, "initial_state")
        and getattr(source, "_inputs", None) is not None
    ):
        mps = MPSState.from_statevector(
            source.initial_state(),
            lowered.n_wires,
            config=config,
        )
    else:
        source_dtype = getattr(source, "dtype", None)
        mps = MPSState.zero(
            lowered.n_wires,
            bsz=bsz if not hasattr(source, "bsz") else source.bsz,
            device=device,
            dtype=source_dtype if isinstance(source_dtype, torch.dtype) else dtype,
            config=config,
        )
    return run_local_noisy_mps_trajectory(
        lowered,
        mps,
        generator=generator,
    )
