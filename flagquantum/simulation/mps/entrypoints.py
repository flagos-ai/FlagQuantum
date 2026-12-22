"""Stable matrix-product-state execution entry points."""

from __future__ import annotations

import os
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, ensure_circuit_ir

from ..kernels.dispatch import _opt_in_environment_flag
from .controlled import (
    controlled_bond_bound,
    matching_prefix,
    prebuilt_controlled_rank,
    simple_pair_topology,
    structural_rank_enabled,
)
from .forward_plan import cap_may_bind, reduced_bond_bound
from .local import run_local_mps
from .models import MPSAdaptiveRunResult, MPSConfig, TruncatedGradient
from .noisy import run_local_noisy_mps_trajectory
from .state import MPSState, _balanced_forward
from .svd_dispatch import _DOUBLE_JACOBI_SCOPE
from .training_policy import _auto_enabled

_TRUNCATED_GRADIENT_POLICIES = frozenset({"refuse", "projected_stop_subspace"})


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

    With gradients disabled and zero cutoff, a finite cap that may bind
    selects symmetric singular-value placement for the full circuit.
    Set ``FQ_MPS_BALANCED_SVD=0`` to retain the asymmetric convention.

    With auto routing, controlled expansion, spatial one-site batching and
    Triton controlled gates enabled, eligible A800 product-state runs at
    cap 32 or 64 and 512–1024 sites may group site programs and replay checked
    prefix sweeps. This trades extra workspace for fewer small launches.
    Set ``FQ_MPS_LOCAL_PREFIX=0`` for ordinary QR after grouping or
    ``FQ_MPS_LOCAL_EXPANSION=0`` to disable both optimizations.

    For single-sample complex64 forwards from 10 sites, A800 auto mode
    can initialize zero sites together and pack compatible gate matrices.
    Disjoint gates can span operations proved inactive on this input.
    Set ``FQ_MPS_BATCH_ZERO=0`` or ``FQ_MPS_LOCAL_PACK=0`` to disable each
    optimization independently. These preserve the original split order.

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

    if hasattr(circuit_or_ir, "to_ir"):
        ir = ensure_circuit_ir(circuit_or_ir)
        if getattr(circuit_or_ir, "_inputs", None) is not None:
            state = circuit_or_ir.initial_state()
            mps = MPSState.from_statevector(
                state,
                ir.n_wires,
                config=MPSConfig(
                    max_bond=max_bond,
                    cutoff=cutoff,
                    dense_observable_qubits=dense_observable_qubits,
                    truncated_gradient=truncated_gradient,
                ),
            )
        else:
            mps = MPSState.zero(
                ir.n_wires,
                bsz=getattr(circuit_or_ir, "bsz", bsz),
                device=getattr(circuit_or_ir, "device", device),
                dtype=getattr(circuit_or_ir, "dtype", dtype),
                config=MPSConfig(
                    max_bond=max_bond,
                    cutoff=cutoff,
                    dense_observable_qubits=dense_observable_qubits,
                    truncated_gradient=truncated_gradient,
                ),
            )
    elif isinstance(circuit_or_ir, CircuitIR):
        ir = ensure_circuit_ir(circuit_or_ir)
        mps = MPSState.zero(
            ir.n_wires,
            bsz=bsz,
            device=device,
            dtype=dtype,
            config=MPSConfig(
                max_bond=max_bond,
                cutoff=cutoff,
                dense_observable_qubits=dense_observable_qubits,
                truncated_gradient=truncated_gradient,
            ),
        )
    else:
        raise TypeError("run_mps expects a Circuit or CircuitIR.")

    binding_source = getattr(circuit_or_ir, "_parameter_bindings", None)
    parameter_bindings = None if binding_source is None else binding_source.values()
    program_cache = getattr(circuit_or_ir, "_backend_programs", None)
    spatial_bucket = os.getenv("FQ_MPS_SPATIAL_BUCKET", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }
    if (
        os.getenv("FQ_MPS_BALANCED_SVD", "auto") == "auto"
        and max_bond is not None
        and cutoff == 0
        and not torch.is_grad_enabled()
    ):
        mps._cap_may_bind = cap_may_bind(ir, mps.bond_dims, max_bond)
    mps._structural_rank = _balanced_forward(
        mps.config, mps._cap_may_bind
    ) and (
        structural_rank_enabled(ir)
        or (
            mps.dtype == torch.complex128
            and mps.bsz == 1
            and mps.config.max_bond in (32, 64)
            and not torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
            and _opt_in_environment_flag("FQ_MPS_PREBUILT_RANK")
            and prebuilt_controlled_rank(ir)
        )
    )
    precision = os.getenv("FQ_MPS_PRECISE_FORWARD")
    if (
        (
            precision == "1"
            or (
                precision == "auto"
                and mps.n_qubits >= 64
                and max_bond in range(2, 65)
                and _auto_enabled(mps.device)
                and _opt_in_environment_flag("FQ_MPS_WIDTH_TWO_PREFIX", "1")
                and _opt_in_environment_flag("FQ_MPS_CONTROLLED_EXPANSION")
            )
        )
        and spatial_bucket
        and getattr(circuit_or_ir, "_inputs", None) is None
        and (
            mps._structural_rank
            or _opt_in_environment_flag("FQ_MPS_CONTROLLED_EXPANSION")
        )
    ):
        from .precise_forward import precise_forward

        result = precise_forward(mps, tuple(ir), width_two_only=precision == "auto")
        if result is not None:
            return result
    if (
        os.getenv("FQ_MPS_PRODUCT_SWAP_RANK") == "1"
        and mps.dtype == torch.complex128
        and max_bond in range(2, 9)
        and not torch.is_grad_enabled()
        and mps.bsz == 1
        and not mps._structural_rank
        and _balanced_forward(mps.config, mps._cap_may_bind)
        and all(d == 1 for d in mps.bond_dims)
        and all(
            g.name == "prebuilt"
            and not g.metadata
            and not g.params
            and not getattr(g, "parameter_slots", ())
            and isinstance(g.matrix, torch.Tensor)
            and len(g.wires) in (1, 2)
            for g in ir.instructions
        )
        and not simple_pair_topology(tuple(ir.instructions), ir.n_wires)
    ):
        mps._untouched = set(range(ir.n_wires))
    token = None
    mps._double_start = None
    if (
        mps.dtype == torch.complex128
        and os.getenv("FQ_TRITON_MPS_JACOBI_DOUBLE") == "auto"
    ):
        eligible = (
            max_bond in range(2, 9)
            and _balanced_forward(mps.config, mps._cap_may_bind)
            and mps.bsz == 1
            and _auto_enabled(mps.device)
            and all(d == 1 for d in mps.bond_dims)
        )
        simple = eligible and simple_pair_topology(tuple(ir.instructions), ir.n_wires)
        if eligible and not simple and os.getenv("FQ_MPS_DOUBLE_LAYER") == "1":
            mps._double_start = matching_prefix(tuple(ir.instructions), ir.n_wires)
        token = _DOUBLE_JACOBI_SCOPE.set(simple)
    try:
        return run_local_mps(
            ir,
            mps,
            parameter_bindings=parameter_bindings,
            program_cache=program_cache,
            fuse_single_qubit=fuse_single_qubit,
            spatial_bucket=spatial_bucket,
        )
    finally:
        if token is not None:
            _DOUBLE_JACOBI_SCOPE.reset(token)
        mps._double_start = None
        mps._untouched = None
        # A returned state may receive gates outside this circuit.
        mps._cap_may_bind = True
        mps._structural_rank = False


def run_mps_adaptive(
    circuit_or_ir: Any,
    *,
    global_error_budget: float = 0.0,
    initial_max_bond: int | None = 1,
    max_bond_cap: int | None = None,
    cutoff: float = 0.0,
    growth_factor: float = 2.0,
    exact_start: bool = False,
    bsz: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    truncated_gradient: TruncatedGradient = "refuse",
) -> MPSAdaptiveRunResult:
    """Run MPS with at most one rerun driven by observed truncation hotspots.

    With exact_start=True, allow a larger initial bond for a zero-budget
    forward from the default product state, within an explicit max_bond_cap.
    The initial state and plan describe the actual first pass. A structural
    fit excludes rank truncation, not floating-point error. If no bound fits,
    retain the measured adaptive policy and inspect final_plan.budget_satisfied.
    """
    if type(exact_start) is not bool:
        raise TypeError("exact_start must be a boolean.")
    if (
        exact_start
        and not torch.is_grad_enabled()
        and global_error_budget == 0
        and cutoff == 0
        and type(initial_max_bond) is int
        and type(max_bond_cap) is int
        and 0 < initial_max_bond < max_bond_cap
        and getattr(circuit_or_ir, "_inputs", None) is None
        and getattr(circuit_or_ir, "bsz", bsz) == 1
    ):
        ir = ensure_circuit_ir(circuit_or_ir)
        # Match the split strategy used by run_local_mps. A low operator
        # Schmidt rank alone does not bound ordinary reduced SVD shapes.
        bound = None
        if _opt_in_environment_flag("FQ_MPS_CONTROLLED_EXPANSION"):
            bound = controlled_bond_bound(ir, max_bond_cap, local=True)
        if (
            bound is None
            and max_bond_cap > 64
            and os.getenv("FQ_MPS_PRECISE_FORWARD") == "1"
            and _opt_in_environment_flag("FQ_MPS_WIDE_EXACT")
            and _opt_in_environment_flag("FQ_MPS_SPATIAL_BUCKET", "1")
            and not torch.is_inference_mode_enabled()
            and getattr(circuit_or_ir, "dtype", dtype) == torch.complex64
        ):
            from .precise_forward import wide_exact_bound

            target = torch.device(getattr(circuit_or_ir, "device", device))
            if target.type == "cpu" or (
                target.type == "cuda" and not torch.cuda.is_current_stream_capturing()
            ):
                bound = wide_exact_bound(tuple(ir), target, ir.n_wires, max_bond_cap)
        # A short or repeatedly touched cut may cost less with ordinary
        # splits. In that case expansion will decline the smaller cap.
        # Forced balanced routing can move both endpoints, unlike the
        # single-sided route modeled by reduced_bond_bound.
        if (bound is None or bound > initial_max_bond) and (
            os.getenv("FQ_MPS_BALANCED_SVD") != "1"
            or all(abs(g.wires[0] - g.wires[1]) == 1 for g in ir if len(g.wires) == 2)
        ):
            reduced = reduced_bond_bound(
                ir,
                (1,) * (ir.n_wires - 1),
                max_bond_cap if bound is None else bound - 1,
            )
            if reduced is not None:
                bound = reduced
        if bound is not None:
            initial_max_bond = max(initial_max_bond, bound)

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
