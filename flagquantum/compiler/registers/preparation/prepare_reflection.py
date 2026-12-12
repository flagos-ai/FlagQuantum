# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 ReflectionUsingPrepare.decompose_from_registers.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/reflections/reflection_using_prepare.py

"""Reflection conjugated by an already bound preparation and its inverse."""

from cmath import phase
from dataclasses import fields, replace
from math import isclose, pi
from typing import cast

from flagquantum.core.ir.circuit import Instruction

from ...resource_analysis.resource_model import ComponentCost, CostCall, GateCost
from ...resource_analysis.symbolic_math import SymbolicInt, smax
from ..bits.bitwise import _validate_wires
from ..control.control_predicate_resource_model import (
    control_predicate_resource_formula,
)
from ..control.multi_control import multi_control_z_ir
from ..resources.symbolic_resource_model import SymbolicResourceFormula


def source_symbolic_zero_reflection_resource_formula(
    selection_width: SymbolicInt, *, legacy_shims: bool = False
) -> SymbolicResourceFormula:
    """Query the locked zero-reflection graph when signal width is unresolved.

    The unknown control pattern uses the shared predicate declaration. The
    source peak falls back to callee/signature maxima, not a physical schedule.
    Concrete widths use source_prepare_reflection_cost instead.
    """
    from ...resource_analysis.qec_gate_cost import query_qec_gate_cost
    from ...resource_analysis.resource_generalization import (
        CliffordCall,
        PredicateControlledCall,
    )

    if type(selection_width) is int:
        raise ValueError("Use the concrete reflection model for resolved widths")
    if selection_width == 0 or selection_width == 1:
        raise ValueError("Locked symbolic zero/one reflection has no resource query")
    predicate = control_predicate_resource_formula(
        selection_width, legacy_shims=legacy_shims
    )
    gates = query_qec_gate_cost(
        PredicateControlledCall(CliffordCall("cz", 2), selection_width),
        legacy_shims=legacy_shims,
    )
    counts = {field.name: getattr(gates, field.name) for field in fields(GateCost)}
    counts["clifford"] += 2
    return SymbolicResourceFormula(
        **counts,
        logical_qubits=cast(
            SymbolicInt,
            smax(selection_width + 1, predicate.logical_qubits),
        ),
    )


def prepare_reflection_requirements(width: int, *, controlled: bool) -> tuple[int, int]:
    """Return reflection-only clean work and reusable classical slots."""
    if type(width) is not int or width < 0 or type(controlled) is not bool:
        raise ValueError(
            "Reflection requires a nonnegative width and boolean controlled flag"
        )
    prefix = max(0, width - 1)
    return prefix + int(not controlled), prefix


def prepare_reflection_ir(
    selection: tuple[int, ...],
    workspace: tuple[int, ...],
    classical_bits: tuple[int, ...],
    *,
    prepare: tuple[Instruction, ...] = (),
    unprepare: tuple[Instruction, ...] = (),
    control: int | None = None,
    control_value: int = 1,
    global_phase: complex = 1,
    adjoint: bool = False,
) -> tuple[Instruction, ...]:
    """Conjugate the pinned zero reflection by the supplied preparation.

    The caller supplies an inverse pair on selection and its preparation
    registers. Any logical preparation junk remains under that pair's
    contract. The reflection marks zero on selection only and restores
    all reflection work. The adjoint conjugates the supplied unit phase.
    """
    controlled = control is not None
    work, slots = prepare_reflection_requirements(len(selection), controlled=controlled)
    if len(workspace) != work or len(classical_bits) != slots:
        raise ValueError(
            f"Reflection requires {work} clean work qubits and {slots} slots"
        )
    if type(control_value) is not int or control_value not in (0, 1):
        raise ValueError("Reflection control value must be zero or one")
    if type(adjoint) is not bool:
        raise ValueError("Reflection adjoint must be boolean")
    if not isclose(abs(global_phase), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Reflection global phase must be a unit coefficient")

    target = control if control is not None else workspace[0]
    prefix = workspace if controlled else workspace[1:]
    _validate_wires((*selection, target, *prefix))
    if bool(prepare) != bool(unprepare) or any(
        target in instruction.wires
        for block in (prepare, unprepare)
        for instruction in block
    ):
        raise ValueError(
            "Reflection requires a preparation pair independent of its phase target"
        )

    mark = multi_control_z_ir(
        selection, (0,) * len(selection), target, prefix, classical_bits
    )
    flip = () if controlled and control_value else (Instruction("x", (target,)),)
    angle = phase(global_phase)
    shift = (
        (
            Instruction(
                "phase", (target,), params={"theta": -angle if adjoint else angle}
            ),
        )
        if global_phase != 1
        else ()
    )
    if controlled and global_phase == -1:
        shift = (Instruction("z", (target,)),)
    return (*unprepare, *flip, *mark, *shift, *flip, *prepare)


def source_uncontrolled_prepare_reflection_cost(
    selection_width: int,
    junk_width: int,
    prepare_cost: ComponentCost,
    unprepare_cost: ComponentCost,
    *,
    mark_junk_width: int | None = None,
) -> ComponentCost:
    """Estimate the locked uncontrolled reflection with scalar coefficient -1."""
    return source_prepare_reflection_cost(
        selection_width,
        junk_width,
        prepare_cost,
        unprepare_cost,
        controlled=False,
        mark_junk_width=mark_junk_width,
    )


def source_prepare_reflection_cost(
    selection_width: int,
    junk_width: int,
    prepare_cost: ComponentCost,
    unprepare_cost: ComponentCost,
    *,
    controlled: bool,
    mark_junk_width: int | None = None,
) -> ComponentCost:
    """Estimate the locked reflection with scalar -1 under optional positive control.

    By default the junk passes through both directions. For sided preparation
    outputs, supply the subset width still live at the mark after unpreparing.
    """
    work, slots = prepare_reflection_requirements(
        selection_width, controlled=controlled
    )
    if type(junk_width) is not int or junk_width < 0:
        raise ValueError("Reflection junk width must be a nonnegative integer")
    live_junk = junk_width if mark_junk_width is None else mark_junk_width
    if type(live_junk) is not int or not 0 <= live_junk <= junk_width:
        raise ValueError("Junk live at the mark must fit the reflection junk width")
    # The source QEC model prices the scalar at zero. MultiControlZ uses
    # dedicated zero/one/two-control paths and an all-zero MultiAnd above two.
    if selection_width < 3:
        mark_cliffords = (1, 3, 2)[selection_width]
    else:
        mark_cliffords = 5 * selection_width
    mark = ComponentCost(
        "MultiControlZ",
        selection_width + work + int(controlled),
        GateCost(and_bloq=slots, clifford=mark_cliffords, measurement=slots),
    )
    # The source QubitCount schedules the phase target only around the mark.
    return ComponentCost(
        "ReflectionUsingPrepare",
        selection_width + junk_width + int(controlled),
        GateCost(clifford=1 if controlled else 2),
        (
            CostCall(unprepare_cost, bystander_qubits=int(controlled)),
            CostCall(mark, bystander_qubits=live_junk),
            CostCall(prepare_cost, bystander_qubits=int(controlled)),
        ),
        family="reflection",
    )


def source_reflection_declared_cost(
    selection_width: int,
    junk_width: int,
    prepare_cost: ComponentCost,
    unprepare_cost: ComponentCost,
    *,
    control_value: int | None = None,
    global_phase: complex = 1,
    precision: float = 1e-11,
    prepare_is_self_adjoint: bool = False,
) -> ComponentCost:
    """Preserve the original direct-graph phase branches and equal-key collapse.

    The open-control, phase-one graph omits the two executed X gates. A
    self-adjoint PREPARE appears once in the original dictionary. These source
    declarations are independent from the physical instruction inventory.
    """
    from ...resource_analysis.compound_control_resource import global_phase_cost_key
    from ...resource_analysis.qec_gate_cost import query_qec_gate_cost

    if control_value is not None and (
        type(control_value) is not int or control_value not in (0, 1)
    ):
        raise ValueError("Reflection control value must be zero or one")
    if type(prepare_is_self_adjoint) is not bool:
        raise ValueError("PREPARE equality declaration must be boolean")
    controlled = control_value is not None
    model = source_prepare_reflection_cost(
        selection_width,
        junk_width,
        prepare_cost,
        unprepare_cost,
        controlled=controlled,
    )
    phase_cost = query_qec_gate_cost(
        global_phase_cost_key(
            phase(global_phase) / pi, (1,) if controlled else (), precision
        )
    )
    counts = {field.name: getattr(phase_cost, field.name) for field in fields(GateCost)}
    counts["clifford"] += 2 * int(
        control_value is None or (control_value == 0 and global_phase != 1)
    )
    if global_phase == 1:
        # The original branch creates no phase callee for coefficient one.
        counts = {field.name: 0 for field in fields(GateCost)}
        counts["clifford"] = 2 * int(control_value is None)
    calls = model.calls
    if prepare_is_self_adjoint:
        calls = calls[:-1]
    return replace(model, gates=GateCost(**counts), calls=calls)
