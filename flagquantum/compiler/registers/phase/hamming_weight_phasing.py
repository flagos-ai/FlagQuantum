# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 HammingWeightPhasing and HammingWeightPhasingViaPhaseGradient.
# Source: https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/rotations/hamming_weight_phasing.py

"""Phase a word by its coherently computed Hamming weight."""

from math import isfinite, pi

from sympy import Expr

from flagquantum.core.ir.circuit import Instruction

from ....core.value_parameters import is_symbolic_value
from ...resource_analysis.resource_classification import classify_resource_gate
from ...resource_analysis.resource_generalization import RotationCall
from ...resource_analysis.resource_model import ComponentCost, CostCall, GateCost
from ...resource_analysis.symbolic_math import SymbolicReal, smax
from ..bits.hamming_weight import hamming_weight_ir, hamming_weight_requirements
from ..bits.hamming_weight_resource_model import source_hamming_weight_cost
from ..resources.symbolic_resource_model import SymbolicResourceFormula
from .cost_function_phasing import BoundStage, RegisterPorts, cost_function_phasing_ir
from .qvr_phase_gradient import (
    qvr_phase_gradient_ir,
    source_qvr_phase_gradient_cost,
    source_symbolic_qvr_gradient_cost,
)


def source_hamming_weight_phasing_cost(
    width: int, exponent: SymbolicReal, *, legacy_shims: bool = False
) -> ComponentCost:
    """Model the source count, repeated Z power, and measured count adjoint.

    The declared Z power uses the same exponent for all calls. Physical
    emission weights the phases by the significance of each count bit.
    """
    if not is_symbolic_value(exponent) and not isfinite(exponent):
        raise ValueError("Hamming phasing requires a finite exponent")
    junk, weight = hamming_weight_requirements(width)
    peak = width + junk + weight
    family = classify_resource_gate(RotationCall("zpow", exponent))
    phase = ComponentCost(
        "ZPowGate",
        1,
        GateCost(
            t=int(family == "t"),
            clifford=int(family == "clifford"),
            rotation=int(family == "rotation"),
        ),
    )
    return ComponentCost(
        "HammingWeightPhasing",
        peak,
        calls=(
            CostCall(source_hamming_weight_cost(width, legacy_shims=legacy_shims)),
            CostCall(phase, weight, peak - 1),
            CostCall(
                source_hamming_weight_cost(
                    width, adjoint=True, legacy_shims=legacy_shims
                )
            ),
        ),
        family="rotations",
    )


def source_hamming_weight_gradient_phasing_cost(
    width: int, exponent: float, epsilon: float, *, legacy_shims: bool = False
) -> ComponentCost:
    """Compose the declared count, QVR and count adjoint costs.

    The width describes the logical words before measured carry lowering.
    The original recursive width query can fail on mixed register dtypes.
    """
    junk, count = hamming_weight_requirements(width)
    qvr = source_qvr_phase_gradient_cost(count, 0, exponent / 2, epsilon)
    gradient = qvr.qubits - count
    return ComponentCost(
        "HammingWeightPhasingViaPhaseGradient",
        width + junk + qvr.qubits,
        calls=(
            CostCall(
                source_hamming_weight_cost(width, legacy_shims=legacy_shims),
                bystander_qubits=gradient,
            ),
            CostCall(qvr, bystander_qubits=width + junk),
            CostCall(
                source_hamming_weight_cost(
                    width, adjoint=True, legacy_shims=legacy_shims
                ),
                bystander_qubits=gradient,
            ),
        ),
        family="rotations",
    )


def source_symbolic_hamming_weight_gradient_phasing_cost(
    width: int, exponent: Expr, epsilon: SymbolicReal, *, legacy_shims: bool = False
) -> SymbolicResourceFormula:
    """Compose symbolic source QEC estimates with declared live storage.

    Logical qubits compose the existing count/QVR/count-adjoint storage and
    atomic-child width fallback. Original recursive query failures remain
    independent diagnostics; symbolic-width source successes are comparable.
    No numerical circuit or precision guarantee is inferred from this model.
    """
    if not isinstance(exponent, Expr):
        raise ValueError("Symbolic Hamming gradient cost requires a SymPy exponent")
    junk, count = hamming_weight_requirements(width)
    qvr = source_symbolic_qvr_gradient_cost(count, 0, exponent / 2, epsilon)
    forward = source_hamming_weight_cost(width, legacy_shims=legacy_shims).gates
    inverse = source_hamming_weight_cost(
        width, adjoint=True, legacy_shims=legacy_shims
    ).gates
    return SymbolicResourceFormula(
        and_bloq=forward.and_bloq + inverse.and_bloq + qvr.and_bloq,
        clifford=forward.clifford + inverse.clifford + qvr.clifford,
        measurement=forward.measurement + inverse.measurement + qvr.measurement,
        logical_qubits=smax(
            width + junk + qvr.logical_qubits,
            width + junk + smax(3, qvr.logical_qubits),
        ),
        t=forward.t + inverse.t + qvr.t,
        toffoli=forward.toffoli + inverse.toffoli + qvr.toffoli,
        cswap=forward.cswap + inverse.cswap + qvr.cswap,
        rotation=forward.rotation + inverse.rotation + qvr.rotation,
    )


def _phase_count(
    source: tuple[int, ...],
    junk: tuple[int, ...],
    weight: tuple[int, ...],
    classical_bits: tuple[int, ...],
    phase: BoundStage,
    phase_extras: RegisterPorts,
) -> tuple[Instruction, ...]:
    return cost_function_phasing_ir(
        {"x": source},
        {"junk": junk, "out": weight},
        phase_extras,
        cost_names=("out",),
        evaluate=lambda ports: hamming_weight_ir(
            ports["x"], ports["junk"], ports["out"]
        ),
        phase=phase,
        erase=lambda ports: hamming_weight_ir(
            ports["x"],
            ports["junk"],
            ports["out"],
            adjoint=True,
            classical_bits=classical_bits,
        ),
    )


def hamming_weight_phasing_ir(
    source: tuple[int, ...],
    junk: tuple[int, ...],
    weight: tuple[int, ...],
    classical_bits: tuple[int, ...],
    *,
    exponent: float,
    adjoint: bool = False,
) -> tuple[Instruction, ...]:
    """Apply a Z power to each source bit through the shared count tree.

    The caller owns the clean count and junk qubits. Only the measured
    erase uses the classical slots. The forward phase order is least
    significant first, and the adjoint reverses and negates those phases.
    The output preserves the source bits and clears all work.
    """
    if type(adjoint) is not bool:
        raise ValueError("Hamming phasing adjoint must be boolean")
    if type(exponent) not in (int, float) or not isfinite(exponent):
        raise ValueError("Hamming phasing requires a finite exponent")

    def phase(ports: RegisterPorts) -> tuple[Instruction, ...]:
        terms = tuple(enumerate(reversed(ports["out"])))
        order = reversed(terms) if adjoint else iter(terms)
        sign = -1 if adjoint else 1
        return tuple(
            Instruction(
                "phase", (wire,), params={"theta": pi * (sign * exponent * (1 << i))}
            )
            for i, wire in order
        )

    return _phase_count(source, junk, weight, classical_bits, phase, {})


def hamming_weight_gradient_phasing_ir(
    source: tuple[int, ...],
    junk: tuple[int, ...],
    weight: tuple[int, ...],
    gradient: tuple[int, ...],
    addition_work: tuple[int, ...],
    count_bits: tuple[int, ...],
    addition_bits: tuple[int, ...],
    *,
    exponent: float,
    epsilon: float,
    adjoint: bool = False,
) -> tuple[Instruction, ...]:
    """Kick back a Hamming-weight phase through a caller-owned gradient.

    The source QVR treats the count as an unsigned integer and scales it
    by exponent/2. Supply the selected negative-exponent gradient state.
    Count, junk and addition work start and end at zero. The two slot
    pools may overlap because addition finishes before count erasure.
    """

    def phase(ports: RegisterPorts) -> tuple[Instruction, ...]:
        return qvr_phase_gradient_ir(
            ports["out"],
            ports["phase_grad"],
            ports["addition_work"],
            addition_bits,
            cost_fraction_bits=0,
            coefficient=exponent / 2,
            epsilon=epsilon,
            adjoint=adjoint,
        )

    return _phase_count(
        source,
        junk,
        weight,
        count_bits,
        phase,
        {"phase_grad": gradient, "addition_work": addition_work},
    )
