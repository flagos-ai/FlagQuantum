"""Determine batched parameter-shift eligibility from gate declarations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagquantum.core.operators.schema import OPERATOR_SCHEMAS, OperatorSchema


def _single_pair_shift_opcodes(
    schemas: Mapping[str, OperatorSchema],
) -> frozenset[str]:
    """Opcodes that differentiate with one positive and one negative evaluation.

    A gate whose generator has one frequency has a two-term shift rule, which is
    what the batched protocol sends for each input parameter. This answers that
    question from the declaration rather than from a gate list, so registering a
    frequency set with more terms removes an opcode from the profile without
    editing this module.

    Args:
        schemas: Opcode-to-schema mapping, normally
            ``flagquantum.core.OPERATOR_SCHEMAS``.

    Returns:
        Every opcode that declares a frequency set and whose every declared
        parameter has a two-term shift rule.
    """

    admitted = set()
    for opcode, schema in schemas.items():
        if not schema.differentiable:
            continue
        if all(len(schema.shift_rule(name)) == 2 for name in schema.parameters):
            admitted.add(opcode)
    return frozenset(admitted)


def _profile_rejection(opcodes: Sequence[str]) -> str:
    """Why the batched profile cannot evaluate each rejected gate."""

    reasons = []
    for opcode in opcodes:
        schema = OPERATOR_SCHEMAS.get(opcode)
        if schema is None:
            reasons.append(f"{opcode} declares no shift rule")
        elif schema.channel:
            reasons.append(f"{opcode} is a channel")
        elif not schema.parameters:
            reasons.append(
                f"{opcode} carries no declared parameter and is not one of the "
                "profile's constant gates H, X, and CX"
            )
        else:
            declared = ", ".join(
                str(frequencies) for frequencies in schema.parameter_frequencies
            )
            pairs = max(len(schema.shift_rule(name)) for name in schema.parameters) // 2
            reasons.append(
                f"{opcode} declares frequencies {declared} and needs {pairs} "
                "evaluation pairs"
            )
    return "; ".join(reasons)
