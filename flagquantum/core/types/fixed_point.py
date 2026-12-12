"""Fixed-point register metadata and shape validation."""

from __future__ import annotations

from flagquantum.core.types.registers import RegisterType
from flagquantum.core.value_math import SymbolicInt as RegisterWidth
from flagquantum.core.value_parameters import is_symbolic_value


def validate_fixed_point_parameters(
    width: RegisterWidth,
    fractional_width: RegisterWidth,
    *,
    signed: bool = False,
    width_label: str = "bitsize",
    encoding_label: str = "Fxp",
) -> None:
    """Preserve source shape checks with the constructor's diagnostic context."""
    if not is_symbolic_value(width) and width == 1 and signed:
        raise ValueError(f"{width_label} must be > 1.")
    if not is_symbolic_value(width) and not is_symbolic_value(fractional_width):
        if signed and width == fractional_width:
            raise ValueError(
                f"num_frac must be less than bitsize if the {encoding_label} is signed."
            )
        if width < fractional_width:
            raise ValueError("bitsize must be >= num_frac.")


def fixed_point_register_type(
    width: RegisterWidth, fractional_width: RegisterWidth, signed: bool = False
) -> RegisterType:
    """Construct quantum fixed-point metadata with the source eager shape checks."""
    validate_fixed_point_parameters(
        width,
        fractional_width,
        signed=signed,
        width_label="num_qubits",
        encoding_label="fixed-point register",
    )
    return RegisterType(
        "fixed_point",
        width,
        parameters=(("fractional_width", fractional_width), ("signed", signed)),
    )


def classical_fixed_point_register_type(
    width: RegisterWidth, fractional_width: RegisterWidth, signed: bool = False
) -> RegisterType:
    """Preserve classical storage identity and the source fixed-point checks."""
    validate_fixed_point_parameters(
        width,
        fractional_width,
        signed=signed,
        width_label="num_qubits",
        encoding_label="fixed-point register",
    )
    return RegisterType(
        "fixed_point",
        0,
        width,
        parameters=(
            ("storage", "classical"),
            ("fractional_width", fractional_width),
            ("signed", signed),
        ),
    )
