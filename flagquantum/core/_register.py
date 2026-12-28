"""Circuit-local addressing for finite-dimensional quantum subsystems."""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import ValidationError


@dataclass(frozen=True, slots=True, eq=False)
class Register:
    """A group of equal-dimensional subsystems, identified by object identity.

    A register may appear in different circuits at different offsets.
    Names are optional labels and must be unique within a circuit.
    """

    size: int
    dim: int = 2
    name: str | None = None

    def __post_init__(self) -> None:
        if type(self.size) is not int or self.size < 1:
            raise ValidationError("Register size must be a positive integer")
        if type(self.dim) is not int or self.dim < 2:
            raise ValidationError("Register dim must be an integer >= 2")
        if self.name is not None and (
            not isinstance(self.name, str) or not self.name.strip()
        ):
            raise ValidationError("Register name must be a nonempty string")

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> RegisterIndex:
        if type(index) is not int:
            raise TypeError("Register index must be an integer")
        if not 0 <= index < self.size:
            raise IndexError("Register index out of range")
        return RegisterIndex(self, index)


@dataclass(frozen=True, slots=True)
class RegisterIndex:
    """An operand whose global index is determined by the receiving circuit."""

    register: Register
    index: int


def register_layout(
    registers: tuple[Register, ...],
) -> tuple[tuple[int, ...], dict[Register, int]]:
    offsets: dict[Register, int] = {}
    names: set[str] = set()
    dimensions: list[int] = []
    for register in registers:
        if not isinstance(register, Register):
            raise TypeError(
                "Circuit positional register arguments must all be Registers"
            )
        if register in offsets:
            raise ValidationError("Cannot add the same register twice")
        if register.name is not None:
            if register.name in names:
                raise ValidationError(f"Duplicate register name: {register.name!r}")
            names.add(register.name)
        offsets[register] = len(dimensions)
        dimensions.extend([register.dim] * register.size)
    return tuple(dimensions), offsets
