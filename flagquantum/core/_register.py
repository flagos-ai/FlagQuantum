"""Circuit-local addressing for finite-dimensional quantum subsystems."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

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


@dataclass(frozen=True, slots=True)
class RegisterLayout:
    """Resolve physical labels in declaration order, most significant first."""

    registers: tuple[Register, ...]
    dimensions: tuple[int, ...]

    def axes(self, target: object) -> tuple[int, ...]:
        if isinstance(target, RegisterIndex):
            axes = self.axes(target.register)
            if type(target.index) is not int or not 0 <= target.index < len(axes):
                raise ValueError("register index out of range")
            return (axes[target.index],)
        if type(target) is int and 0 <= target < len(self.dimensions):
            return (target,)
        offset = 0
        for register in self.registers:
            if target is register or (
                isinstance(target, str) and register.name == target
            ):
                return tuple(range(offset, offset + register.size))
            offset += register.size
        raise ValueError(f"unknown register or subsystem {target!r}")

    def index(self, target: object) -> int:
        axes = self.axes(target)
        if len(axes) != 1:
            raise ValueError("index a multi-site register explicitly")
        return axes[0]

    def select(self, targets: object) -> tuple[int, ...]:
        items = targets if isinstance(targets, (list, tuple)) else (targets,)
        axes = tuple(i for item in items for i in self.axes(item))
        if not axes or len(set(axes)) != len(axes):
            raise ValueError("choose nonempty, disjoint subsystems")
        return axes

    def occupations(self, state: Mapping[Any, Any]) -> tuple[Any, ...]:
        levels: dict[int, Any] = {}
        for key, value in state.items():
            axes = self.axes(key)
            values = value if isinstance(value, (tuple, list)) else (value,)
            if len(axes) != len(values):
                raise ValueError("supply one level per register element")
            for axis, level in zip(axes, values, strict=True):
                if axis in levels:
                    raise ValueError("duplicate initial occupation")
                levels[axis] = level
        if len(levels) != len(self.dimensions):
            raise ValueError("missing initial occupation for a subsystem")
        return tuple(levels[i] for i in range(len(levels)))

    @property
    def labels(self) -> tuple[str, ...]:
        if not self.registers:
            return tuple(str(i) for i in range(len(self.dimensions)))
        names = []
        for i, r in enumerate(self.registers):
            label = r.name or f"register_{i}"
            names.extend(
                [label] if r.size == 1 else [f"{label}[{j}]" for j in range(r.size)]
            )
        return tuple(names)
