"""Compose library constructor adaptation with existing native value codecs."""

from flagquantum.core.types.registers import Register, RegisterType
from flagquantum.ecosystem.legacy.arithmetic_factories import arithmetic_factories
from flagquantum.ecosystem.legacy.word_factories import word_factories
from flagquantum.simulation.classical.components.register_codec import (
    encode_register_value,
)

from ..compiler.formats.component_library.resolution import ComponentFactory


def _constant_bits(dtype: RegisterType, value: object) -> tuple[int, ...]:
    return tuple(encode_register_value(Register("x", dtype), value))


def bitwise_library_factories() -> dict[str, ComponentFactory]:
    """Bind concrete interchange constants with the existing numerical codec.

    This boundary converts values to owned MSB patterns before Compiler builds
    typed word calls. It imports no source framework or provider constructor.
    """
    return word_factories(encode_constant=_constant_bits)


def arithmetic_library_factories() -> dict[str, ComponentFactory]:
    """Bind integer arithmetic constants through the same owned stored-value codec."""
    return arithmetic_factories(encode_constant=_constant_bits)
