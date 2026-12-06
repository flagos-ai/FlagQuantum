"""Decode the verified numeric declarations of synthesized register readouts."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from types import MappingProxyType

from flagquantum.runtime.results.readout import Distribution


def decode_numeric_distribution(
    raw: Distribution,
    registers: Sequence[str],
    formats: Mapping[str, tuple[bool, int]],
    register_qubits: Mapping[str, tuple[int, ...]],
) -> Mapping[tuple[Fraction, ...], float]:
    """Convert packed outcomes to exact signed and scaled values."""
    values = {}
    for key, probability in raw.items():
        decoded = []
        for name, word in zip(registers, key, strict=True):
            signed, fraction = formats[name]
            width = len(register_qubits[name])
            integer = word - (1 << width) if signed and word >> (width - 1) else word
            decoded.append(Fraction(integer, 1 << fraction))
        values[tuple(decoded)] = probability
    return MappingProxyType(values)
