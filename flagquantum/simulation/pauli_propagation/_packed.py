"""Bit-sliced Clifford conjugation across independent Pauli observables."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .clifford import _ADJOINT_TABLES

if TYPE_CHECKING:
    import numpy as np

# Each letter is x + 2*z. Two-letter tables use the first qubit in the low bits.
# A single-qubit gate leaves the second pair of bits unchanged.
_ALPHABET = "IXZY"
_CODES = bytes.maketrans(b"IXZY", bytes(range(4)))
_LETTERS = bytes.maketrans(bytes(range(4)), b"IXZY")
Steps = tuple[tuple[str, tuple[int, ...]], ...]


def _table(gate: str) -> bytes:
    local = _ADJOINT_TABLES[gate]
    result = bytearray()
    for index in range(16):
        a, b = _ALPHABET[index & 3], _ALPHABET[index >> 2]
        if len(local) == 4:
            first, phase = local[a]
            second = b
        else:
            pair, phase = local[a + b]
            first, second = pair[0], pair[1]
        result.append(
            _ALPHABET.index(first) | _ALPHABET.index(second) << 2 | phase << 3
        )
    return bytes(result)


TABLES = {gate: _table(gate) for gate in _ADJOINT_TABLES}


def _polynomials(table: bytes) -> tuple[tuple[int, ...], ...]:
    """Convert each output truth table to XORs of products of input bits."""

    coeff = list(table)
    for bit in (1, 2, 4, 8):
        for mask in range(16):
            if mask & bit:
                coeff[mask] ^= coeff[mask ^ bit]
    # Clifford X/Z outputs are linear. Only the sign needs higher products.
    assert coeff[0] == 0
    assert all(not (c & 15) for m, c in enumerate(coeff) if m & (m - 1))
    return tuple(
        tuple(m for m, c in enumerate(coeff) if c & bit) for bit in (1, 2, 4, 8, 16)
    )


_RULES = {gate: _polynomials(table) for gate, table in TABLES.items()}


def encode(labels: tuple[str, ...], width: int) -> np.ndarray:
    """Return a qubit-major view, one byte per local Pauli."""

    import numpy as np

    data = "".join(labels).encode("ascii").translate(_CODES)
    return np.frombuffer(data, dtype=np.uint8).reshape(len(labels), width).T


def decode(codes: np.ndarray) -> list[str]:
    """Restore qubit order and split the contiguous output into observables."""

    import numpy as np

    raw = np.ascontiguousarray(codes.T).tobytes()
    text = raw.translate(_LETTERS).decode("ascii")
    width = codes.shape[0]
    return [text[i : i + width] for i in range(0, len(text), width)]


def _linear(terms: tuple[int, ...], bits: list[int]) -> int:
    value = bits[terms[0]]
    for term in terms[1:]:
        value ^= bits[term]
    return value


def propagate(steps: Steps, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use arbitrary-width integers to process every observable in parallel."""

    import numpy as np

    width, count = codes.shape
    packed = np.packbits(np.stack((codes & 1, codes >> 1)), axis=2)
    x, z = [[int.from_bytes(row, "little") for row in plane] for plane in packed]
    sign = 0
    bits = [0] * 16
    for gate, wires in reversed(steps):
        a = wires[0]
        bits[1], bits[2] = x[a], z[a]
        if len(wires) == 2:
            b = wires[1]
            bits[4], bits[8] = x[b], z[b]
        xa, za, xb, zb, negative = _RULES[gate]
        for term in negative:
            low = term & -term
            product = bits[low]
            rest = term ^ low
            while rest:
                low = rest & -rest
                product &= bits[low]
                rest ^= low
            sign ^= product
        x[a], z[a] = _linear(xa, bits), _linear(za, bits)
        if len(wires) == 2:
            x[b], z[b] = _linear(xb, bits), _linear(zb, bits)
    stride = packed.shape[2]
    raw = b"".join(word.to_bytes(stride, "little") for word in (*x, *z, sign))
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(2 * width + 1, stride)
    out = np.unpackbits(rows, axis=1, count=count)
    return out[:width] | (out[width:-1] << 1), out[-1]
