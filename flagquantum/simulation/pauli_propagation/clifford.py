"""Exact Clifford conjugation of tracked Pauli strings."""

# The Pauli algebra the readout entry point works in. A tracked Pauli is one
# letter per qubit plus a single `i`-power, so `i**phase * letters` is the
# operator; the letters alone would lose every sign, because `X Z = -i Y`. The
# product table is written out rather than generated from a closed form so a
# reader can check each row against `X Z = -i Y` and `Z X = i Y`.
_PAULI_PRODUCTS: dict[tuple[str, str], tuple[str, int]] = {
    ("I", "I"): ("I", 0),
    ("I", "X"): ("X", 0),
    ("I", "Y"): ("Y", 0),
    ("I", "Z"): ("Z", 0),
    ("X", "I"): ("X", 0),
    ("X", "X"): ("I", 0),
    ("X", "Y"): ("Z", 1),
    ("X", "Z"): ("Y", 3),
    ("Y", "I"): ("Y", 0),
    ("Y", "X"): ("Z", 3),
    ("Y", "Y"): ("I", 0),
    ("Y", "Z"): ("X", 1),
    ("Z", "I"): ("Z", 0),
    ("Z", "X"): ("Y", 1),
    ("Z", "Y"): ("X", 3),
    ("Z", "Z"): ("I", 0),
}

# A Clifford gate conjugates each single-qubit generator into a Pauli, so four
# images describe it completely: `X` and `Z` on each qubit of its support, in
# support order, each as `(letters, i-power)`. A one-qubit gate uses the first two
# images and its support is one qubit long, so the last two are never read. A
# two-letter image is read onto the support in order. `CX` sends `X_a` to
# `X_a X_b` and `Z_b` to `Z_a Z_b`, which is why the control's `Z` is the one that
# is left alone.
_CLIFFORD_IMAGES: dict[str, tuple[tuple[str, int], ...]] = {
    "I": (("X", 0), ("Z", 0), ("X", 0), ("Z", 0)),
    "X": (("X", 0), ("Z", 2), ("X", 0), ("Z", 2)),
    "Y": (("X", 2), ("Z", 2), ("X", 2), ("Z", 2)),
    "Z": (("X", 2), ("Z", 0), ("X", 2), ("Z", 0)),
    "H": (("Z", 0), ("X", 0), ("Z", 0), ("X", 0)),
    "S": (("Y", 0), ("Z", 0), ("Y", 0), ("Z", 0)),
    "S_DAG": (("Y", 2), ("Z", 0), ("Y", 2), ("Z", 0)),
    "SQRT_X": (("X", 0), ("Y", 2), ("X", 0), ("Y", 2)),
    "SQRT_X_DAG": (("X", 0), ("Y", 0), ("X", 0), ("Y", 0)),
    "CX": (("XX", 0), ("ZI", 0), ("IX", 0), ("ZZ", 0)),
    "CZ": (("XZ", 0), ("ZI", 0), ("ZX", 0), ("IZ", 0)),
    "CY": (("XY", 0), ("ZI", 0), ("ZX", 0), ("ZZ", 0)),
    # iSWAP = SWAP CZ (S tensor S). Its inverse replaces S with S_DAG.
    "ISWAP": (("ZY", 0), ("IZ", 0), ("YZ", 0), ("ZI", 0)),
    "ISWAP_DAG": (("ZY", 2), ("IZ", 0), ("YZ", 2), ("ZI", 0)),
    "SWAP": (("IX", 0), ("IZ", 0), ("XI", 0), ("ZI", 0)),
}

# The gates whose inverse is a different gate. Every other gate in
# `_GATE_NAMES` is its own inverse, which is why this table is not a mirror of
# the image table.
_ADJOINT_GATES: dict[str, str] = {
    "ISWAP": "ISWAP_DAG",
    "ISWAP_DAG": "ISWAP",
    "S": "S_DAG",
    "S_DAG": "S",
    "SQRT_X": "SQRT_X_DAG",
    "SQRT_X_DAG": "SQRT_X",
}


def _multiply_paulis(
    letters: str,
    phase: int,
    image: str,
    image_phase: int,
) -> tuple[str, int]:
    """Return the product of two tensor-product Paulis as letters and `i`-power."""

    product: list[str] = []
    total = phase + image_phase
    for one, two in zip(letters, image, strict=True):
        letter, power = _PAULI_PRODUCTS[(one, two)]
        product.append(letter)
        total += power
    return "".join(product), total % 4


def _conjugate_step(
    gate: str,
    support: tuple[int, ...],
    letters: str,
    phase: int,
) -> tuple[str, int]:
    """Return the tracked Pauli after one Clifford gate is pushed across it.

    Only the gate's own support changes. `G P G^dagger` is the product of the
    images of the tracked letters on that support, because `G^dagger G` is the
    identity and a letter outside the support is conjugated to itself. `Y` is
    `i * X * Z`, so a tracked `Y` contributes a factor of `i` of its own on top
    of both of its images. Reading the tracked letters directly is what makes the
    walk cost one step per instruction rather than one per qubit.
    """

    images = _CLIFFORD_IMAGES[gate]
    tracked = "".join(letters[wire] for wire in support)
    conjugated = "I" * len(support)
    conjugated_phase = 0
    for position, letter in enumerate(tracked):
        if letter in "XY":
            conjugated, conjugated_phase = _multiply_paulis(
                conjugated, conjugated_phase, *images[2 * position]
            )
        if letter in "ZY":
            conjugated, conjugated_phase = _multiply_paulis(
                conjugated, conjugated_phase, *images[2 * position + 1]
            )
        if letter == "Y":
            conjugated_phase += 1
    updated = list(letters)
    for offset, wire in enumerate(support):
        updated[wire] = conjugated[offset]
    return "".join(updated), (phase + conjugated_phase) % 4


def _adjoint_table(gate: str) -> dict[str, tuple[str, int]]:
    """Derive all four or sixteen local transitions from the generator images."""

    adjoint = _ADJOINT_GATES.get(gate, gate)
    if len(_CLIFFORD_IMAGES[gate][0][0]) == 1:
        return {a: _conjugate_step(adjoint, (0,), a, 0) for a in "IXYZ"}
    return {
        a + b: _conjugate_step(adjoint, (0, 1), a + b, 0)
        for a in "IXYZ"
        for b in "IXYZ"
    }


_ADJOINT_TABLES = {gate: _adjoint_table(gate) for gate in _CLIFFORD_IMAGES}


def _propagate_adjoint(
    instructions: tuple[tuple[str, tuple[int, ...]], ...], letters: str
) -> tuple[str, int]:
    """Compute U† P U in linear time in the register width plus gate count."""

    tracked = list(letters)
    phase = 0
    for gate, support in reversed(instructions):
        a = support[0]
        first = tracked[a]
        # The local identity is fixed by every Clifford, even on entangled qubits.
        if len(support) == 1:
            if first == "I":
                continue
            tracked[a], power = _ADJOINT_TABLES[gate][first]
        else:
            b = support[1]
            second = tracked[b]
            if first == second == "I":
                continue
            pair, power = _ADJOINT_TABLES[gate][first + second]
            tracked[a], tracked[b] = pair[0], pair[1]
        phase ^= power  # Hermitian local images contribute only 0 or 2.
    return "".join(tracked), phase
