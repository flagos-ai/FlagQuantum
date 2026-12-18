"""Collapse a same-qubit run of single-qubit gates into one exact instruction.

`pipeline` already removes identities, cancels self-inverse pairs, and adds up
adjacent rotations that share one opcode. None of those touch a run that *mixes*
opcodes, which is the shape most programs have: routing walks a `h` in between
two `rz` gates, a composed rotation lands as `x rz(0.4) x`, and four `t` gates
spell one `z`. This module folds such a run into the shortest sequence that
reproduces it, which is the reduction Qiskit's `Optimize1qGates` performs on its
`u1`/`u2`/`u3` basis.

Four properties make a fold admissible here.

**The fold is exact, including the global phase.** A run's product is
accumulated as a 2x2 matrix and the replacement is emitted from that matrix, so
the replacement equals the run entry for entry. Qiskit may drop a global phase
because its DAG carries `global_phase`; FlagQuantum IR has no such field, and
`examples/compiler_optimize` checks an optimization against a raw statevector, so
a fold here may not lose one. The emitted vocabulary is `u3`, `phase`, and `rz`:
`u3` is the universal single-qubit opcode of `OPERATOR_SCHEMAS`, and `phase` and
`rz` together carry any determinant that a bare `u3` cannot. See
`_convention_phase` for the two opcodes whose runtime matrix is not already in
the `U3` convention `one_qubit_synthesis` tabulates.

**A run is replaced only when the replacement is strictly shorter.** Equal
length is not a win, so a run of one gate and a run whose product needs as many
gates as it had are both left alone. That also makes the pass idempotent, which
`_optimize_to_fixed_point` relies on: folding a replacement again yields the same
instructions because the emission is a function of the product alone.

**A run that a single z-rotation/pulse basis already spells is left to that
basis.** `native_gate_legalization` lowers `u3` into the target's z-rotation and
pi/2 pulse, which costs up to five gates; a run already written as those two
opcodes would therefore come back longer than it started if it were re-spelled
here. `optimize` is target-independent and cannot see the target's basis, so it
declines the one case where its own vocabulary is the wrong one. The fold
targets the runs no single z-rotation/pulse basis can keep, which is where the
reduction is real. A run whose product is the identity is not re-spelled but
deleted, so this decline does not apply to it even when its opcodes spell one
pair; `_declines_vocabulary` states why and what that reaches.

**A declared target basis cannot be served here, and the reason is arithmetic.**
`Optimize1qGatesDecomposition` re-synthesizes each run straight into the target's
basis and folds the leftover phase into `dag.global_phase`. A pass here cannot do
that, and no amount of synthesis would let it: the determinant of a word over a
target's arity-1 gates is the product of its factors' determinants, so a word over
`{rz, sx, x}` — the three arity-1 gates of the `ibm-rz-sx-cx` snapshot — carries a
determinant whose argument lies in `{0, pi/2, pi, 3*pi/2}` degrees, while a run
containing `t`, `tdg`, `phase`, `u1`, or `u3` carries one outside that set. Such a
run has *no* exact word over that basis at any length. Measured over 4000 seeded
mixed runs drawn from all 18 declared arity-1 opcodes, a word that agrees only up
to a global phase exists for every run and is three gates shorter on mean, while
one that agrees entry for entry exists for 84 to 425 of them depending on the
pair. The gap between those two columns is exactly the phase the IR has nowhere to
put, which `benchmarks/compiler_one_qubit_decomposition.py` measures per basis and
pins in `tests/benchmark_contract/test_compiler_one_qubit_decomposition.py`.

That obstruction is already realized downstream, where `native_gate_legalization`
reaches a target basis through `one_qubit_synthesis`: its result is documented as
equal to the source up to one global phase, so it drops a phase the IR cannot
record. The smallest witness is two instructions — `h` then the basis's entangler
— and on `ibm-rz-sx-cx` the legalized statevector is the source's multiplied by
`exp(-i*pi/4)`, an amplitude gap of `0.541` that no fold of many gates could be
blamed for. Over 80 seeded entangled programs per basis, 77 or 78 of them shift
by a phase that is neither `1` nor `-1`. A global phase is unobservable, so no
measurement outcome changes; but this repository's own evidence instruments
compare statevectors directly, and the exactness policy of this module exists
precisely because that comparison is the acceptance test. The prerequisite is a
global-phase field on the program, which `flagquantum/core/ir.py` does not have and
which is a protected path. `docs/api-changes/FQ-IR-GLOBAL-PHASE-20261006.md`
records the proposal for it; until it lands, this pass's vocabulary is `u3`,
`phase`, and `rz`, and a caller's basis is reached by `native_gate_legalization`
after the fold rather than by the fold itself.

**No trainable angle is folded.** Composition reads numeric amplitudes, and a
trainable angle has no numeric value to read; the same reason
`one_qubit_synthesis` refuses to select a branch on one. A run that carries any
trainable angle is left to `pipeline.merge_adjacent_rotations`, which adds angles
with the caller's own objects and keeps them in the autograd graph.
"""

from __future__ import annotations

import cmath
import math
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from importlib import import_module
from typing import Any, cast

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.operators.schema import OPERATOR_SCHEMAS, canonical_opcode

from ..synthesis.rotations._static_angle import static_real_angle
from .canonicalization import _RUN_EDITS
from .one_qubit_synthesis import (
    _FIXED_EULER_ANGLES,
    _PARAMETERIZED_EULER_ANGLES,
    _PHASE_EPS,
    HALF_PI_PULSE_OPCODES,
    Z_ROTATION_OPCODES,
    _euler_scalar_phase,
    _has_small_component,
    _is_unitary,
    _synthesize_u3,
)

#: A 2x2 matrix of Python complex numbers, rows first.
Matrix = list[list[complex]]

_FlatMatrix = tuple[complex, complex, complex, complex]
_RustRunProduct = Callable[[list[_FlatMatrix]], _FlatMatrix]
_rust_run_product: _RustRunProduct | None
try:
    _rust = import_module(".._rust", __package__)
except ModuleNotFoundError as exc:
    if exc.name != "flagquantum.compiler._rust":
        raise
    _rust_run_product = None
else:
    _rust_run_product = cast(_RustRunProduct, _rust.multiply_one_qubit_run)

#: Every opcode `one_qubit_synthesis` tabulates a Euler triple for. This is the
#: declared single-qubit unitary set, and it is the set that can join a fold.
_EULER_ANGLES = frozenset(_FIXED_EULER_ANGLES) | frozenset(_PARAMETERIZED_EULER_ANGLES)

#: The general single-qubit opcode a folded run is emitted as.
_GENERAL_OPCODE = "u3"

#: The opcode that carries a determinant a z-rotation cannot, and the z-rotation
#: that carries the rest. Both are declared single-qubit unitary opcodes.
_PHASE_OPCODE = "phase"
_Z_ROTATION_OPCODE = "rz"

#: A rotation this small is float noise from composing the run rather than a
#: rotation the source asked for, so emitting it would spend a gate on nothing.
_ANGLE_EPS = 1.0e-15

_IDENTITY: Matrix = [[1.0 + 0.0j, 0.0j], [0.0j, 1.0 + 0.0j]]


def _convention_phase(opcode: str, params: Mapping[str, Any]) -> float:
    """The global phase the runtime matrix carries over the `U3` convention.

    `one_qubit_synthesis` tabulates a `U3(theta, phi, lam)` triple for every
    declared single-qubit unitary, and for fifteen of the eighteen opcodes that
    triple reproduces the runtime matrix exactly. Three disagree by a global
    phase, which matters here because this module may not drop one:

    ``rz(theta)`` is `exp(-i theta/2)` on one basis state where the same triple
    under `U3` is `phase(theta)`, and `sx` and `sxdg` carry the quarter-turn phase
    of the standard square-root-of-X matrix. `test_compilation_one_qubit_optimization.py`
    pins all three against the runtime gate table, which is the authority.
    """

    scalar = _euler_scalar_phase(opcode, params)
    return 0.0 if scalar is None else float(scalar)


def _u3_matrix(theta: float, phi: float, lam: float) -> Matrix:
    """`U3(theta, phi, lam)` under the convention `one_qubit_synthesis` uses."""

    cosine = math.cos(0.5 * theta)
    sine = math.sin(0.5 * theta)
    return [
        [complex(cosine), -cmath.exp(1j * lam) * sine],
        [cmath.exp(1j * phi) * sine, cmath.exp(1j * (phi + lam)) * cosine],
    ]


def _as_complex_matrix(matrix: Any) -> Matrix | None:
    """Return `matrix` as two rows of two complex numbers, or None."""

    try:
        rows = [[complex(entry) for entry in row] for row in matrix]
    except (TypeError, ValueError):
        return None
    if len(rows) != 2 or any(len(row) != 2 for row in rows):
        return None
    return rows


def _scalar_angle(value: Any) -> float | None:
    """`value` as one angle, or None when it is not exactly one angle.

    `static_real_angle` answers "does this value have a number",
    which a one-element array also does. This asks the narrower question a fold
    needs: is this value *the* angle. Only a true scalar passes; anything
    carrying a shape does not, however few elements it holds.
    """

    if type(value) is float:
        return value
    if getattr(value, "ndim", 0) != 0:
        return None
    return static_real_angle(value)


def _has_scalar_parameters(instruction: Instruction) -> bool:
    """Recognize readable named gates without forming a matrix during admission."""
    if instruction.matrix is not None:
        return False
    params = instruction.params
    opcode = canonical_opcode(instruction.name)
    schema = OPERATOR_SCHEMAS.get(opcode)
    if schema is None:
        return False
    required = schema.parameters
    return len(params) == len(required) and all(
        type(params.get(name)) in (float, int) for name in required
    )


def _instruction_matrix(instruction: Instruction) -> Matrix | None:
    """One single-qubit instruction's exact matrix, or None.

    None means the instruction cannot take part in a fold: it is not a declared
    single-qubit unitary, one of its angles is trainable and therefore has no
    number to compose with, or one of its angles is a batch of angles rather than
    one angle.
    """

    if instruction.matrix is not None:
        matrix = getattr(instruction.matrix, "tensor", instruction.matrix)
        if getattr(matrix, "requires_grad", False):
            return None
        return _as_complex_matrix(matrix)
    # Canonical built-in scalars cannot carry gradients or batch axes.
    # Use the same Euler convention without repeated scalar extraction.
    name = instruction.name
    params = instruction.params
    if type(name) is str and name in _EULER_ANGLES:
        if not params and name in _FIXED_EULER_ANGLES:
            angles = _FIXED_EULER_ANGLES[name]
        elif name in _PARAMETERIZED_EULER_ANGLES and all(
            type(value) is float for value in params.values()
        ):
            angles = _PARAMETERIZED_EULER_ANGLES[name](instruction)
        else:
            angles = None
        if angles is not None:
            scale = cmath.exp(1j * _convention_phase(name, params))
            matrix = _u3_matrix(*angles)
            return [[scale * entry for entry in row] for row in matrix]
    # A fold has to read the angles, where the passes beside it only have to add
    # them, so a batched parameter is refused here rather than left to the
    # runtime. Reading the single element of a matrix of angles would turn a
    # program the runtime refuses into one that runs with one row broadcast to
    # every batch entry -- a silent result change, not a simplification.
    if any(_scalar_angle(value) is None for value in instruction.params.values()):
        return None
    opcode = canonical_opcode(instruction.name)
    angles = _FIXED_EULER_ANGLES.get(opcode)
    if angles is not None and instruction.params:
        return None
    if angles is None:
        source = _PARAMETERIZED_EULER_ANGLES.get(opcode)
        if source is None:
            return None
        angles = source(instruction)
    numbers = tuple(_scalar_angle(angle) for angle in angles)
    if any(number is None for number in numbers):
        return None
    scale = cmath.exp(1j * _convention_phase(opcode, instruction.params))
    matrix = _u3_matrix(*(float(number) for number in numbers))  # type: ignore[arg-type]
    return [[scale * entry for entry in row] for row in matrix]


def _matmul(left: Matrix, right: Matrix) -> Matrix:
    """The product that applies `right` first."""

    return [
        [
            left[row][0] * right[0][column] + left[row][1] * right[1][column]
            for column in range(2)
        ]
        for row in range(2)
    ]


def _run_product(instructions: list[Instruction]) -> Matrix | None:
    """The exact product of one run, or None when any instruction is unreadable."""

    product = _IDENTITY
    for instruction in instructions:
        matrix = _instruction_matrix(instruction)
        if matrix is None:
            return None
        product = _matmul(matrix, product)
    return product


def _split_anchor(matrix: Matrix) -> tuple[float, Matrix]:
    """The trailing z-rotation and the `U3` remainder of one unitary.

    Every unitary factors as ``RZ(anchor) U3(theta, phi, lam)``: the anchor is
    the phase of the leading entry, which a `U3` leaves real and non-negative.
    An anti-diagonal matrix has no leading entry to read, which is exactly the
    case `U3` covers with `theta = pi`, so the anchor is zero there.
    """

    leading = matrix[0][0]
    if abs(leading) < _PHASE_EPS:
        return 0.0, matrix
    phase = cmath.phase(leading)
    return (
        -2.0 * phase,
        [
            [
                cmath.exp(-1j * phase) * matrix[0][0],
                cmath.exp(-1j * phase) * matrix[0][1],
            ],
            [
                cmath.exp(1j * phase) * matrix[1][0],
                cmath.exp(1j * phase) * matrix[1][1],
            ],
        ],
    )


def _u3_angles(matrix: Matrix) -> tuple[float, float, float]:
    """The `U3` triple of a matrix whose leading entry is real and non-negative.

    The two off-diagonal entries give the polar angle and the two azimuths. A
    diagonal matrix has no off-diagonal entry to read an azimuth from — whatever
    survives there is float noise from composing the run — so it is recognized by
    its polar angle and reads the single remaining azimuth off the trailing
    entry instead. Summing the azimuths is what makes the two branches agree, so
    the threshold is on the polar angle rather than on the noise itself.
    """

    leading = matrix[0][0]
    top_right = matrix[0][1]
    bottom_left = matrix[1][0]
    if abs(bottom_left) < _PHASE_EPS and abs(top_right) < _PHASE_EPS:
        return 0.0, 0.0, cmath.phase(matrix[1][1])
    theta = 2.0 * math.atan2(abs(bottom_left), abs(leading))
    phi = cmath.phase(bottom_left)
    lam = cmath.phase(-top_right) if abs(top_right) >= _PHASE_EPS else -phi
    return theta, phi, lam


def _emit(
    matrix: Matrix, *, qubit: int, metadata: Mapping[str, Any]
) -> tuple[Instruction, ...]:
    """The shortest exact sequence over `u3`, `phase`, and `rz` for one matrix."""

    anchor, remainder = _split_anchor(matrix)
    theta, phi, lam = _u3_angles(remainder)
    emitted: list[Instruction] = []
    if theta != 0.0:
        emitted.append(
            Instruction(
                _GENERAL_OPCODE,
                (qubit,),
                params={"theta": theta, "phi": phi, "lbd": lam},
                metadata=metadata,
            )
        )
    elif abs(phi + lam) > _ANGLE_EPS:
        emitted.append(
            Instruction(
                _PHASE_OPCODE,
                (qubit,),
                params={"theta": phi + lam},
                metadata=metadata,
            )
        )
    if abs(anchor) > _ANGLE_EPS:
        emitted.append(
            Instruction(
                _Z_ROTATION_OPCODE,
                (qubit,),
                params={"theta": anchor},
                metadata=metadata,
            )
        )
    return tuple(emitted)


def _is_foldable(instruction: Instruction) -> bool:
    """Whether one instruction is a single-qubit unitary that could join a fold.

    False for anything else — a wider gate, a measurement, a barrier, an opcode
    no Euler table covers, or a carried matrix that is not unitary — and such an
    instruction *ends* the run on each qubit it touches rather than joining it.

    The unitarity test is what keeps a carried operand exact. `_emit` spells a
    matrix as `u3`, `phase`, and `rz`, which carry magnitudes and phases and
    nothing else, so the fold can reproduce a unitary's action and only that; a
    non-unitary operand folded together with its neighbours comes back as the
    unitary nearest to the product rather than as the product. Measured on `x`,
    `h`, then the shear `[[1, 0.5], [0, 1]]`: the fold replaced the shear with
    `u3(2.2143, 3.1416, -3.1416)` and moved the state from
    `(+0.3536, -0.7071)` to `(+0.4472, -0.8944)` — a normalised vector, and the
    wrong one. Declining leaves the instruction the runtime already executes
    faithfully, and only the run it was in stays unfolded.
    """

    if len(instruction.wires) != 1 or _has_small_component(instruction):
        return False
    if instruction.matrix is not None:
        matrix = _instruction_matrix(instruction)
        return matrix is not None and _is_unitary(matrix)
    return canonical_opcode(instruction.name) in _EULER_ANGLES


def _single_basis_pair(instructions: list[Instruction]) -> tuple[str, str] | None:
    """The one z-rotation/pulse pair a run is entirely spelled in, or None.

    The pair is what `native_gate_legalization` lowers a `u3` into, so a run that
    already matches one is the case this module declines: re-spelling it here
    would only make the target's own lowering put it back. Over eighty circuits
    spelled in `rz` and `sx`, folding them took the intermediate program from 758
    to 371 gates while the target-legal output grew from 758 to 902 — the fold
    was undone by the lowering, at a 19% cost.

    That reason needs a replacement to re-spell, so this answers only half the
    question; `_declines_vocabulary` is the rule, and it is what `_fold_run`
    consults.
    """

    opcodes = [canonical_opcode(item.name) for item in instructions]
    if any(item.matrix is not None for item in instructions):
        return None
    if any(
        opcode not in Z_ROTATION_OPCODES + HALF_PI_PULSE_OPCODES for opcode in opcodes
    ):
        return None
    z_rotations = {opcode for opcode in opcodes if opcode in Z_ROTATION_OPCODES}
    pulses = {opcode for opcode in opcodes if opcode in HALF_PI_PULSE_OPCODES}
    if not pulses or len(z_rotations) > 1 or len(pulses) > 1:
        return None
    return next(iter(z_rotations), _Z_ROTATION_OPCODE), next(iter(pulses))


def _declines_vocabulary(
    instructions: list[Instruction], replacement: tuple[Instruction, ...]
) -> bool:
    """Whether the vocabulary decline applies to this run and this replacement.

    The decline exists because `native_gate_legalization` re-spells a folded `u3`
    back into the run it came from, so folding a run a target already publishes
    loses more downstream than it saves here. A replacement with no gates is not a
    re-spelling of the run but the run's deletion: the run's product *is* the
    identity, and a lowering has nothing to put back. The decline therefore does
    not apply, and the run is deleted rather than left standing.

    Deleting is the direction that needs evidence, so it is measured from both
    sides. Over the declared single-qubit unitary opcodes, sweeping runs of two to
    four gates, 291 runs have a product that emits nothing and were left standing
    only because their opcodes spell one z-rotation/pulse pair — `sx sx sx sx`
    among them, exact to 0.000e+00 — and the worst distance from the identity over
    those 291 is 7.348e-16, which is the float noise `_emit` already accepts on
    every run it folds. On the other side, a 60000-run dense sweep over the same
    opcodes deletes 1376 runs and every one of them is within 7.071e-13 of the
    identity, while the 331 runs whose product is `-I` are all written back as a
    rotation instead.
    """

    if not replacement:
        return False
    return _single_basis_pair(instructions) is not None


def _fold_run(
    instructions: list[Instruction],
    *,
    preserve_u3: bool = False,
    product: Matrix | None = None,
) -> tuple[Instruction, ...] | None:
    """The exact replacement of one same-qubit run, or None to leave it.

    Decline a replacement that is not shorter, changes its permitted vocabulary,
    or loses a resolvable component during Euler extraction. The traversal may
    supply the product it already accumulated with the same matrix reader and
    multiplication order; reconstruction still validates every replacement.
    """

    if product is None:
        product = _run_product(instructions)
    if product is None:
        return None
    replacement = _emit(
        product,
        qubit=instructions[0].wires[0],
        metadata=instructions[0].metadata,
    )
    if preserve_u3 and all(item.name == "u3" for item in instructions):
        # Preserve an already universal U vocabulary through Runtime's normal
        # optimization; a legal CX/U target must not acquire phase/RZ leaves.
        converted: list[Instruction] = []
        for item in replacement:
            leaves = _synthesize_u3(item)
            if leaves is None:
                return None
            converted.extend(leaves)
        replacement = tuple(converted)
    if len(replacement) >= len(instructions):
        return None
    if _declines_vocabulary(instructions, replacement):
        return None
    reconstructed = _run_product(list(replacement))
    assert reconstructed is not None
    # Euler extraction can amplify roundoff on small pivots. Retain the source
    # when reconstruction loses a resolvable component or absolute phase;
    # repeated short folds otherwise amplify that loss across a program.
    if any(
        abs(product[row][column] - reconstructed[row][column]) > 8 * math.ulp(1.0)
        for row in range(2)
        for column in range(2)
    ):
        return None
    return replacement


def collapse_one_qubit_runs(ir: CircuitIR) -> CircuitIR:
    """Collapse each same-qubit run of single-qubit gates into one exact sequence.

    A run is maximal: it ends at a gate that shares the qubit, and it continues
    across gates on other qubits, which commute with it. The replacement is
    written at the run's own positions, so the emitted gates keep their order on
    the qubit and land in the same place in program order.

    A run is left untouched when it carries a trainable angle, when a single
    z-rotation/pulse vocabulary already spells it and the replacement has gates
    in it, or when folding it would not be strictly shorter. A wider gate, a
    measurement, or a barrier ends the run instead of joining it, so the gates on
    either side of one still fold.
    """

    preserve_u3 = all(instruction.name in {"u3", "cx"} for instruction in ir)
    edits = _RUN_EDITS.get()
    # A maximal run cannot absorb a neighbour when folded: its boundaries
    # are nonmembers on that qubit and are never rewritten by this pass.
    # Changing the global U3 vocabulary can affect unedited runs too.
    local = (
        edits.runs
        if edits is not None and edits.folded is ir and edits.preserve_u3 == preserve_u3
        else None
    )
    output: list[Instruction | None] | None = None
    written: list[list[int]] = []
    deleted: list[int] = []
    # Only open runs retain a product. Completed runs are written back at their
    # original positions, so spectator qubits and entanglers keep their order.
    open_runs: dict[int, tuple[list[int], list[Matrix]]] = {}

    def close(qubits: Iterable[int]) -> None:
        nonlocal output
        for touched in qubits:
            pending = open_runs.pop(touched, None)
            if pending is None:
                continue
            positions, matrices = pending
            if len(positions) < 2:
                continue
            if _rust_run_product is None:
                product = _IDENTITY
                for matrix in matrices:
                    product = _matmul(matrix, product)
            else:
                a, b, c, d = _rust_run_product(
                    [(row0[0], row0[1], row1[0], row1[1]) for row0, row1 in matrices]
                )
                product = [[a, b], [c, d]]
            replacement = _fold_run(
                [ir.instructions[position] for position in positions],
                preserve_u3=preserve_u3,
                product=product,
            )
            if replacement is None:
                continue
            if output is None:
                output = list(ir.instructions)
            if edits is not None:
                if replacement:
                    written.append(positions[: len(replacement)])
                deleted.extend(positions[len(replacement) :])
            for offset, instruction in enumerate(replacement):
                output[positions[offset]] = instruction
            for position in positions[len(replacement) :]:
                output[position] = None

    # The first sweep has one region in program order. Later regions
    # contain only replacements and never cross a surviving boundary.
    regions: Iterable[Sequence[int]] = (range(len(ir)),) if local is None else local
    instructions = ir.instructions
    for region in regions:
        if local is not None and len(region) < 2:
            continue
        for position in region:
            instruction = instructions[position]
            if not _is_foldable(instruction):
                close(instruction.wires)
                continue
            wire = instruction.wires[0]
            pending = open_runs.get(wire)
            if pending is None and _has_scalar_parameters(instruction):
                # Singletons never reach _fold_run. Materialize the first factor
                # only when another readable gate joins this run.
                open_runs[wire] = [position], []
                continue
            matrix = _instruction_matrix(instruction)
            if matrix is None:
                close(instruction.wires)
                continue
            if pending is None:
                open_runs[wire] = [position], [matrix]
            else:
                positions, matrices = pending
                if not matrices:
                    first = _instruction_matrix(ir.instructions[positions[0]])
                    assert first is not None
                    matrices.append(first)
                positions.append(position)
                matrices.append(matrix)

        close(tuple(open_runs))
    if output is None:
        return ir
    folded = replace(
        ir, instructions=tuple(item for item in output if item is not None)
    )
    if edits is not None:
        # Runs can interleave across qubits. Count holes before each emitted
        # gate, independent of the order in which the runs closed.
        deleted.sort()
        edits.runs = tuple(
            tuple(i - bisect_left(deleted, i) for i in run) for run in written
        )
        edits.preserve_u3 = preserve_u3
        edits.folded = folded
        edits.spectators_checked = edits.identity_checked is ir
        edits.identity_checked = None
    return folded
