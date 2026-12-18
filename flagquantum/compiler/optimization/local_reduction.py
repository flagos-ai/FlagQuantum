"""Fuse exact local reductions before the more expensive matrix passes."""

from dataclasses import replace
from importlib.util import find_spec
from math import pi

from ...core.ir.circuit import CircuitIR, Instruction
from .one_qubit_optimization import collapse_one_qubit_runs
from .one_qubit_synthesis import is_identity_one_qubit
from .two_qubit_optimization import collapse_two_qubit_blocks

# Only this bound alphabet can be replayed without invoking another
# device synthesis pass. Limit the size of optional compilation records.
_DIRECT_GATES = frozenset(
    {"x", "y", "z", "h", "s", "sdg", "cx", "cz", "cy", "rx", "ry", "rz", "rxx", "ryy"}
)
_SOURCE_LIMIT = 256


def reduce_phase_layers(source: CircuitIR) -> CircuitIR | None:
    """Fold Hadamard layers with positive dyadic controlled phases.

    Each pair has two CXs separated by a nonzero target phase. Only the
    control phases commute through those CXs. Keep the original phase gates
    and use the ordinary pass implementations for both numerical rewrites.
    A final reversal has alternating CX directions on disjoint pairs.
    """
    if (
        source.measurements
        or source.observables
        or "routing" in source.metadata
        or not 2 <= source.n_wires <= 16
        or find_spec("flagquantum.compiler._rust") is None
    ):
        return None
    n = source.n_wires
    size = n + 5 * n * (n - 1) // 2
    if len(source) not in (size, size + 3 * (n // 2)):
        return None
    ops = source.instructions
    if any(op.matrix is not None or op.metadata for op in ops):
        return None
    wires = []
    index = 0
    for remaining in reversed(range(n)):
        gate = ops[index]
        if gate.name != "h" or gate.params or len(gate.wires) != 1:
            return None
        wires.append(gate.wires[0])
        index += 1 + 5 * remaining
    if set(wires) != set(range(n)):
        return None
    index = 0
    for j, control in enumerate(wires):
        index += 1
        for distance, target in enumerate(wires[j + 1 :], 1):
            left, right, first, inverse, second = ops[index : index + 5]
            angle = pi / (2 ** (distance + 1))
            for op, wire, theta in (
                (left, control, angle),
                (right, target, angle),
                (inverse, target, -angle),
            ):
                if (
                    op.name != "phase"
                    or op.wires != (wire,)
                    or len(op.params) != 1
                    or type(op.params.get("theta")) is not float
                    or op.params["theta"] != theta
                ):
                    return None
            for cx in (first, second):
                if cx.name != "cx" or cx.wires != (control, target) or cx.params:
                    return None
            index += 5
    for k, op in enumerate(ops[index:]):
        pair = (wires[k // 3], wires[-1 - k // 3])
        if k % 3 == 1:
            pair = pair[::-1]
        if op.name != "cx" or op.params or op.wires != pair:
            return None
    from .commutation_cancellation import merge_commuting_rotations

    return collapse_one_qubit_runs(merge_commuting_rotations(source))


def reduce_bound_source(
    source: CircuitIR, *, compact: bool = False, capture_source: bool = False
) -> CircuitIR | None:
    """Restrict the native word to canonical scalars without external effects."""
    if (
        source.measurements
        or source.observables
        or "routing" in source.metadata
        or not source.instructions
        or find_spec("flagquantum.compiler._rust") is None
    ):
        return None
    from .._rust import compact_phase_word, reduce_bound_word, reduce_local_word

    word: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = []
    for op in source:
        if op.matrix is not None or op.metadata or op.name == "opaque":
            return None
        if op.params:
            if len(op.params) != 1 or type(op.params.get("theta")) is not float:
                return None
            word.append((op.name, op.wires, (op.params["theta"],)))
        else:
            word.append((op.name, op.wires, ()))
    if (
        capture_source
        and compact
        and len(word) <= _SOURCE_LIMIT
        and any(len(wires) == 2 for _, wires, _ in word)
        and all(name in _DIRECT_GATES for name, _, _ in word)
    ):
        source = replace(
            source, metadata={**source.metadata, "local_source_word": tuple(word)}
        )
    if compact and any(name == "rz" for name, _, _ in word):
        phase_edits = compact_phase_word(source.n_wires, word)
        if phase_edits:
            from .canonicalization import merge_self_inverse
            from .pipeline import _optimize_to_fixed_point

            # A closed parity network leaves only diagonal terms separated
            # by H, X and SWAP. Recheck boundaries after dropping identities.
            candidate = _apply_edits(source, phase_edits)
            singles = collapse_one_qubit_runs(candidate)
            if (
                not _phase_overlap(singles)
                and len(merge_self_inverse(singles)) == len(singles)
                and len(collapse_two_qubit_blocks(singles)) == len(singles)
            ):
                return singles
            return _optimize_to_fixed_point(candidate, 2)
    result = reduce_bound_word(source.n_wires, word, compact)
    if result is None:
        return None
    reduced, edits = result
    if len(reduced) != len(source):
        survivors = []
        for index, theta in reduced:
            op = source.instructions[index]
            if theta is not None and theta != op.params["theta"]:
                op = replace(op, params={"theta": theta})
            survivors.append(op)
        source = replace(source, instructions=tuple(survivors))
    if edits:
        return _finish_standard(_apply_edits(source, edits))
    if _isolated_real_controls(source):
        return source
    # Run matrix synthesis once. A newly formed U3 is a barrier for the
    # local rules. Recheck the smaller word for cancellations exposed by
    # dropped gates before accepting it as a fixed point.
    singles = collapse_one_qubit_runs(source)
    if len(singles) != len(source):
        check = []
        for op in singles:
            if op.name == "u3":
                if is_identity_one_qubit(op):
                    return None
                check.append(("opaque", op.wires, ()))
            else:
                check.append((op.name, op.wires, tuple(op.params.values())))
        verified = reduce_local_word(source.n_wires, check)
        if verified is None or len(verified) != len(check):
            return None
    pairs = collapse_two_qubit_blocks(singles)
    if len(pairs) != len(singles):
        return None
    return singles


def _apply_edits(
    source: CircuitIR,
    edits: list[tuple[int, tuple[str, list[int], list[float]] | None]],
) -> CircuitIR:

    result: list[Instruction | None] = list(source.instructions)
    for index, replacement in edits:
        if replacement is None:
            result[index] = None
            continue
        name, wires, params = replacement
        keys = ("theta", "phi", "lbd") if name == "u3" else ("theta",)
        result[index] = Instruction(
            name, tuple(wires), dict(zip(keys, params, strict=True)) if params else {}
        )
    return replace(source, instructions=tuple(op for op in result if op is not None))


def _finish_standard(candidate: CircuitIR) -> CircuitIR:
    """Resolve identities exposed by changing the entangling vocabulary."""
    from .commutation_cancellation import merge_commuting_rotations
    from .pipeline import _optimize_to_fixed_point

    if any(
        op.name == "u3" and op.params["theta"] == 0.0 and is_identity_one_qubit(op)
        for op in candidate
    ):
        return _optimize_to_fixed_point(candidate, 2)
    # A phase correction can join another RZ across a diagonal interaction.
    if sum(op.name == "rz" for op in candidate) > 1:
        merged = merge_commuting_rotations(candidate)
        if len(merged) < len(candidate):
            return _optimize_to_fixed_point(merged, 2)
    # In particular H-CZ-H can now be CX, and DCX followed by CX can be SWAP.
    if any(op.name in {"cy", "dcx", "h"} for op in candidate):
        folded = collapse_two_qubit_blocks(candidate)
        if len(folded) < len(candidate):
            return _optimize_to_fixed_point(folded, 2)
    return candidate


def _isolated_real_controls(source: CircuitIR) -> bool:
    """Certify a fixed point for isolated CX gates with small like-signed RY.

    In an ordered block containing one CX, any such rotation prevents
    the block from fixing |00>. A rotated control before CX entangles
    the input, since its target cannot be an X eigenstate. Otherwise the
    remaining local rotations cannot cancel on |00>.
    Every real fixed two-qubit gate in the folding vocabulary fixes |00>. Adjacent RY
    runs and cancellable CX pairs were already removed by reduce_local_word.
    """
    last: list[tuple[int, ...] | None] = [None] * source.n_wires
    positive = None
    for op in source:
        if op.name == "ry":
            theta = op.params["theta"]
            if not 1e-7 < abs(theta) < pi / 2 - 1e-7:
                return False
            if positive is not None and positive != (theta > 0):
                return False
            positive = theta > 0
        elif op.name == "cx":
            a, b = op.wires
            if last[a] == last[b] == op.wires:
                return False
            last[a] = last[b] = op.wires
        else:
            return False
    return True


def _phase_overlap(program: CircuitIR) -> bool:
    """SWAP commutes with ZZ on the same pair, even in reverse order.

    A repeated pair can expose additional cancellations across a phase.
    Defer ambiguous cases to the full commutation analysis.
    """
    seen: set[tuple[int, int]] = set()
    for op in program:
        if op.name == "rzz":
            a, b = op.wires
            pair = (min(a, b), max(a, b))
            if pair in seen:
                return True
            seen.add(pair)
    return False


def reduce_routed_swaps(program: CircuitIR) -> CircuitIR | None:
    """Cancel the router's SWAPs on an already optimized static word.

    An undirected placement only renames operands and inserts SWAPs. Each
    inserted SWAP blocks local rewrites on both operands. Removing an inverse
    pair restores their previous mapping, so we can reuse the source fixed
    point without rebuilding a commutation graph over the physical trace.
    """
    if program.measurements or program.observables or "routing" not in program.metadata:
        return None
    stacks: list[list[int]] = [[] for _ in range(program.n_wires)]
    removed: set[int] = set()
    reordered = False
    check_commutation = False
    for index, op in enumerate(program):
        if op.name != "swap" or "routing_phase" not in op.metadata:
            if (
                op.name
                not in {"cx", "h", "s", "sdg", "ry", "u3", "rz", "rzz", "swap", "x"}
                or op.matrix is not None
                or "source_instruction_index" not in op.metadata
                or op.metadata.keys()
                - {
                    "layout_mapped",
                    "logical_wires",
                    "routing_strategy",
                    "source_instruction_index",
                }
            ):
                return None
            check_commutation |= op.name in {"rzz", "swap"}
            reordered |= op.metadata["source_instruction_index"] != index
            for wire in op.wires:
                stacks[wire].clear()
            continue
        if (
            not op.metadata.get("routing_phase")
            or op.matrix is not None
            or op.params
            or op.metadata.keys()
            - {
                "routed_from",
                "routing_strategy",
                "routing_phase",
                "logical_wires",
                "source_instruction_index",
            }
        ):
            return None
        a, b = op.wires
        left, right = stacks[a], stacks[b]
        if (
            left
            and right
            and left[-1] == right[-1]
            and program.instructions[left[-1]].wires == op.wires
        ):
            removed.update((left.pop(), index))
            right.pop()
        else:
            left.append(index)
            right.append(index)
    if removed:
        program = replace(
            program,
            instructions=tuple(op for i, op in enumerate(program) if i not in removed),
        )
    # A routed SWAP can commute through ZZ on its own edge.
    if reordered and check_commutation:
        from .canonicalization import merge_self_inverse
        from .commutation_cancellation import (
            cancel_commuting_self_inverse,
            merge_commuting_rotations,
        )

        if (
            len(merge_self_inverse(program)) != len(program)
            or len(cancel_commuting_self_inverse(program)) != len(program)
            or len(merge_commuting_rotations(program)) != len(program)
        ):
            return None
    if reordered:
        if find_spec("flagquantum.compiler._rust") is None:
            return None
        from .._rust import routed_conjugations

        edits = routed_conjugations(
            program.n_wires, [(op.name, op.wires) for op in program]
        )
        if edits:
            updates: list[Instruction | None] = list(program.instructions)
            for left, middle, right in edits:
                updates[left] = updates[right] = None
                updates[middle] = replace(program.instructions[middle], name="cz")
            program = replace(
                program, instructions=tuple(op for op in updates if op is not None)
            )
    # Reordering disjoint gates can expose a new leading block member.
    if reordered:
        folded = collapse_two_qubit_blocks(program)
        if len(folded) < len(program):
            return None
    return program


def consolidate_targetless(program: CircuitIR) -> CircuitIR:
    """Place an exact local product at its last interaction, never on a device."""
    from .._rust import targetless_blocks

    word = []
    for op in program:
        if (
            op.metadata
            or op.matrix is not None
            or any(type(v) not in (int, float) for v in op.params.values())
        ):
            return program
        angles = (
            tuple(op.params[k] for k in ("theta", "phi", "lbd"))
            if op.name == "u3"
            else tuple(op.params.values())
        )
        word.append((op.name, op.wires, angles))
    blocks = targetless_blocks(program.n_wires, word)
    if not blocks:
        return program
    import torch

    result: list[Instruction | None] = list(program.instructions)
    for a, b, members, matrix in blocks:
        anchor = next(i for i in reversed(members) if len(word[i][1]) == 2)
        for i in members:
            result[i] = None
        result[anchor] = Instruction(
            "unitary",
            (a, b),
            matrix=torch.tensor(matrix, dtype=torch.complex128, device="cpu"),
            metadata={"local_unitary_block": True},
        )
    return replace(
        program,
        instructions=tuple(op for op in result if op is not None),
        metadata={**program.metadata, "local_product_word": tuple(word)},
    )
