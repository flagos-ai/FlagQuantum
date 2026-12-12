# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Bounded traversal adapted from Qualtran v0.7.0 unary_iteration_bloq.py.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/multiplexers/unary_iteration_bloq.py

"""Measurement-assisted traversal of a quantum address register."""

from collections.abc import Callable

from flagquantum.core.ir.circuit import Instruction

from ..primitives.and_compute import and_compute_ir, and_uncompute_ir


def unary_iteration_workspace(selection_width: int, control_value: int | None) -> int:
    """Count the clean workspace qubits reserved by the traversal."""
    return max(selection_width + int(control_value is not None) - 1, 0)


def append_unary_iteration(
    instructions: list[Instruction],
    *,
    operand_count: int,
    width: int,
    entries: int,
    control_value: int | None,
    apply_branch: Callable[[int, int | None], None],
    coherent: bool = False,
) -> None:
    """Visit populated addresses in ascending order and clear all workspace.

    Operands start with the optional control and the big-endian address.
    Clean workspace follows the operands. The callback receives the address
    and its active-high predicate qubit, or None for an unconditional leaf.
    It may use that predicate as a control or for a phase, and must preserve
    the computational values of the predicate and address.
    """
    control_width = int(control_value is not None)

    def emit(name: str, *qubits: int) -> None:
        instructions.append(Instruction(name, qubits))

    def visit(control: int, depth: int, start: int, size: int) -> None:
        if start >= entries:
            return
        if size == 1:
            apply_branch(start, control)
            return
        right = control_width + depth
        work = operand_count + depth - (1 - control_width)
        half = size // 2
        # Compute a clean temporary AND of the prefix and the inverted bit.
        emit("x", right)
        if coherent:
            emit("ccx", control, right, work)
            emit("x", right)
            visit(work, depth + 1, start, half)
            emit("cx", control, work)
            visit(work, depth + 1, start + half, half)
            emit("ccx", control, right, work)
            return
        emit("h", work)
        emit("t", work)
        for parent in (control, right):
            emit("cx", parent, work)
        for parent in (control, right):
            emit("cx", work, parent)
        for parent in (control, right):
            emit("tdg", parent)
        emit("t", work)
        for parent in (control, right):
            emit("cx", work, parent)
        emit("h", work)
        emit("s", work)
        emit("x", right)
        visit(work, depth + 1, start, half)
        emit("cx", control, work)
        visit(work, depth + 1, start + half, half)
        emit("h", work)
        instructions.append(
            Instruction(
                "measure", (work,), metadata={"is_dynamic": True, "classical_bit": work}
            )
        )
        instructions.append(
            Instruction("cz", (control, right), metadata={"conditions": ((work, 1),)})
        )
        instructions.append(
            Instruction("reset", (work,), metadata={"is_dynamic": True})
        )

    if control_value is not None:
        if control_value == 0:
            emit("x", 0)
        visit(0, 0, 0, 1 << width)
        if control_value == 0:
            emit("x", 0)
    elif width:
        half = 1 << (width - 1)
        emit("x", 0)
        visit(0, 1, 0, half)
        emit("x", 0)
        visit(0, 1, half, half)
    else:
        apply_branch(0, None)


def append_bounded_unary_tree(
    gates: list[Instruction],
    control: int | None,
    selection: tuple[int, ...],
    extent: int,
    workspace: tuple[int, ...],
    classical_bits: tuple[int, ...],
    visit_leaf: Callable[[int, int], None],
    *,
    lower: int = 0,
    break_early: Callable[[int, int], bool] | None = None,
    adjoint: bool = False,
) -> None:
    """Visit a half-open interval in source order or the reverse traversal.

    The interval lower bound and extent are address values. An empty or
    inverted interval contributes no gates and does not invoke the child.
    """

    def emit_and(
        left: int, right: int, target: int, values: tuple[int, int], erase: bool
    ) -> None:
        if erase:
            gates.extend(
                and_uncompute_ir(
                    left,
                    right,
                    target,
                    classical_bits[workspace.index(target)],
                    values=values,
                )
            )
        else:
            gates.extend(and_compute_ir(left, right, target, values=values))

    _walk_bounded_unary_tree(
        control,
        selection,
        extent,
        workspace,
        visit_leaf,
        gates.append,
        emit_and,
        lower=lower,
        break_early=break_early,
        adjoint=adjoint,
    )


def _walk_bounded_unary_tree(
    control: int | None,
    selection: tuple[int, ...],
    extent: int,
    workspace: tuple[int, ...],
    visit_leaf: Callable[[int, int], None],
    emit_gate: Callable[[Instruction], None],
    emit_and: Callable[[int, int, int, tuple[int, int], bool], None],
    *,
    lower: int = 0,
    break_early: Callable[[int, int], bool] | None = None,
    adjoint: bool = False,
) -> None:
    """Share traversal order between physical IR and typed lifetime calls."""
    if lower >= extent:
        return
    capacity = 1 << len(selection)
    if lower < 0 or extent > capacity:
        raise ValueError("Unary iteration interval must fit the selection register")
    compute_values = (1, 1) if adjoint else (1, 0)
    erase_values = (1, 0) if adjoint else (1, 1)

    def visit(predicate: int, depth: int, start: int, stop: int) -> None:
        if stop <= lower or extent <= start:
            return
        if (
            lower <= start
            and stop <= extent
            and (
                stop - start == 1
                or (break_early is not None and break_early(start, stop))
            )
        ):
            visit_leaf(start, predicate)
            return
        middle = (start + stop) // 2
        if extent <= middle:
            visit(predicate, depth + 1, start, middle)
            return
        if middle <= lower:
            visit(predicate, depth + 1, middle, stop)
            return
        wire, work = selection[depth], workspace[depth]
        halves = ((start, middle), (middle, stop))
        first, second = reversed(halves) if adjoint else halves
        emit_and(predicate, wire, work, compute_values, False)
        visit(work, depth + 1, *first)
        emit_gate(Instruction("cx", (predicate, work)))
        visit(work, depth + 1, *second)
        emit_and(predicate, wire, work, erase_values, True)

    if control is not None:
        visit(control, 0, 0, capacity)
        return
    # The first address bit that distinguishes populated halves is the predicate.
    while extent <= capacity // 2:
        selection = selection[1:]
        capacity //= 2
    predicate, selection = selection[0], selection[1:]
    middle = capacity // 2
    flip = Instruction("x", (predicate,))
    if adjoint:
        visit(predicate, 0, middle, capacity)
        emit_gate(flip)
        visit(predicate, 0, 0, middle)
        emit_gate(flip)
    else:
        emit_gate(flip)
        visit(predicate, 0, 0, middle)
        emit_gate(flip)
        visit(predicate, 0, middle, capacity)


def append_nested_bounded_unary_tree(
    gates: list[Instruction],
    control: int | None,
    axes: tuple[tuple[int, ...], ...],
    extents: tuple[int, ...],
    workspace: tuple[int, ...],
    classical_bits: tuple[int, ...],
    visit_leaf: Callable[[int, int], None],
    *,
    adjoint: bool = False,
    break_early: Callable[[tuple[int, ...], int, int], bool] | None = None,
    zero_selection: Callable[[], None] | None = None,
) -> None:
    """Visit bounded axes, preserving parent indices for source early folding.

    The callback sees the retained parent-axis indices and the current node's
    half-open interval. It must preserve the leaf recipe throughout any folded
    interval. A folded first-axis root requires a separate zero-selection
    recipe, as in the source base class. Empty selectors use that same recipe.
    """

    def emit_and(
        left: int, right: int, target: int, values: tuple[int, int], erase: bool
    ) -> None:
        if erase:
            gates.extend(
                and_uncompute_ir(
                    left,
                    right,
                    target,
                    classical_bits[workspace.index(target)],
                    values=values,
                )
            )
        else:
            gates.extend(and_compute_ir(left, right, target, values=values))

    _walk_nested_bounded_unary_tree(
        control,
        axes,
        extents,
        workspace,
        visit_leaf,
        gates.append,
        emit_and,
        adjoint=adjoint,
        break_early=break_early,
        zero_selection=zero_selection,
    )


def _walk_nested_bounded_unary_tree(
    control: int | None,
    axes: tuple[tuple[int, ...], ...],
    extents: tuple[int, ...],
    workspace: tuple[int, ...],
    visit_leaf: Callable[[int, int], None],
    emit_gate: Callable[[Instruction], None],
    emit_and: Callable[[int, int, int, tuple[int, int], bool], None],
    *,
    adjoint: bool = False,
    break_early: Callable[[tuple[int, ...], int, int], bool] | None = None,
    zero_selection: Callable[[], None] | None = None,
) -> None:
    """Share the original nested traversal between physical and stored calls."""
    if type(adjoint) is not bool:
        raise ValueError("Nested traversal direction must be a boolean")
    if not any(axes) or (break_early is not None and break_early((), 0, extents[0])):
        if zero_selection is None:
            raise ValueError("Folded first-axis root requires a zero-selection recipe")
        zero_selection()
        return

    def walk(
        depth: int,
        prefix: int,
        indices: tuple[int, ...],
        predicate: int | None,
        used: int,
    ) -> None:
        word, extent = axes[depth], extents[depth]
        stop = used + unary_iteration_workspace(len(word), predicate)

        def leaf(index: int, active: int) -> None:
            flat_index = prefix * extent + index
            if depth + 1 == len(axes):
                visit_leaf(flat_index, active)
            else:
                walk(depth + 1, flat_index, (*indices, index), active, stop)

        _walk_bounded_unary_tree(
            predicate,
            word,
            extent,
            workspace[used:stop],
            leaf,
            emit_gate,
            emit_and,
            adjoint=adjoint,
            break_early=(
                None
                if break_early is None
                else lambda left, right: break_early(indices, left, right)
            ),
        )

    walk(0, 0, (), control, 0)
