"""Physical alias and workspace preconditions for a verified expression entry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from flagquantum.compiler.construction.verification.profile import (
    _fail,
    _positive_integer,
    _width,
    verify_construction,
)
from flagquantum.compiler.frontends._structured.model import HybridProgram, ValueId

OutputMode = Literal["value", "phase"]


def verify_bindings(
    functions: Sequence[HybridProgram],
    inputs: Mapping[ValueId, Sequence[int]],
    output: Sequence[int],
    *,
    entry: str,
    n_qubits: int,
    workspace: Sequence[int] = (),
    workspace_state: Literal[
        "fresh_zero", "caller_asserted_zero", "unknown"
    ] = "unknown",
    output_mode: OutputMode = "value",
) -> None:
    """Verify the call graph and disjoint bindings without inspecting quantum state.

    Fresh workspace is an allocator obligation; caller-asserted zero is a
    precondition, not a compiler proof. An XOR target need not initially be zero.
    """
    _positive_integer(n_qubits, "n_wires")
    if output_mode not in ("value", "phase"):
        _fail("output.mode", "choose value or phase output mode")
    function = verify_construction(functions, entry=entry, max_width=n_qubits)
    if workspace_state not in {"fresh_zero", "caller_asserted_zero", "unknown"}:
        _fail("workspace.state", "unknown workspace state declaration")
    block = function.body.blocks[0]
    if set(inputs) != {arg.id for arg in block.arguments}:
        _fail("binding.inputs", "input bindings must exactly cover entry arguments")
    groups = []
    for argument in block.arguments:
        qubits = tuple(inputs[argument.id])
        if len(qubits) != _width(argument.type, n_qubits):
            _fail("binding.width", f"binding width disagrees with {argument.id}")
        groups.append(qubits)
    result_type = block.operations[-1].operands[0].type
    result_width = _width(result_type, n_qubits)
    if output_mode == "phase":
        if result_width != 1:
            _fail("phase.predicate", "phase output requires an exactly one-bit return")
        if len(output) != 0:
            _fail("binding.phase", "phase output has no value-result binding")
    elif len(output) != result_width:
        _fail("binding.width", "output width disagrees with return type")
    groups.extend((tuple(output), tuple(workspace)))
    used: set[int] = set()
    for group in groups:
        for wire in group:
            if (
                isinstance(wire, bool)
                or not isinstance(wire, int)
                or not 0 <= wire < n_qubits
            ):
                _fail("binding.wire", "wire must be an integer within the circuit")
            if wire in used:
                _fail(
                    "binding.alias",
                    f"physical wire {wire} occurs in overlapping bindings",
                )
            used.add(wire)
    if len(workspace) > 0 and workspace_state == "unknown":
        _fail(
            "workspace.precondition", "workspace requires fresh or caller-asserted zero"
        )
