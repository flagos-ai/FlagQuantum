"""Prepare local physical bindings for finite register component adapters."""

from collections.abc import Mapping
from dataclasses import replace

from flagquantum.compiler.registers.component_schedule import (
    _argument_widths,
    _result_widths,
    local_operation_order,
)
from flagquantum.compiler.registers.entry_bindings import entry_input_layout
from flagquantum.compiler.registers.layout.register_binding import (
    BoundRegisterProgram,
    WorkspaceEvent,
    bind_register_program,
)
from flagquantum.core.ir.program import (
    FunctionRecord,
    ProgramRecord,
    verify_program_record,
)
from flagquantum.core.ir.program.register_verifier import executable_register_width


def _bind_local_register_program(
    record: ProgramRecord, entry: str
) -> BoundRegisterProgram:
    """Reuse physical binding with local inputs and conservative work capacity.

    Scheduled live storage bounds each pool without guessing a limit
    or retrying failed bindings. Only qubits actually used by the bound component
    survive compaction. Work ownership and release are checked by the existing
    binder. The caller receives transferred outputs and their lifetime events.
    """
    diagnostics = verify_program_record(record)
    if diagnostics:
        raise ValueError(f"invalid local register Program: {diagnostics}")
    functions = {function.name: function for function in record.functions}
    if entry not in functions:
        raise ValueError(f"unknown Program entry {entry!r}")
    function = functions[entry]
    if any(
        len(f.blocks) != 1
        or f.blocks[0].terminator != "return"
        or f.blocks[0].edges
        or f.blocks[0].return_values is None
        for f in functions.values()
    ):
        raise ValueError("local register binding requires finite function bodies")
    widths, _ = entry_input_layout(function, ())
    inputs: list[tuple[int, ...]] = []
    offset = 0
    for width in widths:
        inputs.append(tuple(range(offset, offset + width)))
        offset += width
    capacity = _allocation_capacity(functions, entry)
    bound = bind_register_program(
        record,
        tuple(inputs),
        clean=tuple(range(offset, offset + capacity[False]))
        or ((0,) if not offset and not capacity[True] else ()),
        borrowed=tuple(
            range(offset + capacity[False], offset + sum(capacity.values()))
        ),
        entry=entry,
        allow_workspace_outputs=True,
        input_ownership=tuple((wire, False) for wire in range(offset)),
    )
    if not offset and not sum(capacity.values()) and bound.circuit.instructions:
        # A registerless scalar still needs a physical SDK carrier lease.
        # Record its lifetime so export can map it through the qubit manager.
        bound = replace(
            bound,
            events=(
                WorkspaceEvent(0, "allocate", (0,), False, instruction_offset=0),
                WorkspaceEvent(
                    1,
                    "free",
                    (0,),
                    False,
                    instruction_offset=len(bound.circuit.instructions),
                ),
            ),
        )
    used = set(range(offset))
    used.update(wire for gate in bound.circuit.instructions for wire in gate.wires)
    used.update(wire for event in bound.events for wire in event.qubits)
    used.update(wire for word in bound.outputs for wire in word)
    if not used:
        used.add(0)
    wires = {wire: index for index, wire in enumerate(sorted(used))}
    if bound.circuit.n_wires == len(wires) and all(
        wire == index for wire, index in wires.items()
    ):
        return bound
    return replace(
        bound,
        circuit=replace(
            bound.circuit,
            n_wires=len(wires),
            shape=(),
            instructions=tuple(
                (
                    gate
                    if all(wires[wire] == wire for wire in gate.wires)
                    else replace(gate, wires=tuple(wires[wire] for wire in gate.wires))
                )
                for gate in bound.circuit.instructions
            ),
        ),
        outputs=tuple(tuple(wires[wire] for wire in word) for word in bound.outputs),
        events=tuple(
            (
                event
                if all(wires[wire] == wire for wire in event.qubits)
                else replace(event, qubits=tuple(wires[wire] for wire in event.qubits))
            )
            for event in bound.events
        ),
    )


def _allocation_capacity(
    functions: Mapping[str, FunctionRecord], entry: str
) -> dict[bool, int]:
    """Bound both pools using shared scheduled allocation/free summaries."""
    capacities: dict[str, dict[bool, int]] = {}
    lifetimes: dict[str, tuple[int, int]] = {}
    pending = [(entry, False)]
    while pending:
        name, expanded = pending.pop()
        if name in capacities:
            continue
        operations = functions[name].blocks[0].operations
        if not expanded:
            pending.append((name, True))
            pending.extend(
                (operation.callee or "", False)
                for operation in operations
                if operation.opcode == "call"
            )
            continue
        capacity = {False: 0, True: 0}
        widths = _argument_widths(functions[name], False)
        for operation in operations:
            widths.update(_result_widths(operation, functions, False))
        live = peak = 0
        for position in local_operation_order(functions[name], functions):
            operation = operations[position]
            if operation.opcode == "call":
                child = capacities[operation.callee or ""]
                capacity[False] += child[False]
                capacity[True] += child[True]
                child_live, child_peak = lifetimes[operation.callee or ""]
                peak = max(peak, live + child_peak)
                live += child_live
            elif operation.opcode == "allocate_register":
                assert operation.register_type is not None
                assert operation.workspace_dirty is not None
                width = executable_register_width(operation.register_type)
                capacity[operation.workspace_dirty] += width
                live += width
                peak = max(peak, live)
            elif operation.opcode == "free_register":
                width = widths[operation.operands[0]]
                assert isinstance(width, int)
                live -= width
        capacities[name] = capacity
        lifetimes[name] = (live, peak)
    input_widths, _ = entry_input_layout(functions[entry], ())
    peak = sum(input_widths) + lifetimes[entry][1]
    # A joined word can contain qubits from both pools, regardless of the free
    # operation's dirty flag. Total live storage safely bounds either pool.
    # Ignore measurement retirement, leaving a conservative upper bound.
    return {dirty: min(total, peak) for dirty, total in capacities[entry].items()}
