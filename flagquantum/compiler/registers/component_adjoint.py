# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Graph reversal adapted from Qualtran v0.7.0 _adjoint_cbloq.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/_infra/adjoint.py

"""Rebuild a typed call graph using explicit specialized adjoint definitions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

from flagquantum.core.types.signatures import Signature

from ...core.ir.program import FunctionRecord, ProgramRecord, verify_program_record
from .component_builder import ComponentProgramBuilder
from .component_expansion import _has_call_decomposition
from .component_graph import _call_entry, _collections, _elements
from .component_schedule import local_operation_order


def adjoint_component_program(
    record: ProgramRecord,
    adjoints: Mapping[str, str],
    entry: str = "main",
) -> ProgramRecord:
    """Reverse typed calls and ports using caller-supplied exact adjoint bodies.

    Every used callee needs a target already defined in the module with exactly
    its adjoint signature. The caller owns the semantic validity of that body,
    including specialized measurement and workspace restoration. Invalid modules,
    missing targets and incompatible signatures raise ValueError. Definitions
    remain shared, with fresh SSA identities for the transformed entry. The
    original forward canonical payload is cleared because its semantics change.
    """
    function = _call_entry(record, entry)
    functions = {f.name: f for f in record.functions}
    rebuilt = _adjoint_function(function, functions, adjoints, entry)
    result = replace(
        record,
        canonical_payload=None,
        functions=tuple(rebuilt if f.name == entry else f for f in record.functions),
    )
    diagnostics = verify_program_record(result)
    if diagnostics:
        raise ValueError(f"invalid adjoint component graph: {diagnostics}")
    return result


def _adjoint_function(
    function: FunctionRecord,
    functions: Mapping[str, FunctionRecord],
    adjoints: Mapping[str, str],
    name: str,
    *,
    closed_dependencies: bool = False,
) -> FunctionRecord:
    assert function.registers is not None
    signature = Signature(function.registers).adjoint()
    block = function.blocks[0]
    for operation in block.operations:
        callee = functions[operation.callee or ""]
        target = adjoints.get(callee.name)
        if target is None or target == name or target not in functions:
            raise ValueError(f"missing adjoint definition for {callee.name!r}")
        assert callee.registers is not None
        target_registers = functions[target].registers
        expected = Signature(callee.registers).adjoint()
        if target_registers is None:
            raise ValueError(f"incompatible adjoint signature for {callee.name!r}")
        actual = Signature(target_registers)
        # Specialized Split/Join adjoints group opposite-side declarations
        # differently. Ordered ports on each side determine call compatibility.
        if tuple(actual.lefts()) != tuple(expected.lefts()) or tuple(
            actual.rights()
        ) != tuple(expected.rights()):
            raise ValueError(f"incompatible adjoint signature for {callee.name!r}")

    # Hierarchical children validate only reachable targets; the final module
    # is checked once. Standalone reversal keeps existing caller checks when
    # changing the entry's directional ports.
    needed: set[str] = set() if closed_dependencies else set(functions)
    pending = [adjoints[op.callee or ""] for op in block.operations]
    for target in pending:
        if target in needed:
            continue
        needed.add(target)
        pending.extend(
            op.callee
            for nested in functions[target].blocks
            for op in nested.operations
            if op.callee is not None
        )
    builder = ComponentProgramBuilder(
        signature,
        (f for f in functions.values() if f.name in needed and f.name != name),
        name=name,
    )
    assert block.return_values is not None
    mapped = dict(
        zip(block.return_values, _elements(builder.inputs.values()), strict=True)
    )
    for position in reversed(
        local_operation_order(function, functions, logical_graph=True)
    ):
        operation = block.operations[position]
        callee = functions[operation.callee or ""]
        assert callee.registers is not None
        ports = Signature(callee.registers)
        arguments = _collections(
            ports.rights(), (mapped[value] for value in operation.results)
        )
        successors = builder.call_dict(adjoints[callee.name], arguments)
        mapped.update(
            zip(operation.operands, _elements(successors.values()), strict=True)
        )
    outputs = _collections(
        signature.rights(), (mapped[value] for value in block.arguments)
    )
    rebuilt = builder.finalize(outputs).functions[0].blocks[0]
    rebuilt = replace(rebuilt, name=block.name)
    return replace(function, name=name, blocks=(rebuilt,), registers=tuple(signature))


def adjoint_component_hierarchy(
    record: ProgramRecord,
    adjoints: Mapping[str, str],
    entry: str = "main",
) -> ProgramRecord:
    """Derive shared stored-body adjoints, stopping at explicit specialized leaves.

    Every unmapped child must supply a typed-call decomposition. Primitive and
    mixed bodies require a caller-provided exact adjoint. The root is derived
    and cannot be mapped. Forward child definitions remain shared and intact.
    Input errors raise ValueError without modifying the immutable input module.
    """
    _call_entry(record, entry)
    if entry in adjoints:
        raise ValueError(
            "hierarchical adjoint derives the entry, which cannot be mapped"
        )
    functions = {f.name: f for f in record.functions}
    resolved = dict(adjoints)
    pending = [(entry, False)]
    generated: list[FunctionRecord] = []
    next_name = 0
    while pending:
        current, ready = pending.pop()
        if current in resolved:
            continue
        function = functions[current]
        if not _has_call_decomposition(function, functions):
            raise ValueError(
                f"missing specialized adjoint for atomic component {current!r}"
            )
        if not ready:
            pending.append((current, True))
            pending.extend(
                (operation.callee or "", False)
                for operation in reversed(function.blocks[0].operations)
                if operation.callee not in resolved
            )
            continue
        name = entry
        if current != entry:
            name = f"__fq_adjoint_{next_name}"
            while name in functions:
                next_name += 1
                name = f"__fq_adjoint_{next_name}"
            next_name += 1
        inverse = _adjoint_function(
            function, functions, resolved, name, closed_dependencies=True
        )
        resolved[current] = name
        if current == entry:
            functions[entry] = inverse
        else:
            generated.append(inverse)
            functions[name] = inverse
    result = replace(
        record,
        canonical_payload=None,
        functions=(
            *(functions[f.name] for f in record.functions),
            *generated,
        ),
    )
    diagnostics = verify_program_record(result)
    if diagnostics:
        raise ValueError(f"invalid hierarchical adjoint graph: {diagnostics}")
    return result


def adjoint_component_calls(
    record: ProgramRecord,
    components: tuple[tuple[ProgramRecord, ProgramRecord], ...],
) -> ProgramRecord:
    """Reverse immediate calls using explicit component pairs and owned views.

    Split/Join and clean allocation/free reuse their existing directional
    definitions. Every computational child must match a supplied forward
    definition literally. Unknown children fail before constructing an inverse.
    """
    from .component_definition_match import component_definition_matcher
    from .component_graph import _namespace_helpers

    definitions = list(record.functions)
    mapping: dict[str, str] = {}
    matcher: Callable[[str, ProgramRecord], bool] | None = None
    used = {op.callee for op in record.functions[0].blocks[0].operations}
    for index, function in enumerate(record.functions[1:]):
        if function.name not in used:
            continue
        name = f"__fq_inverse_call_{index}"
        while any(f.name.startswith(name) for f in definitions):
            name += "_"
        for forward, inverse in components:
            if matcher is None:
                matcher = component_definition_matcher(record)
            if matcher(function.name, forward):
                if inverse == forward:
                    mapping[function.name] = function.name
                else:
                    imported = _namespace_helpers(inverse, name)
                    definitions.extend(imported.functions)
                    mapping[function.name] = imported.functions[0].name
                break
        else:
            view = _adjoint_register_view(function, name)
            definitions.append(view)
            mapping[function.name] = name
    return adjoint_component_program(
        replace(record, functions=tuple(definitions)),
        mapping,
        entry=record.functions[0].name,
    )


def _adjoint_register_view(function: FunctionRecord, name: str) -> FunctionRecord:
    """Reverse only literal owned casts, word views and clean lifetimes."""
    from .component_rebindings import adjoint_word_rebinding
    from .layout.component_cast import cast_word_function
    from .layout.component_workspace import allocate_word_function, free_word_function

    if function.basis_vector is not None:
        assert function.registers is not None
        return replace(
            function,
            name=name,
            registers=tuple(Signature(function.registers).adjoint()),
            basis_vector=replace(
                function.basis_vector, state=not function.basis_vector.state
            ),
        )
    registers = function.registers or ()
    if tuple(reg.name for reg in registers) == ("reg", "reg"):
        left, right = registers
        if (
            left.shape_symbolic == right.shape_symbolic
            and function
            == cast_word_function(function.name, left.dtype, right.dtype, left.shape)
        ):
            view = cast_word_function(name, right.dtype, left.dtype, left.shape)
        else:
            view = adjoint_word_rebinding(function, name)
    elif len(registers) == 1 and function == allocate_word_function(
        function.name, registers[0].dtype, False
    ):
        view = free_word_function(name, registers[0].dtype, False)
    elif len(registers) == 1 and function == free_word_function(
        function.name, registers[0].dtype, False
    ):
        view = allocate_word_function(name, registers[0].dtype, False)
    else:
        raise ValueError(f"Missing exact component adjoint for {function.name!r}")
    return view


def adjoint_component_hierarchy_calls(
    record: ProgramRecord,
    components: tuple[tuple[ProgramRecord, ProgramRecord], ...],
    *,
    declared_adjoints: Mapping[str, ProgramRecord] | None = None,
) -> ProgramRecord:
    """Reverse a closed hierarchy through literal exact owners and named refusals.

    Matched components stop traversal, preserving their supplied measurement and
    workspace promises. Unmapped typed-call bodies are derived recursively;
    casts, word views and clean lifetimes use the same owners as immediate
    adjoints. Computational atoms require explicit pairs. Declared adjoints are
    bound by exact callee name, never inferred from an empty signature.
    """
    from .component_definition_match import component_definition_matcher
    from .component_graph import _namespace_helpers

    if not record.functions:
        raise ValueError("A hierarchical adjoint requires an entry definition")
    _call_entry(record, record.functions[0].name)
    functions = {function.name: function for function in record.functions}
    declarations = dict(declared_adjoints or {})
    if any(name not in functions or functions[name].blocks for name in declarations):
        raise ValueError("Named declared adjoints require existing declared callees")
    match = component_definition_matcher(record)
    definitions = list(record.functions)
    mapping: dict[str, str] = {}
    pending = [op.callee or "" for op in record.functions[0].blocks[0].operations]
    visited: set[str] = set()
    for current in pending:
        if current in visited:
            continue
        if current == record.functions[0].name:
            raise ValueError("A hierarchical adjoint requires an acyclic call graph")
        visited.add(current)
        function = functions[current]
        inverse = declarations.get(current)
        if inverse is None and function.blocks:
            for forward, candidate in components:
                if function.registers == forward.functions[0].registers and match(
                    current, forward
                ):
                    inverse = candidate
                    break
        name = f"__fq_hierarchy_inverse_{len(mapping)}"
        while any(item.name.startswith(name) for item in definitions):
            name += "_"
        if inverse is not None:
            if function.blocks and match(current, inverse):
                mapping[current] = current
            else:
                imported = _namespace_helpers(inverse, name)
                definitions.extend(imported.functions)
                mapping[current] = imported.functions[0].name
        elif _has_call_decomposition(function, functions):
            pending.extend(op.callee or "" for op in function.blocks[0].operations)
        else:
            view = _adjoint_register_view(function, name)
            definitions.append(view)
            mapping[current] = view.name
    return adjoint_component_hierarchy(
        replace(record, functions=tuple(definitions)),
        mapping,
        entry=record.functions[0].name,
    )
