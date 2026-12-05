"""Keep phase constructor ownership while Compiler transforms actual typed calls."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.signatures import Signature
from flagquantum.ecosystem.legacy.word_factories import _rename_program

from ..compiler.registers.component_adjoint import adjoint_component_program
from ..compiler.registers.component_builder import (
    BindingCollection,
    ComponentProgramBuilder,
)
from ..compiler.registers.component_control import (
    ControlAdder,
    control_component_program,
    quantum_control_signature,
)
from ..compiler.registers.component_graph import (
    _namespace_helpers,
    _reachable_component_program,
)
from ..core.ir.program import FunctionRecord, ProgramRecord
from ..errors import SerializationError


@dataclass(frozen=True)
class PhaseContext:
    """Bind known source children without interpreting gates or inferring inverses.

    Leaf providers own specialized semantics and original refusal declarations.
    Composite providers delegate SSA reversal and control threading to Compiler.
    Contexts live only within one source-library resolution.
    """

    program: ProgramRecord
    children: Mapping[str, PhaseContext] | None = None
    inverse_owner: Callable[[str], PhaseContext] | None = None
    control_owner: Callable[[str], PhaseContext] | None = None
    bookkeeping: bool = False

    def renamed(self, name: str) -> PhaseContext:
        program = _rename_program(self.program, name)
        children = self.children
        if children is not None:
            before = self.program.functions[0].blocks[0].operations
            after = program.functions[0].blocks[0].operations
            children = {
                right.callee: children[left.callee]
                for left, right in zip(before, after, strict=True)
                if left.callee is not None and right.callee is not None
            }
        return replace(self, program=program, children=children)

    def adjoint(self, name: str) -> PhaseContext:
        if self.inverse_owner is not None:
            return self.inverse_owner(name)
        if self.children is None:
            if self.program.functions[0].blocks:
                raise SerializationError("Missing exact phase leaf inverse owner")
            ports = tuple(
                Signature(self.program.functions[0].registers or ()).adjoint()
            )
            return PhaseContext(
                ProgramRecord((FunctionRecord(name, (), registers=ports),))
            )
        context = self.renamed(name)
        assert context.children is not None
        functions = list(context.program.functions)
        targets: dict[str, str] = {}
        children: dict[str, PhaseContext] = {}
        for index, (callee, child) in enumerate(context.children.items()):
            prefix = f"{name}__inverse_{index}"
            while any(f.name.startswith(prefix) for f in functions):
                prefix += "_"
            inverse = child.adjoint(prefix)
            imported = _namespace_helpers(inverse.program, prefix)
            functions.extend(imported.functions)
            targets[callee] = imported.functions[0].name
            children[imported.functions[0].name] = inverse
        result = adjoint_component_program(
            replace(context.program, functions=tuple(functions)), targets, entry=name
        )
        return PhaseContext(_reachable_component_program(result, name), children)

    def controlled(self, name: str) -> PhaseContext:
        if self.bookkeeping:
            return self.renamed(name)
        if self.control_owner is not None:
            return self.control_owner(name)
        if self.children is None:
            if self.program.functions[0].blocks:
                raise SerializationError("Missing exact phase leaf control owner")
            ports = quantum_control_signature(
                Signature(self.program.functions[0].registers or ()),
                ((quantum_bit_type(), ()),),
            )
            return PhaseContext(
                ProgramRecord((FunctionRecord(name, (), registers=tuple(ports)),))
            )
        context = self.renamed(name)
        assert context.children is not None
        controlled: dict[str, ControlAdder] = {}
        children: dict[str, PhaseContext] = {}
        for index, (callee, child) in enumerate(context.children.items()):
            target = child.controlled(f"{name}__controlled_{index}")
            controlled[callee] = _context_control_adder(target, children)
        result = control_component_program(context.program, controlled, entry=name)
        return PhaseContext(_reachable_component_program(result, name), children)


def _context_control_adder(
    target: PhaseContext, children: dict[str, PhaseContext]
) -> ControlAdder:
    def add(
        builder: ComponentProgramBuilder,
        control: BindingCollection,
        values: dict[str, BindingCollection],
    ) -> tuple[BindingCollection, tuple[BindingCollection, ...]]:
        entry = target.program.functions[0]
        callee = builder.import_program(target.program, entry=entry.name)
        children[callee] = target
        if target.bookkeeping:
            return control, builder.call_tuple(callee, values)
        assert entry.registers
        control_name = entry.registers[0].name
        outputs = builder.call_dict(callee, {control_name: control, **values})
        successor = outputs.pop(control_name)
        return successor, tuple(outputs.values())

    return add
