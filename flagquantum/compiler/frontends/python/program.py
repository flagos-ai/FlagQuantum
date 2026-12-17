"""Capture typed Python programs into existing checked register/effect records."""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace

from ...construction.analysis.ranges import unsigned_width
from ...construction.program_types import (
    _width_spec,
    adjoint,
    allocate,
    apply,
    control,
    crx,
    cx,
    drop,
    h,
    hadamard_transform,
    inplace_prepare_amplitudes,
    inplace_prepare_state,
    modular_exp,
    phase,
    phase_gate,
    prepare_amplitudes,
    prepare_bell_state,
    prepare_ghz_state,
    prepare_state,
    prepare_uniform_interval_state,
    qct_qst_type1,
    qct_qst_type2,
    qct_type2,
    qdrift,
    qft,
    qpe,
    qst_type2,
    r,
    reset,
    rx,
    rz,
    rzz,
    s,
    select_rotation,
    suzuki_trotter,
    swap,
    u,
    unitary,
    within,
    x,
)
from ...construction.verification.profile import _width
from ...construction.verification.register_profile import (
    equatorial_rotation,
    euler_rotation,
    register_type,
    register_width,
    verify_register_program,
)
from ..structured.model import (
    QUANTUM_EFFECT,
    Block,
    HybridProgram,
    Operation,
    Region,
    Value,
    ValueId,
)
from .borrowed_expression import borrowed_expression
from .calls import capture_helper_call
from .classical import ClassicalValue, bind_inputs, real_number
from .control import capture_control
from .evolution import (
    _Evolution,
    capture_qdrift,
    capture_suzuki_trotter,
    flush_evolutions,
)
from .fixed_xor import capture_fixed_xor
from .increment import capture_increment
from .matrix import capture_unitary
from .numeric import (
    assign_numeric,
    capture_numeric_expression,
    has_numeric,
    has_numeric_reads,
    needs_numeric,
    reject_numeric_reads,
)
from .phase import capture_polynomial_phase, is_unsigned_polynomial_phase
from .ports import _annotation_node, _Port, _resolve, program_ports, quantum_port
from .preparation import capture_preparation
from .python import _error, _QuantumFunction, _Source, capture
from .qpe import capture_qpe
from .regions import capture_adjoint, capture_unitary_within
from .rotation_table import capture_rotation_table
from .statements import capture_statements
from .storage import capture_reset, drop_hidden, hidden_declarations
from .transforms import capture_modular_exp, capture_transform
from .views import gate_target, locations, static_integer
from .xor import capture_expression_xor


class _Capture:
    def __init__(
        self, entry: _QuantumFunction, classical: Mapping[str, ClassicalValue]
    ) -> None:
        self.classical = classical
        self.entry = entry.source.node.name
        self.functions: list[HybridProgram] = []
        self.active: set[int] = set()
        self.seen: set[int] = set()
        self.nodes = 0
        self.serial = 0
        self.inline_calls = 0
        self.loop_steps = 0
        self.expanded_callbacks = 0
        self.effect_limit = 16384
        self.unitary_templates: dict[
            tuple[int, tuple[_Port, ...], tuple[tuple[str, ClassicalValue], ...]],
            HybridProgram,
        ] = {}
        self.cache: dict[
            tuple[int, tuple[int | None, ...], tuple[tuple[bool, int], ...]],
            tuple[HybridProgram, tuple[_Port, ...]],
        ] = {}
        self.expression_cache: dict[
            tuple[str, int, str, tuple[tuple[str, int], ...]], HybridProgram
        ] = {}

    def build(
        self,
        definition: _QuantumFunction,
        widths: tuple[int | None, ...] = (),
        formats: tuple[tuple[bool, int], ...] = (),
        *,
        root: bool = False,
    ) -> tuple[HybridProgram, tuple[_Port, ...]]:
        source = definition.source
        if id(definition) in self.active:
            _error(
                source, source.node, "program.recursion", "qfunc calls must be acyclic"
            )
        key = (id(definition), widths, formats)
        if key in self.cache:
            return self.cache[key]
        if self.serial >= 32 or len(self.active) >= 32:
            _error(
                source,
                source.node,
                "budget",
                "program specialization/call depth exceeds 32",
            )
        if id(definition) not in self.seen:
            self.seen.add(id(definition))
            self.nodes += sum(1 for _ in ast.walk(source.node))
            if self.nodes > 4096:
                _error(
                    source,
                    source.node,
                    "budget",
                    "program definitions exceed 4096 AST nodes",
                )
        ports = program_ports(definition)
        if root and (not ports or any(p.role != "output" for p in ports)):
            _error(
                source,
                source.node,
                "program.entry",
                "a program root requires Output-only ports",
            )
        if widths:
            if len(widths) != len(ports):
                _error(
                    source,
                    source.node,
                    "program.signature",
                    "qfunc argument count disagrees",
                )
            if formats and len(formats) != len(ports):
                _error(
                    source,
                    source.node,
                    "program.signature",
                    "numeric format count disagrees",
                )
            specialized = []
            for index, (port, width) in enumerate(zip(ports, widths, strict=True)):
                if port.width is not None and width is not None and port.width != width:
                    _error(
                        source,
                        source.node,
                        "program.width",
                        "declared and actual widths must agree",
                    )
                numeric = (
                    formats[index] if formats else (port.signed, port.fractional_bits)
                )
                if (
                    port.role == "const"
                    and port.width is not None
                    and numeric != (port.signed, port.fractional_bits)
                ):
                    _error(
                        source,
                        source.node,
                        "program.numeric.format",
                        "declared and actual numeric formats must agree",
                    )
                specialized.append(
                    replace(
                        port,
                        width=port.width if port.width is not None else width,
                        signed=numeric[0] if port.role == "const" else port.signed,
                        fractional_bits=(
                            numeric[1] if port.role == "const" else port.fractional_bits
                        ),
                    )
                )
            ports = tuple(specialized)
        name = (
            self.entry if root else f"{self.entry}.call{self.serial}.{source.node.name}"
        )
        self.serial += 1
        self.active.add(id(definition))
        try:
            builder = _Body(
                self, definition, name, ports, self.classical if root else None
            )
            program = builder.finish()
            resolved = tuple(
                replace(builder.ports[p.name], width=builder.widths[p.name])
                for p in ports
            )
        finally:
            self.active.remove(id(definition))
        self.cache[key] = (program, resolved)
        if not root:
            self.functions.append(program)
        return program, resolved


class _Body:
    def __init__(
        self,
        owner: _Capture,
        definition: _QuantumFunction,
        name: str,
        ports: tuple[_Port, ...],
        classical: Mapping[str, ClassicalValue] | None = None,
    ) -> None:
        self.owner, self.definition, self.name = owner, definition, name
        self.source = definition.source
        self.ports = {p.name: p for p in ports}
        self.inferred_numeric = {
            p.name
            for p in program_ports(definition)
            if p.kind == "qnum" and p.width is None
        }
        self.widths = {p.name: p.width for p in ports}
        self.registers: dict[str, Value] = {}
        self.hidden: set[str] = set()
        self.dropped: set[str] = set()
        self.entry = Value(ValueId(name, 0), QUANTUM_EFFECT)
        self.effect = self.entry
        self.counter = len(ports) + 1
        self.operations: list[Operation] = []
        self.evolutions: list[_Evolution] = []
        self.branch_depth = 0
        self.borrowed_unitary = False
        self.region_depth = 0
        self.expressions = 0
        self.aliases: dict[str, tuple[tuple[Value, int], ...]] | None = None
        self.alias_ports: dict[str, _Port] | None = None
        self.array_names = {p.name for p in ports if p.kind == "qarray"}
        self.loop_variables: dict[str, int] = {}
        self.classical = dict(classical or {})

    def register(self, node: ast.expr, inferred: int | None = None) -> Value:
        if self.aliases is not None:
            _error(
                self.source,
                node,
                "program.borrow",
                "mutable helpers accept gate effects only",
            )
        if not isinstance(node, ast.Name) or node.id not in self.ports:
            _error(self.source, node, "program.port", "use one declared quantum port")
        name = node.id
        if name in self.dropped:
            _error(
                self.source,
                node,
                "program.drop",
                "a dropped register cannot be accessed again",
            )
        width = self.widths[name]
        if width is None:
            self.widths[name] = width = inferred
        if width is None:
            _error(
                self.source,
                node,
                "program.width",
                "declare a width or initialize the port first",
            )
        if inferred is not None and inferred > width:
            _error(
                self.source,
                node,
                "program.width",
                "output width cannot fit the complete expression domain",
            )
        if name not in self.registers:
            index = (
                self.counter
                if name in self.hidden
                else tuple(self.ports).index(name) + 1
            )
            if name in self.hidden:
                self.counter += 1
            self.registers[name] = Value(
                ValueId(self.name, index), register_type(width)
            )
        return self.registers[name]

    def capture_effects(
        self,
        capture_body: Callable[[], None],
        *,
        expanded_callback: bool = False,
        retain: bool = False,
    ) -> tuple[Operation, ...]:
        """Capture a nested effect chain and detach it unless explicitly retained."""
        flush_evolutions(self)
        start, incoming = len(self.operations), self.effect
        self.region_depth += 1
        self.owner.expanded_callbacks += int(expanded_callback)
        keep = False
        try:
            capture_body()
            flush_evolutions(self)
            effects = tuple(self.operations[start:])
            keep = retain
            return effects
        finally:
            self.owner.expanded_callbacks -= int(expanded_callback)
            self.region_depth -= 1
            if not keep:
                del self.operations[start:]
                self.effect = incoming
                self.evolutions.clear()

    def emit(
        self,
        opcode: str,
        node: ast.expr | ast.stmt,
        values: Sequence[Value],
        **attributes: object,
    ) -> None:
        flush_evolutions(self)
        if len(self.operations) >= self.owner.effect_limit:
            _error(
                self.source,
                node,
                "budget",
                f"program exceeds {self.owner.effect_limit} effect operations",
            )
        following = Value(ValueId(self.name, self.counter), QUANTUM_EFFECT)
        self.counter += 1
        self.operations.append(
            Operation(
                opcode,
                (self.effect, *values),
                (following,),
                attributes,
                location=self.source.location(node),
            )
        )
        self.effect = following

    def assign(self, node: ast.AugAssign) -> None:
        if isinstance(node.op, ast.BitXor) and not (
            isinstance(node.value, ast.Constant) and type(node.value.value) is int
        ):
            if capture_fixed_xor(self, node):
                return
        if isinstance(node.op, (ast.Add, ast.Sub)):
            capture_increment(self, node)
            return
        visible = self.aliases if self.aliases is not None else self.ports
        if isinstance(node.op, ast.BitXor) and any(
            isinstance(child, ast.Name) and child.id in visible
            for child in ast.walk(node.value)
        ):
            capture_expression_xor(self, node)
            return
        if (
            isinstance(node.op, ast.BitXor)
            or needs_numeric(self, node.value)
            or (
                isinstance(node.target, ast.Name)
                and node.target.id in self.ports
                and (
                    has_numeric(self.ports[node.target.id])
                    or node.target.id in self.hidden
                )
            )
        ):
            assign_numeric(self, node)
            return
        if not isinstance(node.op, ast.BitOr):
            _error(
                self.source,
                node,
                "program.expression",
                "initialize fresh outputs with |= only",
            )
        if (
            isinstance(node.target, ast.Name)
            and node.target.id in self.ports
            and self.ports[node.target.id].kind == "qarray"
        ):
            _error(
                self.source,
                node,
                "program.expression",
                "initialize arrays with allocate or a preparation, not numeric assignment",
            )
        expr = node.value
        if (
            isinstance(expr, ast.Constant)
            and type(expr.value) is int
            and expr.value >= 0
        ):
            width = unsigned_width(expr.value)
            if width > 256:
                _error(
                    self.source,
                    expr,
                    "program.width",
                    "integer literal exceeds 256 bits",
                )
            self.emit(
                "qreg.initialize",
                node,
                (self.register(node.target, width),),
                value=expr.value,
            )
            return
        graph, actuals = self.capture_expression(expr, node)
        width = _width(graph.body.blocks[0].operations[-1].operands[0].type, 256)
        self.emit(
            "qreg.compute",
            node,
            (self.register(node.target, width), *actuals),
            callee=graph.name,
        )

    def capture_expression(
        self, expr: ast.expr, statement: ast.AST
    ) -> tuple[HybridProgram, tuple[Value, ...]]:
        if needs_numeric(self, expr):
            return capture_numeric_expression(self, expr)
        if self.aliases is None:
            reject_numeric_reads(self, expr, "unsigned expressions")
        bindings = {
            name: value for name, value in self.classical.items() if type(value) is int
        } | self.loop_variables
        if bindings:

            class IntegerLiterals(ast.NodeTransformer):
                def visit_Name(self, node: ast.Name) -> ast.expr:
                    if isinstance(node.ctx, ast.Load) and node.id in bindings:
                        return ast.copy_location(ast.Constant(bindings[node.id]), node)
                    return node

            specialized = IntegerLiterals().visit(deepcopy(expr))
            assert isinstance(specialized, ast.expr)
            expr = specialized
        allowed: tuple[type[ast.AST], ...] = (
            ast.BinOp,
            ast.Name,
            ast.Load,
            ast.Constant,
            ast.Add,
            ast.Mult,
            ast.Pow,
            ast.Mod,
            ast.FloorDiv,
            ast.BitAnd,
            ast.BitOr,
            ast.BitXor,
            ast.UnaryOp,
            ast.Invert,
            ast.Compare,
            ast.Eq,
            ast.NotEq,
            ast.Lt,
            ast.LtE,
            ast.Gt,
            ast.GtE,
            ast.IfExp,
            ast.BoolOp,
            ast.And,
            ast.Or,
            ast.Not,
        )
        if any(not isinstance(child, allowed) for child in ast.walk(expr)):
            _error(
                self.source,
                expr,
                "program.expression",
                "use unsigned arithmetic, comparisons, conditional values, bitwise values or an unsigned literal",
            )
        used = {child.id for child in ast.walk(expr) if isinstance(child, ast.Name)}
        visible = self.aliases if self.aliases is not None else self.ports
        if not used or not used.issubset(visible):
            _error(
                self.source,
                expr,
                "program.expression",
                "arithmetic reads declared quantum ports; basis initialization uses an unsigned literal",
            )
        if used.intersection(self.array_names):
            _error(
                self.source,
                expr,
                "program.expression",
                "array arithmetic is outside the numeric profile",
            )
        names = tuple(name for name in visible if name in used)

        if self.aliases is None:
            actuals = tuple(
                self.register(
                    ast.copy_location(ast.Name(id=name, ctx=ast.Load()), expr)
                )
                for name in names
            )
        else:
            expr, names, actuals = borrowed_expression(self, expr, names)
        expression_key = (
            self.source.filename,
            self.source.location(expr).line,
            ast.dump(expr, include_attributes=False),
            tuple(
                (name, register_width(value))
                for name, value in zip(names, actuals, strict=True)
            ),
        )
        if expression_key in self.owner.expression_cache:
            return self.owner.expression_cache[expression_key], actuals
        function = deepcopy(self.source.node)
        function.name = f"{self.name}.expr{self.expressions}"
        self.expressions += 1
        function.args = ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=name) for name in names],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        )
        function.decorator_list = []
        function.returns = None
        function.body = [ast.copy_location(ast.Return(value=deepcopy(expr)), statement)]
        graph = capture(
            _QuantumFunction(
                _Source(
                    function,
                    self.source.filename,
                    self.source.first_line,
                    self.source.indentation,
                )
            ),
            {
                name: register_width(value)
                for name, value in zip(names, actuals, strict=True)
            },
        )
        self.owner.functions.append(graph)
        self.owner.expression_cache[expression_key] = graph
        return graph, actuals

    def phase_number(self, node: ast.expr) -> float | None:
        return real_number(self, node)

    def resolve_callable(self, node: ast.expr) -> object:
        """Resolve operation identities while respecting all captured local scopes."""
        callable_root = node
        while isinstance(callable_root, ast.Attribute):
            callable_root = callable_root.value
        if isinstance(callable_root, ast.Name) and (
            callable_root.id
            in (self.aliases if self.aliases is not None else self.ports)
            or callable_root.id in self.classical
            or callable_root.id in self.loop_variables
        ):
            _error(
                self.source,
                node,
                "program.call",
                "a quantum port cannot shadow a callable",
            )
        return _resolve(self.definition, node)

    def call(
        self,
        node: ast.Call,
        *,
        inverse: bool = False,
        control_bit: Value | None = None,
        condition_inputs: tuple[Value, ...] = (),
    ) -> None:
        if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
            _error(
                self.source,
                node,
                "program.signature",
                "use positional arguments without unpacking",
            )
        function = self.resolve_callable(node.func)
        if function is not suzuki_trotter:
            flush_evolutions(self)
        if self.aliases is not None and not (
            any(
                function is marker
                for marker in (
                    h,
                    s,
                    x,
                    rx,
                    rz,
                    phase_gate,
                    phase,
                    control,
                    rzz,
                    cx,
                    swap,
                    crx,
                    r,
                    u,
                    hadamard_transform,
                    qft,
                    qct_type2,
                    qst_type2,
                    qct_qst_type2,
                    qct_qst_type1,
                    unitary,
                    inplace_prepare_amplitudes,
                    inplace_prepare_state,
                    modular_exp,
                    suzuki_trotter,
                    select_rotation,
                    qdrift,
                    reset,
                )
            )
            or isinstance(function, _QuantumFunction)
            and function.source.program
        ):
            _error(
                self.source,
                node,
                "program.borrow",
                "mutable helpers allow gates and mutable helper calls only",
            )
        if inverse and (
            not isinstance(function, _QuantumFunction)
            or not function.source.program
            or any(port.role != "const" for port in program_ports(function))
        ):
            _error(
                self.source,
                node,
                "program.adjoint",
                "adjoint requires a static Const-only qfunc",
            )
        if function is reset:
            capture_reset(self, node)
            return
        if function is control:
            capture_control(self, node)
        elif function is drop:
            drop_hidden(self, node)
        elif function is allocate:
            if len(node.args) not in {1, 2}:
                _error(
                    self.source,
                    node,
                    "program.signature",
                    "allocate accepts an output or static integer size and output",
                )
            size = None
            if len(node.args) == 2:
                size_node = node.args[0]
                if any(
                    isinstance(part, (ast.Call, ast.Attribute))
                    for part in ast.walk(size_node)
                ):
                    _error(
                        self.source,
                        size_node,
                        "program.width",
                        "allocation size must be a static integer in 1..256 without calls or attributes",
                    )
                try:
                    size = _width_spec(static_integer(self, size_node))
                except (TypeError, ValueError) as error:
                    _error(self.source, size_node, "program.width", str(error))
            target = node.args[-1]
            destination = self.register(target, size)
            if size is not None and register_width(destination) != size:
                _error(
                    self.source,
                    target,
                    "program.width",
                    "allocation and declared width must agree",
                )
            self.emit("qreg.allocate", node, (destination,))
        elif function is select_rotation:
            capture_rotation_table(self, node)
        elif function is qpe:
            capture_qpe(self, node)
        elif function is unitary:
            capture_unitary(self, node)
        elif function is suzuki_trotter:
            capture_suzuki_trotter(self, node)
        elif function is qdrift:
            capture_qdrift(self, node)
        elif function is modular_exp:
            capture_modular_exp(self, node)
        elif any(
            function is transform
            for transform in (qft, qct_type2, qst_type2, qct_qst_type2, qct_qst_type1)
        ):
            capture_transform(self, node, function)
        elif function is hadamard_transform:
            if len(node.args) != 1:
                _error(
                    self.source,
                    node,
                    "program.signature",
                    "hadamard_transform takes one quantum port",
                )
            for destination, bit in locations(self, node.args[0]):
                self.emit("qreg.gate", node, (destination,), gate="h", index=bit)
        elif any(function is gate for gate in (x, h, s, rx, rz, phase_gate, rzz)):
            angled = not any(function is gate for gate in (x, h, s))
            if len(node.args) != 1 + angled:
                _error(self.source, node, "program.signature", "invalid gate arity")
            attributes: dict[str, object] = {}
            if angled:
                angle = self.phase_number(node.args[0])
                if angle is None:
                    _error(
                        self.source,
                        node,
                        "program.angle",
                        "gate angle must be a finite static real",
                    )
                attributes["angle"] = angle
            if function is rzz:
                targets = locations(self, node.args[-1])
                if len(targets) != 2:
                    _error(
                        self.source,
                        node,
                        "program.width",
                        "RZZ requires exactly two bits",
                    )
                values = tuple(value for value, _ in targets)
                indices = tuple(index for _, index in targets)
                self.emit(
                    "qreg.pair_gate",
                    node,
                    values,
                    gate="rzz",
                    indices=indices,
                    **attributes,
                )
            else:
                destination, index = gate_target(self, node.args[-1])
                gate = next(
                    name
                    for marker, name in (
                        (x, "x"),
                        (h, "h"),
                        (s, "s"),
                        (rx, "rx"),
                        (rz, "rz"),
                        (phase_gate, "phase"),
                    )
                    if function is marker
                )
                self.emit(
                    "qreg.gate",
                    node,
                    (destination,),
                    gate=gate,
                    index=index,
                    **attributes,
                )
        elif any(
            function is preparation
            for preparation in (
                prepare_bell_state,
                prepare_ghz_state,
                prepare_amplitudes,
                prepare_state,
                inplace_prepare_amplitudes,
                inplace_prepare_state,
            )
        ):
            capture_preparation(self, node, function)
        elif function is cx or function is swap or function is crx:
            angled = function is crx
            if len(node.args) != 2 + angled:
                _error(
                    self.source, node, "program.signature", "invalid pair gate arity"
                )
            attributes = {"gate": function.__name__}
            if angled:
                angle = self.phase_number(node.args[0])
                if angle is None:
                    _error(
                        self.source,
                        node.args[0],
                        "program.angle",
                        "CRX requires a finite static real angle",
                    )
                attributes["angle"] = angle
            targets = tuple(gate_target(self, arg) for arg in node.args[int(angled) :])
            operands = tuple(value for value, _ in targets)
            indices = tuple(index for _, index in targets)
            if any(register_width(value) != 1 for value in operands):
                attributes["indices"] = indices
            self.emit("qreg.pair_gate", node, operands, **attributes)
        elif function is prepare_uniform_interval_state:
            if len(node.args) != 3:
                _error(
                    self.source,
                    node,
                    "program.signature",
                    "expected two bounds and a target",
                )
            start, stop, output = node.args
            if (
                not isinstance(start, ast.Constant)
                or type(start.value) is not int
                or not isinstance(stop, ast.Constant)
                or type(stop.value) is not int
            ):
                _error(
                    self.source,
                    node,
                    "program.prepare",
                    "uniform preparation requires literal integer bounds",
                )
            destination = self.register(output)
            self.emit(
                "qreg.uniform_interval",
                node,
                (destination,),
                start=start.value,
                stop=stop.value,
            )
        elif function is r:
            if len(node.args) != 3:
                _error(
                    self.source,
                    node,
                    "program.signature",
                    "R requires two angles and a target",
                )
            theta = self.phase_number(node.args[0])
            phi = self.phase_number(node.args[1])
            if theta is None or phi is None:
                _error(
                    self.source,
                    node,
                    "program.angle",
                    "R requires finite static real angles",
                )
            destination, index = gate_target(self, node.args[2])
            for gate, angle in equatorial_rotation(theta, phi):
                self.emit(
                    "qreg.gate",
                    node,
                    (destination,),
                    gate=gate,
                    index=index,
                    angle=angle,
                )
        elif function is u:
            if len(node.args) != 5:
                _error(
                    self.source,
                    node,
                    "program.signature",
                    "U requires four angles and a target",
                )
            theta, phi, lam, gamma = (self.phase_number(arg) for arg in node.args[:4])
            if theta is None or phi is None or lam is None or gamma is None:
                _error(
                    self.source,
                    node,
                    "program.angle",
                    "U requires finite static real angles",
                )
            destination, index = gate_target(self, node.args[4])
            for gate, angle in euler_rotation(theta, phi, lam):
                self.emit(
                    "qreg.gate",
                    node,
                    (destination,),
                    gate=gate,
                    index=index,
                    angle=angle,
                )
            self.emit("qreg.phase", node, (), angle=gamma)
        elif function is phase:
            if len(node.args) != 2:
                _error(
                    self.source,
                    node,
                    "program.signature",
                    "phase takes an expression and coefficient",
                )
            expr, coefficient = node.args
            reject_numeric_reads(self, coefficient, "phase coefficients")
            angle = self.phase_number(coefficient)
            if angle is None:
                _error(
                    self.source,
                    coefficient,
                    "program.phase",
                    "phase coefficient must be a finite static real",
                )
            constant = self.phase_number(expr)
            if constant is not None:
                radians = constant * angle
                if not math.isfinite(radians):
                    _error(
                        self.source,
                        expr,
                        "program.phase",
                        "constant phase angle must be finite",
                    )
                self.emit("qreg.phase", node, (), angle=radians)
            elif (
                self.aliases is not None
                or self.borrowed_unitary
                or self.owner.expanded_callbacks > 0
                or has_numeric_reads(self, expr)
                or any(
                    isinstance(
                        child,
                        (
                            ast.Subscript,
                            ast.Sub,
                            ast.USub,
                            ast.Div,
                            ast.Pow,
                            ast.BitAnd,
                            ast.BitOr,
                            ast.BitXor,
                            ast.Mod,
                            ast.Invert,
                        ),
                    )
                    or isinstance(child, ast.Name)
                    and child.id in self.classical
                    or isinstance(child, ast.Constant)
                    and type(child.value) is float
                    for child in ast.walk(expr)
                )
                or is_unsigned_polynomial_phase(self, expr, angle)
            ):
                capture_polynomial_phase(self, expr, angle, node)
            else:
                graph, actuals = self.capture_expression(expr, node)
                width = _width(
                    graph.body.blocks[0].operations[-1].operands[0].type, 256
                )
                attributes = {"angle": angle} if angle != math.pi or width != 1 else {}
                self.emit("qreg.phase", node, actuals, callee=graph.name, **attributes)
        elif isinstance(function, _QuantumFunction) and function.source.program:
            capture_helper_call(
                self,
                node,
                function,
                inverse=inverse,
                control_bit=control_bit,
                condition_inputs=condition_inputs,
            )
        else:
            _error(
                self.source,
                node.func,
                "program.call",
                "use a captured operation or a typed qfunc; host calls are not executed",
            )

    def region_marker(self, block: ast.With) -> object:
        if len(block.items) == 1:
            item = block.items[0]
            expression = item.context_expr
            if (
                item.optional_vars is None
                and isinstance(expression, ast.Call)
                and not expression.args
                and not expression.keywords
            ):
                return self.resolve_callable(expression.func)
        return None

    def declare_local(self, node: ast.AnnAssign) -> str:
        if not isinstance(node.target, ast.Name) or node.value is None:
            _error(
                self.source,
                node,
                "program.local",
                "assign an arithmetic expression to a fresh sized QNum local",
            )
        name = node.target.id
        if name in self.ports or name in self.classical or name in self.loop_variables:
            _error(
                self.source,
                node,
                "program.local",
                "a local cannot shadow a quantum name",
            )
        annotation = _annotation_node(self.source, node.annotation)
        port = quantum_port(self.definition, name, annotation, annotation, "output")
        if port.kind != "qnum" or port.width is None:
            _error(
                self.source,
                node,
                "program.local",
                "local declaration requires a sized QNum",
            )
        width = port.width
        value = Value(ValueId(self.name, self.counter), register_type(width))
        self.counter += 1
        self.ports[name] = port
        self.widths[name] = width
        self.registers[name] = value
        self.operations.append(
            Operation(
                "qreg.local",
                results=(value,),
                attributes={"name": f"{self.name}.{name}.{value.id.index}"},
                location=self.source.location(node),
            )
        )
        if needs_numeric(self, node.value) or has_numeric(port):
            update = ast.copy_location(
                ast.AugAssign(target=node.target, op=ast.BitOr(), value=node.value),
                node,
            )
            assign_numeric(self, update)
            if self.operations[-1].name != "qreg.compute":
                _error(
                    self.source,
                    node,
                    "program.numeric.local",
                    "a numeric local requires a quantum computation",
                )
            return name
        graph, actuals = self.capture_expression(node.value, node)
        self.emit("qreg.compute", node, (value, *actuals), callee=graph.name)
        return name

    def within_apply(self, prepare: ast.With, action: ast.stmt | None) -> None:
        if (
            self.region_marker(prepare) is not within
            or not isinstance(action, ast.With)
            or self.region_marker(action) is not apply
        ):
            _error(
                self.source,
                prepare,
                "program.region",
                "pair with within() with a following with apply()",
            )
        if not any(isinstance(statement, ast.AnnAssign) for statement in prepare.body):
            capture_unitary_within(self, prepare, action)
            return
        if self.aliases is not None:
            _error(
                self.source,
                prepare,
                "program.borrow",
                "mutable helpers accept gate effects only",
            )
        locals_in_order: list[str] = []
        for statement in prepare.body:
            if isinstance(statement, ast.AnnAssign):
                locals_in_order.append(self.declare_local(statement))
            else:
                _error(
                    self.source,
                    statement,
                    "program.within",
                    "within prepares fresh arithmetic locals only",
                )
        if not locals_in_order:
            _error(
                self.source,
                prepare,
                "program.within",
                "within requires a local computation",
            )
        for statement in action.body:
            if (
                isinstance(statement, ast.With)
                and self.region_marker(statement) is adjoint
            ):
                self.adjoint_scope(statement)
                continue
            if not isinstance(statement, ast.Expr) or not isinstance(
                statement.value, ast.Call
            ):
                _error(
                    self.source,
                    statement,
                    "program.apply",
                    "apply accepts phase and Const-only qfunc calls",
                )
            function = self.resolve_callable(statement.value.func)
            if function not in (phase, control) and (
                not isinstance(function, _QuantumFunction)
                or not function.source.program
                or any(p.role != "const" for p in program_ports(function))
            ):
                _error(
                    self.source,
                    statement,
                    "program.apply",
                    "apply accepts phase and Const-only qfunc calls",
                )
            self.call(statement.value)
        for name in reversed(locals_in_order):
            value = self.registers.pop(name)
            self.emit("qreg.uncompute", prepare, (value,))
            self.emit("qreg.release", prepare, (value,))
            del self.ports[name]
            del self.widths[name]

    def adjoint_scope(self, block: ast.With) -> None:
        capture_adjoint(self, block)

    def statements(self, body: Sequence[ast.stmt], *, nested: bool = False) -> None:
        capture_statements(self, body, nested=nested)

    def finish(self) -> HybridProgram:
        self.statements(self.source.node.body)
        return self.program()

    def program(self, *, numeric_formats: bool = False) -> HybridProgram:
        flush_evolutions(self)
        values = {
            name: self.register(
                ast.copy_location(ast.Name(id=name, ctx=ast.Load()), self.source.node)
            )
            for name in self.ports
            if name not in self.hidden
        }
        hidden = hidden_declarations(self)
        borrowed = tuple(
            values[p.name] for p in self.ports.values() if p.role == "const"
        )
        outputs = tuple(
            values[p.name] for p in self.ports.values() if p.role == "output"
        )
        declarations = tuple(
            Operation(
                "qreg.declare",
                results=(values[p.name],),
                attributes={
                    "name": p.name,
                    **(
                        {"numeric_format": (p.signed, p.fractional_bits)}
                        if numeric_formats
                        or any(has_numeric(port) for port in self.ports.values())
                        else {}
                    ),
                },
                location=self.source.location(self.source.node),
            )
            for p in self.ports.values()
            if p.role == "output"
        )
        return HybridProgram(
            self.name,
            Region(
                (
                    Block(
                        (self.entry, *borrowed),
                        (
                            *declarations,
                            *hidden,
                            *self.operations,
                            Operation(
                                "qreg.return",
                                (self.effect, *borrowed, *outputs),
                                location=self.source.location(self.source.node),
                            ),
                        ),
                    ),
                )
            ),
            location=self.source.location(self.source.node),
        )


def capture_program(
    definition: _QuantumFunction,
    classical_inputs: Mapping[str, float | Sequence[float]] | None = None,
) -> tuple[HybridProgram, tuple[HybridProgram, ...]]:
    """Capture the reachable typed graph; existing Compiler verifies all effects."""
    from .quantized import try_capture_quantized

    quantized = try_capture_quantized(definition)
    if quantized is not None:
        if classical_inputs:
            _error(
                definition.source,
                definition.source.node,
                "program.quantized.binding",
                "closed quantized programs do not take classical bindings",
            )
        verify_register_program(quantized, ())
        return quantized, ()
    owner = _Capture(definition, bind_inputs(definition, classical_inputs))
    program, _ = owner.build(definition, root=True)
    functions = tuple(owner.functions)
    verify_register_program(program, functions, max_effects=owner.effect_limit)
    return program, functions
