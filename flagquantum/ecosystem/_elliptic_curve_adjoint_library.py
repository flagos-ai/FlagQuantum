# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Exact constructor reversal follows Qualtran v0.7.0 ecc/ec_add.py.

"""Select explicit exact arithmetic owners for curve source adjoints."""

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from itertools import product

import sympy

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.types.register_types import (
    montgomery_register_type,
    unsigned_register_type,
)
from flagquantum.core.types.registers import Register, RegisterSide
from flagquantum.core.types.signatures import Signature
from flagquantum.ecosystem.legacy.basis_vector_factories import basis_vector_factories
from flagquantum.ecosystem.legacy.constant_control_factories import (
    unresolved_constant_addition_program,
)
from flagquantum.ecosystem.legacy.modular_addition_factories import _integer
from flagquantum.ecosystem.legacy.symbolic_modular_controls import (
    symbolic_modular_subtraction_program,
)
from flagquantum.ecosystem.legacy.word_factories import _rename_program

from ..compiler.formats.component_library.arguments import AffinePointArgument
from ..compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from ..compiler.registers.arithmetic.constant_addition_component import (
    constant_addition_program,
)
from ..compiler.registers.bits.bitwise_component import bitwise_word_program
from ..compiler.registers.bits.bitwise_component_control import (
    controlled_bitwise_word_program,
)
from ..compiler.registers.component_adjoint import (
    adjoint_component_calls,
    adjoint_component_hierarchy_calls,
)
from ..compiler.registers.component_gate_function import bit_gate_function
from ..compiler.registers.control.conjunction_program import and_component_program
from ..compiler.registers.control.multi_control_component import (
    multi_control_x_program,
    positive_controlled_multi_x_program,
)
from ..compiler.registers.modular.controlled_modular_subtraction_component import (
    controlled_modular_subtraction_program,
)
from ..compiler.registers.modular.modular_subtraction_component import (
    modular_subtraction_program,
)
from ..core.ir.program import FunctionRecord, ProgramRecord
from ..core.value_math import SymbolicInt
from ..errors import SerializationError
from ._elliptic_curve_addition_library import elliptic_curve_addition_factories
from ._elliptic_curve_arithmetic_library import (
    curve_inverse_program,
    curve_modular_program,
    curve_multiplication_program,
)
from ._elliptic_curve_window_library import elliptic_curve_window_factories
from ._source_constructor_adjoints import constructor_adjoint_factories


def curve_arithmetic_adjoint_pairs(
    width: int,
    modulus: SymbolicInt,
    window: SymbolicInt,
    *,
    include_multiplication: bool = True,
) -> tuple[tuple[ProgramRecord, ProgramRecord], ...]:
    """Reuse source-defined directions, never reverse a measured instruction list."""
    pairs: list[tuple[ProgramRecord, ProgramRecord]] = []
    dtype = montgomery_register_type(width)
    # These exact source constructors return themselves from adjoint(). Keep
    # their complete owned bodies instead of reversing independent Split calls
    # or reversing the internal measured predicate implementation.
    self_adjoint = [
        *(
            owner
            for word in (dtype, montgomery_register_type(2 * width))
            for owner in (
                bitwise_word_program(word, "xor"),
                bitwise_word_program(word, "bitwise_not"),
                controlled_bitwise_word_program(word, "xor"),
                positive_controlled_multi_x_program((0,) * int(word.num_qubits)),
            )
        ),
        *(
            multi_control_x_program(values)
            for values in sorted(
                {
                    (0,) * (2 * width),
                    (0, 0, 0),
                    (0, 1, 1),
                    (1, 1, 1),
                    (1, 1),
                }
            )
        ),
    ]
    pairs.extend((owner, owner) for owner in self_adjoint)
    if type(modulus) is int and 0 <= modulus + 1 < 1 << width:
        forward, inverse = (
            constant_addition_program(
                unsigned_register_type(width),
                modulus + 1,
                control_value=1,
                adjoint=direction,
            )
            for direction in (False, True)
        )
        pairs.extend(((forward, inverse), (inverse, forward)))
    for kind in ("ModAdd", "CModAdd", "ModDbl"):
        forward = curve_modular_program(kind, dtype, modulus)
        inverse = curve_modular_program(kind, dtype, modulus, adjoint=True)
        pairs.extend(((forward, inverse), (inverse, forward)))
    for controlled, owner in (
        (False, modular_subtraction_program),
        (True, controlled_modular_subtraction_program),
    ):
        forward, inverse = (
            (
                symbolic_modular_subtraction_program(
                    dtype,
                    modulus,
                    control_value=1 if controlled else None,
                    adjoint=direction,
                )
                if isinstance(modulus, sympy.Expr)
                else owner(dtype, modulus, adjoint=direction)
            )
            for direction in (False, True)
        )
        pairs.extend(((forward, inverse), (inverse, forward)))
    forward, inverse = (
        curve_inverse_program(width, modulus, adjoint=direction)
        for direction in (False, True)
    )
    pairs.extend(((forward, inverse), (inverse, forward)))
    if include_multiplication:
        forward, inverse = (
            curve_multiplication_program(width, window, modulus, adjoint=direction)
            for direction in (False, True)
        )
        pairs.extend(((forward, inverse), (inverse, forward)))
    for values in product((0, 1), repeat=2):
        forward, inverse = (
            and_component_program(
                (values[0], values[1]), name="and", uncompute=direction
            )
            for direction in (False, True)
        )
        pairs.extend(((forward, inverse), (inverse, forward)))
    factories = basis_vector_factories()
    for state, effect, arguments in (
        ("ZeroState", "ZeroEffect", {}),
        ("IntState", "IntEffect", {"bitsize": width, "val": 0}),
    ):
        args: dict[str, ResolvedArgument] = dict(arguments)
        programs = []
        for kind in (state, effect):
            record = factories["qualtran.bloqs.basic_gates.z_basis." + kind](
                kind, None, args
            )
            programs.append(
                record
                if isinstance(record, ProgramRecord)
                else ProgramRecord((record,))
            )
        pairs.extend(((programs[0], programs[1]), (programs[1], programs[0])))
    return tuple(pairs)


def literal_curve_stage_adjoint(
    record: ProgramRecord,
    width: int,
    modulus: SymbolicInt,
    window: SymbolicInt,
    *,
    components: tuple[tuple[ProgramRecord, ProgramRecord], ...] = (),
    declared_adjoints: Mapping[str, ProgramRecord] | None = None,
) -> ProgramRecord:
    """Derive available typed calls, stopping at complete exact owned subroutines."""
    # A template can only match this exact five-port interface. Do not construct
    # an unrelated dirty multiplier: its stronger carry-width precondition does
    # not apply to independently valid flag or cleanup stages.
    include_multiplication = any(
        tuple(register.name for register in function.registers or ())
        == ("x", "y", "target", "qrom_indices", "reduced")
        for function in record.functions
    )
    pairs = [
        *curve_arithmetic_adjoint_pairs(
            width, modulus, window, include_multiplication=include_multiplication
        ),
        *components,
    ]
    inverse_gates = {
        "x": "x",
        "y": "y",
        "z": "z",
        "h": "h",
        "s": "sdg",
        "sdg": "s",
        "t": "tdg",
        "tdg": "t",
        "cx": "cx",
        "cz": "cz",
        "ccx": "ccx",
        "swap": "swap",
    }
    seen_gate_ports: set[tuple[Register, ...]] = set()
    for function in record.functions[1:]:
        registers = function.registers
        if not registers or any(
            r.side is not RegisterSide.THRU or r.bitsize != 1 or r.dtype.num_cbits
            for r in registers
        ):
            continue
        wires = sum(r.total_qubits() for r in registers)
        if type(wires) is not int or wires not in (1, 2, 3):
            continue
        if registers in seen_gate_ports:
            continue
        seen_gate_ports.add(registers)
        for forward, inverse in inverse_gates.items():
            arity = (
                3 if forward == "ccx" else 2 if forward in {"cx", "cz", "swap"} else 1
            )
            if wires != arity:
                continue
            pairs.append(
                (
                    ProgramRecord(
                        (
                            bit_gate_function(
                                "gate",
                                registers,
                                CircuitIR(
                                    wires, (Instruction(forward, tuple(range(wires))),)
                                ),
                            ),
                        )
                    ),
                    ProgramRecord(
                        (
                            bit_gate_function(
                                "gate_inverse",
                                registers,
                                CircuitIR(
                                    wires, (Instruction(inverse, tuple(range(wires))),)
                                ),
                            ),
                        )
                    ),
                )
            )
    declared = dict(declared_adjoints or {})
    multipliers = (
        tuple(
            curve_multiplication_program(width, window, modulus, adjoint=direction)
            for direction in (False, True)
        )
        if any(
            not f.blocks and (f.name == "multiply" or f.name.endswith("_multiply"))
            for f in record.functions[1:]
        )
        else ()
    )
    for function in record.functions[1:]:
        if function.blocks:
            continue
        if function.name == "multiply" or function.name.endswith("_multiply"):
            for direction, multiplier in enumerate(multipliers):
                if function.registers == multiplier.functions[0].registers:
                    declared[function.name] = multipliers[1 - direction]
                    break
        elif isinstance(modulus, sympy.Expr) and (
            function.name == "controlled_correction"
            or function.name.endswith("_controlled_correction")
        ):
            ports = function.registers or ()
            if len(ports) != 2:
                raise SerializationError("Invalid curve modulus-correction role")
            correction_program = unresolved_constant_addition_program(
                ports[1].dtype,
                modulus + 1,
                name="controlled_correction",
                controlled=True,
            )
            if function.registers != correction_program.functions[0].registers:
                raise SerializationError("Invalid curve modulus-correction signature")
            declared[function.name] = unresolved_constant_addition_program(
                ports[1].dtype,
                modulus + 1,
                name="controlled_correction_inverse",
                controlled=True,
                adjoint=True,
            )
    return adjoint_component_hierarchy_calls(
        record, tuple(pairs), declared_adjoints=declared
    )


def _curve_constructor_inverse(
    kind: str,
    owner: ComponentFactory,
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> FunctionRecord | ProgramRecord:
    forward = owner(name + "_forward", None, arguments)
    record = (
        forward if isinstance(forward, ProgramRecord) else ProgramRecord((forward,))
    )
    signature = tuple(Signature(record.functions[0].registers or ()).adjoint())
    if registers is not None and registers != signature:
        raise SerializationError("Invalid original curve adjoint signature")
    if not record.functions[0].blocks:
        return FunctionRecord(name, (), registers=signature)
    width, modulus = (_integer(arguments, key) for key in ("n", "mod"))
    window = _integer({"window_size": arguments.get("window_size", 1)}, "window_size")
    if type(width) is not int and kind == "ECAdd":
        # This exact root owns six specific directional stage constructors.
        # Each symbolic-width stage is source-refused; retain those named
        # inverse declarations instead of matching arbitrary empty signatures.
        functions = {f.name: f for f in record.functions}
        declared: dict[str, ProgramRecord] = {}
        for op in record.functions[0].blocks[0].operations:
            child = functions[op.callee or ""]
            if child.blocks:
                raise SerializationError("Unexpected symbolic curve stage body")
            declared[child.name] = ProgramRecord(
                (
                    FunctionRecord(
                        child.name + "_inverse",
                        (),
                        registers=tuple(Signature(child.registers or ()).adjoint()),
                    ),
                )
            )
        return _rename_program(
            adjoint_component_hierarchy_calls(record, (), declared_adjoints=declared),
            name,
        )
    if type(width) is not int:
        raise SerializationError("Missing exact symbolic-width curve inverse owner")
    assert isinstance(width, int)
    return _rename_program(
        literal_curve_stage_adjoint(record, width, modulus, window), name
    )


def elliptic_curve_adjoint_factories() -> dict[str, ComponentFactory]:
    """Retain original curve constructor recipes for explicit exact inverses."""
    owners = elliptic_curve_addition_factories()
    windows = elliptic_curve_window_factories()
    inverses = {
        key: partial(_curve_constructor_inverse, key.rsplit(".", 1)[-1], owner)
        for key, owner in owners.items()
    }
    inverses.update(
        {
            key: partial(_window_constructor_inverse, owner)
            for key, owner in windows.items()
        }
    )
    return constructor_adjoint_factories({**owners, **windows}, inverses)


def _window_constructor_inverse(
    owner: ComponentFactory,
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> FunctionRecord | ProgramRecord:
    forward = owner(name + "_forward", None, arguments)
    record = (
        forward if isinstance(forward, ProgramRecord) else ProgramRecord((forward,))
    )
    signature = tuple(Signature(record.functions[0].registers or ()).adjoint())
    if registers is not None and registers != signature:
        raise SerializationError("Invalid original curve window adjoint signature")
    if not record.functions[0].blocks:
        return FunctionRecord(name, (), registers=signature)
    width = _integer(arguments, "n")
    window = _integer({"window": arguments.get("mul_window_size", 1)}, "window")
    point = arguments.get("R")
    assert isinstance(point, AffinePointArgument)
    definitions = {f.name: f for f in record.functions}
    calls = record.functions[0].blocks[0].operations
    if len(calls) != 5:
        raise SerializationError("Invalid source window composition")
    children = []
    for position in (1, 2, 3):
        child = definitions[calls[position].callee or ""]
        needed: set[str] = set()
        pending = [child.name]
        for dependency in pending:
            if dependency in needed:
                continue
            needed.add(dependency)
            pending.extend(
                op.callee
                for block in definitions[dependency].blocks
                for op in block.operations
                if op.callee is not None
            )
        children.append(
            replace(
                record,
                functions=(
                    child,
                    *(
                        f
                        for f in record.functions
                        if f.name in needed and f.name != child.name
                    ),
                ),
            )
        )
    lookup, addition, erase = children
    inverse_result = _curve_constructor_inverse(
        "ECAdd",
        elliptic_curve_addition_factories()[
            "qualtran.bloqs.cryptography.ecc.ec_add.ECAdd"
        ],
        addition.functions[0].name + "_inverse",
        None,
        {"n": width, "mod": point.mod, "window_size": window},
    )
    inverse_addition = (
        inverse_result
        if isinstance(inverse_result, ProgramRecord)
        else ProgramRecord((inverse_result,))
    )
    # QROAMClean and its wrapper explicitly return each other from adjoint().
    # This logical pair retains the loaded-domain promise and never reverses
    # the paper-based measurement erasure's primitive instructions.
    inverse = adjoint_component_calls(
        record, ((lookup, erase), (erase, lookup), (addition, inverse_addition))
    )
    return _rename_program(inverse, name)
