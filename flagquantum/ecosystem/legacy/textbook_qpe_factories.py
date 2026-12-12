# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructors follow Qualtran v0.7.0 phase_estimation/text_book_qpe.py.

"""Resolve stored phase estimation through owned window and phase-call recipes."""

from collections.abc import Callable, Mapping
from functools import partial

import sympy

from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.formats.symbolic_parameters import symbolic_parameter_value
from flagquantum.compiler.registers.phase.phase_estimation_component import (
    phase_estimation_program,
    rectangular_z_phase_estimation_program,
)
from flagquantum.compiler.registers.phase.textbook_qft_component import (
    textbook_qft_program,
)
from flagquantum.core.ir.program import FunctionRecord, ProgramRecord
from flagquantum.core.types.registers import Register
from flagquantum.core.value_math import SymbolicInt, SymbolicReal
from flagquantum.ecosystem.legacy.phase_window_factories import (
    phase_window_library_factories,
)
from flagquantum.ecosystem.legacy.qft_factories import qft_factories
from flagquantum.ecosystem.legacy.rotation_factories import (
    _real_argument,
    rotation_factories,
)
from flagquantum.ecosystem.legacy.word_factories import _rename_program
from flagquantum.errors import SerializationError

_Z = "qualtran.bloqs.basic_gates.rotation.ZPowGate"
_WINDOW = "qualtran.bloqs.phase_estimation.qpe_window_state.RectangularWindowState"
_QFT = "qualtran.bloqs.qft.qft_text_book.QFTTextBook"
_QPE = "qualtran.bloqs.phase_estimation.text_book_qpe.TextbookQPE"
_ADJOINT = "qualtran._infra.adjoint.Adjoint"
ExactPair = tuple[ProgramRecord, ProgramRecord]


def textbook_qpe_library_factories(
    *,
    preparation_factories: Mapping[str, ComponentFactory] | None = None,
    preparation_pair: Callable[[FunctionRecord], ExactPair] | None = None,
    unitary_powers: (
        Callable[[FunctionRecord, int], tuple[ExactPair, ...]] | None
    ) = None,
) -> dict[str, ComponentFactory]:
    """Retain constructor provenance instead of inferring a child from its ports.

    The four original examples use ZPow and rectangular preparation. Other
    unitary/window owners compose their explicit powered Programs through the
    shared Compiler owner; they are not replaced by same-width ZPow recipes.
    Preparation providers register complete native Programs in this compilation
    context. Compiler never imports their Algorithms or SDK owners.
    Symbolic declarations remain logical and cannot be bound for execution.
    """
    if (preparation_pair is None) != (unitary_powers is None):
        raise ValueError("QPE dependency owners must be supplied together")
    phases: dict[FunctionRecord, SymbolicReal] = {}
    windows: dict[FunctionRecord, ProgramRecord] = {}
    fourier: dict[FunctionRecord, tuple[SymbolicInt, bool, bool]] = {}
    estimates: dict[
        FunctionRecord, tuple[ProgramRecord, SymbolicReal, bool, bool, bool]
    ] = {}
    owned_estimates: dict[
        FunctionRecord,
        tuple[ExactPair, tuple[ExactPair, ...], ExactPair, tuple[Register, ...], bool],
    ] = {}

    def checked(
        name: str, registers: tuple[Register, ...] | None, record: ProgramRecord
    ) -> ProgramRecord:
        if registers is not None and registers != record.functions[0].registers:
            raise SerializationError("Invalid phase-estimation register signature")
        return _rename_program(record, name)

    def z(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord | ProgramRecord:
        record = rotation_factories()[_Z](name, registers, arguments)
        root = record.functions[0] if isinstance(record, ProgramRecord) else record
        phases[root] = _real_argument(arguments, "exponent", 1.0)
        return record

    def window(
        factory: ComponentFactory,
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord | ProgramRecord:
        record = factory(name, registers, arguments)
        if isinstance(record, ProgramRecord):
            windows[record.functions[0]] = record
        elif record.registers is not None:
            windows[record] = ProgramRecord((record,))
        return record

    def qft(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord | ProgramRecord:
        record = qft_factories()[_QFT](name, registers, arguments)
        root = record.functions[0] if isinstance(record, ProgramRecord) else record
        assert root.registers is not None
        fourier[root] = (
            root.registers[0].bitsize,
            bool(arguments.get("with_reverse", True)),
            False,
        )
        return record

    def make(
        name: str,
        registers: tuple[Register, ...] | None,
        preparation: ProgramRecord,
        exponent: SymbolicReal,
        reverse: bool,
        qft_inverse: bool,
        inverse: bool,
    ) -> ProgramRecord:
        ports = preparation.functions[0].registers
        assert ports is not None
        width = ports[0].bitsize
        if type(width) is not int:
            # The source carries symbolic widths without decomposing a circuit.
            from flagquantum.core.types.register_types import quantum_bit_type

            target = Register("q", quantum_bit_type())
            signature = (ports[0].adjoint() if inverse else ports[0], target)
            record = ProgramRecord((FunctionRecord(name, (), registers=signature),))
        else:
            angle = (
                symbolic_parameter_value(exponent)
                if isinstance(exponent, sympy.Expr)
                else exponent
            )
            record = rectangular_z_phase_estimation_program(
                preparation,
                angle,
                with_reverse=reverse,
                qft_adjoint=qft_inverse,
                adjoint=inverse,
            )
        record = checked(name, registers, record)
        estimates[record.functions[0]] = (
            preparation,
            exponent,
            reverse,
            qft_inverse,
            inverse,
        )
        return record

    def estimate(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        if not {
            "unitary",
            "ctrl_state_prep",
        } <= arguments.keys() or arguments.keys() - {
            "unitary",
            "ctrl_state_prep",
            "qft_inv",
        }:
            raise SerializationError(
                "Phase estimation requires unitary, preparation and optional inverse QFT"
            )
        unitary, prep = arguments["unitary"], arguments["ctrl_state_prep"]
        if (
            not isinstance(unitary, FunctionRecord)
            or not isinstance(prep, FunctionRecord)
            or prep not in windows
        ):
            raise SerializationError("Missing exact unitary/window constructor context")
        assert prep.registers is not None
        width = prep.registers[0].bitsize
        inverse_qft = arguments.get("qft_inv")
        if "qft_inv" not in arguments:
            reverse, direction = True, True
        elif isinstance(inverse_qft, FunctionRecord) and inverse_qft in fourier:
            qft_width, reverse, direction = fourier[inverse_qft]
            if qft_width != width:
                raise SerializationError("Phase word and Fourier widths differ")
        else:
            raise SerializationError("Missing exact Fourier constructor context")
        if unitary not in phases:
            if preparation_pair is None or unitary_powers is None:
                raise SerializationError("Missing exact unitary constructor context")
            if type(width) is not int or width < 1 or unitary.registers is None:
                raise SerializationError("Owned QPE needs concrete typed dependencies")
            preparation = preparation_pair(prep)
            if preparation[0] != windows[prep]:
                raise SerializationError("QPE preparation owner context differs")
            powers = unitary_powers(unitary, width)
            fourier_pair = (
                textbook_qft_program(width, with_reverse=reverse, adjoint=direction),
                textbook_qft_program(
                    width, with_reverse=reverse, adjoint=not direction
                ),
            )
            return make_owned(
                name,
                registers,
                preparation,
                powers,
                fourier_pair,
                unitary.registers,
                False,
            )
        return make(
            name, registers, windows[prep], phases[unitary], reverse, direction, False
        )

    def make_owned(
        name: str,
        registers: tuple[Register, ...] | None,
        preparation: ExactPair,
        powers: tuple[ExactPair, ...],
        fourier_pair: ExactPair,
        targets: tuple[Register, ...],
        inverse: bool,
    ) -> ProgramRecord:
        record = phase_estimation_program(
            preparation[0],
            tuple(pair[0] for pair in powers),
            fourier_pair[0],
            targets,
            adjoint=inverse,
            inverse_pairs=(preparation, *powers, fourier_pair),
        )
        record = checked(name, registers, record)
        owned_estimates[record.functions[0]] = (
            preparation,
            powers,
            fourier_pair,
            targets,
            inverse,
        )
        return record

    def adjoint(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord | ProgramRecord:
        child = arguments.get("subbloq")
        if arguments.keys() != {"subbloq"} or not isinstance(child, FunctionRecord):
            raise SerializationError(
                "Phase-estimation adjoint requires a resolved child"
            )
        if child in fourier:
            width, reverse, inverse = fourier[child]
            if type(width) is int and width > 0:
                record = checked(
                    name,
                    registers,
                    textbook_qft_program(
                        width, with_reverse=reverse, adjoint=not inverse
                    ),
                )
                root = record.functions[0]
            else:
                root = FunctionRecord(name, (), registers=child.registers)
                record = ProgramRecord((root,))
                if registers is not None and registers != root.registers:
                    raise SerializationError(
                        "Invalid symbolic Fourier register signature"
                    )
            fourier[root] = (width, reverse, not inverse)
            return record
        if child in estimates:
            preparation, exponent, reverse, direction, inverse = estimates[child]
            return make(
                name, registers, preparation, exponent, reverse, direction, not inverse
            )
        if child in owned_estimates:
            preparation_pair_, powers, fourier_pair_, targets, inverse = (
                owned_estimates[child]
            )
            return make_owned(
                name,
                registers,
                preparation_pair_,
                powers,
                fourier_pair_,
                targets,
                not inverse,
            )
        raise SerializationError("Missing exact phase-estimation adjoint context")

    preparations = {
        _WINDOW: phase_window_library_factories()[_WINDOW],
        **(preparation_factories or {}),
    }
    return {
        **{key: partial(window, factory) for key, factory in preparations.items()},
        _Z: z,
        _QFT: qft,
        _QPE: estimate,
        _ADJOINT: adjoint,
    }
