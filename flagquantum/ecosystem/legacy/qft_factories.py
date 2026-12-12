# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructor adapted from locked Qualtran v0.7.0 qft/qft_text_book.py.

"""Resolve textbook Fourier metadata through its existing component graph."""

from collections.abc import Mapping

from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.registers.phase.textbook_qft_component import (
    textbook_qft_program,
)
from flagquantum.core.ir.program import FunctionRecord, ProgramRecord
from flagquantum.core.types.register_types import unsigned_register_type
from flagquantum.core.types.registers import Register
from flagquantum.ecosystem.legacy.modular_addition_factories import _integer
from flagquantum.ecosystem.legacy.word_factories import _rename_program
from flagquantum.errors import SerializationError


def _textbook_qft_factory(
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> FunctionRecord | ProgramRecord:
    if "bitsize" not in arguments or arguments.keys() - {"bitsize", "with_reverse"}:
        raise SerializationError("Textbook QFT requires bitsize and optional reversal")
    width = _integer(arguments, "bitsize")
    reverse = arguments.get("with_reverse", True)
    if type(reverse) not in (bool, int) or reverse not in (0, 1):
        raise SerializationError("Textbook QFT reversal requires a boolean")
    ports = (Register("q", unsigned_register_type(width)),)
    if registers is not None and registers != ports:
        raise SerializationError("Invalid textbook QFT register signature")
    if type(width) is not int or width == 0:
        return FunctionRecord(name, (), registers=ports)
    return _rename_program(
        textbook_qft_program(width, with_reverse=bool(reverse)), name
    )


def qft_factories() -> dict[str, ComponentFactory]:
    """Supply textbook Fourier construction with its complete native helper closure."""
    return {"qualtran.bloqs.qft.qft_text_book.QFTTextBook": _textbook_qft_factory}
