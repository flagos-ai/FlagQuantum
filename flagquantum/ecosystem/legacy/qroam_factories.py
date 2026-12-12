# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructors adapted from Qualtran v0.7.0 data_loading/qroam_clean.py.

"""Resolve clean lookup constructors without replacing the source erasure leaf."""

from collections.abc import Mapping
from typing import cast

from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.registers.lookup.qroam_clean_adjoint_component import (
    qroam_clean_adjoint_wrapper_program,
)
from flagquantum.compiler.registers.lookup.qroam_clean_component import (
    qroam_clean_program,
)
from flagquantum.compiler.registers.lookup.qrom_table import QromTable
from flagquantum.compiler.registers.lookup.source_qroam_clean import QroamCleanTable
from flagquantum.core.ir.program import FunctionRecord, ProgramRecord
from flagquantum.core.types.registers import Register, RegisterSide
from flagquantum.core.types.signatures import Signature
from flagquantum.ecosystem.legacy.lookup_metadata import read_blocked_lookup_arguments
from flagquantum.ecosystem.legacy.qrom_factories import _dimensions
from flagquantum.ecosystem.legacy.word_factories import _rename_program
from flagquantum.errors import SerializationError


def _erasure_signature(table: QromTable) -> tuple[Register, ...]:
    return tuple(
        (
            Register(
                register.name,
                register.dtype,
                register.shape_symbolic,
                RegisterSide.LEFT,
            )
            if register.name.startswith("target")
            else register
        )
        for register in table.signature
    )


def _check_signature(
    expected: tuple[Register, ...], supplied: tuple[Register, ...] | None
) -> None:
    if supplied is not None and expected != supplied:
        raise SerializationError("Invalid clean QROAM register signature")


def qroam_factories(*, reserve_workspace: bool = True) -> dict[str, ComponentFactory]:
    """Keep forward recipes and reshape calls local to one library compilation.

    Native forward lookup uses shared source-reserved unary storage. The source
    adjoint is a model-only leaf, so its declaration remains bodyless. Separately
    certified native measurement erasure is not silently substituted for it.
    """
    recipes: dict[FunctionRecord, tuple[QromTable, QroamCleanTable]] = {}

    def forward(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        base, logs = read_blocked_lookup_arguments(arguments)
        if any(base.target_shapes):
            raise SerializationError("QROAMClean requires scalar dataset targets")
        assert base.datasets is not None
        table = QroamCleanTable(cast(tuple[int, ...], base.shape), logs, base.datasets)
        record = _rename_program(
            qroam_clean_program(
                table,
                cast(tuple[int, ...], base.target_bitsizes),
                selection_widths=cast(tuple[int, ...], base.selection_bitsizes),
                num_controls=cast(int, base.num_controls),
                reserve_workspace=reserve_workspace,
            ),
            name,
        )
        root = record.functions[0]
        assert root.registers is not None
        _check_signature(root.registers, registers)
        recipes[root] = (base, table)
        return record

    def leaf(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord:
        base, _ = read_blocked_lookup_arguments(arguments)
        signature = _erasure_signature(base)
        _check_signature(signature, registers)
        return FunctionRecord(name, (), registers=signature)

    def wrapper(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        if set(arguments) != {"qroam_clean", "log_block_sizes"}:
            raise SerializationError(
                "QROAM erasure wrapper requires lookup and block metadata"
            )
        child = arguments["qroam_clean"]
        if not isinstance(child, FunctionRecord) or child not in recipes:
            raise SerializationError("Missing clean QROAM constructor context")
        _dimensions(arguments["log_block_sizes"])
        base, table = recipes[child]
        assert child.registers is not None
        signature = Signature(child.registers).adjoint()
        _check_signature(tuple(signature), registers)
        padded = tuple(
            n * k for n, k in zip(table.batch_shape, table.block_shape, strict=True)
        )
        leaf_table = QromTable.from_shape(
            padded,
            base.target_bitsizes,
            target_shapes=(table.block_shape,) * len(base.target_bitsizes),
            num_controls=base.num_controls,
        )
        erased = FunctionRecord(
            name + "_erase", (), registers=_erasure_signature(leaf_table)
        )
        return qroam_clean_adjoint_wrapper_program(
            Signature(child.registers), erased, table.block_shape, name=name
        )

    prefix = "qualtran.bloqs.data_loading.qroam_clean."
    return {
        prefix + "QROAMClean": forward,
        prefix + "QROAMCleanAdjoint": leaf,
        prefix + "QROAMCleanAdjointWrapper": wrapper,
    }
