# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 StatePreparationAliasSampling.from_n_coeff.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/state_preparation/state_preparation_alias_sampling.py
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/linalg/lcu_util.py

"""Shape-only alias preparation with locked precision and resource rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from flagquantum.core.types.register_types import bounded_unsigned_register_type
from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature

from ...compiler.registers.comparison.comparison_resource_model import (
    source_less_equal_resource_formula,
)
from ...compiler.registers.comparison.less_equal import (
    source_equal_width_less_equal_decomposition_peak,
)
from ...compiler.registers.preparation.uniform_preparation_resource_model import (
    source_uniform_preparation_resource_formula,
)
from ...compiler.registers.resources.symbolic_resource_model import (
    SymbolicResourceFormula,
    source_qrom_resource_formula,
)
from ...compiler.resource_analysis.symbolic_math import (
    SymbolicInt,
    SymbolicReal,
    bit_length,
    smax,
)
from .alias_discretization import alias_precision_bits
from .alias_sampling import AliasSamplingTable
from .prepare_oracle import PrepareOracle


def alias_probability_bits(rows: SymbolicInt, precision: SymbolicReal) -> SymbolicInt:
    """Return the source bit width at normalized precision."""
    if isinstance(rows, int) and rows < 1:
        raise ValueError("Alias preparation requires a positive row count")
    if isinstance(precision, (int, float)) and not 0 < precision < float("inf"):
        raise ValueError("Alias precision must be positive and finite")
    return alias_precision_bits(rows, precision)


@dataclass(frozen=True)
class AliasPreparationShape(PrepareOracle):
    """A table-free alias signature and model with symbolic dimensions."""

    rows: SymbolicInt
    normalization: SymbolicReal
    probability_bits: SymbolicInt
    support_size: SymbolicInt | None = None

    @classmethod
    def from_table(cls, table: AliasSamplingTable) -> AliasPreparationShape:
        """Declare the ports of an existing dense or sparse table."""
        support_size = None if table.indices is None else len(table.indices)
        return cls(
            table.selection_size, float(table.normalization), table.mu, support_size
        )

    @property
    def selection_registers(self) -> tuple[Register, ...]:
        return (
            Register(
                "selection",
                bounded_unsigned_register_type(self.selection_width, self.rows),
            ),
        )

    @property
    def junk_registers(self) -> tuple[Register, ...]:
        return tuple(
            Signature.build(
                sigma_mu=self.probability_bits,
                sparse_index=self.sparse_index_width,
                alt=self.selection_width,
                keep=self.probability_bits,
                less_than_equal=1,
            )
        )

    @property
    def l1_norm_of_coeffs(self) -> SymbolicReal:
        return self.normalization

    @classmethod
    def from_precision(
        cls,
        rows: SymbolicInt,
        normalization: SymbolicReal,
        precision: SymbolicReal,
    ) -> "AliasPreparationShape":
        """Bind the source dimensions using absolute coefficient precision."""
        if isinstance(normalization, (int, float)) and not 0 < normalization < float(
            "inf"
        ):
            raise ValueError("Alias normalization must be positive and finite")
        return cls(
            rows, normalization, alias_probability_bits(rows, precision / normalization)
        )

    @classmethod
    def from_sparse_precision(
        cls,
        selection_size: SymbolicInt,
        support_size: SymbolicInt,
        normalization: SymbolicReal,
        precision: SymbolicReal,
    ) -> "AliasPreparationShape":
        """Build the three-table source shape at normalized precision."""
        if isinstance(selection_size, int) and isinstance(support_size, int):
            if not 1 <= support_size <= selection_size:
                raise ValueError("Sparse support must fit the selection domain")
        if isinstance(support_size, int) and support_size < 1:
            raise ValueError("Sparse support must be positive")
        if isinstance(normalization, (int, float)) and not 0 < normalization < float(
            "inf"
        ):
            raise ValueError("Alias normalization must be positive and finite")
        return cls(
            selection_size,
            normalization,
            alias_probability_bits(selection_size, precision),
            support_size,
        )

    @property
    def selection_width(self) -> SymbolicInt:
        if isinstance(self.rows, int):
            return (self.rows - 1).bit_length()
        return bit_length(self.rows - 1)

    @property
    def sparse_index_width(self) -> SymbolicInt:
        if self.support_size is None:
            return 0
        if isinstance(self.support_size, int):
            return (self.support_size - 1).bit_length()
        return bit_length(self.support_size - 1)

    @property
    def junk_width(self) -> SymbolicInt:
        return (
            self.selection_width
            + self.sparse_index_width
            + 2 * self.probability_bits
            + 1
        )

    @property
    def decomposed_probability_bits(self) -> SymbolicInt:
        """Return the bit width that the concrete alias table would allocate."""
        return cast(SymbolicInt, smax(1, self.probability_bits))

    def dense_decomposition_peak(self) -> SymbolicInt:
        """Price the concrete dense schedule at a possibly symbolic precision."""
        rows = self.rows
        if self.support_size is not None or type(rows) is not int or rows < 2:
            raise ValueError(
                "Dense decomposition requires a concrete row count of at least two"
            )
        selection = (rows - 1).bit_length()
        mu = self.decomposed_probability_bits
        junk = selection + 2 * mu + 1
        uniform = source_uniform_preparation_resource_formula(rows)
        lookup = source_qrom_resource_formula(
            (rows,), (selection, mu), selection_widths=(selection,)
        )
        comparison = source_equal_width_less_equal_decomposition_peak(mu)
        return cast(
            SymbolicInt,
            smax(
                selection + junk,
                uniform.logical_qubits + junk,
                lookup.logical_qubits + mu + 1,
                comparison + 2 * selection,
            ),
        )

    def resource_model(self, *, legacy_shims: bool = False) -> SymbolicResourceFormula:
        """Estimate the source call graph for at least two table-free rows."""
        sparse = self.support_size is not None
        rows = self.rows if self.support_size is None else self.support_size
        selection, mu = self.selection_width, self.probability_bits
        sparse_width = self.sparse_index_width
        address = sparse_width if sparse else selection
        if isinstance(rows, int) and rows < 2:
            raise ValueError("The shape-only cost requires at least two rows")
        uniform = source_uniform_preparation_resource_formula(
            rows, legacy_shims=legacy_shims
        )

        targets = (selection, selection, mu) if sparse else (selection, mu)
        qrom = source_qrom_resource_formula(
            (rows,), targets, selection_widths=(address,), legacy_shims=legacy_shims
        )
        comparison = source_less_equal_resource_formula(
            mu, mu, legacy_shims=legacy_shims
        )
        ands = uniform.and_bloq + qrom.and_bloq + comparison.and_bloq
        peak = cast(
            SymbolicInt,
            smax(
                0,
                selection + self.junk_width,
                uniform.logical_qubits + selection + self.junk_width - address,
                qrom.logical_qubits + mu + 1,
                comparison.logical_qubits + 2 * selection + sparse_width,
                smax(3, 2 * selection + 1) + 2 * mu + sparse_width,
                smax(1, mu) + 2 * selection + sparse_width + mu + 1,
            ),
        )
        return SymbolicResourceFormula(
            ands,
            uniform.clifford + qrom.clifford + comparison.clifford + mu,
            ands,
            peak,
            cswap=selection,
            rotation=uniform.rotation,
        )
