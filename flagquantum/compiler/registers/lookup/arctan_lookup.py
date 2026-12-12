# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# ArcTan.apply sign and magnitude contract from Qualtran v0.7.0:
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/arithmetic/trigonometric/arctan.py

"""Concrete ArcTan lookup on the shared unary QROM."""

import numpy as np

from flagquantum.core.ir.circuit import Instruction

from .source_qrom import source_qrom_ir


def arctan_lookup_requirements(source_width: int, target_width: int) -> tuple[int, int]:
    """Return clean workspace and slots for a concrete ArcTan table."""
    if type(source_width) is not int or source_width < 0:
        raise ValueError("ArcTan lookup requires nonnegative source bits")
    # The locked binary64/Fxp converter overflows its signed int64 scaling
    # at 63 fractional bits. Table size otherwise follows the existing QROM.
    if type(target_width) is not int or not 0 <= target_width <= 62:
        raise ValueError("ArcTan lookup requires 0 to 62 target bits")
    size = max(0, source_width - 1)
    return size, size


def _arctan_magnitude_word(value: int, target_width: int) -> int:
    """Compile an unsigned entry with the original binary64 and wrapping rules."""
    magnitude = 2 * np.arctan(value, dtype=np.double) / np.pi
    return int(np.ldexp(magnitude, target_width)) & ((1 << target_width) - 1)


def _arctan_magnitude_words(source_width: int, target_width: int) -> tuple[int, ...]:
    return tuple(
        _arctan_magnitude_word(x, target_width) for x in range(1 << source_width)
    )


def arctan_lookup_ir(
    source: tuple[int, ...],
    sign: int,
    target: tuple[int, ...],
    workspace: tuple[int, ...],
    classical_bits: tuple[int, ...],
) -> tuple[Instruction, ...]:
    """XOR the sign and fractional magnitude of -2*atan(x)/pi.

    Source and target are big endian. The unsigned source is preserved.
    Target and sign may be occupied, and the same circuit erases a
    prior lookup. Clean QROM scratch is restored for every outcome.
    """
    arctan_lookup_requirements(len(source), len(target))
    size = 1 << len(source)
    signs = (0,) + (1,) * (size - 1)
    targets = (((sign,),), (target,)) if target else (((sign,),),)
    datasets = (
        (signs, _arctan_magnitude_words(len(source), len(target)))
        if target
        else (signs,)
    )
    return source_qrom_ir(
        (),
        (source,),
        (size,),
        targets,
        datasets,
        workspace,
        classical_bits,
    )
