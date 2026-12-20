"""Exact controlled-gate expansion for a product-state MPS forward pass."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from functools import lru_cache

import torch

from flagquantum.core.ir.circuit import Instruction

from ..kernels.catalog import (
    KernelMatchResult,
    KernelRequest,
    match_kernel_implementations,
)
from ..kernels.dispatch import (
    _find_cataloged_operand_kernel,
    _load_cataloged_tensor_kernel,
    _opt_in_environment_flag,
)
from .models import MPSConfig


@lru_cache(maxsize=8)
def _expansion_match(*, device_type: str, dtype: str) -> KernelMatchResult:
    return match_kernel_implementations(
        KernelRequest(
            semantic_id="mps.controlled.expand_site.local",
            device=device_type,
            dtype=dtype,
            layout="mps_site_tensor",
            direction="forward",
            addressing=("local",),
            providers=("triton",),
        )
    )


def structural_rank_enabled(instructions: Iterable[Instruction]) -> bool:
    """Require a native rank-at-most-two operator at every adjacent split."""
    return _opt_in_environment_flag("FQ_MPS_STRUCTURAL_RANK") and all(
        len(g.wires) == 1
        or (
            len(g.wires) == 2
            and abs(g.wires[0] - g.wires[1]) == 1
            and g.matrix is None
            and not g.metadata
            and not getattr(g, "parameter_slots", ())
            and (
                (g.name in ("cx", "cz") and not g.params)
                or (g.name == "rzz" and set(g.params) == {"theta"})
            )
        )
        for g in instructions
    )


@lru_cache(maxsize=128)
def _with_cap(config: MPSConfig, cap: int) -> MPSConfig:
    return replace(config, max_bond=cap)


def controlled_split_config(
    config: MPSConfig, middle: int, left: int, right: int
) -> MPSConfig:
    """Each operator term contributes at most the incoming bond width.

    Keep the usual balanced SVD and account for any floating-point tail
    in its discarded weight. Never raise the caller's truncation cap.
    """
    if config.max_bond is None or 2 * middle >= min(
        config.max_bond, 2 * left, 2 * right
    ):
        return config
    return _with_cap(config, 2 * middle)


def controlled_fits(
    instructions: Iterable[Instruction], cap: int, *, local: bool = False
) -> bool:
    """Prove the whole program fits before changing any gauge.

    Starting at width one, each operator doubles every cut in its span.
    Distributed ranks only use structural IR decisions. A single local
    executor can additionally verify carried diagonals and bridge gaps.
    """
    widths: dict[int, int] = {}
    matrices: list[torch.Tensor] = []
    for gate in instructions:
        if len(gate.wires) == 1:
            continue
        if (
            len(gate.wires) != 2
            or gate.metadata
            or getattr(gate, "parameter_slots", ())
        ):
            return False
        start, end = sorted(gate.wires)
        if start == end or (not local and end - start != 1):
            return False
        if gate.matrix is not None:
            matrix = gate.matrix
            if not (
                local
                and gate.name == "prebuilt"
                and not gate.params
                and isinstance(matrix, torch.Tensor)
                and matrix.shape == (4, 4)
                and matrix.layout == torch.strided
                and matrix.is_complex()
            ):
                return False
            matrices.append(matrix)
        elif gate.name == "rzz":
            if set(gate.params) != {"theta"}:
                return False
        elif gate.name not in ("cx", "cz") or gate.params:
            return False
        for cut in range(start, end):
            widths[cut] = 2 * widths.get(cut, 1)
            if widths[cut] > min(cap, 64):
                return False
    if matrices:
        # One exact structural check for the batch. Never synchronize a
        # captured stream or materialize a host copy of a device matrix.
        first = matrices[0]
        if (
            first.device.type not in ("cpu", "cuda")
            or any(m.device != first.device or m.dtype != first.dtype for m in matrices)
            or (first.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            return False
        packed = torch.stack(matrices)
        if not torch.equal(packed, torch.diag_embed(packed.diagonal(dim1=-2, dim2=-1))):
            return False
    return bool(widths)


def bridge_controlled_site(site: torch.Tensor) -> torch.Tensor:
    """Pass one binary branch through the site with an identity on that index."""
    blank = torch.zeros_like(site)
    return torch.cat((torch.cat((site, blank), 3), torch.cat((blank, site), 3)), 1)


def expand_controlled_site(
    site: torch.Tensor,
    *,
    control: bool,
    left: bool,
    gate: str,
    diagonal: torch.Tensor | None = None,
) -> torch.Tensor:
    """Append the same branch index at both endpoints without data exchange.

    The two branches represent P0 ⊗ U0 + P1 ⊗ U1 in control/target order.
    Each owner can compute its factor with only its own site tensor.
    """
    if (
        site.is_cuda
        and not torch.is_grad_enabled()
        and site.shape[0] == 1
        and site.layout == torch.strided
        and 0 < site.numel() < 2**29
        and (diagonal is None or diagonal.numel() == 4)
        and _opt_in_environment_flag("FQ_TRITON_MPS_CONTROLLED")
    ):
        operands = (site,) if diagonal is None else (site, diagonal)
        implementation = _find_cataloged_operand_kernel(
            operands, _expansion_match, "FQKI-TRITON-MPS-016-A"
        )
        if implementation is not None:
            return _load_cataloged_tensor_kernel(implementation)(
                site, control=control, left=left, gate=gate, diagonal=diagonal
            )
    axis = 3 if left else 1
    if control:
        zero, one = site.unbind(2)
        blank = torch.zeros_like(zero)
        bond_axis = 2 if left else 1
        return torch.stack(
            (
                torch.cat((zero, blank), bond_axis),
                torch.cat((blank, one), bond_axis),
            ),
            dim=2,
        )
    if diagonal is not None:
        # The physical order is control, target even for a reversed pair.
        phases = diagonal.reshape(-1, 2, 2)
        return torch.cat(
            (site * phases[:, 0, None, :, None], site * phases[:, 1, None, :, None]),
            dim=axis,
        )
    if gate == "cx":
        transformed = site.flip(2)
    elif gate == "cz":
        transformed = torch.stack((site[:, :, 0], -site[:, :, 1]), dim=2)
    else:
        raise ValueError("Expected CX or CZ")
    return torch.cat((site, transformed), dim=axis)
