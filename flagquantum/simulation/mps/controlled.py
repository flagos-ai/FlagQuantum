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


def prebuilt_controlled_rank(instructions: Iterable[Instruction]) -> bool:
    """Prove a sum of at most two product operators at every adjacent cut.

    An exactly block-diagonal gate is P0 tensor A + P1 tensor B, with
    P0 and P1 the computational basis projectors on the first wire.
    Recheck matrix values on each invocation, including cached programs.
    """
    matrices: list[torch.Tensor] = []
    for gate in instructions:
        if len(gate.wires) == 1:
            continue
        matrix = gate.matrix
        if (
            len(gate.wires) != 2
            or abs(gate.wires[0] - gate.wires[1]) != 1
            or gate.name != "prebuilt"
            or gate.params
            or gate.metadata
            or getattr(gate, "parameter_slots", ())
            or not isinstance(matrix, torch.Tensor)
            or matrix.shape != (4, 4)
            or matrix.layout != torch.strided
            or matrix.dtype != torch.complex128
            or matrix.requires_grad
            or matrix.device.type not in ("cpu", "cuda")
            or (matrices and matrix.device != matrices[0].device)
        ):
            return False
        matrices.append(matrix)
    if not matrices:
        return False
    if matrices[0].is_cuda:
        with torch.cuda.device(matrices[0].device):
            if torch.cuda.is_current_stream_capturing():
                return False
    packed = torch.stack(matrices)
    off = torch.stack((packed[:, :2, 2:], packed[:, 2:, :2]))
    return bool(torch.isfinite(packed).all() & (off == 0).all())


@lru_cache(maxsize=128)
def _with_cap(config: MPSConfig, cap: int) -> MPSConfig:
    return replace(config, max_bond=cap)


def product_swap_rank(
    untouched: set[int], bond: int, left: int, middle: int, right: int, rank: int
) -> int:
    """Move product labels and bound the reshaped pair without a tolerance.

    If A[l,p,k] = u[p] L[l,k], the swapped matrix with indices
    (l,q) and (p,r) has at most r independent columns. The right
    product case is symmetric. Two product sites also retain the old
    middle bound. Every nonzero singular vector on the product side
    stays in that product subspace, including after truncation.
    """
    a, b = bond in untouched, bond + 1 in untouched
    if a and b:
        return min(rank, left, middle, right)
    if a or b:
        untouched.symmetric_difference_update((bond, bond + 1))
        return min(rank, right if a else left)
    return rank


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
    return controlled_bond_bound(instructions, cap, local=local) is not None


def controlled_bond_bound(
    instructions: Iterable[Instruction],
    cap: int,
    *,
    local: bool = False,
    expansion_limit: int = 64,
) -> int | None:
    """Return the largest expanded cut width, or None without a fit proof."""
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
            return None
        start, end = sorted(gate.wires)
        if start == end or (not local and end - start != 1):
            return None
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
                return None
            matrices.append(matrix)
        elif gate.name == "rzz":
            if set(gate.params) != {"theta"}:
                return None
        elif gate.name not in ("cx", "cz") or gate.params:
            return None
        for cut in range(start, end):
            widths[cut] = 2 * widths.get(cut, 1)
            if widths[cut] > min(cap, expansion_limit):
                return None
    if not widths or not _diagonal_matrices(matrices):
        return None
    return max(widths.values())


def _diagonal_matrices(matrices: list[torch.Tensor]) -> bool:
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
    return True


def diagonal_cycle_closure(instructions: tuple[Instruction, ...], n: int) -> int | None:
    """Find a diagonal path closed by its first remote two-site gate.

    Starting with a product state, moving the two ends inward by SWAP
    leaves each side of every cut a contiguous arc of the cycle (ignoring
    untouched exterior sites). The same holds on the way back. At most
    two diagonal factors cross any cut. Each is a sum of at most two
    product operators, hence the state has Schmidt rank at most four.
    A later mixer or another interaction invalidates this argument.
    """
    path: set[int] = set()
    matrices: list[torch.Tensor] = []
    for index, gate in enumerate(instructions):
        if gate.metadata or gate.name in {"measure", "reset"}:
            return None
        if len(gate.wires) == 1 and not path:
            continue
        if len(gate.wires) != 2 or getattr(gate, "parameter_slots", ()):
            return None
        a, b = sorted(gate.wires)
        if not 0 <= a < b < n:
            return None
        if gate.matrix is not None:
            matrix = gate.matrix
            if not (
                gate.name == "prebuilt"
                and not gate.params
                and isinstance(matrix, torch.Tensor)
                and matrix.shape == (4, 4)
                and matrix.layout == torch.strided
                and matrix.is_complex()
            ):
                return None
            matrices.append(matrix)
        elif not (
            (gate.name == "cz" and not gate.params)
            or (gate.name == "rzz" and set(gate.params) == {"theta"})
        ):
            return None
        if b != a + 1:
            # Only a chain of six or more sites can exceed width four.
            if b - a >= 5 and path == set(range(a, b)) and _diagonal_matrices(matrices):
                return index
            return None
        if a in path:
            return None
        path.add(a)
    return None


def matching_prefix(instructions: tuple[Instruction, ...], n: int) -> int | None:
    """Find a complete disjoint first pair layer in a static circuit."""
    used: set[int] = set()
    end = None
    for i, gate in enumerate(instructions):
        k = len(gate.wires)
        if (
            k not in (1, 2)
            or gate.metadata
            or gate.params
            or gate.name != "prebuilt"
            or not isinstance(gate.matrix, torch.Tensor)
            or gate.matrix.layout != torch.strided
            or gate.matrix.shape != (1 << k, 1 << k)
            or not gate.matrix.is_complex()
        ):
            return None
        if k == 1:
            if used and end is None:
                return None
            continue
        if end is None:
            if used.intersection(gate.wires):
                return None
            used.update(gate.wires)
            if len(used) == n:
                end = i + 1
    return end if end != len(instructions) else None


def simple_pair_topology(instructions: tuple[Instruction, ...], n: int) -> bool:
    """Limit automatic double Jacobi to chains and diagonal endpoint cycles.

    Unstructured SWAP sequences can amplify roundoff across repeated
    balanced splits. Use the library solver throughout those circuits.
    """
    remote = []
    for gate in instructions:
        if len(gate.wires) == 1:
            continue
        if len(gate.wires) != 2:
            return False
        a, b = sorted(gate.wires)
        if b == a + 1:
            continue
        if (
            (a, b) != (0, n - 1)
            or gate.metadata
            or gate.params
            or gate.name != "prebuilt"
        ):
            return False
        m = gate.matrix
        if (
            not isinstance(m, torch.Tensor)
            or m.shape != (4, 4)
            or m.layout != torch.strided
            or not m.is_complex()
        ):
            return False
        remote.append(m)
    return not remote or (
        diagonal_cycle_closure(instructions, n) is not None
        and _diagonal_matrices(remote)
    )


def routed_cycle_window(instructions: tuple[Instruction, ...], n: int) -> range:
    """Prove a centered, fully routed first diagonal ring from a product state.

    Only accept the full path followed by the exact SWAP permutation, its
    diagonal closure, and the inverse permutation. Reconstitute the original
    edge to reuse the unpermuted proof. Any deviation keeps the normal cap.
    """
    if n < 6:
        return range(0)
    prefix = next(
        (i for i, g in enumerate(instructions) if len(g.wires) != 1), len(instructions)
    )
    start = prefix + n - 1
    pivot = (n - 1) // 2
    path = [*range(pivot), *range(n - 2, pivot, -1)]
    middle = start + len(path)
    stop = middle + 1 + len(path)
    if stop > len(instructions):
        return range(0)
    center = instructions[middle]
    if sorted(center.wires) != [pivot, pivot + 1]:
        return range(0)
    original = (*instructions[:start], replace(center, wires=(0, n - 1)))
    if diagonal_cycle_closure(original, n) != start:
        return range(0)
    swaps = []
    for i, gate in zip(
        path + path[::-1],
        (*instructions[start:middle], *instructions[middle + 1 : stop]),
        strict=True,
    ):
        m = gate.matrix
        if (
            gate.name != "prebuilt"
            or tuple(gate.wires) != (i, i + 1)
            or gate.params
            or gate.metadata
            or getattr(gate, "parameter_slots", ())
            or not isinstance(m, torch.Tensor)
            or m.shape != (4, 4)
            or m.layout != torch.strided
            or not m.is_complex()
            or m.device.type not in ("cpu", "cuda")
            or (m.is_cuda and torch.cuda.is_current_stream_capturing())
            or (swaps and (m.device != swaps[0].device or m.dtype != swaps[0].dtype))
        ):
            return range(0)
        swaps.append(m)
    packed = torch.stack(swaps)
    swap = (
        torch.eye(4, device=packed.device, dtype=packed.dtype)
        .reshape(2, 2, 4)
        .transpose(0, 1)
        .reshape(4, 4)
    )
    return (
        range(start, stop) if torch.equal(packed, swap.expand_as(packed)) else range(0)
    )


def cycle_split_config(config: MPSConfig) -> MPSConfig:
    """Preserve all caller settings except the proven width bound."""
    return _with_cap(config, 4)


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
    project_opposite: bool = False,
) -> torch.Tensor:
    """Append the same branch index at both endpoints without data exchange.

    The two branches represent P0 ⊗ U0 + P1 ⊗ U1 in control/target order.
    Each owner can compute its factor with only its own site tensor.
    """
    if project_opposite and (
        control or diagonal is None or diagonal.shape != (site.shape[0], 4)
    ):
        raise ValueError("Expected four phases per diagonal target")
    if (
        site.is_cuda
        and not torch.is_grad_enabled()
        and (project_opposite or site.shape[0] == 1)
        and site.layout == torch.strided
        and 0 < site.numel() < (2**28 if project_opposite else 2**29)
        and (project_opposite or diagonal is None or diagonal.numel() == 4)
        and _opt_in_environment_flag("FQ_TRITON_MPS_CONTROLLED")
    ):
        operands = (site,) if diagonal is None else (site, diagonal)
        implementation = _find_cataloged_operand_kernel(
            operands, _expansion_match, "FQKI-TRITON-MPS-016-A"
        )
        if implementation is not None:
            return _load_cataloged_tensor_kernel(implementation)(
                site,
                control=control,
                left=left,
                gate=gate,
                diagonal=diagonal,
                project_opposite=project_opposite,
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
        target = torch.cat(
            (site * phases[:, 0, None, :, None], site * phases[:, 1, None, :, None]),
            dim=axis,
        )
        if project_opposite:
            return expand_controlled_site(
                target, control=True, left=not left, gate="cz"
            )
        return target
    if gate == "cx":
        transformed = site.flip(2)
    elif gate == "cz":
        transformed = torch.stack((site[:, :, 0], -site[:, :, 1]), dim=2)
    else:
        raise ValueError("Expected CX or CZ")
    return torch.cat((site, transformed), dim=axis)
