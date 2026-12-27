"""Lower regular CPU training pairs to batched matrix products."""

from functools import lru_cache
from math import prod
from typing import NamedTuple

import torch

from flagquantum.simulation.kernels.real_imag import (
    _canonical_bmm_layout_by_labels,
    complex_einsum_pair,
)


class _Layout(NamedTuple):
    left: tuple[int, ...] | None
    right: tuple[int, ...] | None
    lhs: tuple[int, int, int]
    rhs: tuple[int, int, int]
    output: tuple[int, ...]
    order: tuple[int, ...] | None


def _permutation(axes: tuple[int, ...]) -> tuple[int, ...] | None:
    return None if axes == tuple(range(len(axes))) else axes


@lru_cache(maxsize=2048)
def _layout(equation: str, left: torch.Size, right: torch.Size) -> _Layout | None:
    inputs, output = equation.split("->")
    a, b = inputs.split(",")
    if (
        0 in left
        or 0 in right
        or max(len(a), len(b), len(output)) > 25
        or len(set(output)) != len(output)
        or not set(output).issubset(a + b)
    ):
        return None
    layout = _canonical_bmm_layout_by_labels(a, b, output, left, right)
    if layout is None:
        return None
    x, y, (batch, m, n), shape, axes, groups = layout
    k = prod(groups[2])
    return _Layout(
        _permutation(x),
        _permutation(y),
        (batch, m, k),
        (batch, k, n),
        shape,
        _permutation(axes),
    )


def cpu_pair(
    equation: str,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    compile_cuda: bool = False,
) -> torch.Tensor:
    """Use the same logical layout for contiguous, expanded and conjugate views."""
    layout = _layout(equation, left.shape, right.shape)
    if layout is None:
        return complex_einsum_pair(equation, left, right, compile_cuda=compile_cuda)
    if layout.left is not None:
        left = left.permute(layout.left)
    if layout.right is not None:
        right = right.permute(layout.right)
    result = torch.bmm(left.reshape(layout.lhs), right.reshape(layout.rhs)).view(
        layout.output
    )
    return result.permute(layout.order) if layout.order is not None else result


def cpu_pullback(
    left_equation: str,
    right_equation: str,
    seed: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    compile_cuda: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        cpu_pair(left_equation, seed, right.conj(), compile_cuda=compile_cuda),
        cpu_pair(right_equation, left.conj(), seed, compile_cuda=compile_cuda),
    )
