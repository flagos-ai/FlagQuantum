"""Forward-mode tangents for fused complex batched matrix multiplication."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _sum_terms(*terms: torch.Tensor | None) -> torch.Tensor | None:
    result = None
    for term in terms:
        if term is not None:
            result = term if result is None else result + term
    return result


def bmm_jvp(
    ctx: Any,
    tangents: tuple[Any, Any],
    launch: Callable[..., torch.Tensor],
) -> torch.Tensor | None:
    left, right = ctx.saved_tensors
    left_tangent, right_tangent = tangents
    return _sum_terms(
        None if left_tangent is None else launch(left_tangent, right),
        None if right_tangent is None else launch(left, right_tangent),
    )


def layout_bmm_jvp(
    ctx: Any,
    tangents: tuple[Any, ...],
    launch: Callable[..., torch.Tensor],
) -> torch.Tensor | None:
    left, right = ctx.saved_tensors
    left_tangent, right_tangent = tangents[:2]
    arguments = (
        ctx.left_permutation,
        ctx.right_permutation,
        *ctx.shapes,
    )
    return _sum_terms(
        None if left_tangent is None else launch(left_tangent, right, *arguments),
        None if right_tangent is None else launch(left, right_tangent, *arguments),
    )
