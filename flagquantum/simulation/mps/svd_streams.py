"""Concurrent cuSOLVER decompositions of independent spatial MPS bonds."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import torch

from .training_policy import _training_mode

_Factors = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@lru_cache(maxsize=1)
def _workers() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=8, thread_name_prefix="mps-svd")


def _solve(
    part: torch.Tensor,
    stream: torch.cuda.Stream,
    outputs: _Factors,
) -> None:
    with torch.cuda.device(part.device), torch.cuda.stream(stream), torch.no_grad():
        try:
            torch.linalg.svd(part, full_matrices=False, driver="gesvd", out=outputs)
        finally:
            stream.synchronize()


def _streamed_svd(matrix: torch.Tensor, driver: str | None) -> _Factors | None:
    """Keep the solver, factor order and column-major vector layout unchanged."""
    if (
        driver != "gesvd"
        or matrix.requires_grad
        or torch.is_inference_mode_enabled()
        or not matrix.is_cuda
        or matrix.dtype != torch.complex64
        or matrix.ndim != 4
        or matrix.shape[0] < 8
        or matrix.shape[1] != 1
        or matrix.shape[-2] != matrix.shape[-1]
        or matrix.shape[-1] not in (32, 64, 128, 256)
        or (
            matrix.shape[-1] == 32 and (torch.is_grad_enabled() or matrix.shape[0] < 12)
        )
        or _training_mode("FQ_MPS_SVD_STREAMS", matrix.device) != "1"
    ):
        return None
    with torch.cuda.device(matrix.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        caller = torch.cuda.current_stream()
        # Allocate all factors on the caller stream. The worker threads
        # write disjoint slices and finish before any buffer can be reused.
        # Avoid a three-matrix tail when splitting an odd number of bonds.
        chunks = (
            min(8, (matrix.shape[0] + 1) // 2)
            if not torch.is_grad_enabled()
            else min(8, matrix.shape[0] // 2)
        )
        u = torch.empty_like(matrix, memory_format=torch.contiguous_format).mT
        vh = torch.empty_like(u)
        singular = matrix.real.new_empty(matrix.shape[:-1])
        pending = []
        try:
            for part, left, values, right in zip(
                matrix.tensor_split(chunks),
                u.tensor_split(chunks),
                singular.tensor_split(chunks),
                vh.tensor_split(chunks),
                strict=True,
            ):
                stream = torch.cuda.Stream()
                stream.wait_stream(caller)
                pending.append(
                    _workers().submit(_solve, part, stream, (left, values, right))
                )
            for future in pending:
                future.result()
        finally:
            for future in pending:
                future.exception()
        return u, singular, vh
