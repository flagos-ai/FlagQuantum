"""Checked leading subspace for wide balanced forward splits."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from threading import local
from typing import NamedTuple, TypeVar

import torch

from ..kernels.catalog import KernelRequest, match_kernel_implementations
from ..kernels.dispatch import (
    _load_cataloged_tensor_kernel,
    _opt_in_environment_flag,
    _require_cataloged_kernel,
)
from .models import MPSConfig
from .training_policy import _auto_enabled

_CHUNK_SIZE = 14
_WideSplit = tuple[torch.Tensor, torch.Tensor, list[tuple[float, float]]]


def _energy(x: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(x).square().sum((-3, -2, -1))


def _bounded_eigh(
    gram: torch.Tensor, *, batch_single: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bound solver workspace without splitting contractions or diagnostics."""
    # On A800, a two-item CUDA solve can have lower latency than a
    # singleton. Broadcast the input without allocating another Gram
    # matrix. Only the first eigensystem enters the checked projection.
    if batch_single and gram.shape in ((1, 64, 64), (1, 128, 128)):
        values, vectors = torch.linalg.eigh(gram.expand(2, -1, -1))
        return values[:1], vectors[:1]
    if gram.shape[0] <= _CHUNK_SIZE:
        return torch.linalg.eigh(gram)
    eigensystems = [torch.linalg.eigh(chunk) for chunk in gram.split(_CHUNK_SIZE)]
    values, vectors = zip(*eigensystems, strict=True)
    return torch.cat(values), torch.cat(vectors)


class _Inputs(NamedTuple):
    matrix: torch.Tensor
    energy: torch.Tensor
    gram: torch.Tensor
    values: torch.Tensor
    vectors: torch.Tensor


class _Factors(NamedTuple):
    left: torch.Tensor
    right: torch.Tensor
    diagnostics: torch.Tensor


@lru_cache(maxsize=1)
def _correction_launcher() -> Callable[..., torch.Tensor]:
    request = KernelRequest(
        semantic_id="mps.factorization.refinement_step.local",
        device="cuda",
        dtype="complex128",
        layout="mps_pair_bucket",
        direction="forward",
        addressing=("local",),
        providers=("triton",),
    )
    implementation = _require_cataloged_kernel(
        match_kernel_implementations(request),
        implementation_id="FQKI-TRITON-MPS-017-A",
        description="MPS refinement correction",
    )
    return _load_cataloged_tensor_kernel(implementation)


def _fuse(seed: torch.Tensor) -> bool:
    return (
        seed.dtype == torch.complex64
        and seed.is_cuda
        and 1 <= seed.numel() // 16384 <= 5
        and not torch.is_grad_enabled()
        and _opt_in_environment_flag("FQ_TRITON_MPS_SHARDED")
    )


def _refine_basis(
    gram: torch.Tensor, energy: torch.Tensor, seed: torch.Tensor, *, short: bool = False
) -> torch.Tensor:
    """Resolve the 64 retained directions and their nearest competitor."""
    tolerances = (1e-7, 1e-11) if short else (1e-7, 1e-11, 1e-11)
    if _fuse(seed):
        # Group both (batch, 1, n, n) buckets and single splits for baddbmm.
        correction = _correction_launcher()
        v = seed.cdouble().reshape(-1, 128, 128)
        g = gram.reshape_as(v)
        for tolerance in tolerances:
            delta = correction(v.mH @ (g @ v), v.mH @ v, energy, tolerance)
            v = torch.baddbmm(v, v, delta)
        identity = torch.eye(128, device=v.device, dtype=v.dtype)
        return torch.baddbmm(v, v, identity - v.mH @ v, alpha=0.5).reshape_as(seed)

    v = seed.cdouble()
    index = torch.arange(128, device=v.device)
    eye = (index[:, None] == index[None, :]).double()
    # Avoid dividing by small gaps inside the discarded block. For a
    # poorly separated pair, only correct the orthogonality defect.
    resolve = (index[:, None] >= 63) | (index[None, :] >= 63)
    for tolerance in tolerances:
        h = v.mH @ (gram @ v)
        overlap = v.mH @ v
        rayleigh = (
            h.diagonal(dim1=-2, dim2=-1).real / overlap.diagonal(dim1=-2, dim2=-1).real
        )
        gap = rayleigh.unsqueeze(-2) - rayleigh.unsqueeze(-1)
        error = h - overlap * rayleigh.unsqueeze(-2)
        safe = (
            resolve
            & (gap.abs() > tolerance * energy[..., None, None])
            & (error.abs() < 0.2 * gap.abs())
        )
        v = v + v @ torch.where(safe, error / gap, (eye - overlap) * 0.5)
    return v + v @ ((eye - v.mH @ v) * 0.5)


def _check_basis(
    gram: torch.Tensor,
    energy: torch.Tensor,
    v: torch.Tensor,
    coefficients: torch.Tensor,
    squared: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Check the entire invariant decomposition, including the unresolved
    # block. Its maximum absolute row sum bounds every omitted eigenvalue.
    tail = coefficients[..., :63, :]
    block = tail @ tail.mH
    upper = block.abs().sum(-1).amax(-1)
    gv = gram @ v
    values = (v.conj() * gv).sum(-2).real
    expected = torch.cat(
        (v[..., :63] @ block, v[..., 63:] * squared[..., None, 63:]), -1
    )
    eye = torch.eye(128, dtype=torch.float64, device=v.device)
    margin = 4e-12 * energy
    gap = (squared[..., 64] - margin).clamp_min(0).sqrt() - (
        squared[..., 63] + margin
    ).sqrt()
    stable = (
        (_energy(v.mH @ v - eye) <= 1e-24)
        & (upper <= squared[..., 63] + 1e-13 * energy)
        & (squared[..., 63:].diff(dim=-1).amin(-1) >= 0)
        & (gap > 1e-5 * energy.sqrt())
    )
    return stable, values, _energy(gv - expected)


def _finish(
    inputs: _Inputs,
    start: int,
    transpose: bool,
    dtype: torch.dtype,
    check_balance: bool = False,
    *,
    short: bool = False,
) -> _Factors:
    a, energy, gram, values, vectors = inputs
    refining = vectors.dtype == torch.complex64 and gram.dtype == torch.complex128
    if refining:
        vectors = _refine_basis(gram, energy, vectors, short=short)
    # Measure singular values and discarded weight in the original space.
    # In particular, do not take square roots of noisy null eigenvalues.
    coefficients = vectors.mH @ a
    squared = torch.view_as_real(coefficients).square().sum((-2, -1))
    # For an untruncated rectangle the smallest singular value must
    # itself be separated from zero. Its discarded weight is exactly zero.
    gap = squared[..., start].sqrt()
    if start:
        gap = gap - squared[..., start - 1].sqrt()
    tail = squared[..., :start].sum(-1)
    singular = squared[..., start:].sqrt()
    scale = singular.sqrt()
    left = vectors[..., start:] * scale.unsqueeze(-2)
    if check_balance and not start and a.shape[-2:] == (64, 64):
        # All directions are retained. A zero coefficient row needs two
        # zero factors, without division by zero. Verify the balanced SVD
        # identities in the original space before rounding either factor.
        right = coefficients / torch.where(scale > 0, scale, 1.0).unsqueeze(-1)
        diagonal = torch.diag_embed(singular)
        stable = (_energy(left.mH @ left - diagonal) <= 1e-20 * energy) & (
            _energy(right @ right.mH - diagonal) <= 1e-20 * energy
        )
    else:
        stable = gap > 1e-5 * energy.sqrt()
        right = coefficients[..., start:, :] / scale.unsqueeze(-1)
    # Reverse the retained columns to preserve descending order.
    left = left.flip(-1).to(dtype)
    right = right.flip(-2).to(dtype)

    if refining:
        checked, values, residual = _check_basis(
            gram, energy, vectors, coefficients, squared
        )
        stable = stable & checked
    else:
        residual = _energy(gram @ vectors - vectors * values.unsqueeze(-2))
    del coefficients
    del gram, vectors
    reconstructed = left.to(a.dtype) @ right.to(a.dtype)
    loss = _energy(a - reconstructed)
    valid = (
        torch.isfinite(energy)
        & (energy > 0)
        & stable
        & (residual <= 1e-24 * energy.square())
        & ((squared - values).abs().amax(-1) <= 1e-12 * energy)
        & ((squared.sum(-1) - energy).abs() <= 1e-12 * energy)
        & ((loss - tail).abs() <= 1e-11 * energy)
    )
    if transpose:
        # A contiguous adjoint may still carry a lazy conjugate bit.
        # Materialize it before passing either factor to a raw CUDA kernel.
        left, right = (
            right.mH.contiguous().resolve_conj(),
            left.mH.contiguous().resolve_conj(),
        )
    elif not start:
        left = left.contiguous()
    report = torch.stack((valid, gap, tail), -1).reshape(-1, 3)
    return _Factors(left, right, report)


_Gram = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
_Result = TypeVar("_Result")


def _prepare(matrix: torch.Tensor) -> _Gram:
    # Never pass a nonfinite matrix to the eigensolver.
    a = matrix.to(torch.complex128)
    energy = _energy(a)
    a = torch.where(torch.isfinite(energy)[..., None, None], a, 0.0)
    return a, energy, a @ a.mH


class _GramReplay(NamedTuple):
    source: torch.Tensor
    graph: torch.cuda.CUDAGraph
    outputs: _Gram


class _Replay(NamedTuple):
    inputs: _Inputs
    graph: torch.cuda.CUDAGraph
    outputs: _Factors


class _Linked(NamedTuple):
    source: torch.Tensor
    prepare: torch.cuda.CUDAGraph
    normalized: torch.Tensor
    inputs: _Inputs
    finish: torch.cuda.CUDAGraph
    outputs: _Factors


class _ProjectionCache(local):
    """Keep mutable CUDA storage private to the calling thread."""

    def __init__(self) -> None:
        self.entries: dict[
            tuple[torch.device, torch.Size, int, bool, bool, torch.dtype, bool], _Replay
        ] = {}
        self.linked: dict[tuple[torch.device, torch.Size, bool, bool], _Linked] = {}
        self.grams: dict[
            tuple[torch.device, torch.Size, tuple[int, ...]], _GramReplay
        ] = {}
        self.streams: dict[torch.device, torch.cuda.Stream] = {}
        self.probes: dict[torch.device, torch.cuda.Stream] = {}


_cache = _ProjectionCache()


def _capture_probe_stream(main: torch.cuda.Stream) -> torch.cuda.Stream:
    """Reuse one side stream per device and thread across graph warmups.

    BLAS may retain a separate workspace for every distinct stream.
    The graph contains the fork and join, so replay needs no stream cache.
    """
    device = main.device
    probe = _cache.probes.get(device)
    if probe is None or probe == main:
        probe = torch.cuda.Stream(device=device)
        if probe == main:
            probe = torch.cuda.Stream(device=device)
        _cache.probes[device] = probe
    return probe


def _capture_graph(
    frozen: tuple[torch.Tensor, ...], compute: Callable[[], _Result]
) -> tuple[torch.cuda.CUDAGraph, _Result]:
    device = frozen[0].device
    caller = torch.cuda.current_stream(device)
    stream = _cache.streams.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _cache.streams[device] = stream
    stream.wait_stream(caller)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for tensor in frozen:
            tensor.record_stream(stream)
        # Warm up BLAS on the capture stream. A device-wide synchronize
        # here could wait for an outstanding neighbor exchange.
        compute()
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            outputs = compute()
        finally:
            graph.capture_end()
    caller.wait_stream(stream)
    return graph, outputs


def _replay_gram(matrix: torch.Tensor) -> _Gram:
    # Only the default stream in this thread can reuse these buffers.
    # The solver and diagnostics consume them before the next projection.
    key = (matrix.device, matrix.shape, matrix.stride())
    entry = _cache.grams.get(key)
    if entry is None:
        if len(_cache.grams) >= 8:
            return _prepare(matrix)
        source = matrix.clone()
        graph, outputs = _capture_graph((source,), lambda: _prepare(source))
        entry = _GramReplay(source, graph, outputs)
        _cache.grams[key] = entry
    else:
        entry.source.copy_(matrix)
    entry.graph.replay()
    return entry.outputs


def _capture(
    inputs: _Inputs, start: int, transpose: bool, check_balance: bool
) -> _Replay:
    frozen = _Inputs(*(tensor.clone() for tensor in inputs))
    graph, outputs = _capture_graph(
        frozen,
        lambda: _finish(frozen, start, transpose, torch.complex64, check_balance),
    )
    return _Replay(frozen, graph, outputs)


def _replay(
    inputs: _Inputs, start: int, transpose: bool, check_balance: bool
) -> _Factors:
    matrix = inputs.matrix
    key = (
        matrix.device,
        matrix.shape,
        start,
        transpose,
        check_balance,
        inputs.vectors.dtype,
        _fuse(inputs.vectors),
    )
    entry = _cache.entries.get(key)
    if entry is None:
        if len(_cache.entries) >= 8:
            return _finish(inputs, start, transpose, torch.complex64, check_balance)
        entry = _capture(inputs, start, transpose, check_balance)
        _cache.entries[key] = entry
    else:
        for destination, source in zip(entry.inputs, inputs, strict=True):
            destination.copy_(source)
    entry.graph.replay()
    left, right, report = entry.outputs
    # Factors outlive the next invocation. The report is consumed
    # synchronously before returning to the caller.
    return _Factors(left.clone(), right.clone(), report)


def _linked_projection(matrix: torch.Tensor, batch_single: bool) -> _Factors | None:
    """Keep the full Gram and energy in place across the host eigensolve."""
    key = (matrix.device, matrix.shape, batch_single, _fuse(matrix))
    entry = _cache.linked.get(key)
    if entry is None:
        if len(_cache.linked) >= 6:
            return None
        source = matrix.contiguous().clone()

        def prepare() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            a, energy, gram = _prepare(source)
            scale = torch.where(energy > 0, energy, 1.0)
            return a, energy, gram, (gram / scale[..., None, None]).cfloat()

        first, (a, energy, gram, normalized) = _capture_graph((source,), prepare)
        first.replay()
        values, vectors = _bounded_eigh(normalized, batch_single=batch_single)
        inputs = _Inputs(a, energy, gram, values, vectors)
        second, outputs = _capture_graph(
            inputs, lambda: _finish(inputs, 64, False, torch.complex64, short=True)
        )
        entry = _Linked(source, first, normalized, inputs, second, outputs)
        _cache.linked[key] = entry
    else:
        entry.source.copy_(matrix)
        entry.prepare.replay()
        values, vectors = _bounded_eigh(entry.normalized, batch_single=batch_single)
        entry.inputs.values.copy_(values)
        entry.inputs.vectors.copy_(vectors)
    entry.finish.replay()
    return entry.outputs


def _project(
    matrix: torch.Tensor,
    cap: int = 64,
    *,
    replay: bool = False,
    batch_single: bool = False,
    gram_graphs: bool = False,
    refine: bool = False,
    check_balance: bool = False,
) -> _WideSplit | None:
    """Form the smaller Gram matrix, retaining the original orientation on return."""
    transpose = matrix.shape[-2] > matrix.shape[-1]
    if transpose:
        matrix = matrix.mH
    start = max(0, matrix.shape[-2] - cap)
    refine = refine and start == 64 and matrix.shape[-2:] == (128, 128)
    if (
        refine
        and replay
        and gram_graphs
        and matrix.is_cuda
        and _opt_in_environment_flag("FQ_MPS_LINKED_PROJECTION")
    ):
        try:
            linked = _linked_projection(matrix, batch_single)
        except torch.linalg.LinAlgError:
            refine = False
        else:
            if linked is not None:
                report = linked.diagnostics.tolist()
                if all(ok for ok, _, _ in report):
                    return (
                        linked.left.clone(),
                        linked.right.clone(),
                        [(g, t) for _, g, t in report],
                    )
                # Discard the entire provisional batch. Retry in complex128.
                refine = False
    a, energy, gram = _replay_gram(matrix) if gram_graphs else _prepare(matrix)
    for mixed in (True, False) if refine else (False,):
        source = gram
        if mixed:
            scale = torch.where(energy > 0, energy, 1.0)
            source = (gram / scale[..., None, None]).cfloat()
        try:
            values, vectors = _bounded_eigh(source, batch_single=batch_single)
        except torch.linalg.LinAlgError:
            continue
        inputs = _Inputs(a, energy, gram, values, vectors)
        left, right, diagnostics = (
            _replay(inputs, start, transpose, check_balance)
            if replay
            else _finish(inputs, start, transpose, matrix.dtype, check_balance)
        )
        report = diagnostics.tolist()
        if all(ok for ok, _, _ in report):
            return left, right, [(g, t) for _, g, t in report]
    return None


_SHAPES = frozenset(
    {
        (128, 128),
        (128, 64),
        (64, 128),
        (128, 32),
        (32, 128),
        (64, 16),
        (16, 64),
        (64, 32),
        (32, 64),
    }
)


def allow_shard_projection(sites: int, max_bond: int | None) -> bool:
    """Limit cap-64 projection to the validated chain length.

    At 512 and 1024 sites, locally valid Gram splits can accumulate
    squared-norm disagreement above 1e-4 with direct GESVD. The last
    passing size in the doubling series was 256 sites.
    """
    return max_bond != 64 or sites <= 256


def limit_shard_projection(sites: int, max_bond: int | None) -> bool:
    """Enable the experimental mixed solver only within the long-chain sweep."""
    return (
        max_bond == 64
        and 256 < sites <= 1024
        and _opt_in_environment_flag("FQ_MPS_SHARD_PARTIAL_PROJECTION")
        and _opt_in_environment_flag("FQ_MPS_SHARD_STREAMS")
        and _opt_in_environment_flag("FQ_MPS_WIDE_PROJECTION", "1")
    )


def half_shard_projection(sites: int, max_bond: int | None) -> bool:
    """Keep the conservative one-sixth prefix above 512 sites."""
    return (
        sites <= 512
        and limit_shard_projection(sites, max_bond)
        and _opt_in_environment_flag("FQ_MPS_HALF_PROJECTION")
    )


def try_wide_projection(
    matrix: torch.Tensor,
    config: MPSConfig,
    driver: str | None,
    *,
    sharded: bool = False,
) -> _WideSplit | None:
    """Called only for balanced forward splits. Keep the strict SVD fallback."""
    if not config.allow_wide_projection or config.limit_shard_projection:
        return None
    cap = config.max_bond
    if matrix.shape[-2:] == (64, 64):
        if not sharded and not (
            cap == 32
            and matrix.ndim == 4
            and matrix.shape[0] >= 2
            and _opt_in_environment_flag("FQ_MPS_LOCAL_PROJECTION_32")
        ):
            return None
        if cap not in (32, 64):
            return None
    elif cap != 64 or matrix.shape[-2:] not in _SHAPES:
        return None
    if (
        matrix.ndim not in (3, 4)
        or matrix.shape[-3] != 1
        or not 1 <= matrix.shape[0] <= 32
        or not matrix.is_cuda
        or matrix.dtype != torch.complex64
        or matrix.requires_grad
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or config.cutoff != 0
        or driver != "gesvd"
        or not _opt_in_environment_flag("FQ_MPS_WIDE_PROJECTION", "1")
    ):
        return None
    with torch.cuda.device(matrix.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        if sharded:
            if not _opt_in_environment_flag("FQ_MPS_SHARD_STREAMS"):
                return None
        elif not _auto_enabled(matrix.device):
            return None
        replay = (
            sharded
            and (
                matrix.shape[0] <= 4
                or (
                    config.refine_projection
                    and matrix.shape[0] == 5
                    and matrix.shape[-2:] == (128, 128)
                )
            )
            and _opt_in_environment_flag("FQ_MPS_PROJECTION_GRAPHS")
            and torch.cuda.current_stream() == torch.cuda.default_stream()
        )
        return _project(
            matrix,
            cap,
            replay=replay,
            refine=replay and config.refine_projection,
            gram_graphs=sharded
            and matrix.shape[0] <= 5
            and _opt_in_environment_flag("FQ_MPS_GRAM_GRAPHS")
            and torch.cuda.current_stream() == torch.cuda.default_stream(),
            check_balance=sharded
            and cap == 64
            and matrix.shape[-2:] == (64, 64)
            and _opt_in_environment_flag("FQ_MPS_FULL_BALANCE"),
            batch_single=sharded
            and matrix.ndim == 3
            and _opt_in_environment_flag("FQ_MPS_BATCH_SINGLE_EIGH"),
        )
