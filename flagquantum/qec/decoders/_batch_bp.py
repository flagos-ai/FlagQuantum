"""Private reference and native tensor kernels for independent batches of sum-product BP.

Edges are numbered in check order. Equal-degree checks share a tensor kernel.
The reference uses scalar libm for ties. Native kernels use device math and
fixed rounds with frozen decisions. Optional CUDA OSD packs the reordered detector equations into words.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from importlib.util import find_spec
from itertools import accumulate
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from flagquantum.qec.decoders._native_osd import Solver

import torch
from torch import Tensor

from flagquantum.compute.local import get_platform_runtime
from flagquantum.compute.local.pytorch import cuda_device_count, cuda_has_compile_kernel
from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders.belief_propagation import (
    _CLIP,
    _DEFAULT_MAX_ITERATIONS,
    _TANH_LIMIT,
    BeliefPropagationDecoder,
    _decision,
    _explains,
    _factor_graph,
    _FactorGraph,
    _OSDOrder,
    _pivot_order,
    _syndrome_mask,
)
from flagquantum.qec.dem import DetectorErrorModel
from flagquantum.qec.dem.model import _count


@dataclass(frozen=True, eq=False)
class BPPlan:
    """Reusable read-only topology. Scratch space belongs to each call."""

    kernel: Literal["reference", "native"]
    requested_device: str
    _updates: tuple[tuple[Tensor, Tensor], ...]
    _graph: _FactorGraph
    _osd_solver: Solver | None
    osd_workers: int
    _offsets: Tensor | None
    _pack_four: bool
    _osd_columns: Tensor | None
    _osd_starts: Tensor | None
    _max_degree: int
    decoder: BeliefPropagationDecoder
    _osd_order: _OSDOrder
    model_digest: str
    _message_limit: Tensor
    _priors: Tensor
    _variables: Tensor
    _checks: Tensor
    _groups: tuple[Tensor, ...]
    _logical_sources: Tensor
    _logical_targets: Tensor
    workspace_per_row: int
    chunk_rows: int
    cuda_osd_bytes: int
    cuda_osd_rows: int
    _ordered_edges: Tensor | None = None
    _prior_messages: Tensor | None = None


@dataclass(frozen=True, eq=False)
class BPResult:
    """Successful batches have no invalid rows. Retry and convergence are independent."""

    predictions: Tensor
    converged: Tensor
    iterations: Tensor
    valid: Tensor
    retried: Tensor
    model_digest: str
    kernel: Literal["reference", "native"] = "reference"
    requested_device: str = "cpu"
    actual_device: str = "cpu"
    precision: torch.dtype = torch.float64
    transfer_bytes: int = 0
    posterior_bytes: int = 0
    cuda_osd_count: int = 0
    refined_count: int = 0
    osd_workers: int = 0
    fallback: Literal["error", "cpu_retry", "cpu_osd", "hybrid_osd"] = "error"

    @property
    def retry_count(self) -> int:
        return int(self.retried.sum().item())


def prepare_bp(
    model: DetectorErrorModel,
    *,
    max_iterations: int = _DEFAULT_MAX_ITERATIONS,
    osd: bool = True,
    osd_order: _OSDOrder = "most_reliable_first",
    osd_workers: int = 0,
    fuse_checks: bool = False,
    kernel: Literal["reference", "native"] = "reference",
    device: str | torch.device = "cpu",
    precision: torch.dtype = torch.float64,
    budget_bytes: int = 256 * 1024**2,
) -> BPPlan:
    """Compile an independent-shot graph on the requested device.

    osd_workers=0 keeps Python OSD. Positive values request the separately
    built native solver, with up to that many concurrent failed rows.
    The budget targets tensor scratch, excluding inputs,
    result storage, static topology, allocator overhead and scalar retry work.
    """
    target = torch.device(device)
    if not isinstance(fuse_checks, bool):
        raise TypeError("fuse_checks must be boolean")
    if fuse_checks:
        if target.type != "cuda":
            raise CapabilityError("fused checks require CUDA")
        if find_spec("triton") is None:
            raise CapabilityError("fused checks require the Triton CUDA extra")
    if kernel not in ("reference", "native"):
        raise ValueError("unknown BP kernel")
    if osd_order not in ("most_reliable_first", "least_reliable_first"):
        raise ValueError("unknown OSD pivot order")
    if target == torch.device("cpu"):
        if precision not in (torch.float32, torch.float64) or (
            kernel == "reference" and precision != torch.float64
        ):
            raise CapabilityError(
                "CPU reference requires FP64, native requires FP32 or FP64"
            )
    elif target.type == "cuda":
        if kernel != "native" or precision not in (torch.float32, torch.float64):
            raise CapabilityError("CUDA requires native FP32 or FP64")
        cuda_platform = get_platform_runtime("cuda")
        if not cuda_platform.is_available():
            raise CapabilityError("CUDA is unavailable")
        if target.index is not None and target.index >= cuda_device_count():
            raise CapabilityError(f"CUDA device {target} is unavailable")
    elif target.type == "mps" and target.index in (None, 0):
        if kernel != "native" or precision != torch.float32:
            raise CapabilityError("MPS requires native FP32")
        if not torch.backends.mps.is_available():
            raise CapabilityError("MPS is unavailable")
    else:
        raise CapabilityError("batch BP supports CPU, CUDA or MPS")

    def _indices(values: list[int]) -> Tensor:
        return torch.tensor(values, dtype=torch.long, device=target)

    budget = _count(budget_bytes, name="workspace budget")
    decoder = BeliefPropagationDecoder(model, max_iterations=max_iterations, osd=osd)
    if decoder.max_iterations > torch.iinfo(torch.int32).max:
        raise ValueError("iteration limit exceeds int32")
    graph = _factor_graph(model)
    if not all(map(math.isfinite, graph.priors)):
        raise CapabilityError("batch BP requires finite prior log odds")

    workers = _count(osd_workers, name="OSD worker count")
    if workers > 64:
        raise ValueError("OSD supports at most 64 workers")
    solver = None
    if workers:
        if not osd:
            raise CapabilityError("native OSD requires ordered statistics")
        try:
            from flagquantum.qec.decoders._native_osd import Solver
        except ImportError as exc:
            raise CapabilityError(
                "build the native OSD extension using csrc/build_osd.py build_ext --inplace"
            ) from exc
        solver = Solver(
            graph.num_detectors,
            model.num_observables,
            graph.columns,
            [error.observables for error in model.errors],
            osd_order == "least_reliable_first",
        )

    variables: list[int] = []
    checks: list[int] = []
    groups: dict[int, list[int]] = defaultdict(list)
    for check, neighbors in enumerate(graph.checks):
        degree = len(neighbors)
        if degree:
            groups[degree].extend(range(len(variables), len(variables) + degree))
            variables.extend(neighbors)
            checks.extend([check] * degree)

    # At depth k each variable occurs once. Add in check order without
    # competing floating-point writes to a shared variable.
    updates: list[tuple[Tensor, Tensor]] = []
    if kernel == "native":
        by_depth: dict[int, list[int]] = defaultdict(list)
        depths = [0] * graph.num_mechanisms
        for edge, variable in enumerate(variables):
            by_depth[depths[variable]].append(edge)
            depths[variable] += 1
        for ids in by_depth.values():
            updates.append((_indices(ids), _indices([variables[i] for i in ids])))

    sources: list[int] = []
    targets: list[int] = []
    digest = hashlib.sha256(str((model.num_detectors, model.num_observables)).encode())
    for column, error in enumerate(model.errors):
        sources.extend([column] * len(error.observables))
        targets.extend(error.observables)
        digest.update(
            repr((error.probability, error.detectors, error.observables)).encode()
        )

    # Conservative tensor estimate including gather, parity and masks.
    per_row = (
        128
        + (128 if precision == torch.float32 else 64) * len(variables)
        + 32
        * (
            graph.num_mechanisms
            + graph.num_detectors
            + model.num_observables
            + len(sources)
        )
    )
    if budget < per_row:
        raise CapabilityError(
            f"batch BP needs an estimated {per_row} bytes for one row"
        )
    pack_four = graph.num_detectors <= 65535 and all(
        len(col) <= 4 for col in graph.columns
    )
    d, m = graph.num_detectors, graph.num_mechanisms
    width = min(256, (m + 31) // 32)
    if osd and target.type == "cuda" and pack_four and m > 8192:
        from ._osd_cuda import _panel_words

        width = _panel_words(d, m, pack_four)
    # General fallback can overlap BP, rank permutations and the active panel.
    osd_bytes = per_row + 64 * m + 4 * d * ((d + 31) // 32 + width)
    return BPPlan(
        kernel=kernel,
        requested_device=str(target),
        _updates=tuple(updates),
        _graph=graph,
        _osd_solver=solver,
        osd_workers=workers,
        _offsets=(
            _indices(list(accumulate(map(len, graph.checks), initial=0)))
            if fuse_checks
            else None
        ),
        _pack_four=pack_four,
        _osd_columns=(
            torch.tensor(
                [k for col in graph.columns for k in col],
                dtype=torch.int32,
                device=target,
            )
            if target.type == "cuda"
            else None
        ),
        _osd_starts=(
            torch.tensor(
                list(accumulate(map(len, graph.columns), initial=0)),
                dtype=torch.int32,
                device=target,
            )
            if target.type == "cuda"
            else None
        ),
        _max_degree=max(groups, default=0),
        decoder=decoder,
        _osd_order=osd_order,
        model_digest=digest.hexdigest(),
        # Compute the scalar bound once in FP64 before casting. The tangent
        # limit itself rounds to one in FP32, but the resulting LLR is finite.
        _message_limit=torch.tensor(_TANH_LIMIT, dtype=torch.float64, device="cpu")
        .atanh()
        .mul(2)
        .to(device=target, dtype=precision),
        _priors=torch.tensor(graph.priors, dtype=precision, device=target),
        _variables=_indices(variables),
        _checks=_indices(checks),
        _groups=tuple(_indices(ids).view(-1, degree) for degree, ids in groups.items()),
        _logical_sources=_indices(sources),
        _logical_targets=_indices(targets),
        workspace_per_row=per_row,
        chunk_rows=budget // per_row,
        cuda_osd_bytes=osd_bytes,
        cuda_osd_rows=min(65535, budget // osd_bytes),
    )


def _parity(bits: Tensor, sources: Tensor, targets: Tensor, width: int) -> Tensor:
    counts = bits.new_zeros((len(bits), width), dtype=torch.int32)
    counts.index_add_(1, targets, bits.index_select(1, sources).int())
    return counts.remainder_(2).bool()


def _detector_parity(plan: BPPlan, selected: Tensor) -> Tensor:
    if (
        plan._ordered_edges is not None
        and selected.numel() > 0
        and len(selected) * plan._graph.num_detectors < 2**31
        and selected.stride(1) == 1
    ):
        from ._bp_cuda import check_parity

        assert plan._offsets is not None
        return check_parity(selected, plan._variables, plan._offsets, plan._max_degree)
    return _parity(selected, plan._variables, plan._checks, plan._graph.num_detectors)


def _wide_plan(plan: BPPlan) -> BPPlan:
    """Cache stable incident-edge ordering for bounded CUDA topologies."""
    if (
        plan._offsets is None
        or plan._osd_starts is None
        or not 512 <= plan._graph.num_detectors <= 65535
        or not 1 <= plan._max_degree <= 128
        or not 1 <= len(plan._updates) <= 4
        or plan._variables.numel() >= 2**30
        or not cuda_has_compile_kernel()
        or plan._priors.dtype != torch.float64
    ):
        return plan
    wide = replace(plan, _ordered_edges=torch.argsort(plan._variables, stable=True))
    if plan.decoder.max_iterations < 2 or any(
        len(row) == 1 for row in plan._graph.checks
    ):
        return wide

    # Without singleton checks, every excluded product in the initial
    # zero-message round contains a zero. Decisions stay fixed and each
    # outgoing message is its prior. Cache the next check update for both
    # syndrome signs, using the same FP64 arithmetic as later rounds.
    priors = plan._priors.index_select(0, plan._variables).repeat(2, 1)
    signs = torch.zeros(
        (2, plan._graph.num_detectors), dtype=torch.bool, device=priors.device
    )
    signs[1].fill_(True)
    return replace(wide, _prior_messages=_exchange(wide, priors, signs))


def _fp32_messages(products: Tensor, probabilities: Tensor) -> Tensor:
    """Use small tail probabilities where inverse tanh is ill-conditioned."""
    odd = torch.zeros_like(products)
    for slot in range(products.size(2)):
        p = probabilities[:, :, slot : slot + 1]
        # XOR with an independent bit updates q to q + p(1 - 2q).
        for view in (odd[:, :, :slot], odd[:, :, slot + 1 :]):
            view.addcmul_(p, 1 - 2 * view)
    strong = products.sign() * ((1 - odd).log() - odd.log())
    return torch.where(products.abs() > 0.9, strong, products.atanh().mul_(2))


def _cuda_fp32_messages(
    tangents: Tensor, signs: Tensor, limit: float, tails: Tensor
) -> Tensor:
    """Exclusive scans avoid per-neighbor launches and division by zero."""
    left = tangents[..., :-1]
    right = tangents[..., 1:].flip(-1)
    signs[..., 1:].mul_(left.cumprod(-1))
    signs[..., :-1].mul_(right.cumprod(-1).flip(-1))
    products = signs.clamp_(-limit, limit)
    # For nearly saturated products, sum log magnitudes without subtracting
    # the excluded term. Only the branch with all |tanh| > 0.9 uses this
    # value, so capping tails below 0.5 avoids log(0) on the unused branch.
    logs = tails.clamp_max(0.25).mul_(-2).log1p_()
    excluded = torch.zeros_like(logs)
    excluded[..., 1:] = logs[..., :-1].cumsum(-1)
    excluded[..., :-1].add_(logs[..., 1:].flip(-1).cumsum(-1).flip(-1))
    odd = excluded.expm1_().mul_(-0.5)
    strong = products.sign() * ((1 - odd).log() - odd.log())
    return torch.where(products.abs() > 0.9, strong, products.atanh().mul_(2))


def _exchange(plan: BPPlan, outgoing: Tensor, signs: Tensor) -> Tensor:
    # Consume the old messages. A zero tangent must only zero the products
    # that include it, so dividing by the excluded tangent is unsafe.
    limit = min(_TANH_LIMIT, 1.0 - torch.finfo(outgoing.dtype).eps / 2)
    if (
        plan._ordered_edges is not None
        and plan._offsets is not None
        and outgoing.dtype == torch.float64
        and signs.dtype == torch.bool
        and 0 < len(outgoing) <= 65535
    ):
        from ._bp_cuda import wide_messages

        return wide_messages(
            outgoing.contiguous(), signs.contiguous(), plan._offsets, _CLIP, limit
        )
    # Near saturation FP32 tanh loses the distance to one. Track the
    # probability of odd parity q = (1 - |product|) / 2 independently.
    tails = None
    if outgoing.dtype == torch.float32:
        tails = outgoing.abs().minimum(plan._message_limit).neg_().sigmoid_()
    outgoing.clamp_(-_CLIP, _CLIP).mul_(0.5)
    if plan.kernel == "native":
        outgoing.tanh_()
    else:
        outgoing.apply_(math.tanh)
    outgoing.clamp_(-limit, limit)
    if plan._offsets is not None:
        from flagquantum.qec.decoders._bp_cuda import check_messages

        return check_messages(
            outgoing.contiguous(),
            signs.contiguous(),
            plan._offsets,
            plan._max_degree,
            limit,
            tails,
            plan._message_limit,
        )
    incoming = torch.empty_like(outgoing)
    for edges in plan._groups:
        tangents = outgoing[:, edges]
        products = signs[:, edges]
        # Preserve FP64 product order near saturation, where inverse tanh
        # amplifies even one unit of rounding error.
        if outgoing.is_cuda and tails is not None:
            if edges.size(1) == 1:
                incoming[:, edges] = products * plan._message_limit
            else:
                incoming[:, edges] = _cuda_fp32_messages(
                    tangents,
                    products,
                    limit,
                    tails[:, edges],
                )
            continue
        for slot in range(edges.size(1)):
            factor = tangents[:, :, slot : slot + 1]
            products[:, :, :slot].mul_(factor)
            products[:, :, slot + 1 :].mul_(factor)
        products.clamp_(-limit, limit)
        if tails is not None:
            if edges.size(1) == 1:
                products = signs[:, edges] * plan._message_limit
            else:
                products = _fp32_messages(products, tails[:, edges])
        elif plan.kernel == "native":
            products.atanh_().mul_(2)
        else:
            products.apply_(math.atanh).mul_(2)
        incoming[:, edges] = products
    return incoming


def _run_chunk(plan: BPPlan, bits: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Final beliefs are meaningful only for unresolved rows."""
    totals = plan._priors.expand(len(bits), -1)
    selected = (plan._priors < 0).expand(len(bits), -1)
    iterations = bits.new_zeros(len(bits), dtype=torch.int32)
    cached = plan._prior_messages if len(bits) <= 65535 else None
    if plan._offsets is not None:
        # Keep one syndrome bit per detector. The fused kernel broadcasts
        # the sign to all its edges, including checks split across blocks.
        signs = bits
        shape = (len(bits), plan._variables.numel())
        outgoing = (
            totals.new_empty(shape) if cached is not None else totals.new_zeros(shape)
        )
    else:
        signs = (
            bits.index_select(1, plan._checks).to(plan._priors.dtype).mul_(-2).add_(1)
        )
        outgoing = torch.zeros_like(signs)
    active = bits.new_ones(len(bits))
    for step in range(plan.decoder.max_iterations + 1):
        if step == 1 and cached is not None:
            # Step zero has already performed both iterations.
            continue
        flipped = _detector_parity(plan, selected)
        active = active & (flipped != bits).any(dim=1)
        if step == plan.decoder.max_iterations or (
            plan.kernel == "reference" and not active.any()
        ):
            break
        if step == 0 and cached is not None:
            iterations.add_(active, alpha=2)
            incoming = torch.where(
                bits.index_select(1, plan._checks), cached[1], cached[0]
            )
        else:
            iterations += active
            incoming = _exchange(plan, outgoing, signs)
        if plan._ordered_edges is not None and len(bits) <= 65535:
            from ._bp_cuda import update_columns

            assert plan._osd_starts is not None
            totals = update_columns(
                plan._priors,
                plan._osd_starts,
                plan._ordered_edges,
                incoming,
                outgoing,
                len(plan._updates),
            )
            del incoming
            selected = torch.where(active[:, None], totals < 0, selected)
            continue
        totals = plan._priors.repeat(len(bits), 1)
        if plan.kernel == "native":
            for edges, columns in plan._updates:
                values = totals.index_select(1, columns) + incoming.index_select(
                    1, edges
                )
                totals.index_copy_(1, columns, values)
                del values
        else:
            totals.index_add_(1, plan._variables, incoming)
        if plan._offsets is not None:
            # The tangent buffer is dead after the fused check update.
            torch.index_select(totals, 1, plan._variables, out=outgoing)
            outgoing.sub_(incoming)
        else:
            outgoing = totals.index_select(1, plan._variables).sub_(incoming)
        del incoming
        selected = torch.where(active[:, None], totals < 0, selected)
    predictions = _parity(
        selected,
        plan._logical_sources,
        plan._logical_targets,
        plan.decoder.model.num_observables,
    )
    return predictions, ~active, iterations, totals


def _retry(plan: BPPlan, bits: Tensor, result: BPResult, failed: Tensor) -> int:
    """Stage failed rows once and count the payload crossing device boundaries."""
    device = bits.device
    indices = failed.to(device)
    rows = bits.index_select(0, indices).cpu()
    predictions = rows.new_zeros((len(rows), plan.decoder.model.num_observables))
    converged = rows.new_empty(len(rows))
    iterations = rows.new_empty(len(rows), dtype=torch.int32)
    for offset, row in enumerate(failed.tolist()):
        try:
            answer = plan.decoder.decode(rows[offset].nonzero().flatten().tolist())
        except CapabilityError as exc:
            raise CapabilityError(f"batch BP row {row}: {exc}") from exc
        for index in answer.observables:
            predictions[offset, index] = True
        converged[offset] = answer.converged
        iterations[offset] = answer.iterations
    result.predictions.index_copy_(0, indices, predictions.to(device))
    result.converged.index_copy_(0, indices, converged.to(device))
    result.iterations.index_copy_(0, indices, iterations.to(device))
    result.retried.index_fill_(0, indices, True)
    return (
        failed.nbytes
        + rows.nbytes
        + predictions.nbytes
        + converged.nbytes
        + iterations.nbytes
    )


def _ambiguous_rows(beliefs: Tensor) -> Tensor:
    """Flag FP32 hard decisions or OSD rankings sensitive to small LLR errors."""
    magnitude = beliefs.abs().sort(dim=1).values
    # Absolute tolerance covers observed FP32 message errors near zero.
    # Allow four extra relative epsilons for large accumulated beliefs.
    tolerance = 1e-5 + 4 * torch.finfo(beliefs.dtype).eps * magnitude[:, 1:]
    ties = (magnitude.diff(dim=1) <= tolerance).any(dim=1)
    return (ties | (magnitude < 1e-5).any(dim=1)).nonzero().flatten()


def _column_osd(
    graph: _FactorGraph,
    syndrome: int,
    posteriors: list[float],
    osd_order: _OSDOrder = "most_reliable_first",
) -> int:
    """Solve for a correction to the hard decision in the greedy OSD-0 basis.

    Each pivot stores a detector mask and its coordinates in the accepted
    columns. Later independent columns cannot change a solution already in
    their predecessors' span. Thus the first exact solution is final, even
    for rank-deficient checks. Stable sorting breaks ties by mechanism ID.
    """
    hard = _decision(posteriors)
    residual = syndrome
    for m, value in enumerate(posteriors):
        if value < 0:
            for check in graph.columns[m]:
                residual ^= 1 << check
    if not residual:
        return hard
    basis: dict[int, tuple[int, int]] = {}
    columns: list[int] = []
    correction = 0
    order = _pivot_order(posteriors, osd_order)
    for m in order:
        mask = sum(1 << check for check in graph.columns[m])
        coordinates = 1 << len(columns)
        while mask:
            pivot = mask.bit_length() - 1
            previous = basis.get(pivot)
            if previous is None:
                basis[pivot] = mask, coordinates
                columns.append(m)
                break
            mask ^= previous[0]
            coordinates ^= previous[1]
        while residual:
            entry = basis.get(residual.bit_length() - 1)
            if entry is None:
                break
            residual ^= entry[0]
            correction ^= entry[1]
        if not residual:
            while correction:
                index = correction.bit_length() - 1
                hard ^= 1 << columns[index]
                correction ^= 1 << index
            return hard
    raise CapabilityError("no set of mechanisms explains this syndrome")


def _finish_cuda(
    plan: BPPlan,
    bits: Tensor,
    result: BPResult,
    start: int,
    failed: Tensor,
    totals: Tensor,
) -> tuple[int, int, int]:
    """Keep posterior vectors on device. Only routing and error metadata cross the bus."""
    from flagquantum.qec.decoders._osd_cuda import solve

    local = failed.to(bits.device)
    indices = local + start
    result.retried.index_fill_(0, indices, True)
    beliefs = totals.index_select(0, local)
    payload = failed.nbytes
    refined = 0
    if beliefs.dtype == torch.float32:
        uncertain = _ambiguous_rows(beliefs)
        refined = uncertain.numel()
        if refined:
            priors = torch.tensor(
                plan._graph.priors, dtype=torch.float64, device=bits.device
            )
            replay = local.index_select(0, uncertain)
            pred, ok, steps, precise = _run_chunk(
                replace(plan, _priors=priors), bits.index_select(0, replay)
            )
            beliefs = beliefs.double()
            beliefs.index_copy_(0, uncertain, precise)
            result.converged.index_copy_(0, replay + start, ok)
            result.iterations.index_copy_(0, replay + start, steps)
            result.predictions.index_copy_(0, replay + start, pred)
            keep = (~result.converged.index_select(0, indices)).nonzero().flatten()
            local = local.index_select(0, keep)
            beliefs = beliefs.index_select(0, keep)
            payload += priors.nbytes
    for pos in range(0, len(local), plan.cuda_osd_rows):
        span = slice(pos, pos + plan.cuda_osd_rows)
        chosen, status = solve(plan, bits.index_select(0, local[span]), beliefs[span])
        values = _parity(
            chosen,
            plan._logical_sources,
            plan._logical_targets,
            result.predictions.size(1),
        )
        result.predictions.index_copy_(0, local[span] + start, values)
        errors = status.cpu()
        payload += errors.nbytes
        bad = errors.nonzero().flatten()
        if bad.numel():
            i = int(bad[0])
            reason = (
                "non-finite BP posterior"
                if errors[i] == 1
                else "no set of mechanisms explains this syndrome"
            )
            raise CapabilityError(
                f"batch BP row {start + int(local[pos + i])}: {reason}"
            )
    return payload, refined, len(local)


def _finish_osd(
    plan: BPPlan,
    bits: Tensor,
    result: BPResult,
    start: int,
    failed: Tensor,
    totals: Tensor,
) -> tuple[int, int, int]:
    """Reuse failed-row posteriors, refining ambiguous FP32 ranks on the plan device."""
    device = bits.device
    local = failed.to(device)
    rows = bits.index_select(0, local).cpu()
    beliefs = totals.index_select(0, local).cpu()
    predictions = rows.new_zeros((len(rows), plan.decoder.model.num_observables))
    graph = plan._graph
    payload = failed.nbytes + rows.nbytes + predictions.nbytes
    posterior_bytes = beliefs.nbytes
    refined = 0
    settled: set[int] = set()
    if beliefs.dtype == torch.float32:
        uncertain = _ambiguous_rows(beliefs)
        refined = uncertain.numel()
        if refined:
            # Reuse topology but rebuild priors from the original model precision.
            priors = torch.tensor(graph.priors, dtype=torch.float64, device=device)
            high = replace(plan, _priors=priors)
            positions = uncertain.to(device)
            replay = local.index_select(0, positions)
            pred, ok, steps, precise = _run_chunk(high, bits.index_select(0, replay))
            beliefs = beliefs.double()
            beliefs.index_copy_(0, uncertain, precise.cpu())
            result.converged.index_copy_(0, replay + start, ok)
            result.iterations.index_copy_(0, replay + start, steps)
            predictions.index_copy_(0, uncertain, (pred & ok[:, None]).cpu())
            settled = set(uncertain[ok.cpu()].tolist())
            posterior_bytes += precise.nbytes
            payload += priors.nbytes + uncertain.nbytes + pred.nbytes + ok.nbytes
    if plan._osd_solver is not None:
        pending = None
        if settled:
            pending = torch.tensor(
                [i for i in range(len(rows)) if i not in settled],
                dtype=torch.long,
                device="cpu",
            )
            rows = rows.index_select(0, pending)
            beliefs = beliefs.index_select(0, pending)
        values, status, _ = plan._osd_solver.batch(
            rows.numpy(), beliefs.numpy(), plan.osd_workers
        )
        errors = status.nonzero()[0]
        if len(errors):
            index = int(errors[0])
            offset = index if pending is None else int(pending[index])
            reason = {
                1: "non-finite BP posterior",
                2: "no set of mechanisms explains this syndrome",
                3: "OSD correction does not explain the syndrome",
            }[int(status[index])]
            raise CapabilityError(
                f"batch BP row {start + int(failed[offset])}: {reason}"
            )
        if pending is None:
            predictions = torch.from_numpy(values)
        else:
            predictions.index_copy_(0, pending, torch.from_numpy(values))
    else:
        for offset, row in enumerate(failed.tolist()):
            try:
                if offset in settled:
                    continue
                posterior = beliefs[offset].tolist()
                if not all(map(math.isfinite, posterior)):
                    raise CapabilityError("non-finite BP posterior")
                syndrome = _syndrome_mask(
                    rows[offset].nonzero().flatten().tolist(),
                    num_detectors=graph.num_detectors,
                )
                selected = _column_osd(graph, syndrome, posterior, plan._osd_order)
                if not _explains(graph, syndrome, selected):
                    raise CapabilityError(
                        "OSD correction does not explain the syndrome"
                    )
                answer = plan.decoder._result(
                    graph,
                    selected,
                    converged=False,
                    iterations=plan.decoder.max_iterations,
                )
            except CapabilityError as exc:
                raise CapabilityError(f"batch BP row {start + row}: {exc}") from exc
            for index in answer.observables:
                predictions[offset, index] = True
    indices = local + start
    result.predictions.index_copy_(0, indices, predictions.to(device))
    result.retried.index_fill_(0, indices, True)
    return payload + posterior_bytes, posterior_bytes, refined


def _route_capacity(
    plan: BPPlan, failed: int, threshold: int | None, available: int
) -> int:
    """Zero selects CPU. The explicit threshold overrides the work estimate."""
    d = plan._graph.num_detectors
    if not failed or d > 32 * (12288 - 1):
        return 0
    capacity = min(plan.cuda_osd_rows, max(0, available) // plan.cuda_osd_bytes)
    if threshold is None:
        # For a native CPU solver, keep cheap single-wave batches on host.
        # Large detector systems justify a CUDA launch even for one shot.
        threshold = (
            1
            if d >= 2048 or not plan.osd_workers
            else (min(4, plan.osd_workers + 1) if d < 512 else 2)
        )
    return capacity if min(failed, capacity) >= threshold else 0


def _cuda_capacity(plan: BPPlan, failed: int, threshold: int | None) -> int:
    device = plan._priors.device
    memory = get_platform_runtime("cuda").memory_snapshot(device)
    free = memory.free_bytes or 0
    reusable = (memory.reserved_bytes or 0) - (memory.allocated_bytes or 0)
    # Leave headroom for allocator fragmentation and concurrent workloads.
    return _route_capacity(plan, failed, threshold, (free + reusable) * 4 // 5)


def decode(
    plan: BPPlan,
    syndromes: Tensor,
    *,
    fallback: Literal["error", "cpu_retry", "cpu_osd", "hybrid_osd"] = "error",
    cuda_min_rows: int | None = None,
    output_device: str | torch.device | None = None,
) -> BPResult:
    """Decode contiguous bool[B,D] on the plan device, returning tensors there.

    Native iterations stay on device. Strict mode checks convergence once at
    the batch boundary. cpu_retry restarts scalar BP. cpu_osd transfers
    only failed rows and their final beliefs per chunk for CPU OSD-0.
    hybrid_osd considers detector count, CPU workers, unresolved rows and
    current memory headroom. Set cuda_min_rows to override the crossover.
    Ambiguous FP32 rankings are refined in FP64 on the same device.
    This heuristic cannot guarantee bitwise agreement on arbitrary models.
    """
    if not isinstance(plan, BPPlan):
        raise TypeError("expected a BPPlan")
    if not isinstance(syndromes, Tensor) or syndromes.dtype != torch.bool:
        raise TypeError("syndromes must be a bool tensor")
    target = plan._priors.device
    output = target if output_device is None else torch.device(output_device)
    if target.type == "cuda" and output == torch.device("cuda"):
        output = target
    if syndromes.device != target or output not in (target, torch.device(target.type)):
        raise CapabilityError("batch BP input and output must match the plan device")
    if syndromes.layout != torch.strided or not syndromes.is_contiguous():
        raise ValueError("expected contiguous strided syndromes")
    model = plan.decoder.model
    if syndromes.ndim != 2 or syndromes.size(1) != model.num_detectors:
        raise ValueError(f"expected syndromes of shape [B, {model.num_detectors}]")
    if fallback not in ("error", "cpu_retry", "cpu_osd", "hybrid_osd"):
        raise ValueError("unknown batch BP fallback")
    use_osd = fallback in ("cpu_osd", "hybrid_osd")
    if fallback == "hybrid_osd":
        if target.type != "cuda":
            raise CapabilityError("hybrid_osd requires CUDA")
        if cuda_min_rows is not None and not _count(
            cuda_min_rows, name="CUDA OSD threshold"
        ):
            raise ValueError("CUDA OSD threshold must be positive")
    if use_osd and not plan.decoder.osd:
        raise CapabilityError(f"{fallback} requires ordered statistics to be enabled")
    if fallback == "cpu_osd" and target.type != "cuda" and plan.kernel != "reference":
        raise CapabilityError("cpu_osd requires CUDA or the CPU reference kernel")
    rows = len(syndromes)
    result = BPResult(
        predictions=syndromes.new_empty((rows, model.num_observables)),
        converged=syndromes.new_empty(rows),
        iterations=syndromes.new_empty(rows, dtype=torch.int32),
        valid=syndromes.new_ones(rows),
        retried=syndromes.new_zeros(rows),
        model_digest=plan.model_digest,
        kernel=plan.kernel,
        fallback=fallback,
        osd_workers=plan.osd_workers if use_osd else 0,
        requested_device=plan.requested_device,
        actual_device=str(target),
        precision=plan._priors.dtype,
    )
    transferred = result.converged.nbytes
    posterior_bytes = 0
    cuda_count = 0
    refined_count = 0
    for start in range(0, rows, plan.chunk_rows):
        span = slice(start, start + plan.chunk_rows)
        predictions, converged, iterations, totals = _run_chunk(plan, syndromes[span])
        result.predictions[span] = predictions
        result.converged[span] = converged
        result.iterations[span] = iterations
        if use_osd:
            failed = (~converged.cpu()).nonzero().flatten()
            capacity = (
                _cuda_capacity(plan, failed.numel(), cuda_min_rows)
                if fallback == "hybrid_osd" and failed.numel()
                else 0
            )
            if capacity:
                payload, refined, solved = _finish_cuda(
                    replace(plan, cuda_osd_rows=capacity),
                    syndromes[span],
                    result,
                    start,
                    failed,
                    totals,
                )
                transferred += payload
                refined_count += refined
                cuda_count += solved
            elif failed.numel():
                payload, posterior, refined = _finish_osd(
                    plan, syndromes[span], result, start, failed, totals
                )
                transferred += payload
                posterior_bytes += posterior
                refined_count += refined
        del totals
    if not use_osd:
        failed = (~result.converged.cpu()).nonzero().flatten()
        if failed.numel() and fallback == "error":
            raise CapabilityError(f"batch BP row {int(failed[0])} did not converge")
        if failed.numel():
            transferred += _retry(plan, syndromes, result, failed)
    if target.type == "cpu":
        return replace(result, refined_count=refined_count)
    return replace(
        result,
        cuda_osd_count=cuda_count,
        transfer_bytes=transferred,
        posterior_bytes=posterior_bytes,
        refined_count=refined_count,
    )
