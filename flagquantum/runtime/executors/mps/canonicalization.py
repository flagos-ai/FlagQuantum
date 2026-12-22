"""Cross-rank canonicalization for rank-owned PyTorch MPS states."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from threading import local
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from ....simulation.kernels.dispatch import _opt_in_environment_flag
from ....simulation.mps.boundary_trial import predict_transfer, verify_transfer
from ....simulation.mps.canonical_chain import (
    chain_enabled,
    chain_limit,
    chain_widths,
    fast_sweep_enabled,
    square_transfer,
    try_canonical_chain,
)
from ....simulation.mps.canonicalization import (
    absorb_left_canonical_transfer,
    absorb_right_canonical_transfer,
    factor_left_canonical_site,
    factor_right_canonical_site,
    local_mixed_canonical_residual,
    mps_center_norms,
)
from ....simulation.mps.early_transfer import try_early_transfer
from ....simulation.mps.rank_local import tensor_nbytes
from .exchange import ForwardExchange
from .metadata_transport import _gather_metadata_rows
from .transport import _recv_tensor_p2p, _send_tensor_p2p

if TYPE_CHECKING:
    from .state import RankOwnedMPSState


@dataclass(frozen=True)
class MPSCanonicalizationMetrics:
    center: int
    residual: float
    state_norms: tuple[float, ...]
    messages_by_rank: tuple[int, ...]
    bytes_by_rank: tuple[int, ...]
    temporary_bytes_by_rank: tuple[int, ...]


def _owner(state: RankOwnedMPSState, wire: int) -> int:
    return state.owner(wire)


def _reference(state: RankOwnedMPSState) -> torch.Tensor:
    return next(iter(state.local_tensors.values()))


class _TrialCounts(local):
    sends: int = 0
    retries: int = 0


_counts = _TrialCounts()


def boundary_counts() -> tuple[int, int]:
    """Per-thread submissions and collective retries, without reading device state."""
    return _counts.sends, _counts.retries


@dataclass
class _BoundaryTrial:
    transfer: torch.Tensor
    right: bool
    scale: torch.Tensor | None = None
    valid: torch.Tensor | None = None

    def verify(self, actual: torch.Tensor) -> None:
        self.valid, self.scale = verify_transfer(
            actual, self.transfer, right=self.right
        )


def _send_trial(
    state: RankOwnedMPSState, first: int, last: int, target: int, plan: ForwardExchange
) -> _BoundaryTrial | None:
    """Send before receiving only on an interior, uniform window."""
    if (
        first == 0
        or last == state.n_qubits - 1
        or first <= target <= last
        or last - first < 12
    ):
        return None
    # Limit speculative boundaries to one per side. Every additional
    # forecast is another opportunity for a global retry.
    offset = max(1, state.world_size // 4)
    if state.rank not in (offset, state.world_size - 1 - offset):
        return None
    right = first > target
    edge = first if right else last
    step = -1 if right else 1
    shape = (plan.right_sweep if right else plan.left_sweep).get(edge)
    if shape != (1, 32, 32, 1):
        return None
    sites = [state.local_tensors[edge - step * i] for i in range(11, -1, -1)]
    if any(t.shape != (1, 32, 2, 32) or t.dtype != torch.complex64 for t in sites):
        return None
    transfer = predict_transfer(sites, right=right)
    _send_tensor_p2p(
        transfer.unsqueeze(-1), dst=_owner(state, edge + step), planned=shape
    )
    _counts.sends += 1
    return _BoundaryTrial(transfer, right)


def _left_step(
    state: RankOwnedMPSState,
    wire: int,
    planned: tuple[int, ...] | None = None,
    ready: tuple[torch.Tensor, torch.Tensor] | None = None,
    trial: _BoundaryTrial | None = None,
) -> tuple[int, int, int]:
    left_owner, right_owner = _owner(state, wire), _owner(state, wire + 1)
    messages = communicated = temporary = 0
    if state.rank == left_owner:
        tensor = state.local_tensors[wire]
        canonical, transfer = (
            factor_left_canonical_site(tensor) if ready is None else ready
        )
        state.local_tensors[wire] = canonical
        temporary = tensor_nbytes(canonical) + tensor_nbytes(transfer)
        if left_owner == right_owner:
            right = state.local_tensors[wire + 1]
            updated = absorb_left_canonical_transfer(transfer, right)
            state.local_tensors[wire + 1] = updated
            temporary += tensor_nbytes(updated)
        else:
            if trial is None:
                _send_tensor_p2p(
                    transfer.unsqueeze(-1), dst=right_owner, planned=planned
                )
            else:
                trial.verify(transfer)
            messages = 1
            communicated = tensor_nbytes(transfer)
    elif state.rank == right_owner:
        right = state.local_tensors[wire + 1]
        transfer = _recv_tensor_p2p(
            src=left_owner, reference=right, planned=planned
        ).squeeze(-1)
        updated = absorb_left_canonical_transfer(transfer, right)
        state.local_tensors[wire + 1] = updated
        messages = 1
        communicated = tensor_nbytes(transfer)
        temporary = tensor_nbytes(transfer) + tensor_nbytes(updated)
    return messages, communicated, temporary


def _right_step(
    state: RankOwnedMPSState,
    wire: int,
    planned: tuple[int, ...] | None = None,
    ready: tuple[torch.Tensor, torch.Tensor] | None = None,
    trial: _BoundaryTrial | None = None,
) -> tuple[int, int, int]:
    left_owner, right_owner = _owner(state, wire - 1), _owner(state, wire)
    messages = communicated = temporary = 0
    if state.rank == right_owner:
        tensor = state.local_tensors[wire]
        transfer, canonical = (
            factor_right_canonical_site(tensor) if ready is None else ready[::-1]
        )
        state.local_tensors[wire] = canonical
        temporary = tensor_nbytes(canonical) + tensor_nbytes(transfer)
        if left_owner == right_owner:
            left = state.local_tensors[wire - 1]
            updated = absorb_right_canonical_transfer(left, transfer)
            state.local_tensors[wire - 1] = updated
            temporary += tensor_nbytes(updated)
        else:
            if trial is None:
                _send_tensor_p2p(
                    transfer.unsqueeze(-1), dst=left_owner, planned=planned
                )
            else:
                trial.verify(transfer)
            messages = 1
            communicated = tensor_nbytes(transfer)
    elif state.rank == left_owner:
        left = state.local_tensors[wire - 1]
        transfer = _recv_tensor_p2p(
            src=right_owner, reference=left, planned=planned
        ).squeeze(-1)
        updated = absorb_right_canonical_transfer(left, transfer)
        state.local_tensors[wire - 1] = updated
        messages = 1
        communicated = tensor_nbytes(transfer)
        temporary = tensor_nbytes(transfer) + tensor_nbytes(updated)
    return messages, communicated, temporary


def _steps(
    state: RankOwnedMPSState,
    wires: range,
    enabled: bool,
    checks: list[torch.Tensor] | None = None,
    polar: bool = False,
    *,
    short: bool = False,
) -> Iterator[tuple[int, tuple[torch.Tensor, torch.Tensor] | None, int]]:
    """Factor only local runs, after the preceding transfer has been consumed."""
    local = state.local_tensors
    if not enabled:
        for wire in wires:
            yield wire, None, 0
        return
    fast = fast_sweep_enabled()
    limit = chain_limit()
    limits = {16: chain_limit(16), 32: limit if short else chain_limit(32, polar=polar)}
    shapes = {(1, width, 2, width) for width in chain_widths()}
    offset = 0
    while offset < len(wires):
        first = wires[offset]
        if fast and first in local:
            ready = square_transfer(local[first], right=wires.step < 0)
            if ready is not None:
                yield first, ready, 0
                offset += 1
                continue
        run = []
        if first in local and (shape := local[first].shape) in shapes:
            group_size = limits.get(shape[1], limit)
            for wire in wires[offset : offset + group_size]:
                if wire not in local or local[wire].shape != shape:
                    break
                run.append(wire)
        size = max(1, len(run))
        if (
            polar
            and checks is not None
            and size >= 2
            and fast
            and run[-1] + wires.step not in local
            and _opt_in_environment_flag("FQ_MPS_EARLY_TRANSFER")
        ):
            pending = try_early_transfer([local[w] for w in run], right=wires.step < 0)
            if pending is not None:
                # The boundary step only sends the transfer. Keep the original
                # site until the generator resumes to finish the local solve.
                site = local[run[-1]]
                yield (
                    run[-1],
                    (site, pending.transfer),
                    (size - 1) * tensor_nbytes(site),
                )
                sites, valid = pending.finish()
                checks.append(valid)
                local.update(zip(run, sites, strict=True))
                offset += size
                continue
        result = (
            try_canonical_chain(
                [local[w] for w in run],
                right=wires.step < 0,
                checks=checks,
                polar=polar,
            )
            if size >= 2
            else None
        )
        if result is None and polar and size > limit and local[first].shape[1] == 32:
            # Keep the incoming transfer intact. Each smaller group consumes
            # the previous result only after the caller absorbs it.
            yield from _steps(
                state, wires[offset : offset + size], enabled, checks, polar, short=True
            )
        elif result is None:
            for wire in wires[offset : offset + size]:
                yield wire, None, 0
        else:
            sites, transfer = result
            for wire, site in zip(run[:-1], sites[:-1], strict=True):
                local[wire] = site
            # The existing step handles the final absorption or send. Account
            # for the other canonical outputs live alongside that step.
            yield run[-1], (sites[-1], transfer), (size - 1) * tensor_nbytes(sites[-1])
        offset += size


def canonicalize_rank_owned_mps(
    state: Any,
    *,
    center: int | None = None,
    inward: bool = False,
    plan: ForwardExchange | None = None,
    local_only: bool = False,
    expanded_controls: bool = False,
    gather_metrics: Callable[[torch.Tensor], torch.Tensor] | None = None,
    phase_observer: Callable[[str], None] | None = None,
) -> MPSCanonicalizationMetrics:
    """Move a sharded MPS center using local QR and boundary transfer matrices."""

    # This is a collective policy. Ranks with no eligible groups must also
    # participate in the decision and retain their original shard.
    # Exact expansion can carry redundant bond directions. The opt-in
    # polar pipeline sends only guarded trial transfers. A rejection on
    # any rank discards the entire sweep before local short-group retries.
    polar = (
        expanded_controls
        and fast_sweep_enabled()
        and _opt_in_environment_flag("FQ_MPS_POLAR_SWEEP")
    )
    deferred = (
        (
            not expanded_controls
            or (polar and _opt_in_environment_flag("FQ_MPS_POLAR_PIPELINE"))
        )
        and inward
        and plan is not None
        and not local_only
        and state.world_size > 1
        and _opt_in_environment_flag("FQ_MPS_DEFERRED_SWEEP")
        and fast_sweep_enabled()
        and chain_enabled(_reference(state))
    )
    original = state.local_tensors.copy() if deferred else None
    first = _canonicalize_once(
        state,
        center=center,
        inward=inward,
        plan=plan,
        local_only=local_only,
        gather_metrics=gather_metrics,
        phase_observer=phase_observer,
        # A singleton has no exchange plan. Reuse the checked chain
        # solver for its inward sweep, with immediate local validation.
        # Redundant expanded bonds still require the polar policy.
        local_chain=local_only and not expanded_controls and fast_sweep_enabled(),
        checks=[] if deferred else None,
        polar=polar,
    )
    if original is None or first.residual >= 0:
        return first
    # Steps assign new tensors and never write through the saved references.
    # A second gather replaces the first fused report on every rank.
    if polar and _opt_in_environment_flag("FQ_MPS_BOUNDARY_TRIAL"):
        _counts.retries += 1
    state.local_tensors.update(original)
    original.clear()
    retry = _canonicalize_once(
        state,
        center=center,
        inward=inward,
        plan=plan,
        local_only=False,
        gather_metrics=gather_metrics,
        phase_observer=None,
        checks=None,
        polar=polar,
    )
    return replace(
        retry,
        messages_by_rank=tuple(
            a + b
            for a, b in zip(first.messages_by_rank, retry.messages_by_rank, strict=True)
        ),
        bytes_by_rank=tuple(
            a + b for a, b in zip(first.bytes_by_rank, retry.bytes_by_rank, strict=True)
        ),
        temporary_bytes_by_rank=tuple(
            max(a, b)
            for a, b in zip(
                first.temporary_bytes_by_rank,
                retry.temporary_bytes_by_rank,
                strict=True,
            )
        ),
    )


def _canonicalize_once(
    state: RankOwnedMPSState,
    *,
    center: int | None,
    inward: bool,
    plan: ForwardExchange | None,
    local_only: bool,
    gather_metrics: Callable[[torch.Tensor], torch.Tensor] | None,
    phase_observer: Callable[[str], None] | None,
    checks: list[torch.Tensor] | None,
    polar: bool = False,
    local_chain: bool = False,
) -> MPSCanonicalizationMetrics:
    if local_only and state.world_size != 1:
        raise ValueError("Local canonical metrics require a single rank")
    target = state.n_qubits - 1 if center is None else int(center)
    if not 0 <= target < state.n_qubits:
        raise ValueError(f"canonical center must be in [0, {state.n_qubits - 1}]")
    local_messages = local_bytes = local_temporary = 0
    retained = (
        sum(tensor_nbytes(x) for x in state.local_tensors.values())
        if checks is not None
        else 0
    )
    # An inward sweep never touches the far side of the center. Ranks
    # there can immediately start the opposite sweep. Only the center
    # consumes both transfers, in deterministic left-then-right order.
    left_stop = target if inward else state.n_qubits - 1
    # Include the incoming edge on either side of the local interval.
    # Internal steps of other shards cannot affect this rank.
    first, last = min(state.local_tensors), max(state.local_tensors)
    grouped = (
        inward
        and (plan is not None or (local_only and (polar or local_chain)))
        and chain_enabled(_reference(state))
    )
    parallel = (
        checks is not None
        and polar
        and state.bsz == 1
        and _opt_in_environment_flag("FQ_MPS_BOUNDARY_TRIAL")
    )
    trial = (
        _send_trial(state, first, last, target, plan)
        if parallel and plan is not None
        else None
    )
    left_wires = range(max(0, first - 1), min(last + 1, left_stop))
    for wire, ready, extra in _steps(state, left_wires, grouped, checks, polar):
        messages, byte_count, temporary = _left_step(
            state,
            wire,
            ready=ready,
            trial=trial,
            planned=plan.left_sweep.get(wire) if plan is not None else None,
        )
        local_messages += messages
        local_bytes += byte_count
        local_temporary = max(local_temporary, temporary + extra)
    right_wires = range(min(state.n_qubits - 1, last + 1), max(first - 1, target), -1)
    for wire, ready, extra in _steps(state, right_wires, grouped, checks, polar):
        messages, byte_count, temporary = _right_step(
            state,
            wire,
            ready=ready,
            trial=trial,
            planned=plan.right_sweep.get(wire) if plan is not None else None,
        )
        local_messages += messages
        local_bytes += byte_count
        local_temporary = max(local_temporary, temporary + extra)

    if phase_observer is not None:
        phase_observer("sweep")
    # Finished shards can check their isometries while downstream ranks
    # consume the transfers. Keep the collective order identical on all ranks.
    residual = local_mixed_canonical_residual(state.local_tensors, target)
    if local_only:
        norms = mps_center_norms(state.local_tensors[target]).double()
        values = torch.cat((residual.reshape(1), norms)).tolist()
        return MPSCanonicalizationMetrics(
            center=target,
            residual=values[0],
            state_norms=tuple(values[1:]),
            messages_by_rank=(0,),
            bytes_by_rank=(0,),
            temporary_bytes_by_rank=(local_temporary,),
        )
    if plan is not None:
        # All ranks need the same three counters, the worst residual and
        # the center owner's norm. One fixed-size gather delivers all five.
        device = _reference(state).device
        center_owner = _owner(state, target)
        norms = (
            mps_center_norms(state.local_tensors[target]).double()
            if state.rank == center_owner
            else torch.zeros(state.bsz, dtype=torch.float64, device=device)
        )
        if trial is not None:
            assert (
                checks is not None
                and trial.valid is not None
                and trial.scale is not None
            )
            checks.append(trial.valid)
            norms = trial.scale
            local_temporary += tensor_nbytes(trial.transfer)
        local_bytes += (4 + state.bsz) * 8
        local_temporary += retained
        if checks:
            # Residuals are nonnegative. Reserve -1 in the existing report
            # to request an all-rank retry without an extra collective.
            residual = torch.where(torch.stack(checks).all(), residual, -1.0)
        # Every rank sends at least one message. Its sign advertises the
        # trial so a mixed configuration fails before any rank can retry.
        messages = local_messages + 1
        scalar = torch.ones((), dtype=torch.int64, device=device)
        counters = torch.stack(
            (
                scalar * (-messages if checks is not None else messages),
                scalar * (-local_bytes if parallel else local_bytes),
                scalar * local_temporary,
            )
        )
        # Integer transport retains the exact counter and floating-point bits.
        packed = torch.cat(
            (counters, residual.reshape(1).view(torch.int64), norms.view(torch.int64))
        )
        if gather_metrics is not None:
            results = gather_metrics(packed)
        else:
            blocks = packed.new_empty((state.world_size, packed.numel()))
            _gather_metadata_rows(
                blocks,
                packed,
                contiguous=device.type == "cuda" and dist.get_backend() == "nccl",
            )
            results = blocks.cpu()
        values = results[:, 3:].view(torch.float64)
        counts = results[:, 0].tolist()
        if any((count < 0) != (checks is not None) for count in counts):
            raise RuntimeError("Inconsistent deferred MPS sweep across ranks")
        rejected = checks is not None and bool((values[:, 0] < 0).any())
        byte_counts = results[:, 1].tolist()
        center_norms = values[center_owner, 1:]
        if any((b < 0) != parallel for b in byte_counts):
            raise RuntimeError("Inconsistent MPS boundary trial across ranks")
        if parallel and not rejected:
            # Non-center norm fields are otherwise unused. A zero means
            # ordinary transport. Positive ratios commute through all sites.
            factor = math.prod(
                v
                for i, v in enumerate(values[:, 1].tolist())
                if i != center_owner and v != 0
            )
            if not math.isfinite(factor) or not 0.99 < factor < 1.01:
                rejected = True
            elif factor != 1.0:
                if state.rank == center_owner:
                    state.local_tensors[target] = state.local_tensors[target] * factor
                center_norms = center_norms * factor**2
        return MPSCanonicalizationMetrics(
            center=target,
            residual=-1.0 if rejected else float(values[:, 0].amax()),
            state_norms=tuple(center_norms.tolist()),
            messages_by_rank=tuple(abs(count) for count in counts),
            bytes_by_rank=tuple(abs(b) for b in byte_counts),
            temporary_bytes_by_rank=tuple(results[:, 2].tolist()),
        )
    # Account for the metrics all-gather, norm broadcast and residual all-reduce.
    local_messages += 3
    local_bytes += 3 * torch.empty((), dtype=torch.int64).element_size()
    local_bytes += state.bsz * torch.empty((), dtype=torch.float64).element_size()
    local_bytes += torch.empty((), dtype=torch.float64).element_size()
    device = _reference(state).device
    # The three counters are host-known integers, so they are scaled onto the
    # device rather than written into a device vector field by field. The
    # gathered table is then read back once instead of three times per rank, so
    # the reporting this function does costs one device-to-host copy rather
    # than one per field per rank.
    counters = torch.stack(
        [
            torch.ones((), dtype=torch.int64, device=device) * local_messages,
            torch.ones((), dtype=torch.int64, device=device) * local_bytes,
            torch.ones((), dtype=torch.int64, device=device) * local_temporary,
        ]
    )
    gathered = [torch.zeros_like(counters) for _ in range(state.world_size)]
    dist.all_gather(gathered, counters)
    table = torch.stack(gathered).tolist()
    center_owner = _owner(state, target)
    if state.rank == center_owner:
        norms = mps_center_norms(state.local_tensors[target])
    else:
        norms = torch.empty(state.bsz, dtype=torch.float64, device=device)
    norms = norms.to(dtype=torch.float64)
    dist.broadcast(norms, src=center_owner)
    dist.all_reduce(residual, op=dist.ReduceOp.MAX)
    return MPSCanonicalizationMetrics(
        center=target,
        residual=float(residual.cpu()),
        state_norms=tuple(float(value) for value in norms.cpu()),
        messages_by_rank=tuple(int(row[0]) for row in table),
        bytes_by_rank=tuple(int(row[1]) for row in table),
        temporary_bytes_by_rank=tuple(int(row[2]) for row in table),
    )


__all__ = [
    "MPSCanonicalizationMetrics",
    "canonicalize_rank_owned_mps",
]
