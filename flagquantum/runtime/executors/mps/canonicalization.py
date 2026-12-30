"""Cross-rank canonicalization for rank-owned PyTorch MPS states."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from ....simulation.mps.canonical_chain import (
    ALIGNMENT_LIMIT,
    MIN_ALIGNMENT_SITES,
    alignment_width,
    chain_enabled,
    try_alignment_segment,
    try_canonical_chain,
)
from ....simulation.mps.canonicalization import (
    absorb_left_canonical_transfer,
    absorb_right_canonical_transfer,
    factor_left_canonical_site,
    factor_right_canonical_site,
    local_mixed_canonical_residual,
    mps_center_norms,
    square_site_gauge,
)
from ....simulation.mps.rank_local import tensor_nbytes
from ...distributed.scope_state import _group_global_rank
from .metadata_transport import _gather_equal_rows
from .p2p_transport import (
    TORCH_DISTRIBUTED_P2P,
    MPSTensorTransport,
    TorchDistributedMPSTensorTransport,
)

if TYPE_CHECKING:
    from .distribution import _ForwardReport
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


def _left_step(
    state: RankOwnedMPSState,
    wire: int,
    *,
    transport: MPSTensorTransport,
    ready: tuple[torch.Tensor, torch.Tensor] | None = None,
    normalize_phase: bool = True,
) -> tuple[int, int, int]:
    left_owner, right_owner = _owner(state, wire), _owner(state, wire + 1)
    messages = communicated = temporary = 0
    if state.rank == left_owner:
        tensor = state.local_tensors[wire]
        canonical, transfer = (
            factor_left_canonical_site(tensor, normalize_phase=normalize_phase)
            if ready is None
            else ready
        )
        state.local_tensors[wire] = canonical
        temporary = tensor_nbytes(canonical) + tensor_nbytes(transfer)
        if left_owner == right_owner:
            right = state.local_tensors[wire + 1]
            updated = absorb_left_canonical_transfer(transfer, right)
            state.local_tensors[wire + 1] = updated
            temporary += tensor_nbytes(updated)
        else:
            transport.send(transfer.unsqueeze(-1), dst=right_owner)
            messages = 1
            communicated = tensor_nbytes(transfer)
    elif state.rank == right_owner:
        right = state.local_tensors[wire + 1]
        transfer = transport.receive(src=left_owner, reference=right).squeeze(-1)
        updated = absorb_left_canonical_transfer(transfer, right)
        state.local_tensors[wire + 1] = updated
        messages = 1
        communicated = tensor_nbytes(transfer)
        temporary = tensor_nbytes(transfer) + tensor_nbytes(updated)
    return messages, communicated, temporary


def _right_step(
    state: RankOwnedMPSState,
    wire: int,
    *,
    transport: MPSTensorTransport,
    ready: tuple[torch.Tensor, torch.Tensor] | None = None,
    normalize_phase: bool = True,
) -> tuple[int, int, int]:
    left_owner, right_owner = _owner(state, wire - 1), _owner(state, wire)
    messages = communicated = temporary = 0
    if state.rank == right_owner:
        tensor = state.local_tensors[wire]
        transfer, canonical = (
            factor_right_canonical_site(tensor, normalize_phase=normalize_phase)
            if ready is None
            else (ready[1], ready[0])
        )
        state.local_tensors[wire] = canonical
        temporary = tensor_nbytes(canonical) + tensor_nbytes(transfer)
        if left_owner == right_owner:
            left = state.local_tensors[wire - 1]
            updated = absorb_right_canonical_transfer(left, transfer)
            state.local_tensors[wire - 1] = updated
            temporary += tensor_nbytes(updated)
        else:
            transport.send(transfer.unsqueeze(-1), dst=left_owner)
            messages = 1
            communicated = tensor_nbytes(transfer)
    elif state.rank == left_owner:
        left = state.local_tensors[wire - 1]
        transfer = transport.receive(src=right_owner, reference=left).squeeze(-1)
        updated = absorb_right_canonical_transfer(left, transfer)
        state.local_tensors[wire - 1] = updated
        messages = 1
        communicated = tensor_nbytes(transfer)
        temporary = tensor_nbytes(transfer) + tensor_nbytes(updated)
    return messages, communicated, temporary


def _validate_canonical_inference(
    instructions: Sequence[Any],
    max_bond: int | None,
    rotation_bonds: list[tuple[int, int]] | None,
    truncation_gradient_policy: str,
    compile_site_kernels: bool,
    p2p_transport: MPSTensorTransport,
) -> None:
    if (
        torch.is_grad_enabled()
        or truncation_gradient_policy != "unsupported"
        or type(max_bond) is not int
        or max_bond <= 0
        or rotation_bonds is None
        or compile_site_kernels
        or any(
            isinstance(angle, complex)
            or (isinstance(angle, torch.Tensor) and angle.is_complex())
            for gate in instructions
            for angle in gate.params.values()
        )
        or type(p2p_transport) is not TorchDistributedMPSTensorTransport
    ):
        raise ValueError(
            "canonical_truncation requires no-grad inference with built-in "
            "rotations with real angles, a positive cap, zero cutoff, finite rebalance threshold, "
            "eager execution and the standard transport"
        )


class _TruncationSweep:
    """Track the interval outside which the MPS is already isometric.

    All ranks simulate the same thin splits. A one-site unitary preserves
    either isometry. A projected pair can carry its weights in either direction.
    Only a split that can discard weight needs both environments aligned.
    """

    def __init__(self, sites: int, cap: int, transport: MPSTensorTransport):
        self.bonds = [1] * (sites + 1)
        self.cap = cap
        self.transport = transport
        self.first = self.last = 0
        self.identity = False
        self.square_gauges = False
        self.projecting = False
        self.bidirectional = False
        self.segment: int | None = None
        self.crossed = False
        self.previous: int | None = None
        self.weights_left = False
        self.intervals: dict[int, tuple[int, int]] = {}
        self.current: int | None = None
        self.messages = self.bytes = self.steps = 0

    def select_block(
        self, order: Sequence[tuple[int, int]], index: int, state: RankOwnedMPSState
    ) -> None:
        """Track separate centers until the first gate outside the prefix."""
        if index >= len(order):
            if index == len(order):
                # The first global projection must see every component's
                # accumulated norm, even those away from the joining gate.
                self.first, self.last = 0, state.n_qubits - 1
            return
        start, _ = order[index]
        if start == self.current:
            return
        if self.current is not None:
            self.intervals[self.current] = (self.first, self.last)
        self.first, self.last = self.intervals.get(start, (start, start))
        self.current = start

    def product_prefix(self, cuts: list[tuple[int, int]]) -> dict[int, int]:
        """Avoid exchanging sites while exact Pauli products match thin QR shapes.

        Stop at the first possible truncation. Every later projection then
        sees aligned environments and keeps the usual left-isometric split.
        """
        dims = self.bonds.copy()
        splits = {}
        for index, left in cuts:
            width = 2 * min(dims[left], dims[left + 2])
            if width > self.cap:
                break
            if width == 2 * dims[left + 1]:
                splits[index] = width
            dims[left + 1] = width
        return splits

    def prepare(
        self,
        state: RankOwnedMPSState,
        left: int,
        product: bool = False,
        *,
        local_exact: bool = False,
    ) -> None:
        right = left + 1
        width = 2 * min(self.bonds[left], self.bonds[right + 1])
        self.projecting = width > self.cap
        # In a complete descending sweep the next pair shares the left
        # site. Leave the center there to avoid a QR and a possible send.
        self.weights_left = (
            self.bidirectional and self.projecting and self.previous == right
        )
        self.previous = left
        self.bonds[right] = min(self.cap, width)
        # At small caps the identity allocations offset the saved QR calls.
        self.identity = (
            local_exact and self.cap >= 64 and not product and width <= self.cap
        )
        if self.identity and self.bonds[left] > self.bonds[right + 1]:
            # A right identity keeps the weights on the left site. A unitary
            # acting entirely in the right-isometric suffix preserves its
            # row isometry, so the unresolved interval need not move.
            if left >= self.last:
                return
            if self.square_gauges:
                # The unresolved suffix still needs alignment. Carry the
                # weights left without rotating its computational basis.
                self.first = min(self.first, left)
                return
            self.identity = False
        if self.projecting:
            owned = state.ownership[state.rank]
            start, end = owned[0], owned[-1]
            self.steps += max(0, left - self.first) + max(0, self.last - right)
            for step, wires in (
                (_left_step, range(max(self.first, start - 1), min(left, end + 1))),
                (
                    _right_step,
                    range(min(self.last, end + 1), max(right, start - 1), -1),
                ),
            ):
                if not wires:
                    continue
                # Product expansions often have deficient rank at the first
                # long alignment. Start batching on the following pass.
                segment = self.segment or 0
                if self.segment is None and len(wires) >= MIN_ALIGNMENT_SITES:
                    self.segment = (
                        alignment_width(_reference(state), self.cap)
                        if self.bidirectional
                        else 0
                    )
                if (
                    self.bidirectional
                    and len(state.ownership) == 2
                    and self.cap in ALIGNMENT_LIMIT
                ):
                    cut = state.ownership[1][0]
                    lo, hi = (
                        (self.first, left)
                        if step is _left_step
                        else (right + 1, self.last + 1)
                    )
                    if lo <= cut - 6 and hi >= cut + 6:
                        if (
                            self.crossed
                            and _pipeline_enabled(state)
                            and all(
                                b == self.cap for b in self.bonds[cut - 6 : cut + 7]
                            )
                        ):
                            wires = self._pipeline(
                                state, wires, cut, step is _right_step
                            )
                        self.crossed = True
                for wire, ready, _ in _local_steps(
                    state,
                    wires,
                    right=step is _right_step,
                    grouped=bool(segment) and len(wires) >= MIN_ALIGNMENT_SITES,
                    segment=segment,
                ):
                    # Both environments need isometries only. A diagonal
                    # unitary cancels against the transfer on the next site.
                    count, size, _ = step(
                        state,
                        wire,
                        transport=self.transport,
                        normalize_phase=False,
                        ready=(
                            square_site_gauge(
                                state.local_tensors[wire], left=step is _left_step
                            )
                            if self.square_gauges and wire in state.local_tensors
                            else ready
                        ),
                    )
                    self.messages += count
                    self.bytes += size
            self.first = self.last = left if self.weights_left else right
        else:
            # Neither side of a product expansion is guaranteed isometric.
            if product:
                self.first = min(self.first, left)
            elif self.first >= left:
                self.first = right
            self.last = max(self.last, right)

    def _pipeline(
        self, state: RankOwnedMPSState, wires: range, cut: int, right: bool
    ) -> range:
        local = state.local_tensors
        peer = 1 - state.rank
        sending = state.rank == int(right)
        step = _right_step if right else _left_step
        width = self.cap
        count = 0
        candidates = wires[::-1] if sending else wires[1:]
        for wire in candidates[: ALIGNMENT_LIMIT[width]]:
            if local[wire].shape != (1, width, 2, width):
                break
            count += 1
        assert count >= 6
        if sending:
            for wire, ready, _ in _local_steps(
                state, wires[:-count], right=right, grouped=True, segment=width
            ):
                step(
                    state,
                    wire,
                    transport=self.transport,
                    ready=ready,
                    normalize_phase=False,
                )
            run = wires[-count:]

            def send(value: torch.Tensor) -> None:
                self.transport.send(value.unsqueeze(-1), dst=peer)

            result = try_alignment_segment(
                [local[w] for w in run], right=right, preview=send
            )
            self.messages += 1
            self.bytes += width * width * local[run[0]].element_size()
            if result is None:
                return run
            local.update(zip(run, result.sites, strict=True))
            send(result.transfer)
            self.messages += 1
            self.bytes += tensor_nbytes(result.transfer)
            return wires[:0]
        run = wires[1 : count + 1]
        sites = [local[w] for w in run]

        def receive() -> torch.Tensor:
            return self.transport.receive(src=peer, reference=sites[0]).squeeze(-1)

        def absorb(value: torch.Tensor) -> torch.Tensor:
            site = local[run[0]]
            return (
                absorb_right_canonical_transfer(site, value)
                if right
                else absorb_left_canonical_transfer(value, site)
            )

        tentative = receive()
        sites[0] = absorb(tentative)
        result = try_alignment_segment(sites, right=right)
        actual = receive()
        self.messages += 2
        self.bytes += 2 * tensor_nbytes(actual)
        if result is None or not torch.equal(tentative, actual):
            local[run[0]] = absorb(actual)
            return wires[1:]
        local.update(zip(run, result.sites, strict=True))
        step(
            state,
            run[-1],
            transport=self.transport,
            ready=(result.sites[-1], result.transfer),
            normalize_phase=False,
        )
        return wires[count + 1 :]


def _pipeline_enabled(state: RankOwnedMPSState) -> bool:
    return _reference(state).dtype == torch.complex64


def _local_steps(
    state: RankOwnedMPSState,
    qubits: range,
    *,
    right: bool,
    grouped: bool,
    segment: int = 0,
) -> Iterator[tuple[int, tuple[torch.Tensor, torch.Tensor] | None, int]]:
    """Yield sweep steps, replacing supported local runs with one chain."""

    if not grouped:
        for wire in qubits:
            yield wire, None, 0
        return
    local = state.local_tensors
    offset = 0
    selected = tuple(qubits)
    width = segment or 64
    limit = ALIGNMENT_LIMIT[width] if segment else 8
    factor = try_alignment_segment if segment else try_canonical_chain
    while offset < len(selected):
        first = selected[offset]
        if first not in local:
            yield first, None, 0
            offset += 1
            continue
        run = []
        for wire in selected[offset : offset + limit]:
            tensor = local.get(wire)
            if tensor is None or tensor.shape != (1, width, 2, width):
                break
            run.append(wire)
        result = (
            factor([local[wire] for wire in run], right=right)
            if len(run) >= 2
            else None
        )
        if result is None:
            for wire in run or [first]:
                yield wire, None, 0
            offset += max(1, len(run))
            continue
        for wire, site in zip(run[:-1], result.sites[:-1], strict=True):
            local[wire] = site
        extra = result.working_bytes
        yield run[-1], (result.sites[-1], result.transfer), extra
        offset += len(run)


def _independent_prefix(
    state: RankOwnedMPSState, first: int, stop: int
) -> tuple[int, torch.Tensor, int] | None:
    """Factor repeated, disjoint components before receiving a scalar transfer.

    Both external bonds of each component have dimension one. Its outgoing
    factor is therefore a scalar per sample, which commutes with every other
    component. The exclusive stop bounds the local chunk. At the global
    endpoint keep the updated center outside the final QR.
    """
    local = state.local_tensors
    if not state.bsz or stop - first < 4 or local[first].shape[1] != 1:
        return None
    width = 1
    while local[first + width - 1].shape[-1] != 1:
        width += 1
        if width > 8 or width * 4 > stop - first:
            return None
    pattern = tuple(local[first + i].shape for i in range(width))
    size = sum(tensor_nbytes(local[first + i]) for i in range(width))
    capacity = min(256, (8 * 1024 * 1024) // max(1, size), (stop - first) // width)
    if capacity < 4:
        return None
    count = 1
    while count < capacity:
        start = first + count * width
        if any(local[start + j].shape != shape for j, shape in enumerate(pattern)):
            break
        count += 1
    if count < 4:
        return None
    end = first + width * count
    transfer = None
    peak = 0
    for j in range(width):
        wires = range(first + j, end, width)
        packed = torch.cat([local[w] for w in wires])
        if transfer is not None:
            updated = absorb_left_canonical_transfer(transfer, packed)
            peak = max(
                peak,
                tensor_nbytes(packed)
                + tensor_nbytes(transfer)
                + tensor_nbytes(updated),
            )
            packed = updated
            del updated, transfer
        packed_bytes = tensor_nbytes(packed)
        if end == state.n_qubits and j == width - 1:
            # The final component can share all preceding factorizations.
            # Keep its center unnormalized for the combined scalar transfer.
            end -= 1
            count -= 1
            local[end] = packed[-state.bsz :]
            packed = packed[: -state.bsz]
            wires = wires[:-1]
        canonical, transfer = factor_left_canonical_site(packed)
        peak = max(
            peak,
            packed_bytes + tensor_nbytes(canonical) + tensor_nbytes(transfer),
        )
        local.update(zip(wires, torch.split(canonical, state.bsz), strict=True))
        del packed, canonical
    assert transfer is not None
    scale = transfer.reshape(count, state.bsz, 1, 1).prod(dim=0)
    return end, scale, peak


def _finish_scalar_rows(
    state: RankOwnedMPSState, rows: torch.Tensor, target: int
) -> torch.Tensor:
    """Apply disconnected shard factors and measure the actual scaled center."""
    ref = _reference(state)
    words = state.bsz * ref.element_size() // 8
    factors = rows[:-1, :words].reshape(-1).view(ref.dtype).reshape(-1, state.bsz)
    scale = factors.prod(dim=0).reshape(state.bsz, 1, 1, 1)
    if state.rank == state.world_size - 1:
        # Keep the local autograd graph. Remote factors are detached just
        # as they are for an ordinary point-to-point boundary transfer.
        center = scale * state.local_tensors[target]
        state.local_tensors[target] = center
    else:
        # An odd metadata width may leave a complex128 row misaligned.
        center = scale * rows[-1].clone().view(ref.dtype).reshape(state.bsz, -1, 2, 1)
    return mps_center_norms(center.detach()).double()


def canonicalize_rank_owned_mps(
    state: Any,
    *,
    center: int | None = None,
    independent_components: bool = False,
    scale_row_elements: int = 0,
    report: _ForwardReport | None = None,
    truncation_sweep: _TruncationSweep | None = None,
    transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P,
) -> MPSCanonicalizationMetrics:
    """Move a sharded MPS center using local QR and boundary transfer matrices."""

    target = state.n_qubits - 1 if center is None else int(center)
    if not 0 <= target < state.n_qubits:
        raise ValueError(f"canonical center must be in [0, {state.n_qubits - 1}]")
    local_messages = local_bytes = local_temporary = 0
    grouped = chain_enabled(_reference(state))
    # A sweep touches only local bonds and the two adjacent transfers.
    # Only a scalar incoming transfer may be deferred past independent sites.
    owned = state.ownership[state.rank]
    first, last = owned[0], owned[-1]
    outgoing = None
    start = first if scale_row_elements else max(0, first - 1)
    stop = last if scale_row_elements else min(last + 1, state.n_qubits - 1)
    right_start = min(last + 1, state.n_qubits - 1)
    if truncation_sweep is not None:
        # Only the unresolved interval and the path to the requested center
        # need transfers. Include the neighboring site for each receive.
        start = max(start, truncation_sweep.first)
        stop = min(stop, target)
        right_start = min(right_start, truncation_sweep.last)
    limit = last + 1 if state.world_size > 1 else stop
    prefix = (
        _independent_prefix(state, first, limit) if independent_components else None
    )
    if prefix is not None:
        start, scale, local_temporary = prefix
        while limit - start >= 4:
            more = _independent_prefix(state, start, limit)
            if more is None:
                break
            start, factor, peak = more
            local_temporary = max(local_temporary, peak + tensor_nbytes(scale))
            scale = scale * factor
            del more, factor
        if first and not scale_row_elements:
            incoming = transport.receive(
                src=_owner(state, first - 1), reference=state.local_tensors[first]
            ).squeeze(-1)
            local_messages += 1
            local_bytes += tensor_nbytes(incoming)
            scale = incoming * scale
            del incoming
        if start > last and scale_row_elements:
            outgoing = scale
        elif start > last:
            # A complete shard of independent components has scalar output.
            # No local QR needs to wait for the previous owner's scale.
            transport.send(scale.unsqueeze(-1), dst=_owner(state, start))
            local_messages += 1
            local_bytes += tensor_nbytes(scale)
        else:
            # The center may still have a nontrivial left bond. Apply the
            # independent scale to every entry in its sample.
            updated = scale.unsqueeze(-1) * state.local_tensors[start]
            state.local_tensors[start] = updated
            local_temporary = max(
                local_temporary, tensor_nbytes(scale) + tensor_nbytes(updated)
            )
            del updated
        del scale, prefix
    for wire, ready, extra in _local_steps(
        state,
        range(start, stop),
        right=False,
        grouped=grouped,
    ):
        messages, byte_count, temporary = _left_step(
            state,
            wire,
            transport=transport,
            ready=ready,
        )
        local_messages += messages
        local_bytes += byte_count
        local_temporary = max(local_temporary, temporary + extra)
    for wire, ready, extra in _local_steps(
        state,
        range(right_start, max(target, first - 1), -1),
        right=True,
        grouped=grouped,
    ):
        messages, byte_count, temporary = _right_step(
            state,
            wire,
            transport=transport,
            ready=ready,
        )
        local_messages += messages
        local_bytes += byte_count
        local_temporary = max(local_temporary, temporary + extra)

    if scale_row_elements and last != target and outgoing is None:
        # A short or irregular shard may not have a complete packed prefix.
        canonical, outgoing = factor_left_canonical_site(state.local_tensors[last])
        state.local_tensors[last] = canonical
        local_temporary = max(
            local_temporary, tensor_nbytes(canonical) + tensor_nbytes(outgoing)
        )

    return _collect_metrics(
        state,
        target,
        report,
        scale_row_elements,
        outgoing,
        local_messages,
        local_bytes,
        local_temporary,
    )


def _collect_metrics(
    state: RankOwnedMPSState,
    target: int,
    report: _ForwardReport | None,
    scale_row_elements: int,
    outgoing: torch.Tensor | None,
    local_messages: int,
    local_bytes: int,
    local_temporary: int,
) -> MPSCanonicalizationMetrics:
    # All-gather one fixed-width metrics row per rank. A large vector of
    # norms uses its own broadcast to avoid replicating it on every row.
    pack_norms = state.bsz * state.world_size <= 4096
    local_messages += 1 if pack_norms else 2
    payload_words = state.bsz if pack_norms else 0
    device = _reference(state).device
    center_owner = _owner(state, target)
    if scale_row_elements:
        source = state.local_tensors[target] if outgoing is None else outgoing
        payload_words = scale_row_elements * source.element_size() // 8
        raw = (
            torch.view_as_real(source.detach().resolve_conj())
            .reshape(-1)
            .view(torch.int64)
        )
        # All other owners contribute one complex scalar per sample. The
        # final owner fills its row with the unscaled center instead, letting
        # every rank recover identical norms including rounding in the MPS dtype.
        if outgoing is None:
            payload = raw
        else:
            payload = raw.new_zeros(payload_words)
            payload[: raw.numel()].copy_(raw)
        local_temporary = max(
            local_temporary,
            2 * tensor_nbytes(payload)
            + state.world_size * state.bsz * source.element_size(),
        )
    elif state.rank == center_owner:
        payload = (
            mps_center_norms(state.local_tensors[target])
            .detach()
            .double()
            .view(torch.int64)
        )
    else:
        payload = torch.zeros(state.bsz, dtype=torch.int64, device=device)
    local_bytes += (4 + (payload_words if pack_norms else state.bsz)) * 8
    residual = local_mixed_canonical_residual(state.local_tensors, target).detach()
    counts = (local_messages, local_bytes, local_temporary)
    if device.type == "cpu":
        counters = torch.tensor(counts, dtype=torch.int64, device=device)
    else:
        # Keep host counters out of synchronous accelerator transfers.
        one = torch.ones((), dtype=torch.int64, device=device)
        counters = torch.stack([one * value for value in counts])
    # Bit views preserve both int64 counters and float64 diagnostics exactly.
    fields = [counters, residual.reshape(1).view(torch.int64)]
    if pack_norms:
        fields.append(payload)
    if report is not None:
        # Layout and split bytes retain their own accounting scope. Only the
        # canonicalization fields above contribute to the canonical counters.
        metadata = torch.tensor(report.pack(state), dtype=torch.int64, device="cpu")
        fields.append(metadata.to(device, non_blocking=True))
    row = torch.cat(fields)
    gathered = row.new_empty((state.world_size, row.numel()))
    if state.world_size > 1 and dist.get_backend(state.process_group) in (
        "gloo",
        "nccl",
    ):
        _gather_equal_rows(
            gathered.view(-1), row, state.process_group, state.world_size
        )
    else:
        dist.all_gather(list(gathered.unbind()), row, group=state.process_group)
    stop = 4 + payload_words
    if scale_row_elements:
        norms = _finish_scalar_rows(state, gathered[:, 4:stop], target)
        if device.type != "cpu":
            # Reuse the gathered buffer for a single host read.
            gathered[center_owner, 4 : 4 + state.bsz].copy_(norms.view(torch.int64))
    elif not pack_norms:
        norms = payload.view(torch.float64)
        dist.broadcast(
            norms,
            src=_group_global_rank(state.process_group, center_owner),
            group=state.process_group,
        )
    host = gathered.cpu()
    table = host[:, :3].tolist()
    if report is not None:
        report.unpack(state, host[:, stop:].tolist())
    values = host[:, 3:stop].view(torch.float64)
    if pack_norms and (not scale_row_elements or device.type != "cpu"):
        norms = values[center_owner, 1 : 1 + state.bsz]
    return MPSCanonicalizationMetrics(
        center=target,
        residual=float(values[:, 0].max()),
        state_norms=tuple(norms.tolist()),
        messages_by_rank=tuple(int(row[0]) for row in table),
        bytes_by_rank=tuple(int(row[1]) for row in table),
        temporary_bytes_by_rank=tuple(int(row[2]) for row in table),
    )


__all__ = [
    "MPSCanonicalizationMetrics",
    "canonicalize_rank_owned_mps",
]
