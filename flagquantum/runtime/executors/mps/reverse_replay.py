"""Tape replay and gradient reduction for distributed MPS reverse mode."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import torch
import torch.distributed as dist
from torch.profiler import record_function

from flagquantum.runtime.distributed.scope_state import _group_global_rank

from ....simulation.mps.compiled_layers import (
    apply_mps_one_site_bucket,
    contract_mps_two_site_bucket,
)
from ....simulation.mps.rank_local import (
    apply_rank_local_mps_instruction,
    replay_projected_pair,
)
from ....simulation.mps.reverse import mps_rotation_saved_vjp, mps_ry_vjp, mps_vjp
from .errors import MPSReverseContractError
from .factorization import mps_qr_forward
from .records import MPSReverseTapeRecord, TorchDistributedMPSGradientResult
from .reverse_transport import (
    adjacent_cut_batch,
    receive_static_reverse_tensor,
    send_static_reverse_tensor,
)
from .state import RankOwnedMPSState


def _saved_pair_adjoint(
    payload: Any, output_adjoints: Sequence[torch.Tensor], operation_id: str
) -> torch.Tensor:
    """Pull an adjoint through a saved split, including projected SVDs."""
    if payload.exact_view_split:
        # _split_pair_matrix_exact_autograd exposes a view on the larger
        # side and a constant identity on the other. The view VJP only
        # restores the matrix shape, including for noncontiguous cotangents.
        pair = payload.factorization_pair
        index = 1 if pair.shape[-2] <= pair.shape[-1] else 0
        return output_adjoints[index].reshape_as(pair).detach()
    saved_differentiable = tuple(
        (output, output_adjoint)
        for output, output_adjoint in zip(
            payload.factorization_outputs, output_adjoints, strict=True
        )
        if output.requires_grad
    )
    if not saved_differentiable:
        raise MPSReverseContractError(
            f"saved factorization has no differentiable output at {operation_id}"
        )
    return torch.autograd.grad(
        tuple(value[0] for value in saved_differentiable),
        (payload.factorization_pair,),
        grad_outputs=tuple(value[1] for value in saved_differentiable),
        allow_unused=False,
    )[0]


_FINITE_PACK_BYTES = 256 * 1024


def _segment_is_finite(derivatives: Sequence[torch.Tensor | None]) -> bool:
    """Read one status per local VJP segment, without casting derivatives."""
    groups: dict[tuple[torch.device, torch.dtype, torch.Size], list[torch.Tensor]] = {}
    for value in derivatives:
        if value is not None:
            groups.setdefault((value.device, value.dtype, value.shape), []).append(
                value
            )

    checks = []
    for tensors in groups.values():
        first = tensors[0]
        size = first.numel() * first.element_size()
        # Bound the additional packed input even for very long single-site
        # layers. Large derivatives are checked directly without copying.
        width = max(1, _FINITE_PACK_BYTES // max(size, 1))
        for start in range(0, len(tensors), width):
            items = tensors[start : start + width]
            block = items[0] if len(items) == 1 else torch.stack(items)
            checks.append(torch.isfinite(block).all())
            del block
    if not checks:
        return True
    if len(checks) == 1:
        return bool(checks[0])
    if any(check.device != checks[0].device for check in checks):
        return all(checks)
    return bool(torch.stack(checks).all())


def _single_vjp_is_finite(derivatives: Sequence[torch.Tensor | None]) -> bool:
    """Check a site's complex components and real angles with one host read."""
    values = [v for v in derivatives if v is not None]
    if not values:
        return True
    # A typical gate has two differently shaped sites and a scalar. Pack
    # their real components only when no promotion or device move is needed.
    # Larger inputs use the bounded per-shape checks instead.
    first = values[0]
    if len(values) == 1:
        return bool(torch.isfinite(first).all())
    dtype = first.real.dtype
    total = 0
    for value in values:
        total += value.numel() * value.element_size()
        if (
            total > _FINITE_PACK_BYTES
            or value.device != first.device
            or value.real.dtype != dtype
            or value.is_conj()
        ):
            return _segment_is_finite(values)
    parts = [
        (torch.view_as_real(v) if v.is_complex() else v).reshape(-1) for v in values
    ]
    return bool(torch.isfinite(torch.cat(parts)).all())


def _pack_scalar_gradients(
    gradients: Sequence[torch.Tensor | None],
    pieces: Sequence[tuple[int, int, int]],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Pack one independent scalar per parameter in collective order."""
    values = [gradients[index] for index, _, _ in pieces]
    missing = sum(value is None for value in values)
    if missing == len(values):
        return torch.zeros(len(values), dtype=dtype, device=device)
    if missing:
        zero = torch.zeros((), dtype=dtype, device=device)
        return torch.stack([zero if value is None else value for value in values])
    return torch.stack(cast(list[torch.Tensor], values))


def _write_scalar_gradients(
    parameters: Sequence[torch.Tensor],
    pieces: Sequence[tuple[int, int, int]],
    flat: torch.Tensor,
) -> None:
    """Preserve independent gradient storage and existing accumulation buffers."""
    targets = [parameters[index] for index, _, _ in pieces]
    values = flat.unbind()
    if all(parameter.grad is None for parameter in targets):
        # Out-of-place addition matches zero-initialized accumulation. Never
        # expose views into the collective buffer as optimizer gradients.
        for parameter, grad in zip(targets, torch._foreach_add(values, 0), strict=True):
            parameter.grad = grad
        return
    for parameter, value in zip(targets, values, strict=True):
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        parameter.grad.add_(value)


def _scatter_scalar_gradients(
    parameters: Sequence[torch.Tensor],
    local_gradients: Sequence[torch.Tensor | None],
    gradient_buckets: Sequence[Any],
    *,
    scatter_width: int,
    rank: int,
    device: torch.device,
    process_group: dist.ProcessGroup | None,
) -> None:
    """Sum a padded scalar row for each optimizer owner in one collective."""
    # The plan has exactly one scalar bucket per rank, possibly in
    # first-use order. Lay out rows in process-group rank order.
    rows = sorted(gradient_buckets, key=lambda bucket: bucket[1])
    bucket_dtype = rows[0][0]
    slots: list[torch.Tensor | None] = [None] * (scatter_width * len(rows))
    for _, owner, pieces in rows:
        for column, (index, _, _) in enumerate(pieces):
            slots[owner * scatter_width + column] = local_gradients[index]
    zero = torch.zeros((), dtype=bucket_dtype, device=device)
    packed = torch.stack([zero if value is None else value for value in slots])
    reduced = packed.new_empty(scatter_width)
    with record_function("flagquantum::mps::gradient_collective"):
        if (
            device.type == "cpu"
            and 2 <= len(rows) <= 8
            and packed.nbytes <= 512 * 1024
            and dist.get_backend(process_group) == "gloo"
        ):
            # Send one equal row directly to each owner. The scatter planner
            # guarantees at most one nonzero producer per scalar column.
            received = torch.empty_like(packed)
            dist.all_to_all_single(received, packed, group=process_group)
            torch.sum(received.view(len(rows), scatter_width), dim=0, out=reduced)
        else:
            scatter = getattr(dist, "reduce_scatter_single", dist.reduce_scatter_tensor)
            scatter(reduced, packed, op=dist.ReduceOp.SUM, group=process_group)
    for _, owner, pieces in rows:
        if rank == owner:
            _write_scalar_gradients(parameters, pieces, reduced[: len(pieces)])
        else:
            for index, _, _ in pieces:
                parameters[index].grad = None


def _projected_bases(
    records: Sequence[MPSReverseTapeRecord],
    payloads: Mapping[int, Any],
    local_tensors: Mapping[int, torch.Tensor],
) -> dict[int, torch.Tensor]:
    """Locate left factors in existing rank-local storage without saving a split."""
    next_inputs: dict[int, torch.Tensor | None] = {}
    bases: dict[int, torch.Tensor] = {}
    for record in reversed(records):
        index = record.forward_sequence
        payload = payloads.get(index)
        # Payloads keep sites in spatial order, even for reversed gates.
        sites = sorted(record.wires)
        if payload is None:
            # A remote owner consumed the site. Its input is unavailable here.
            for site in sites:
                next_inputs[site] = None
            continue
        if (
            record.kind == "two_site"
            and record.factorization_method == "svd"
            and payload.factorization_pair is None
        ):
            left = sites[0]
            basis = next_inputs.get(left, local_tensors.get(left))
            if basis is not None and tuple(basis.shape) == record.output_shapes[0]:
                bases[index] = basis
        for site, tensor in zip(sites, payload.inputs, strict=True):
            next_inputs[site] = tensor
    return bases


def build_mps_reverse_backward(
    *,
    state: RankOwnedMPSState,
    payloads: dict[int, Any],
    payload_factory: Callable[..., Any],
    parameters: Sequence[torch.Tensor],
    adjoints: dict[int, torch.Tensor],
    local_tensors: Mapping[int, torch.Tensor],
    reverse_segments: Sequence[Sequence[MPSReverseTapeRecord]],
    gradient_buckets: Sequence[Any],
    zero_gradients: frozenset[int] = frozenset(),
    local_buckets: frozenset[int] = frozenset(),
    scatter_width: int = 0,
    rank: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    compile_site_kernels: bool,
    reverse_delay_seconds: float,
    gradient_owner_ranks: Sequence[int] | None,
    cut_windows: (
        Mapping[int, tuple[int, tuple[MPSReverseTapeRecord, ...]]] | None
    ) = None,
) -> Callable[[TorchDistributedMPSGradientResult], None]:
    """Create the single-use reverse replay closure for a recorded MPS tape."""

    def backward(result: TorchDistributedMPSGradientResult) -> None:
        def finite(
            value: torch.Tensor | None,
            *,
            operation: str,
            like: torch.Tensor | None = None,
            checked: bool = False,
        ) -> torch.Tensor:
            if value is None:
                if like is None:
                    raise MPSReverseContractError(
                        f"missing MPS reverse VJP at {operation}"
                    )
                return torch.zeros_like(like)
            if not checked and not torch.isfinite(value).all():
                raise MPSReverseContractError(
                    f"non-finite MPS reverse VJP at {operation}"
                )
            return value.detach()

        bases: dict[int, torch.Tensor] | None = None
        local_gradients: list[torch.Tensor | None] = [None] * len(parameters)

        def accumulate(parameter_index: int, value: torch.Tensor) -> None:
            # Preserve VJP finite checks above this boundary. Existing
            # gradient buckets encode missing contributions as exact zeros.
            if parameter_index in zero_gradients:
                return
            previous = local_gradients[parameter_index]
            local_gradients[parameter_index] = (
                value if previous is None else previous + value
            )

        def replay_sites(
            saved: Sequence[Any],
            inputs: Sequence[torch.Tensor],
            active: Sequence[torch.Tensor],
            incoming: Sequence[torch.Tensor],
        ) -> tuple[torch.Tensor | None, ...]:
            instructions = tuple(payload.instruction for payload in saved)
            if not compile_site_kernels and all(
                gate is not None for gate in instructions
            ):
                direct = mps_ry_vjp(instructions, inputs, active, incoming)
                if direct is not None:
                    return direct
            outputs = apply_mps_one_site_bucket(
                instructions,
                inputs,
                bsz=batch_size,
                device=device,
                dtype=dtype,
                compile_ry=compile_site_kernels,
            )
            return mps_vjp(outputs, inputs, active, incoming)

        def replay_pairs(
            saved: Sequence[Any],
            inputs: Sequence[torch.Tensor],
            active: Sequence[torch.Tensor],
            incoming: Sequence[torch.Tensor],
        ) -> tuple[torch.Tensor | None, ...]:
            instructions = tuple(payload.instruction for payload in saved)
            if not compile_site_kernels:
                direct = mps_rotation_saved_vjp(
                    instructions,
                    inputs,
                    active,
                    tuple(payload.factorization_pair for payload in saved),
                    incoming,
                )
                if direct is not None:
                    return direct
            pairs = contract_mps_two_site_bucket(
                instructions,
                inputs[::2],
                inputs[1::2],
                bsz=batch_size,
                device=device,
                dtype=dtype,
                compiled=compile_site_kernels,
            )
            return mps_vjp((pairs,), inputs, active, (torch.stack(tuple(incoming)),))

        if reverse_delay_seconds > 0:
            time.sleep(float(reverse_delay_seconds) * rank)
        derivatives: tuple[torch.Tensor | None, ...] | None
        # Exchange both incoming adjoints before either boundary can
        # block on its return. Only the compute owner uses a remote buffer.
        # A rank with two cuts sends one site and receives one in each
        # phase. All other boundaries use the same code with one record.
        pending: tuple[MPSReverseTapeRecord, ...] = ()
        remote: torch.Tensor | None = None
        outgoing: torch.Tensor | None = None
        finish_at = -1

        def finish_exchange() -> None:
            nonlocal pending, remote, outgoing, finish_at
            batch = adjacent_cut_batch(len(pending), device, state.world_size)
            for cut in pending:
                tag = 3_000_000 + cut.reverse_sequence * 2 + 1
                if rank == cut.compute_owner:
                    assert cut.communication_peer is not None and outgoing is not None
                    send_static_reverse_tensor(
                        outgoing,
                        destination=cut.communication_peer,
                        sequence=tag,
                        batch=batch,
                        shape=cut.input_shapes[1],
                    )
                else:
                    adjoints[max(cut.wires)] = receive_static_reverse_tensor(
                        adjoints[max(cut.wires)],
                        source=cut.compute_owner,
                        sequence=tag,
                        batch=batch,
                        shape=cut.input_shapes[1],
                    )
            if batch is not None:
                batch.flush()
            pending = ()
            remote = outgoing = None
            finish_at = -1

        for segment in reverse_segments:
            record = segment[0]
            peer = record.communication_peer
            window = cut_windows.get(record.forward_sequence) if cut_windows else None
            if not pending and (
                window is not None
                or (peer is not None and rank in (peer, record.compute_owner))
            ):
                finish_at, pending = window or (record.forward_sequence, (record,))
                batch = adjacent_cut_batch(len(pending), device, state.world_size)
                for cut in pending:
                    tag = 3_000_000 + cut.reverse_sequence * 2
                    if rank == cut.compute_owner:
                        assert cut.communication_peer is not None
                        remote = receive_static_reverse_tensor(
                            next(iter(local_tensors.values())),
                            source=cut.communication_peer,
                            sequence=tag,
                            batch=batch,
                            shape=cut.output_shapes[1],
                        )
                    else:
                        send_static_reverse_tensor(
                            adjoints[max(cut.wires)],
                            destination=cut.compute_owner,
                            sequence=tag,
                            batch=batch,
                            shape=cut.output_shapes[1],
                        )
                if batch is not None:
                    batch.flush()
            if len(segment) > 1:
                owner = segment[0].compute_owner
                if rank == owner:
                    saved = tuple(
                        payloads[record.forward_sequence] for record in segment
                    )
                    segment_inputs = tuple(
                        tensor.detach().requires_grad_(True)
                        for payload in saved
                        for tensor in payload.inputs
                    )
                    wires = tuple(wire for record in segment for wire in record.wires)
                    incoming = tuple(adjoints[wire] for wire in wires)
                    active_indices = tuple(
                        dict.fromkeys(
                            index
                            for record in segment
                            for index in record.parameter_indices
                        )
                    )
                    active = tuple(parameters[index] for index in active_indices)
                    paired = segment[0].kind == "two_site"
                    with record_function(
                        "flagquantum::mps::fused_local_reverse_segment"
                    ):
                        try:
                            if paired:
                                derivatives = replay_pairs(
                                    saved,
                                    segment_inputs,
                                    active,
                                    tuple(
                                        _saved_pair_adjoint(
                                            payload,
                                            incoming[2 * i : 2 * i + 2],
                                            record.operation_id,
                                        )
                                        for i, (payload, record) in enumerate(
                                            zip(saved, segment, strict=True)
                                        )
                                    ),
                                )
                            else:
                                # Align bond axes by view before stacking. Undo
                                # the permutation only on site gradients.
                                flipped = tuple(
                                    i
                                    for i, site in enumerate(segment_inputs)
                                    if site.shape != segment_inputs[0].shape
                                )
                                if flipped:
                                    sites = list(segment_inputs)
                                    seeds = list(incoming)
                                    for i in flipped:
                                        sites[i] = sites[i].transpose(1, 3)
                                        seeds[i] = seeds[i].transpose(1, 3)
                                    restored = list(
                                        replay_sites(saved, sites, active, seeds)
                                    )
                                    for i in flipped:
                                        grad = restored[i]
                                        if grad is not None:
                                            restored[i] = grad.transpose(1, 3)
                                    derivatives = tuple(restored)
                                else:
                                    derivatives = replay_sites(
                                        saved, segment_inputs, active, incoming
                                    )
                        except (RuntimeError, ValueError) as error:
                            operation_ids = ",".join(
                                record.operation_id for record in segment
                            )
                            raise MPSReverseContractError(
                                f"fused local MPS VJP failed at segment [{operation_ids}]: {error}"
                            ) from error
                    for record, payload in zip(segment, saved, strict=True):
                        if paired:
                            payloads[record.forward_sequence] = payload_factory(
                                payload.kind, payload.inputs, payload.instruction
                            )
                    # On failure repeat the individual checks in tape order
                    # to preserve the original operation-specific error.
                    checked = _segment_is_finite(derivatives)
                    for index, wire in enumerate(wires):
                        adjoints[wire] = finite(
                            derivatives[index],
                            operation=segment[
                                index // 2 if paired else index
                            ].operation_id,
                            like=segment_inputs[index],
                            checked=checked,
                        )
                    del saved, incoming
                    for parameter_index, derivative in zip(
                        active_indices, derivatives[len(segment_inputs) :], strict=True
                    ):
                        if derivative is not None:
                            accumulate(
                                parameter_index,
                                finite(
                                    derivative,
                                    operation=segment[0].operation_id,
                                    checked=checked,
                                ),
                            )
                if segment[-1].forward_sequence == finish_at:
                    finish_exchange()
                for record in segment:
                    result._last_completed_record = record.reverse_sequence
                continue
            left_wire = min(record.wires)
            if rank == record.compute_owner:
                output_adjoints = [adjoints[left_wire]]
                if peer is not None:
                    assert remote is not None
                    output_adjoints.append(remote)
                elif len(record.wires) == 2:
                    output_adjoints.append(adjoints[left_wire + 1])
                payload = payloads[record.forward_sequence]
                inputs = tuple(
                    value.detach().requires_grad_(True) for value in payload.inputs
                )
                active = tuple(parameters[index] for index in record.parameter_indices)
                derivatives = None
                outputs: tuple[torch.Tensor, ...]
                if payload.kind == "one_site":
                    try:
                        derivatives = replay_sites(
                            (payload,), inputs, active, output_adjoints
                        )
                    except (RuntimeError, ValueError) as error:
                        raise MPSReverseContractError(
                            f"local MPS VJP failed at {record.operation_id}: {error}"
                        ) from error
                elif (
                    payload.kind == "two_site"
                    and payload.factorization_pair is not None
                    and payload.factorization_outputs is not None
                ):
                    pair_adjoint = _saved_pair_adjoint(
                        payload, output_adjoints, record.operation_id
                    )
                    try:
                        derivatives = replay_pairs(
                            (payload,), inputs, active, (pair_adjoint,)
                        )
                    except (RuntimeError, ValueError) as error:
                        raise MPSReverseContractError(
                            f"local MPS VJP failed at {record.operation_id}: {error}"
                        ) from error
                elif payload.kind == "two_site":
                    if bases is None:
                        bases = (
                            _projected_bases(
                                result.tape.records, payloads, local_tensors
                            )
                            if not compile_site_kernels
                            and state.config.truncated_gradient
                            == "projected_stop_subspace"
                            else {}
                        )
                    basis = bases.pop(record.forward_sequence, None)
                    if basis is not None:
                        outputs = replay_projected_pair(
                            payload.instruction, inputs, basis, state.config
                        )
                    else:
                        outputs, _ = apply_rank_local_mps_instruction(
                            payload.instruction,
                            inputs,
                            state.config,
                            bsz=batch_size,
                            device=device,
                            dtype=dtype,
                        )
                else:
                    outputs = mps_qr_forward(inputs[0], inputs[1])
                if derivatives is None:
                    try:
                        derivatives = mps_vjp(
                            outputs,
                            inputs,
                            active,
                            output_adjoints,
                        )
                    except (RuntimeError, ValueError) as error:
                        raise MPSReverseContractError(
                            f"local MPS VJP failed at {record.operation_id}: {error}"
                        ) from error
                if payload.factorization_pair is not None:
                    # The result is single-use. Drop the saved split graph as
                    # soon as its pair adjoint has been consumed so the next
                    # training step cannot overlap two generations of SVD
                    # checkpoints.
                    payloads[record.forward_sequence] = payload_factory(
                        payload.kind, payload.inputs, payload.instruction
                    )
                # CUDA synchronizes on every host status read. Check once
                # before any adjoint is sent, with the usual per-value
                # diagnostics on failure. CPU needs no synchronization.
                checked = device.type == "cuda" and _single_vjp_is_finite(derivatives)
                input_derivatives = derivatives[: len(inputs)]
                adjoints[left_wire] = finite(
                    input_derivatives[0],
                    operation=record.operation_id,
                    like=inputs[0],
                    checked=checked,
                )
                if len(inputs) == 2:
                    right_adjoint = finite(
                        input_derivatives[1],
                        operation=record.operation_id,
                        like=inputs[1],
                        checked=checked,
                    )
                    if peer is None:
                        adjoints[left_wire + 1] = right_adjoint
                    else:
                        outgoing = right_adjoint
                for parameter_index, derivative in zip(
                    record.parameter_indices, derivatives[len(inputs) :], strict=True
                ):
                    if derivative is not None:
                        accumulate(
                            parameter_index,
                            finite(
                                derivative,
                                operation=record.operation_id,
                                checked=checked,
                            ),
                        )
            if record.forward_sequence == finish_at:
                finish_exchange()
            result._last_completed_record = record.reverse_sequence
        if scatter_width:
            _scatter_scalar_gradients(
                parameters,
                local_gradients,
                gradient_buckets,
                scatter_width=scatter_width,
                rank=rank,
                device=device,
                process_group=state.process_group,
            )
            return
        for position, (bucket_dtype, owner, pieces) in enumerate(gradient_buckets):
            scalar = all(parameters[index].ndim == 0 for index, _, _ in pieces)
            if scalar:
                flat = _pack_scalar_gradients(
                    local_gradients, pieces, bucket_dtype, device
                )
            else:
                flat = torch.cat(
                    [
                        (
                            torch.zeros(end - start, dtype=bucket_dtype, device=device)
                            if local_gradients[index] is None
                            else local_gradients[index].reshape(-1)[start:end]
                        )
                        for index, start, end in pieces
                    ]
                )
            # Keep normal owner writeback for optimizer state and accumulation.
            if position not in local_buckets:
                with record_function("flagquantum::mps::gradient_collective"):
                    if owner is None:
                        dist.all_reduce(
                            flat, op=dist.ReduceOp.SUM, group=state.process_group
                        )
                    else:
                        dist.reduce(
                            flat,
                            dst=_group_global_rank(state.process_group, owner),
                            op=dist.ReduceOp.SUM,
                            group=state.process_group,
                        )
            if owner is None or rank == owner:
                if scalar:
                    _write_scalar_gradients(parameters, pieces, flat)
                    continue
                offset = 0
                for index, start, end in pieces:
                    count = end - start
                    parameter = parameters[index]
                    if parameter.grad is None:
                        parameter.grad = torch.zeros_like(parameter)
                    parameter.grad.reshape(-1)[start:end].add_(
                        flat[offset : offset + count]
                    )
                    offset += count
            elif gradient_owner_ranks is not None:
                for index, _, _ in pieces:
                    parameters[index].grad = None

    return backward


__all__ = ("build_mps_reverse_backward",)
