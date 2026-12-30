"""Observable contracts and parsers for distributed MPS reverse execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.profiler import record_function

from flagquantum.compute.local.pytorch import cuda_current_device
from flagquantum.runtime.distributed.scope_state import _group_global_rank

from ....simulation.matrices import gate_entry
from ....simulation.mps.observables import (
    ZFieldTransfer,
    join_heisenberg_environments,
    mps_heisenberg_local_scan,
    mps_local_observable_adjoint,
    mps_z_field_local_scan,
    mps_z_field_pullback,
    transfer_identity_environment,
    transfer_mps_operator_environment,
    transfer_mps_operator_right_environment,
)
from ....simulation.mps.reverse import mps_vjp
from ....simulation.mps.training_policy import cuda_stream_is_capturing
from .identity_replay import BLOCK, transfer_identity_run
from .reverse_transport import (
    receive_static_reverse_tensor,
    send_static_reverse_tensor,
)
from .state import RankOwnedMPSState


@dataclass(frozen=True)
class SiteShardedZZScanResult:
    """Reusable value/objective result from one site-sharded Z/ZZ scan."""

    values: torch.Tensor
    loss: torch.Tensor | None
    adjoints: Mapping[int, torch.Tensor]
    forward_scans: int
    reverse_scans: int
    forward_messages: int
    reverse_messages: int


def _center_rank(state: RankOwnedMPSState) -> int:
    """Left owner of the cut nearest the middle of the chain."""
    return min(
        range(state.world_size - 1),
        key=lambda rank: abs(2 * state.ownership[rank + 1][0] - state.n_qubits),
        default=0,
    )


def _standard_identity(matrix: object) -> bool:
    return (
        type(matrix) is torch.Tensor
        and matrix.device.type == "cpu"
        and matrix.dtype == torch.complex128
        and not matrix.requires_grad
        and torch.equal(matrix, torch.eye(2, dtype=matrix.dtype, device="cpu"))
    )


def _scan_neighbors(rank: int, center: int, active: bytearray) -> tuple[int, int]:
    """Keep the meeting cut and bypass scalar identity relays on each side."""
    active[center] = active[center + 1] = 1
    if not active[rank]:
        return -1, -1
    left = active.rfind(b"\x01", 0, rank)
    right = active.find(b"\x01", rank + 1)
    return (right, left) if rank > center else (left, right)


def _scan_pauli_sites(
    tensors: Mapping[int, torch.Tensor],
    operators: Mapping[int, torch.Tensor],
    requested: set[int],
    environment: torch.Tensor,
    *,
    from_right: bool,
    identity: torch.Tensor | None,
    sites: tuple[int, ...],
    stop_at: int | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Store only the incoming environments needed for local adjoints."""
    saved = {}
    if from_right:
        sites = sites[::-1]
    direction = "right" if from_right else "left"
    with record_function(f"flagquantum::mps::{direction}_environment_scan"):
        group_runs = identity is not None and (
            (environment.device.type == "cpu" and len(sites) >= BLOCK)
            or (
                environment.is_cuda
                and len(sites) >= BLOCK * 4
                and environment.device.index == cuda_current_device()
                and not cuda_stream_is_capturing(environment.device)
                and not torch.is_inference_mode_enabled()
            )
        )
        pending: list[torch.Tensor] = []
        for wire in sites:
            if group_runs and wire not in requested and operators[wire] is identity:
                pending.append(tensors[wire])
                if len(pending) < BLOCK:
                    continue
                environment = transfer_identity_run(
                    environment, pending, from_right=from_right
                )
                pending.clear()
                continue
            if pending:
                environment = transfer_identity_run(
                    environment, pending, from_right=from_right
                )
                pending.clear()
            if wire in requested:
                saved[wire] = environment
                if wire == stop_at:
                    break
            site = tensors[wire]
            operator = operators[wire]
            if operator is identity:
                environment = transfer_identity_environment(
                    environment, site, from_right=from_right
                )
            elif from_right:
                environment = transfer_mps_operator_right_environment(
                    site, operator, environment
                )
            else:
                environment = transfer_mps_operator_environment(
                    environment, site, operator
                )
        if pending:
            environment = transfer_identity_run(
                environment, pending, from_right=from_right
            )
    return environment, saved


def _batch_views(
    tensors: dict[int, torch.Tensor], start: int, stop: int
) -> dict[int, torch.Tensor]:
    """Keep consecutive shared sites identical for repeated transfers."""
    views: dict[int, torch.Tensor] = {}
    previous: torch.Tensor | None = None
    for q, tensor in tensors.items():
        if tensor is not previous:
            view = tensor[start:stop]
            previous = tensor
        views[q] = view
    return views


def _sweep_pauli(
    state: RankOwnedMPSState,
    operators: Mapping[int, torch.Tensor],
    requested: set[int],
    boundary: torch.Tensor,
    *,
    from_right: bool,
    identity: torch.Tensor | None,
    sites: tuple[int, ...],
    source: int,
    destination: int,
    sequence: int,
    parts: int,
    stop_at: int | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Forward each batch slice before computing the next one on this shard."""
    rank = state.rank
    tensors = state.local_tensors
    if source >= 0:
        owned = state.ownership[rank]
        edge = tensors[owned[-1] if from_right else owned[0]]
        dim = edge.shape[3] if from_right else edge.shape[1]
    outputs: list[torch.Tensor] = []
    saved: list[dict[int, torch.Tensor]] = []
    width = state.bsz // parts
    for i in range(parts):
        start = i * state.bsz // parts
        stop = (i + 1) * state.bsz // parts
        # Uneven slices alternate between two widths. Give the wider
        # slices their own descriptor slot on each edge in both sweeps.
        slot = sequence if stop - start == width else sequence + state.world_size
        if source >= 0:
            incoming = receive_static_reverse_tensor(
                boundary,
                source=source,
                sequence=slot + min(rank, source),
                shape=(stop - start, dim, dim, 1),
            ).squeeze(-1)
        else:
            incoming = boundary if parts == 1 else boundary[start:stop]
        result, local = _scan_pauli_sites(
            tensors if parts == 1 else _batch_views(tensors, start, stop),
            operators,
            requested,
            incoming,
            from_right=from_right,
            identity=identity,
            sites=sites,
            stop_at=stop_at,
        )
        if destination >= 0:
            send_static_reverse_tensor(
                result.unsqueeze(-1),
                destination=destination,
                sequence=slot + min(rank, destination),
                shape=(*result.shape, 1),
            )
        if parts == 1:
            return result, local
        outputs.append(result)
        saved.append(local)
    # Release each set of slices as soon as its full environment is ready.
    return torch.cat(outputs), {
        q: torch.cat([item.pop(q) for item in saved]) for q in requested
    }


def _packed_pauli_adjoints(
    requested: list[int],
    tensors: dict[int, torch.Tensor],
    left_envs: dict[int, torch.Tensor],
    right_envs: dict[int, torch.Tensor],
    operators: dict[int, torch.Tensor],
    identity: torch.Tensor | None,
    weights: torch.Tensor,
) -> dict[int, torch.Tensor]:
    """Batch independent Hermitian pullbacks with the same operator and bonds."""
    result: dict[int, torch.Tensor] = {}
    batch = weights.numel()
    for offset in range(0, len(requested), BLOCK):
        groups: dict[tuple[int, torch.Size], list[int]] = {}
        for q in requested[offset : offset + BLOCK]:
            # Packing a strided matrix can change the CPU contraction
            # kernel and its rounding. Leave those sites on the scalar path.
            if (
                tensors[q].is_contiguous()
                and left_envs[q].is_contiguous()
                and right_envs[q].is_contiguous()
            ):
                groups.setdefault((id(operators[q]), tensors[q].shape), []).append(q)
        for sites in groups.values():
            if len(sites) < 4:
                continue
            first = sites[0]
            _, left, _, right = tensors[first].shape
            # Bound the three concatenated inputs together, including
            # rectangular environments: L² + 2LR + R² = (L + R)².
            elements = len(sites) * batch * (left + right) ** 2
            if elements * tensors[first].element_size() > 1024 * 1024:
                continue
            packed = mps_local_observable_adjoint(
                torch.cat([tensors[q] for q in sites]),
                torch.cat([left_envs[q] for q in sites]),
                torch.cat([right_envs[q] for q in sites]),
                operators[first],
                weights.repeat(len(sites)),
                hermitian=True,
                _verified_identity=operators[first] is identity,
            )
            result.update(zip(sites, torch.split(packed, batch), strict=True))
    return result


def mps_expectation_and_adjoints(
    state: RankOwnedMPSState,
    observable: Mapping[int, str],
    target: torch.Tensor | float | None = None,
    *,
    adjoint_qubits: Sequence[int] | None = None,
    _untouched_zero: bool = False,
    _shared_requests: bool = False,
    _active_ranks: bytearray | None = None,
    _batch_parts: int = 1,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Evaluate one Pauli observable and its rank-local tensor adjoints."""

    reference = next(iter(state.local_tensors.values()))
    requested_adjoint_qubits = (
        set(state.local_tensors)
        if adjoint_qubits is None
        else {int(qubit) for qubit in adjoint_qubits}
    )
    local_adjoint_qubits = {
        q for q in requested_adjoint_qubits if q in state.local_tensors
    }
    rank, world = state.rank, state.world_size
    scan_sites = state.ownership[rank]
    # Untouched product sites need no operator entry if the registry
    # still provides the standard identity. Preserve custom mapping lookups.
    if (
        _untouched_zero
        and type(observable) is dict
        and len(observable) + len(local_adjoint_qubits) < len(scan_sites)
        and all(type(q) is int for q in observable)
        and _standard_identity(gate_entry("i"))
    ):
        explicit = {q for q in observable if q in state.local_tensors}
        scan_sites = tuple(sorted(explicit | local_adjoint_qubits))
    operators = {}
    cache: dict[str, torch.Tensor] = {}
    identity = None
    for qubit in scan_sites:
        name = str(observable.get(qubit, "i")).lower()
        if name not in cache:
            matrix = gate_entry(name)
            if not isinstance(matrix, torch.Tensor):
                raise ValueError(f"observable {name!r} requires a fixed gate matrix")
            cache[name] = matrix.to(device=reference.device, dtype=reference.dtype)
            # The gate registry is mutable. Verify the CPU master once,
            # before casting, without synchronizing the accelerator.
            if name == "i" and _standard_identity(matrix):
                identity = cache[name]
        operators[qubit] = cache[name]
    hermitian = all(
        str(name).lower() in {"i", "x", "y", "z"} for name in observable.values()
    )

    if _untouched_zero and identity is not None:
        # An untouched |0> with an identity insertion passes the scalar
        # environment through exactly. Preserve the real shard edges for P2P
        # even if a rank has nothing left to contract.
        scan_sites = tuple(
            q
            for q in scan_sites
            if q in local_adjoint_qubits or operators[q] is not identity
        )
    center = _center_rank(state)
    mirrored = rank > center
    step = -1 if mirrored else 1
    outer, inner = rank - step, rank + step
    if _active_ranks is not None:
        outer, inner = _scan_neighbors(rank, center, _active_ranks)
    unit = reference.new_ones((state.bsz, 1, 1))
    # Join full batches across the meeting cut. Within either half, every
    # edge carries slices in the same order, first inward and then outward.
    at_cut = rank in (center, center + 1)
    # Only the validated tape guarantees identical requests on every rank.
    # Other callers can supply local subsets and must agree on all exchanges.
    low, high = 0, state.n_qubits - 1
    if _shared_requests:
        low = min(requested_adjoint_qubits, default=state.n_qubits)
        high = max(requested_adjoint_qubits, default=-1)
    # A local mean has constant adjoint weights. Meet the return sweep
    # just after the last requested site instead of scanning a long suffix
    # twice. Keep the original reduction order for residual-based weights.
    join_local = (
        world == 1
        and _shared_requests
        and not _untouched_zero
        and target is None
        and hermitian
        and high in local_adjoint_qubits
        and len(scan_sites) - high - 1 >= BLOCK
    )
    inward, first = _sweep_pauli(
        state,
        operators,
        local_adjoint_qubits,
        unit,
        from_right=mirrored,
        identity=identity,
        sites=scan_sites[: high + 1] if join_local else scan_sites,
        source=outer if outer < world else -1,
        destination=-1 if at_cut else inner,
        sequence=2_000_000,
        parts=_batch_parts,
    )
    owned = state.ownership[rank]
    relay = high > owned[-1] if mirrored else low < owned[0]
    needs_return = high >= owned[0] if mirrored else low <= owned[-1]
    returning = unit
    # The two half chains meet at one cut. Both environments already carry
    # the conjugated bra, so their contraction uses no further conjugation.
    if world > 1:
        if inner < 0:
            needs_return = False
            expectation = reference.real.new_empty(state.bsz)
        elif rank == center:
            returning = receive_static_reverse_tensor(
                reference,
                source=rank + 1,
                sequence=2_000_000 + rank,
                shape=(*inward.shape, 1),
            ).squeeze(-1)
            if high > owned[-1]:
                send_static_reverse_tensor(
                    inward.unsqueeze(-1),
                    destination=rank + 1,
                    sequence=2_100_000 + rank,
                    shape=(*inward.shape, 1),
                )
            expectation = (inward * returning).real.sum((1, 2)).detach()
        else:
            if at_cut:
                send_static_reverse_tensor(
                    inward.unsqueeze(-1),
                    destination=inner,
                    sequence=2_000_000 + center,
                    shape=(*inward.shape, 1),
                )
                if needs_return:
                    returning = receive_static_reverse_tensor(
                        reference,
                        source=inner,
                        sequence=2_100_000 + center,
                        shape=(*inward.shape, 1),
                    ).squeeze(-1)
            expectation = reference.real.new_empty(state.bsz)

    second: dict[int, torch.Tensor] = {}
    if needs_return:
        # The last adjoint needs its incoming environment only.
        _, second = _sweep_pauli(
            state,
            operators,
            local_adjoint_qubits,
            returning,
            from_right=not mirrored,
            identity=identity,
            sites=scan_sites,
            source=-1 if at_cut else inner,
            destination=outer if relay else -1,
            sequence=2_100_000,
            parts=_batch_parts,
            stop_at=(high if mirrored else low) if _shared_requests else None,
        )
    left_envs, right_envs = (second, first) if mirrored else (first, second)
    if world > 1:
        dist.broadcast(
            expectation,
            src=_group_global_rank(state.process_group, center),
            group=state.process_group,
        )
    elif join_local:
        expectation = (inward * second[high]).real.sum((1, 2)).detach()
    else:
        expectation = inward[:, 0, 0].real.detach().contiguous()
    if target is None:
        value = expectation.mean()
        weights = torch.full_like(expectation, 1.0 / state.bsz)
    else:
        resolved_target = torch.as_tensor(
            target, dtype=expectation.dtype, device=expectation.device
        ).reshape(-1)
        if resolved_target.numel() == 1:
            resolved_target = resolved_target.expand_as(expectation)
        if resolved_target.shape != expectation.shape:
            raise ValueError(
                "observable target must be scalar or have one value per MPS batch item"
            )
        residual = expectation - resolved_target
        value = residual.square().mean()
        weights = 2.0 * residual / state.bsz

    adjoints = {}
    with record_function("flagquantum::mps::objective_adjoint"):
        requested = sorted(local_adjoint_qubits)
        if (
            _shared_requests
            and hermitian
            and reference.device.type == "cpu"
            and len(requested) >= 4
        ):
            adjoints = _packed_pauli_adjoints(
                requested,
                state.local_tensors,
                left_envs,
                right_envs,
                operators,
                identity,
                weights,
            )
        for qubit in requested:
            if qubit in adjoints:
                continue
            tensor = state.local_tensors[qubit]
            operator = operators[qubit]
            adjoints[qubit] = mps_local_observable_adjoint(
                tensor,
                left_envs[qubit],
                right_envs[qubit],
                operator,
                weights,
                hermitian=hermitian,
                _verified_identity=operator is identity,
            )
    return value, adjoints


def _use_direct_field_pullback(device: torch.device) -> bool:
    # The direct scan reduces CUDA launches. CPU training with several
    # ranks can be slower overall even when the isolated scan is faster.
    return device.type == "cuda"


def mps_heisenberg_energy_and_adjoints(
    state: RankOwnedMPSState,
    coefficients: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    fields_only: bool = False,
    adjoint_qubits: set[int] | None = None,
    _shared_requests: bool = False,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Sweep inward from both ends and propagate adjoints back outward."""
    rank, world = state.rank, state.world_size
    # Meet across the partition boundary nearest the middle site. Each edge
    # still carries one environment and one adjoint.
    channels = 2 if fields_only else 5
    center = _center_rank(state)
    mirrored = rank > center
    step = -1 if mirrored else 1
    outer, inner = rank - step, rank + step
    wires = state.ownership[rank]
    # Only validated global requests allow both peers to omit an exchange.
    # Each half still computes its full inward environment for the energy.
    low, high = 0, state.n_qubits - 1
    if _shared_requests and adjoint_qubits is not None:
        low = min(adjoint_qubits, default=state.n_qubits)
        high = max(adjoint_qubits, default=-1)
    relay = high > wires[-1] if mirrored else low < wires[0]
    needs_seed = high >= wires[0] if mirrored else low <= wires[-1]
    if adjoint_qubits is None or adjoint_qubits.issuperset(wires):
        adjoint_qubits = None
        targets = wires
        variables = selected = tuple(
            state.local_tensors[q].detach().requires_grad_(True) for q in wires
        )
    else:
        variables = tuple(
            state.local_tensors[q].detach().requires_grad_(q in adjoint_qubits)
            for q in wires
        )
        targets = tuple(q for q in wires if q in adjoint_qubits)
        selected = tuple(t for t in variables if t.requires_grad)
    reference = variables[0]
    with record_function("flagquantum::mps::heisenberg_mpo_forward"):
        if 0 <= outer < world:
            dim = variables[-1].shape[3] if mirrored else reference.shape[1]
            carry = receive_static_reverse_tensor(
                reference,
                source=outer,
                sequence=2_700_000 + min(rank, outer),
                shape=(channels, state.bsz, dim, dim),
            )
            inputs = tuple(item.requires_grad_(relay) for item in carry.unbind(0))
        else:
            identity = reference.new_ones((state.bsz, 1, 1))
            inputs = (identity,) + tuple(
                torch.zeros_like(identity) for _ in range(channels - 1)
            )
        outputs: tuple[torch.Tensor, ...]
        direct = fields_only and _use_direct_field_pullback(reference.device)
        transfers: list[ZFieldTransfer] = []
        if fields_only:
            with torch.no_grad() if direct else nullcontext():
                outputs = mps_z_field_local_scan(
                    inputs,
                    (
                        tuple(t.transpose(1, 3) for t in reversed(variables))
                        if mirrored
                        else variables
                    ),
                    wires[::-1] if mirrored else wires,
                    coefficients[0],
                    transfers=transfers if direct else None,
                    adjoint_qubits=adjoint_qubits,
                )
        elif mirrored:
            # Reflect the bond axes only. The physical basis, including Y,
            # is unchanged. Keep the original variables as the VJP targets.
            outputs = mps_heisenberg_local_scan(
                inputs,
                tuple(t.transpose(1, 3) for t in reversed(variables)),
                tuple(state.n_qubits - 1 - wire for wire in reversed(wires)),
                (
                    coefficients[0].flip(0),
                    coefficients[1].flip(0),
                    coefficients[2].flip(0),
                    coefficients[3].flip(0),
                ),
            )
        else:
            outputs = mps_heisenberg_local_scan(inputs, variables, wires, coefficients)

        value = reference.real.new_zeros(())
        if world == 1:
            objective = outputs[-1][:, 0, 0].real.mean()
            value = objective.detach()
        elif rank == center:
            left = torch.stack([item.detach() for item in outputs])
            right = receive_static_reverse_tensor(
                reference, source=rank + 1, sequence=2_700_000 + rank, shape=left.shape
            )
            value, seed, other_seed = join_heisenberg_environments(
                left, right, coefficients[1:], wires[-1]
            )
            value = value.detach()
        else:
            payload = torch.stack([item.detach() for item in outputs])
            send_static_reverse_tensor(
                payload,
                destination=inner,
                sequence=2_700_000 + min(rank, inner),
                shape=payload.shape,
            )

    with record_function("flagquantum::mps::heisenberg_mpo_reverse"):
        if world > 1:
            if rank == center:
                if high > wires[-1]:
                    send_static_reverse_tensor(
                        other_seed.detach(),
                        destination=rank + 1,
                        sequence=2_800_000 + rank,
                        shape=other_seed.shape,
                    )
            elif needs_seed:
                seed = receive_static_reverse_tensor(
                    reference,
                    source=inner,
                    sequence=2_800_000 + min(rank, inner),
                    shape=payload.shape,
                )

        def return_channels(gradients: torch.Tensor) -> None:
            send_static_reverse_tensor(
                gradients,
                destination=outer,
                sequence=2_800_000 + min(rank, outer),
                shape=gradients.shape,
            )

        site_gradients: tuple[torch.Tensor | None, ...]
        if not relay and not selected:
            site_gradients = ()
        elif direct:
            if world == 1:
                seed = reference.new_zeros((2, state.bsz, 1, 1))
                seed[1].fill_(1 / state.bsz)
            if not relay and adjoint_qubits is not None:
                # Earlier transfers feed no requested derivative.
                first = next(
                    i for i, t in enumerate(transfers) if t.channels is not None
                )
                transfers = transfers[first:]
            gradients = mps_z_field_pullback(
                transfers, seed, on_channels=return_channels if relay else None
            )[2:]
            site_gradients = (
                tuple(t.transpose(1, 3) for t in reversed(gradients))
                if mirrored
                else gradients
            )
        elif world == 1:
            site_gradients = mps_vjp(
                (objective,), (), selected, (torch.ones_like(objective),)
            )
        elif not relay:
            site_gradients = mps_vjp(outputs, (), selected, seed.unbind(0))
        else:
            derivatives = mps_vjp(outputs, inputs, selected, seed.unbind(0))
            site_gradients = derivatives[channels:]
            return_channels(
                torch.stack(
                    [
                        torch.zeros_like(item) if gradient is None else gradient
                        for item, gradient in zip(
                            inputs, derivatives[:channels], strict=True
                        )
                    ]
                )
            )

    dist.broadcast(
        value,
        src=_group_global_rank(state.process_group, center),
        group=state.process_group,
    )
    adjoints = {
        wire: torch.zeros_like(tensor) if gradient is None else gradient.detach()
        for wire, tensor, gradient in zip(
            targets, selected, site_gradients, strict=True
        )
    }
    return value, adjoints


def parse_mps_z_zz_terms(
    state: RankOwnedMPSState,
    terms: Sequence[tuple[Mapping[int, str], torch.Tensor | float]],
) -> tuple[tuple[tuple[int, ...], torch.Tensor], ...] | None:
    """Normalize supported local Z and adjacent ZZ objective terms."""

    parsed = []
    reference = next(iter(state.local_tensors.values())).real
    for observable, target in terms:
        qubits = tuple(
            sorted(
                int(qubit)
                for qubit, name in observable.items()
                if str(name).lower() != "i"
            )
        )
        if (
            not qubits
            or len(qubits) > 2
            or any(str(observable[qubit]).lower() != "z" for qubit in qubits)
        ):
            return None
        if len(qubits) == 2 and qubits[1] != qubits[0] + 1:
            return None
        value = torch.as_tensor(
            target, dtype=reference.dtype, device=reference.device
        ).reshape(-1)
        if value.numel() == 1:
            value = value.expand(state.bsz)
        if value.shape != (state.bsz,):
            raise ValueError(
                "Z/ZZ target must be scalar or have one value per batch item"
            )
        parsed.append((qubits, value))
    return tuple(parsed)


def parse_mps_heisenberg_terms(
    state: RankOwnedMPSState,
    terms: Sequence[tuple[Mapping[int, str], torch.Tensor | float]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Normalize Z fields and adjacent XX/YY/ZZ Hamiltonian couplings."""

    if not terms:
        raise ValueError("hamiltonian_terms must contain at least one term")
    reference = next(iter(state.local_tensors.values())).real
    n = state.n_qubits
    sizes = (n, n - 1, n - 1, n - 1)
    axes = {"x": 1, "y": 2, "z": 3}
    locations = []
    for observable, coefficient in terms:
        ops = tuple(
            sorted(
                (int(qubit), str(name).lower())
                for qubit, name in observable.items()
                if str(name).lower() != "i"
            )
        )
        if len(ops) == 1 and ops[0][1] == "z" and 0 <= ops[0][0] < n:
            channel = 0
        elif (
            len(ops) == 2
            and ops[1][0] == ops[0][0] + 1
            and ops[0][1] == ops[1][1]
            and ops[0][1] in axes
            and 0 <= ops[0][0] < n - 1
        ):
            channel = axes[ops[0][1]]
        else:
            return None
        locations.append((channel, ops[0][0], coefficient))

    # Build distinct Python scalars on the host and transfer all four channels
    # together. Repeated terms must accumulate in the destination precision.
    offsets = (0, n, 2 * n - 1, 3 * n - 2)
    packed = [0.0] * sum(sizes)
    seen = set()
    for channel, wire, coefficient in locations:
        index = offsets[channel] + wire
        if (
            type(coefficient) is not int and type(coefficient) is not float
        ) or index in seen:
            break
        seen.add(index)
        packed[index] = coefficient
    else:
        field, x, y, z = torch.split(reference.new_tensor(packed), list(sizes))
        return field, x, y, z

    # Keep tensor coefficients connected to autograd, including mixed terms.
    channels = tuple(reference.new_zeros(size) for size in sizes)
    for channel, wire, coefficient in locations:
        value = torch.as_tensor(
            coefficient, dtype=reference.dtype, device=reference.device
        )
        if value.numel() != 1:
            return None
        channels[channel][wire] += value.reshape(())
    return channels[0], channels[1], channels[2], channels[3]


__all__ = (
    "SiteShardedZZScanResult",
    "mps_expectation_and_adjoints",
    "mps_heisenberg_energy_and_adjoints",
    "parse_mps_heisenberg_terms",
    "parse_mps_z_zz_terms",
)
