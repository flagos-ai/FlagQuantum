"""Rank-local numerical scans for MPS observables."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import torch

from .observable_adjoint_dispatch import (
    _try_apply_cataloged_mps_observable_adjoint,
)
from .site_kernels import (
    _record_mps_observable_adjoint_fallback,
    _record_mps_observable_adjoint_route,
    environment_transfer,
    environment_transfer_channels,
)


def _left_operator_action(
    environment: torch.Tensor,
    tensor: torch.Tensor,
    operator: torch.Tensor,
) -> torch.Tensor:
    """Apply the incoming bond and physical operators to the ket."""
    batch, left, physical, right = tensor.shape
    carried = torch.bmm(environment, tensor.reshape(batch, left, physical * right))
    return torch.matmul(operator, carried.reshape(batch, left, physical, right))


def transfer_identity_environment(
    environment: torch.Tensor, tensor: torch.Tensor, *, from_right: bool
) -> torch.Tensor:
    """Keep both bond contractions in scan order without a physical rotation."""
    batch, left, physical, right = tensor.shape
    columns = tensor.reshape(batch, left, physical * right)
    rows = tensor.reshape(batch, left * physical, right)
    if from_right:
        carried = torch.bmm(rows.conj(), environment)
        return torch.bmm(carried.reshape_as(columns), columns.transpose(1, 2))
    carried = torch.bmm(environment, columns)
    return torch.bmm(rows.mH, carried.reshape_as(rows))


def transfer_mps_operator_environment(
    environment: torch.Tensor,
    tensor: torch.Tensor,
    operator: torch.Tensor,
) -> torch.Tensor:
    """Advance a batched MPS environment through one explicit operator."""

    ket = _left_operator_action(environment, tensor, operator)
    return torch.bmm(tensor.flatten(1, 2).mH, ket.flatten(1, 2))


def transfer_mps_operator_right_environment(
    tensor: torch.Tensor,
    operator: torch.Tensor,
    environment: torch.Tensor,
) -> torch.Tensor:
    """Move a batched MPS operator environment from right to left.

    The four-operand contraction
    ``sum_{p,q,r,s} conj(T[i,p,r]) O[p,q] T[j,q,s] E[r,s]`` is a reassociation
    of two batched matrix products once the operator is folded into the bra
    tensor's physical leg, ``L[i,q,r] = sum_p conj(T[i,p,r]) O[p,q]``: the
    environment contracts against ``L`` over ``r``, and the result contracts
    against the ket tensor over the fused ``(q, s)`` pair. Naming that order
    matters because the operator is diagonal at every site but the measured one,
    and leaving the order to the einsum planner costs 2.8x at the recorded hot
    shape -- environment ``(1, 64, 64)``, tensor ``(1, 64, 2, 64)``, operator
    ``(2, 2)`` -- measured as a chain, which is what the scan is.

    A site tensor's two bond legs are not one leg: ``T[i, p, r]`` contracts the
    left bond ``i`` with the site to its left and the right bond ``r`` with the
    site to its right, and a scan walking right to left hands this function an
    environment that lives on ``r``. Every reshaping below therefore names the
    leg it folds, because the two dimensions are equal only in the interior of a
    bond-uniform chain. The edge tensors of a chain whose bond is still growing,
    and the first site after each truncation, are exactly where they differ.
    """

    batch = tensor.shape[0]
    left, physical, right = tensor.shape[1], tensor.shape[2], tensor.shape[3]
    lifted = torch.einsum("bipr,pq->biqr", tensor.conj(), operator)
    contracted = torch.bmm(
        lifted.reshape(batch, left * physical, right), environment
    ).reshape(batch, left, physical * right)
    ket = tensor.reshape(batch, left, physical * right)
    return torch.bmm(contracted, ket.transpose(1, 2))


def mps_local_observable_adjoint(
    tensor: torch.Tensor,
    left_environment: torch.Tensor,
    right_environment: torch.Tensor,
    operator: torch.Tensor,
    weights: torch.Tensor,
    *,
    hermitian: bool = False,
    _verified_identity: bool = False,
) -> torch.Tensor:
    """Differentiate one local tensor contribution to a weighted observable.

    ``hermitian=True`` records that the caller has established the MPS-006
    semantic invariant for both environments and the local operator.
    Only the scan that verified the identity matrix before casting may
    set ``_verified_identity``. Catalog dispatch always gets the full operator.
    """

    cataloged = _try_apply_cataloged_mps_observable_adjoint(
        tensor,
        left_environment,
        right_environment,
        operator,
        weights,
        hermitian=hermitian,
    )
    if cataloged is not None:
        _record_mps_observable_adjoint_route()
        return cataloged
    _record_mps_observable_adjoint_fallback()

    if hermitian:
        # For real weights and Hermitian H the real-valued quadratic form
        # has PyTorch gradient 2 H|tensor>. The ket index s contracts with
        # R[r,s], hence transpose here, without another conjugation.
        with torch.no_grad():
            if _verified_identity:
                ket = torch.bmm(left_environment, tensor.flatten(2)).reshape_as(tensor)
            else:
                ket = _left_operator_action(left_environment, tensor, operator)
            applied = torch.bmm(ket.flatten(1, 2), right_environment.transpose(1, 2))
            return applied.reshape_as(tensor) * (2 * weights).reshape(-1, 1, 1, 1)

    variable = tensor.detach().requires_grad_(True)
    local_values = torch.real(
        torch.einsum(
            "bij,bipr,pq,bjqs,brs->b",
            left_environment,
            variable.conj(),
            operator,
            variable,
            right_environment,
        )
    )
    return torch.autograd.grad(torch.sum(weights * local_values), variable)[0].detach()


def mps_z_zz_local_scan(
    inputs: Sequence[torch.Tensor],
    tensors: Sequence[torch.Tensor],
    qubits: Sequence[int],
    z_terms: Mapping[int, Sequence[int]],
    zz_terms: Mapping[int, Sequence[int]],
    *,
    compiled: bool,
) -> tuple[torch.Tensor, ...]:
    """Advance all Z and adjacent-ZZ channels across one rank-local site block."""

    if len(tensors) != len(qubits):
        raise ValueError("MPS observable tensors and qubits must have equal length")
    norm, previous_z, *channel_values = inputs
    channels = torch.stack(channel_values)
    for qubit, tensor in zip(qubits, tensors, strict=True):
        next_norm = environment_transfer(norm, tensor, z=False, compiled=compiled)
        next_z = environment_transfer(norm, tensor, z=True, compiled=compiled)
        channel_list = list(
            environment_transfer_channels(
                channels,
                tensor,
                compiled=compiled,
            ).unbind(0)
        )
        for index in z_terms.get(int(qubit), ()):
            channel_list[index] = next_z
        for index in zz_terms.get(int(qubit), ()):
            channel_list[index] = environment_transfer(
                previous_z,
                tensor,
                z=True,
                compiled=compiled,
            )
        norm, previous_z, channels = next_norm, next_z, torch.stack(channel_list)
    return (norm, previous_z) + tuple(channels.unbind(0))


class ZFieldTransfer(NamedTuple):
    """Inputs of the two matrix products at one site in scan order."""

    tensor: torch.Tensor
    channels: torch.Tensor | None
    ket: torch.Tensor | None
    weight: torch.Tensor


def mps_z_field_local_scan(
    inputs: Sequence[torch.Tensor],
    tensors: Sequence[torch.Tensor],
    qubits: Sequence[int],
    field: torch.Tensor,
    *,
    transfers: list[ZFieldTransfer] | None = None,
    adjoint_qubits: set[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate norm and accumulated energy for a sum of on-site Z fields."""
    norm, energy = inputs
    for qubit, tensor in zip(qubits, tensors, strict=True):
        batch, left, _, right = tensor.shape
        # Group channels for the ket contraction, then batch the two
        # physical indices for the bra. No off-diagonal blocks are needed.
        channels = torch.cat((norm, energy), dim=1)
        ket = torch.bmm(channels, tensor.flatten(2))
        ket = ket.reshape(batch, 2, left, 2, right).permute(0, 3, 2, 1, 4)
        bra = tensor.transpose(1, 2).reshape(2 * batch, left, right).mH
        packed = ket.reshape(2 * batch, left, 2 * right)
        weight = field[qubit]
        if transfers is not None:
            # Only the site gradient needs the forward intermediates.
            if adjoint_qubits is None or qubit in adjoint_qubits:
                transfers.append(ZFieldTransfer(tensor, channels, packed, weight))
            else:
                transfers.append(ZFieldTransfer(tensor, None, None, weight))
        blocks = torch.bmm(bra, packed)
        zero, one = blocks.reshape(batch, 2, right, 2, right).unbind(1)
        up, energy_up = zero.unbind(2)
        down, energy_down = one.unbind(2)
        norm = up + down
        energy = energy_up + energy_down + weight * (up - down)
    return norm, energy


_FIELD_DEFERRED_BYTES = 4 * 1024 * 1024


def _field_site_gradient(
    transfer: ZFieldTransfer, blocks: torch.Tensor, dket: torch.Tensor
) -> torch.Tensor:
    tensor, channels, ket, _ = transfer
    assert channels is not None and ket is not None
    batch, left, _, right = tensor.shape
    bra_term = torch.bmm(blocks, ket.mH).mH.reshape(batch, 2, left, right)
    ket_term = torch.bmm(channels.mH, dket).reshape_as(tensor)
    return bra_term.transpose(1, 2) + ket_term


@torch.no_grad()
def mps_z_field_pullback(
    transfers: Sequence[ZFieldTransfer],
    seed: torch.Tensor,
    *,
    on_channels: Callable[[torch.Tensor], None] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Return both input channels and the selected site gradients in scan order."""
    norm, energy = seed.unbind(0)
    sites = []
    deferred: list[tuple[ZFieldTransfer, torch.Tensor, torch.Tensor]] = []
    # Only blocks and dket extend their lifetime. Keep large shards streaming.
    defer = (
        on_channels is not None
        and sum(
            4
            * t.tensor.shape[0]
            * t.tensor.shape[3]
            * (t.tensor.shape[1] + t.tensor.shape[3])
            * t.tensor.element_size()
            for t in transfers
            if t.channels is not None
        )
        <= _FIELD_DEFERRED_BYTES
    )
    for transfer in reversed(transfers):
        tensor, _, _, weight = transfer
        batch, left, _, right = tensor.shape
        # The two physical blocks contribute with opposite signs to Z.
        # Keep the independent bra and ket terms even for non-Hermitian seeds.
        z = weight.conj() * energy
        blocks = torch.stack((norm + z, energy, norm - z, energy), dim=1)
        blocks = blocks.reshape(batch, 2, 2, right, right).transpose(2, 3)
        blocks = blocks.reshape(2 * batch, right, 2 * right)
        site = tensor.transpose(1, 2).reshape(2 * batch, left, right)
        dket = torch.bmm(site, blocks).reshape(batch, 2, left, 2, right)
        dket = dket.permute(0, 3, 2, 1, 4).reshape(batch, 2 * left, 2 * right)
        previous = torch.bmm(dket, tensor.flatten(2).mH)
        norm, energy = previous.chunk(2, dim=1)
        if transfer.channels is None:
            continue
        if defer:
            deferred.append((transfer, blocks, dket))
        else:
            sites.append(_field_site_gradient(transfer, blocks, dket))
    if on_channels is not None:
        on_channels(torch.stack((norm, energy)))
        for args in deferred:
            sites.append(_field_site_gradient(*args))
    return norm, energy, *reversed(sites)


def join_heisenberg_environments(
    left: torch.Tensor,
    right: torch.Tensor,
    couplings: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bond: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Join two Hamiltonian scans and seed both VJPs at the shared bond.

    Both environments already contain conjugated bra tensors. Their bond
    contraction is bilinear, not a Hermitian inner product. The derivative of
    its real part uses the conjugate of the opposite environment.
    """
    if left.shape[0] == 2:
        # No interaction crosses the cut. Pair norm with energy and vice versa.
        right_dual = right.flip(0) / left.shape[1]
        value = (left * right_dual).real.sum()
        return (
            value,
            right_dual.conj_physical(),
            left.flip(0).conj_physical() / left.shape[1],
        )
    identity = couplings[0].new_ones(())
    weights = torch.stack((identity, *(axis[bond] for axis in couplings), identity))
    weights = weights.reshape(5, 1, 1, 1) / left.shape[1]

    def dual(channels: torch.Tensor) -> torch.Tensor:
        norm, x, y, z, energy = channels.unbind(0)
        return torch.stack((energy, x, y, z, norm)) * weights

    left_dual = dual(right)
    value = (left * left_dual).real.sum()
    return value, left_dual.conj_physical(), dual(left).conj_physical()


def mps_heisenberg_local_scan(
    inputs: Sequence[torch.Tensor],
    tensors: Sequence[torch.Tensor],
    qubits: Sequence[int],
    coefficients: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """Advance the five-channel nearest-neighbor Heisenberg MPO on one rank."""

    if len(inputs) != 5:
        raise ValueError("Heisenberg MPS scan requires five input channels")
    if len(tensors) != len(qubits):
        raise ValueError("Heisenberg MPS tensors and qubits must have equal length")
    field_z, coupling_x, coupling_y, coupling_z = coefficients
    norm, open_x, open_y, open_z, energy = inputs
    for qubit, tensor in zip(qubits, tensors, strict=True):
        batch, left, _, right = tensor.shape
        # Keep both physical indices open. All four Pauli transfers share
        # this contraction, including the off-diagonal blocks for X and Y.
        site = tensor.reshape(batch, left, 2 * right)
        blocks = torch.bmm(site.mH, torch.bmm(norm, site))
        zero, one = blocks.reshape(batch, 2, right, 2, right).unbind(1)
        aa, ab = zero.unbind(2)
        ba, bb = one.unbind(2)
        next_z = aa - bb

        # Close all incoming interactions with one operator on (bond, spin).
        # Rows index the bra spin and columns the ket spin, so the upper
        # off-diagonal contains -iY. Site zero has no incoming interactions.
        if qubit > 0:
            x = coupling_x[qubit - 1] * open_x
            y = coupling_y[qubit - 1] * open_y
            z = coupling_z[qubit - 1] * open_z
            iy = 1j * y if tensor.is_complex() else torch.zeros_like(y)
            upper = torch.cat((energy + z, x - iy), dim=2)
            lower = torch.cat((x + iy, energy - z), dim=2)
            incoming = torch.cat((upper, lower), dim=1)
            ket = tensor.transpose(1, 2).reshape(batch, 2 * left, right)
            energy = torch.bmm(ket.mH, torch.bmm(incoming, ket))
        else:
            carried = torch.bmm(energy, site).reshape(batch, 2 * left, right)
            energy = torch.bmm(tensor.reshape(batch, 2 * left, right).mH, carried)

        energy = energy + field_z[qubit] * next_z
        norm = aa + bb
        open_x = ab + ba
        open_y = 1j * (ba - ab) if tensor.is_complex() else torch.zeros_like(ab)
        open_z = next_z
    return norm, open_x, open_y, open_z, energy


__all__ = (
    "mps_heisenberg_local_scan",
    "mps_local_observable_adjoint",
    "mps_z_zz_local_scan",
    "transfer_mps_operator_environment",
    "transfer_mps_operator_right_environment",
)


def _training_z_zz_chain(
    tensors: Sequence[torch.Tensor],
    z: Mapping[int, float],
    zz: Mapping[int, float],
) -> torch.Tensor:
    """Advance identity, pending Z and accumulated energy in two BMMs per site."""
    batch = tensors[0].shape[0]
    identity = tensors[0].new_ones((batch, 1, 1))
    pending = torch.zeros_like(identity)
    energy = torch.zeros_like(identity)
    for wire, site in enumerate(tensors):
        _, left, _, right = site.shape
        # Contract the ket once for all three channels, then group the
        # physical index with the batch for the conjugate bra contraction.
        channels = torch.cat((identity, pending, energy), dim=1)
        ket = torch.bmm(channels, site.flatten(2))
        ket = ket.reshape(batch, 3, left, 2, right).permute(0, 3, 2, 1, 4)
        bra = site.transpose(1, 2).reshape(2 * batch, left, right).mH
        blocks = torch.bmm(bra, ket.reshape(2 * batch, left, 3 * right))
        zero, one = blocks.reshape(batch, 2, right, 3, right).unbind(1)
        i0, p0, e0 = zero.unbind(2)
        i1, p1, e1 = one.unbind(2)
        identity = i0 + i1
        pending = i0 - i1
        energy = e0 + e1
        if wire in z:
            energy = torch.add(energy, pending, alpha=z[wire])
        if wire - 1 in zz:
            energy = torch.add(energy, p0 - p1, alpha=zz[wire - 1])
    return energy[:, 0, 0].real
