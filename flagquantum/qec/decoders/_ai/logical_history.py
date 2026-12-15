"""Bounded posterior search over noisy Z-check histories of a CSS CX circuit."""

from __future__ import annotations

import torch

from .adaptive_parity import AdaptiveParity

MAX_EDITS = 4


def _log_mass(decoder: AdaptiveParity, bits: torch.Tensor) -> torch.Tensor:
    mass = torch.cat(
        [decoder.marginal.contract(batch)[:, 0] for batch in torch.split(bits, 8192)]
    )
    # A finite floor allows a search to leave impossible majority histories.
    return mass.clamp_min(torch.finfo(mass.dtype).tiny).log()


def refine_history(
    decoder: AdaptiveParity,
    deltas: torch.Tensor,
    split: torch.Tensor,
    rates: torch.Tensor,
    gates: tuple[tuple[int, int], ...],
) -> torch.Tensor:
    """Refine majority deltas in place on a private copy.

    Deltas have axes (shot, time, patch, check). Split marks 2:1 votes
    before each gate. Terminal data readout has no measurement variable.
    Each candidate toggles its own delta and its CX image one step later.
    """
    history = deltas.contiguous().clone()
    rates = rates.double()
    shots, layers, patches, width = history.shape
    if (
        layers != len(gates) + 1
        or split.shape != history[:, :-1].shape
        or rates.shape != (width,)
        or history.dtype != torch.bool
        or split.dtype != torch.bool
        or not bool(((rates >= 0) & (rates < 0.5)).all())
    ):
        raise ValueError("invalid check history or measurement rates")
    candidates = (split & (rates > 0)).nonzero()
    if not len(candidates):
        return history
    control, target = torch.tensor(gates).T
    # For three reads, a minority hypothesis pays exactly one log odds.
    penalty = torch.log1p(-rates) - rates.log()
    flat = history.view(shots, layers * patches, width)
    current = _log_mass(decoder, flat.flatten(0, 1)).reshape(shots, -1)
    for _ in range(MAX_EDITS):
        shot, t, block, check = candidates.T
        index = t * patches + block
        crosses = block == control[t]
        owner = torch.arange(len(shot))
        # A control vote also enters the target delta after transversal CX.
        which = torch.cat((owner, owner, owner[crosses]))
        where = torch.cat(
            (index, index + patches, ((t + 1) * patches + target[t])[crosses])
        )
        rows = shot[which]
        cols = check[which]
        proposed = flat[rows, where]
        proposed[torch.arange(len(rows)), cols] ^= True
        mass = _log_mass(decoder, proposed)
        gain = -penalty[check]
        gain.index_add_(0, which, mass - current[rows, where])
        best = gain.new_zeros(shots)
        best.scatter_reduce_(0, shot, gain, "amax")
        # Resolve equal scores by the first coordinate in time order.
        winner = owner.new_full((shots,), len(owner))
        tied = (gain == best[shot]) & (gain > 0)
        winner.scatter_reduce_(0, shot[tied], owner[tied], "amin")
        chosen = winner[shot] == owner
        if not chosen.any():
            break
        take = chosen[which]
        flat[rows[take], where[take]] = proposed[take]
        current[rows[take], where[take]] = mass[take]
        # Each split vote may be changed once. Stop converged shots.
        candidates = candidates[(best[shot] > 0) & ~chosen]
        if not len(candidates):
            break
    return history
