"""Bounded exact inference and learned joint faults for three-round Z memory."""

from __future__ import annotations

import itertools

import torch
from torch import nn

from flagquantum.qec.dem.model import DetectorErrorModel


def packed(bits: torch.Tensor, width: int) -> torch.Tensor:
    """Pack detector zero into the least significant bit."""
    if (
        bits.ndim != 2
        or bits.shape[1] != width
        or not bool(((bits == 0) | (bits == 1)).all())
    ):
        raise ValueError("expected binary detector batches of the declared width")
    return bits.long() @ (1 << torch.arange(width))


def base_table(dem: DetectorErrorModel, *, best_path: bool = False) -> torch.Tensor:
    """Propagate a product DEM by XOR convolution, retaining logical parity.

    Sum-product marginalizes paths. Max-product finds the most likely
    individual correction, equivalent to minimum log-odds cost matching
    for independent graphlike mechanisms with probabilities below 1/2.
    """
    if dem.num_observables != 1 or dem.num_detectors > 16 or dem.exclusive_groups():
        raise ValueError(
            "requires independent faults, at most 16 detectors and one logical"
        )
    size = 1 << dem.num_detectors
    ids = torch.arange(2 * size)
    mass = torch.zeros(2 * size, dtype=torch.float64)
    mass[0] = 1
    for error in dem.errors:
        mask = sum(1 << d for d in error.detectors) + (size if error.observables else 0)
        quiet = mass * (1 - error.probability)
        fired = mass.index_select(0, ids ^ mask) * error.probability
        mass = torch.maximum(quiet, fired) if best_path else quiet + fired
    return mass.view(2, size)


def fault_masks(distance: int) -> torch.Tensor:
    """Encode none, X0, X2 and X0 X2 at each post-readout boundary.

    The next detector layer sees the incident checks. Each single data
    flip also toggles the odd-distance terminal parity. The pair retains
    the complete detector hyperedge and cancels its logical contribution.
    """
    if type(distance) is not int or distance not in (3, 5):
        raise ValueError("expected repetition distance 3 or 5")
    width = distance - 1
    logical = 1 << (4 * width)
    rows = []
    for t in (1, 2, 3):
        x0 = logical | (1 << (t * width))
        x2 = logical | ((2 if distance == 3 else 6) << (t * width))
        rows.append([0, x0, x2, x0 ^ x2])
    return torch.tensor(rows)


def extend(
    base: torch.Tensor, rates: torch.Tensor, *, best_path: bool = False
) -> torch.Tensor:
    """Combine three independent locations with four exclusive outcomes each."""
    if base.shape not in ((2, 256), (2, 65536)):
        raise ValueError("expected a three-round repetition table")
    if (
        rates.shape != (3, 4)
        or not bool((rates >= 0).all())
        or not torch.allclose(rates.sum(1), rates.new_ones(3), atol=1e-10, rtol=1e-8)
    ):
        raise ValueError("expected three normalized joint distributions")
    masks = fault_masks(3 if base.shape[1] == 256 else 5)
    mass = base.flatten()
    ids = torch.arange(len(mass))
    for row, probabilities in zip(masks, rates, strict=True):
        branches = mass[ids[None, :] ^ row[:, None]] * probabilities[:, None]
        mass = branches.amax(0) if best_path else branches.sum(0)
    return mass.view_as(base)


def decisions(table: torch.Tensor) -> torch.Tensor:
    """Logical MAP lookup, breaking exact ties toward zero."""
    return (table[1] > table[0]).to(torch.int8).unsqueeze(1)


class JointFaultModel(nn.Module):
    """Share a small network across the three round boundaries."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 3)
        ).double()

    def forward(self) -> torch.Tensor:
        rounds = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)
        logits = self.network(rounds) - 6.0
        return nn.functional.pad(logits, (1, 0)).softmax(dim=1)


def fit_joint(
    model: JointFaultModel, reference: torch.Tensor, bits: torch.Tensor, *, steps: int
) -> list[float]:
    """Fit syndrome likelihood only, summing out every hidden fault assignment."""
    if type(steps) is not int or steps < 1 or not len(bits):
        raise ValueError("positive steps and nonempty training set required")
    if reference.shape not in ((2, 256), (2, 65536)):
        raise ValueError("unexpected reference shape")
    distance = 3 if reference.shape[1] == 256 else 5
    indices, counts = torch.unique(packed(bits, 4 * (distance - 1)), return_counts=True)
    combinations = torch.tensor(list(itertools.product(range(4), repeat=3)))
    masks = fault_masks(distance)
    offsets = masks[torch.arange(3), combinations]
    shifts = (offsets[:, 0] ^ offsets[:, 1] ^ offsets[:, 2]) % (reference.shape[1])
    evidence = reference.sum(0)[indices[:, None] ^ shifts]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.04)
    losses = []
    for _ in range(steps):
        weights = model()[torch.arange(3), combinations].prod(1)
        loss = -(counts * (evidence @ weights).log()).sum() / len(bits)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite syndrome likelihood")
        optimizer.zero_grad()
        torch.autograd.backward(loss)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return losses
