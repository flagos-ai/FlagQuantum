"""Locate one extra X-pair mechanism from one-round Z-memory records."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import torch
from torch import nn

from flagquantum.qec.codes import RotatedSurfaceCode
from flagquantum.qec.decoders._ai.parity_train import ParityTrain, compile_train
from flagquantum.qec.dem.model import DemError, DetectorErrorModel


def surface_dem(
    code: RotatedSurfaceCode, rates: tuple[float, ...]
) -> DetectorErrorModel:
    """After XOR of initial and terminal checks, only data X faults remain."""
    checks = [c.stabilizer.z_qubits for c in code.checks if c.stabilizer.z_qubits]
    logical = code.logical_observables[0].z_qubits
    errors = tuple(
        DemError(
            p,
            tuple(i for i, support in enumerate(checks) if wire in support),
            (0,) if wire in logical else (),
        )
        for wire, p in zip(code.data_qubits, rates, strict=True)
    )
    return DetectorErrorModel(len(checks), 1, errors)


def fold(records: torch.Tensor, width: int) -> torch.Tensor:
    if records.ndim != 2 or records.shape[1] != 2 * width:
        raise ValueError("expected two equal detector layers")
    if not bool(((records == 0) | (records == 1)).all()):
        raise ValueError("expected binary detector records")
    return records[:, :width].to(torch.int8) ^ records[:, width:].to(torch.int8)


def signatures(code: RotatedSurfaceCode, device: torch.device) -> torch.Tensor:
    checks = [c.stabilizer.z_qubits for c in code.checks if c.stabilizer.z_qubits]
    return torch.tensor(
        [[int(w in check) for check in checks] for w in code.data_qubits],
        dtype=torch.int8,
        device=device,
    )


def discover(
    records: torch.Tensor, signs: torch.Tensor, rates: tuple[float, ...]
) -> tuple[list[tuple[int, int]], float]:
    """Match excess single- and two-detector parity moments to pair signatures.

    For any parity probe touching a burst an odd number of times, the
    calibrated spin expectation is multiplied by (1 - 2p). Estimate p by
    least squares, then return every pair indistinguishable by syndrome.
    """
    device = records.device
    n = records.shape[1]
    if not len(records) or signs.shape != (len(rates), n):
        raise ValueError("expected nonempty calibrated detector records")
    x = 1 - 2 * records.double()
    a, b = torch.triu_indices(n, n, offset=1, device=device)
    observed = torch.cat((x.mean(0), (x.T @ x)[a, b] / len(x)))
    probes = torch.cat((signs, signs[:, a] ^ signs[:, b]), dim=1)
    p = torch.tensor(rates, dtype=torch.float64, device=device)
    expected = torch.exp(torch.log1p(-2 * p) @ probes.double())
    pairs = list(combinations(range(len(rates)), 2))
    left, right = torch.tensor(pairs, device=device).T
    design = (probes[left] ^ probes[right]) * expected
    projection = (design @ (expected - observed)).clamp_min(0)
    norm = design.square().sum(1).clamp_min(1e-15)
    best = int((projection.square() / norm).argmax())
    same = (design == design[best]).all(1).nonzero().flatten().tolist()
    return [pairs[i] for i in same], float(projection[best] / (2 * norm[best]))


def hypotheses(
    code: RotatedSurfaceCode, signs: torch.Tensor, pair: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    a, b = pair
    logical = code.logical_observables[0].z_qubits
    shifts = torch.stack(
        (torch.zeros_like(signs[a]), signs[a], signs[b], signs[a] ^ signs[b])
    )
    flips = torch.tensor(
        [False, a in logical, b in logical, (a in logical) != (b in logical)],
        device=signs.device,
    )
    return shifts, flips


def likelihoods(
    train: ParityTrain, bits: torch.Tensor, shifts: torch.Tensor, flips: torch.Tensor
) -> torch.Tensor:
    """Return the two logical masses under each exclusive extra fault."""
    values = torch.stack([train.contract(bits ^ shift) for shift in shifts], 1)
    return torch.where(flips[None, :, None], values.flip(-1), values)


def fit_pair(
    train: ParityTrain,
    bits: torch.Tensor,
    shifts: torch.Tensor,
    flips: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    """Fit a four-class softmax model from detector evidence only."""
    device = bits.device
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        network = (
            nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
            .double()
            .to(device)
        )
    features = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        dtype=torch.float64,
        device=device,
    )
    offset = features.sum(1).clamp_max(1) * 5
    inputs, counts = torch.unique(bits, dim=0, return_counts=True)
    evidence = likelihoods(train, inputs, shifts, flips).sum(2)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.05)
    for _ in range(150):
        weights = (network(features).flatten() - offset).softmax(0)
        loss = -(counts * (evidence @ weights).log()).sum() / len(bits)
        if not torch.isfinite(loss):
            raise ValueError("zero or nonfinite detector evidence")
        optimizer.zero_grad()
        torch.autograd.backward(loss)
        optimizer.step()
    logits: torch.Tensor = network(features)
    return (logits.detach().flatten() - offset).softmax(0)


def score(
    bits: torch.Tensor,
    truth: torch.Tensor,
    reference: ParityTrain,
    compressed: ParityTrain,
    shifts: torch.Tensor,
    flips: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Compare unmodified, learned full and learned compressed predictions."""
    indices = torch.arange(bits.shape[1], device=bits.device)
    keys = (bits.long() << indices).sum(1)
    ids, inverse = torch.unique(keys, return_inverse=True)
    unique = ((ids[:, None] >> indices) & 1).to(torch.int8)
    full = likelihoods(reference, unique, shifts, flips)
    small = likelihoods(compressed, unique, shifts, flips)
    masses = (full * weights[None, :, None]).sum(1)
    approx = (small * weights[None, :, None]).sum(1)
    if not bool((masses.sum(1) > 0).all()):
        raise ValueError("full contraction failed to cover the observed syndrome")
    uncovered = approx.sum(1) == 0
    first = full[:, 0].argmax(1)[inverse]
    second = masses.argmax(1)[inverse]
    third = torch.where(uncovered, masses.argmax(1), approx.argmax(1))[inverse]
    base = first != truth.flatten()
    exact = second != truth.flatten()
    trial = third != truth.flatten()
    return torch.stack(
        [
            x.sum()
            for x in (
                base,
                exact,
                trial,
                base & ~trial,
                ~base & trial,
                second != third,
                uncovered[inverse],
                base & ~exact,
                ~base & exact,
            )
        ]
    )


class SurfacePolicy:
    """Restore a fixed policy from a trusted surface study report."""

    def __init__(self, report: dict[str, Any], *, device: torch.device) -> None:
        code = RotatedSurfaceCode(report["distance"])
        self.enabled = report["enabled"]
        dem = surface_dem(code, tuple(report["data_flip"]))
        self.width = dem.num_detectors
        self.reference = compile_train(
            dem, bond=report["reference_bond"], device=device
        )
        if abs(self.reference.retained_mass - 1) > 1e-10:
            raise ValueError("incomplete reference")
        self.small = compile_train(dem, bond=report["compressed_bond"], device=device)
        self.shifts, self.flips = hypotheses(
            code, signatures(code, device), report["top_equivalent_pairs"][0]
        )
        self.weights = torch.tensor(
            report["weights_none_first_second_both"], dtype=torch.float64, device=device
        )
        if (
            self.weights.shape != (4,)
            or not bool((self.weights >= 0).all())
            or abs(float(self.weights.sum()) - 1) > 1e-9
        ):
            raise ValueError("invalid joint probabilities")

    @torch.no_grad()
    def decode(self, records: torch.Tensor) -> torch.Tensor:
        """Apply the validated policy to a batch of raw detector records."""
        bits = fold(records, self.width).to(self.weights.device)
        if not self.enabled:
            return self.reference.contract(bits).argmax(1, keepdim=True)
        masses = (
            likelihoods(self.small, bits, self.shifts, self.flips)
            * self.weights[None, :, None]
        ).sum(1)
        missing = masses.sum(1) == 0
        if missing.any():
            masses[missing] = (
                likelihoods(self.reference, bits[missing], self.shifts, self.flips)
                * self.weights[None, :, None]
            ).sum(1)
        return masses.argmax(1, keepdim=True)
