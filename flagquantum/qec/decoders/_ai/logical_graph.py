"""Offline neural belief propagation for independent spacetime DEMs."""

from __future__ import annotations

import torch
from torch import nn

from flagquantum.qec.decoders._ai.predecoder import Predecoder


class LogicalGraph(nn.Module):
    """Learn damped parity messages and predict logical flips directly.

    A variable is one DEM mechanism. Each detector factor connects the
    mechanisms incident on its spacetime site, including readout faults
    spanning consecutive rounds. Only graph structure and priors are fixed.
    """

    others: torch.Tensor
    detectors: torch.Tensor
    edges: torch.Tensor
    boundary: torch.Tensor
    prior_llr: torch.Tensor

    def __init__(self, source: Predecoder, depth: int = 5) -> None:
        super().__init__()
        if type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        if source.logical.shape[0] != 1 or not source.logical.any():
            raise ValueError("requires one visible logical observable")
        detectors, edges = source.h.nonzero(as_tuple=True)
        self.dem_text = source.dem_text
        self.width = source.h.shape[0]
        # For each directed incidence, gather all other inputs at its factor.
        neighbors = [
            ((detectors == detector) & (edges != edge)).nonzero().flatten()
            for detector, edge in zip(detectors, edges, strict=True)
        ]
        self.register_buffer(
            "others",
            nn.utils.rnn.pad_sequence(
                neighbors, batch_first=True, padding_value=len(edges)
            ),
        )
        self.register_buffer("detectors", detectors)
        self.register_buffer("edges", edges)
        self.register_buffer("boundary", source.logical[0].nonzero().flatten())
        self.register_buffer("prior_llr", -source.prior.logit())
        self.log_gain = nn.Parameter(torch.zeros(depth))
        self.damping = nn.Parameter(torch.full((depth,), -1.5))
        self.log_temperature = nn.Parameter(torch.zeros(()))

    def edge_llr(self, bits: torch.Tensor) -> torch.Tensor:
        """Return log odds of no fault in original DEM column order."""
        if (
            bits.ndim != 2
            or bits.shape[1] != self.width
            or not bool(((bits == 0) | (bits == 1)).all())
        ):
            raise ValueError("expected binary detector batch with matching width")
        sign = 1 - 2 * bits[:, self.detectors].float()
        incoming = torch.zeros_like(sign)
        posterior = self.prior_llr.expand(len(bits), -1)
        for gain, damping in zip(self.log_gain, self.damping, strict=True):
            # Exclude the destination's own message to avoid immediate feedback.
            outgoing = posterior[:, self.edges] - incoming
            padded = nn.functional.pad((outgoing / 2).tanh(), (0, 1), value=1.0)
            product = padded[:, self.others].prod(-1)
            update = 2 * sign * product.clamp(-0.999999, 0.999999).atanh()
            incoming = torch.lerp(gain.exp() * update, incoming, damping.sigmoid())
            posterior = self.prior_llr.expand(len(bits), -1).index_add(
                1, self.edges, incoming
            )
        return posterior

    def forward(self, bits: torch.Tensor) -> torch.Tensor:
        """Return log odds of logical one given the observed detector bits."""
        posterior = self.edge_llr(bits)
        # Approximate logical parity by the product of marginal spin means.
        spin = (posterior[:, self.boundary] / 2).tanh().prod(1, keepdim=True)
        return -2 * spin.clamp(-0.999999, 0.999999).atanh() / self.log_temperature.exp()

    @torch.no_grad()
    def decode(self, bits: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self(bits)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite logical prediction")
        return (logits > 0).to(torch.int8)


def fit_logical(
    model: LogicalGraph, source: Predecoder, *, steps: int, batch_size: int, seed: int
) -> list[float]:
    """Optimize observable cross entropy using the MLP's same seeded stream."""
    if any(type(x) is not int or x < 1 for x in (steps, batch_size)):
        raise ValueError("positive steps and batch size required")
    if model.dem_text != source.dem_text:
        raise ValueError("training DEM differs from graph")
    generator = torch.Generator(device=source.prior.device).manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    model.train()
    for _ in range(steps):
        sample = source.sample(batch_size, generator).sample
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(sample.detectors), sample.observables.float()
        )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite logical loss")
        optimizer.zero_grad()
        torch.autograd.backward(loss)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return losses
