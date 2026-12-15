"""Adaptive logical decisions with a detector-conditioned mass bound."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.qec.codes import RotatedSurfaceCode
from flagquantum.qec.decoders._ai.parity_train import ParityTrain, compile_train
from flagquantum.qec.decoders._ai.surface_pairs import (
    hypotheses,
    signatures,
    surface_dem,
)
from flagquantum.qec.dem.model import DemError, DetectorErrorModel

_CPU = torch.device("cpu")


@dataclass(frozen=True)
class AdaptiveResult:
    predictions: torch.Tensor
    refined: torch.Tensor
    coarse: torch.Tensor


class AdaptiveParity:
    """Bound omitted mass by contracting the same DEM without logical labels.

    A pruned nonnegative train lower-bounds each class. A class retaining
    strictly more than half of the exact syndrome mass cannot lose, even
    if all missing paths contribute to the other class.
    """

    def __init__(
        self,
        dem: DetectorErrorModel,
        *,
        bond: int,
        limit: int = 1024,
        device: torch.device = _CPU,
        mixture: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        if type(limit) is not int or type(bond) is not int or not 2 <= bond <= limit:
            raise ValueError("require 2 <= bond <= limit")
        self.full = compile_train(dem, bond=limit, device=device)
        if self.full.truncated:
            raise ValueError(
                "reference bond limit is insufficient for exact refinement"
            )
        self.small = compile_train(dem, bond=bond, device=device)
        marginal = DetectorErrorModel(
            dem.num_detectors,
            1,
            tuple(
                DemError(e.probability, e.detectors) for e in dem.errors if e.detectors
            ),
        )
        self.marginal = compile_train(marginal, bond=limit, device=device)
        if self.marginal.truncated:
            raise ValueError("detector mass calculation requires an untruncated train")
        self.device = device
        if mixture is None:
            mixture = (
                torch.zeros((1, dem.num_detectors), dtype=torch.int8),
                torch.tensor([False]),
                torch.ones(1, dtype=torch.float64),
            )
        shifts, flips, weights = mixture
        if (
            weights.ndim != 1
            or shifts.shape != (len(weights), dem.num_detectors)
            or flips.shape != weights.shape
            or not bool(((shifts == 0) | (shifts == 1)).all())
            or not bool(((flips == 0) | (flips == 1)).all())
            or not bool((weights >= 0).all())
            or not abs(float(weights.double().sum()) - 1) < 1e-9
        ):
            raise ValueError("invalid joint noise mixture")
        self.shifts = shifts.to(device=device, dtype=torch.int8)
        self.flips = flips.to(device=device, dtype=torch.bool)
        self.weights = weights.to(device=device, dtype=torch.float64)
        self.guard = (
            64
            * torch.finfo(torch.float64).eps
            * len(self.full.cores)
            * self.full.peak_bond
        )

    @classmethod
    def from_surface_report(
        cls,
        report: dict[str, Any],
        *,
        bond: int = 24,
        device: torch.device = _CPU,
    ) -> AdaptiveParity:
        """Restore the Phase 11 learned candidate, independent of its deployment gate."""
        code = RotatedSurfaceCode(report["distance"])
        if report["rounds"] != 1:
            raise ValueError("the learned pair report requires a single round")
        dem = surface_dem(code, tuple(report["data_flip"]))
        shifts, flips = hypotheses(
            code, signatures(code, device), report["top_equivalent_pairs"][0]
        )
        weights = torch.tensor(
            report["weights_none_first_second_both"], dtype=torch.float64
        )
        return cls(dem, bond=bond, device=device, mixture=(shifts, flips, weights))

    def _mass(self, train: ParityTrain, bits: torch.Tensor) -> torch.Tensor:
        if (
            len(self.weights) == 1
            and not bool(self.shifts.any())
            and not bool(self.flips.any())
        ):
            return train.contract(bits)
        shifted = (bits[:, None, :] ^ self.shifts).flatten(0, 1)
        values = train.contract(shifted).reshape(len(bits), len(self.weights), 2)
        if train is not self.marginal:
            values = torch.where(self.flips[None, :, None], values.flip(-1), values)
        return (values * self.weights[None, :, None]).sum(1)

    def _inputs(self, bits: torch.Tensor) -> torch.Tensor:
        if (
            bits.ndim != 2
            or bits.shape[1] != len(self.full.cores)
            or not bool(((bits == 0) | (bits == 1)).all())
        ):
            raise ValueError("expected a binary detector batch of the compiled width")
        return bits.to(device=self.device, dtype=torch.int8)

    @torch.no_grad()
    def compressed(self, bits: torch.Tensor) -> torch.Tensor:
        """Decode at fixed bond without refinement or an accuracy guarantee."""
        return self._mass(self.small, self._inputs(bits)).argmax(1)

    @torch.no_grad()
    def exact(self, bits: torch.Tensor) -> torch.Tensor:
        return self._mass(self.full, self._inputs(bits)).argmax(1)

    @torch.no_grad()
    def decode(self, bits: torch.Tensor) -> AdaptiveResult:
        bits = self._inputs(bits)
        lower = self._mass(self.small, bits)
        coarse = lower.argmax(1)
        if not self.small.truncated:
            return AdaptiveResult(
                coarse, torch.zeros_like(coarse, dtype=torch.bool), coarse
            )
        total = self._mass(self.marginal, bits)[:, 0]
        refine = (2 * lower.amax(1) <= total * (1 + self.guard)) | (
            total < torch.finfo(total.dtype).tiny
        )
        predicted = coarse.clone()
        if refine.any():
            predicted[refine] = self._mass(self.full, bits[refine]).argmax(1)
        return AdaptiveResult(predicted, refine, coarse)
