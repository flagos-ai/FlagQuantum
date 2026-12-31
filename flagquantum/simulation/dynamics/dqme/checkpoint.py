"""Continuation data independent of live plans, callbacks and solver objects."""

from __future__ import annotations

import math
from dataclasses import dataclass
from os import PathLike

import torch

from flagquantum.core._register import RegisterLayout

from .evolution import Problem
from .graded import block_count


@dataclass(frozen=True, eq=False)
class HierarchyState:
    """Full hierarchy with the vacuum at blocks[0], optionally followed by batch."""

    time: float
    blocks: torch.Tensor
    dimensions: tuple[int, ...]
    labels: tuple[str, ...]
    max_tier: int
    mode_counts: tuple[int, ...]
    coefficients: tuple[torch.Tensor, torch.Tensor, torch.Tensor]

    fermionic: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        n = sum(self.mode_counts)
        if self.fermionic and (
            len(self.fermionic) != len(self.mode_counts)
            or not any(self.fermionic)
            or any(
                type(f) is not bool or (f and size % 2)
                for size, f in zip(self.mode_counts, self.fermionic, strict=True)
            )
        ):
            raise ValueError("invalid hierarchy checkpoint statistics")
        nf = (
            sum(
                size
                for size, f in zip(self.mode_counts, self.fermionic, strict=True)
                if f
            )
            if self.fermionic
            else 0
        )
        d = math.prod(self.dimensions)
        if (
            not math.isfinite(self.time)
            or not self.dimensions
            or len(self.dimensions) != len(self.labels)
            or any(type(x) is not int or x < 2 for x in self.dimensions)
            or any(type(x) is not int or x < 1 for x in self.mode_counts)
            or type(self.max_tier) is not int
            or self.max_tier < 0
            or bool(n) != bool(self.max_tier)
            or self.blocks.ndim not in (3, 4)
            or self.blocks.shape[-2:] != (d, d)
            or self.blocks.size(0) != block_count(n - nf, nf, self.max_tier)
            or self.blocks.dtype not in (torch.complex64, torch.complex128)
            or not self.blocks.numel()
            or not torch.isfinite(self.blocks).all()
            or len(self.coefficients) != 3
            or any(
                c.shape != (n,)
                or c.dtype != self.blocks.dtype
                or not torch.isfinite(c).all()
                for c in self.coefficients
            )
        ):
            raise ValueError(
                "invalid hierarchy checkpoint shape, coefficients or values"
            )

    def restore(self, layout: RegisterLayout, problem: Problem) -> torch.Tensor:
        """Reject incompatible mode ordering, tensor layout and absolute time."""
        check_time(problem.times, self.time)
        if (
            layout.dimensions != self.dimensions
            or layout.labels != self.labels
            or self.max_tier != problem.max_tier
            or self.fermionic != problem.fermionic
            or self.mode_counts != problem.mode_counts
            or self.blocks.dtype != problem.initial.dtype
            or any(
                not torch.equal(old.to(new.device), new)
                for old, new in zip(
                    self.coefficients, problem.coefficients, strict=True
                )
            )
        ):
            raise ValueError(
                "checkpoint requires matching registers, precision, tier and bath modes"
            )
        return self.blocks.to(problem.initial.device)

    def save(self, path: str | PathLike[str]) -> None:
        """Save an independent CPU snapshot without the model or gradient graph."""

        def copy(t: torch.Tensor) -> torch.Tensor:
            return t.detach().to("cpu", copy=True)

        torch.save(
            dict(
                version=2 if self.fermionic else 1,
                **({"fermionic": self.fermionic} if self.fermionic else {}),
                time=self.time,
                blocks=copy(self.blocks),
                dimensions=self.dimensions,
                labels=self.labels,
                max_tier=self.max_tier,
                mode_counts=self.mode_counts,
                coefficients=tuple(copy(c) for c in self.coefficients),
            ),
            path,
        )

    @classmethod
    def load(cls, path: str | PathLike[str]) -> HierarchyState:
        """Load tensor data from a versioned checkpoint on CPU."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        version = data.pop("version", None) if isinstance(data, dict) else None
        if version not in (1, 2) or (version == 2) != bool(data.get("fermionic")):
            raise ValueError("unsupported hierarchy checkpoint")
        try:
            return cls(**data)
        except (AttributeError, TypeError, OverflowError) as exc:
            raise ValueError("invalid hierarchy checkpoint") from exc


def check_time(times: torch.Tensor, t: float) -> None:
    if not torch.isclose(
        times[0], times.new_tensor(t), rtol=4 * torch.finfo(times.dtype).eps, atol=0
    ):
        raise ValueError("times must start at the checkpoint time")
