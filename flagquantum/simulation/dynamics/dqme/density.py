"""Conditional density evolution of the encoded hierarchy register."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.errors import ExecutionError
from flagquantum.simulation.numerics.postselection import project_density


@dataclass
class EncodedDensity:
    matrix: torch.Tensor
    anchor: torch.Tensor | None

    @classmethod
    def prepare(cls, initial: torch.Tensor, noisy: bool) -> EncodedDensity:
        state = cls(initial.unsqueeze(-1) * initial.conj().unsqueeze(-2), None)
        if not noisy:
            state.anchor = initial.gather(1, state.pivot()[:, None]).flatten()
        return state

    def pivot(self) -> torch.Tensor:
        return self.matrix.diagonal(dim1=-2, dim2=-1).real.argmax(-1)

    def project(self, ir: CircuitIR) -> torch.Tensor:
        previous = self.matrix
        old = self.pivot()
        self.matrix, probability = project_density(previous, ir)
        if self.anchor is not None:
            # A projector loses global phase. Carry one complex amplitude at
            # the largest population using (K sigma)[new,old] = (Kv)[new] v*[old].
            # The clean LCU block K = a I + b P has at most two entries per row.
            first, *controls, last = ir.instructions
            assert first.matrix is not None and last.matrix is not None
            a, b = first.matrix[:, 0] * last.matrix[0, :]
            row = self.pivot()
            column = row
            factor = torch.ones_like(self.anchor)
            for gate in controls:
                bit = ir.n_wires - 1 - gate.wires[1]
                if gate.name in ("cx", "cy"):
                    column = column ^ (1 << bit)
                if gate.name in ("cy", "cz"):
                    factor = factor * (1 - 2 * ((row >> bit) & 1))
                if gate.name == "cy":
                    factor = factor * (-1j)
            batch = torch.arange(row.numel(), device=row.device)
            entry = (
                a * previous[batch, row, old]
                + b * factor * previous[batch, column, old]
            )
            # Use the new population for magnitude to avoid cumulative roundoff.
            phase = entry * self.anchor
            if (phase.abs() == 0).any():
                raise ExecutionError("lost encoded density phase reference")
            self.anchor = phase / phase.abs() * self.matrix[batch, row, row].real.sqrt()
        return probability

    def vacuum(self, d: int, log_norm: torch.Tensor) -> torch.Tensor:
        if self.anchor is not None:
            batch = torch.arange(self.matrix.size(0), device=self.matrix.device)
            amplitudes = (
                self.matrix[batch, : d * d, self.pivot()] / self.anchor.conj()[:, None]
            )
            return amplitudes * log_norm.exp()[:, None]
        # Mixed states have no unique amplitude vector. Contract with
        # t = |vacuum> vec(I) and report V sigma t / (t† sigma t).
        column = self.matrix[:, : d * d, : d * d : d + 1].sum(-1)
        trace = column[:, :: d + 1].sum(-1).real
        if (
            not torch.isfinite(trace).all()
            or (trace <= torch.finfo(trace.dtype).eps * d).any()
        ):
            raise ExecutionError("insufficient vacuum trace reference for noisy DQME")
        return column / trace[:, None]
