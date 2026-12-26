"""Rank-local measurements for distributed statevector results."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist

from flagquantum.runtime.distributed.scope_state import (
    _collective_enabled,
    _collective_world_size,
    _resolve_process_group,
)

from .errors import FullStateMaterializationError

if TYPE_CHECKING:
    from .forward import TorchDistributedStatevectorResult
    from .models import DistributedStatevectorPlan, StatevectorShardState


class _DistributedMeasurementMixin:
    """Measurement API shared by rank-local distributed statevector results."""

    if TYPE_CHECKING:
        plan: DistributedStatevectorPlan
        shard_state: StatevectorShardState
        logical_to_physical_qubits: tuple[int, ...]

    @property
    def n_qubits(self) -> int:
        return int(self.plan.n_qubits)

    @property
    def bsz(self) -> int:
        return int(self.plan.bsz)

    @property
    def device(self) -> torch.device:
        return self.shard_state.amplitudes.device

    def _logical_to_physical(self) -> tuple[int, ...]:
        mapping = tuple(int(qubit) for qubit in self.logical_to_physical_qubits)
        if sorted(mapping) != list(range(self.n_qubits)):
            raise FullStateMaterializationError(
                "logical_to_physical_qubits is not a permutation of "
                f"{self.n_qubits} qubits: {mapping}"
            )
        return mapping

    def _logical_wire_bits(
        self,
        global_indices: torch.Tensor,
        qubits: Sequence[int],
        mapping: tuple[int, ...],
    ) -> torch.Tensor:
        bits = torch.zeros(
            global_indices.shape,
            dtype=torch.long,
            device=global_indices.device,
        )
        for wire in qubits:
            physical_qubit = mapping[int(wire)]
            bit = (global_indices >> (self.n_qubits - physical_qubit - 1)) & 1
            bits = (bits << 1) | bit
        return bits

    def _storage_indices(self) -> torch.Tensor:
        from .forward import _storage_global_indices

        return _storage_global_indices(
            self.shard_state,
            0,
            int(self.shard_state.shard.local_amplitudes),
            plan=self.plan,
        )

    def _reduce_probability_totals(self, probabilities: torch.Tensor) -> torch.Tensor:
        if self.plan.world_size <= 1:
            return probabilities
        if not _collective_enabled():
            raise FullStateMaterializationError(
                "distributed measurement requires a live fq.distributed scope "
                "or initialized default process group"
            )
        group = _resolve_process_group()
        world_size = _collective_world_size(group)
        if world_size != int(self.plan.world_size):
            raise FullStateMaterializationError(
                f"the process group holds {world_size} ranks but the measurement "
                f"plan was built for {self.plan.world_size}"
            )
        dist.all_reduce(probabilities, op=dist.ReduceOp.SUM, group=group)
        return probabilities

    def marginal_probabilities(self, qubits: Sequence[int]) -> torch.Tensor:
        """Return one joint probability marginal in logical qubit order."""

        normalized = tuple(int(qubit) for qubit in qubits)
        if any(not 0 <= wire < self.n_qubits for wire in normalized):
            raise ValueError(
                f"measurement qubits {normalized!r} are outside a "
                f"{self.n_qubits}-qubit circuit"
            )
        if len(set(normalized)) != len(normalized):
            raise ValueError("measurement qubits must be unique")

        amplitudes = self.shard_state.amplitudes
        local_probabilities = amplitudes.abs().square()
        global_indices = self._storage_indices()
        outcome_indices = self._logical_wire_bits(
            global_indices,
            normalized,
            self._logical_to_physical(),
        )
        marginal = torch.zeros(
            (self.bsz, 1 << len(normalized)),
            dtype=local_probabilities.dtype,
            device=local_probabilities.device,
        )
        marginal.index_add_(1, outcome_indices, local_probabilities)
        return self._reduce_probability_totals(marginal)

    def probabilities(self) -> torch.Tensor:
        """Return the full computational-basis probability distribution."""

        return self.marginal_probabilities(tuple(range(self.n_qubits)))

    def expectation_z(
        self,
        qubits: Sequence[int] | int | None = None,
    ) -> torch.Tensor:
        """Return Z expectations on the requested logical qubits."""

        if qubits is None:
            wires = tuple(range(self.n_qubits))
        elif isinstance(qubits, int):
            wires = (int(qubits),)
        else:
            wires = tuple(int(qubit) for qubit in qubits)
        if any(not 0 <= wire < self.n_qubits for wire in wires):
            raise ValueError(
                f"measurement qubits {wires!r} are outside a "
                f"{self.n_qubits}-qubit circuit"
            )
        if len(set(wires)) != len(wires):
            raise ValueError("measurement qubits must be unique")

        local_probabilities = self.shard_state.amplitudes.abs().square()
        if not wires:
            return torch.zeros(
                (self.bsz, 0),
                dtype=local_probabilities.dtype,
                device=local_probabilities.device,
            )
        global_indices = self._storage_indices()
        mapping = self._logical_to_physical()
        expectations: list[torch.Tensor] = []
        for wire in wires:
            bit = (global_indices >> (self.n_qubits - mapping[wire] - 1)) & 1
            signs = (1 - 2 * bit).to(local_probabilities.dtype)
            expectations.append(local_probabilities @ signs)
        stacked = torch.stack(expectations, dim=-1)
        return self._reduce_probability_totals(stacked)

    def expectation_ps(
        self,
        *,
        z: Sequence[int] | None = None,
        x: Sequence[int] | None = None,
        y: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Return an exact Pauli-product expectation.

        Z products reduce the local basis probabilities. X and Y mix amplitudes
        across ranks, so those requests use the explicit full-state gather path
        and are not part of a rank-local scaling measurement.
        """

        x_wires = tuple(dict.fromkeys(int(wire) for wire in (x or ())))
        y_wires = tuple(dict.fromkeys(int(wire) for wire in (y or ())))
        z_wires = tuple(dict.fromkeys(int(wire) for wire in (z or ())))
        if (
            (set(x_wires) & set(y_wires))
            or (set(x_wires) & set(z_wires))
            or (set(y_wires) & set(z_wires))
        ):
            raise ValueError("A qubit can appear in only one of x, y, or z.")
        all_wires = x_wires + y_wires + z_wires
        if any(not 0 <= wire < self.n_qubits for wire in all_wires):
            raise ValueError(
                f"measurement qubits {all_wires!r} are outside a "
                f"{self.n_qubits}-qubit circuit"
            )
        if x_wires or y_wires:
            from .gather import gather_distributed_statevector

            gathered = gather_distributed_statevector(
                cast("TorchDistributedStatevectorResult", self)
            )
            from flagquantum.circuit import Circuit

            circuit = Circuit(
                n_qubits=self.n_qubits,
                bsz=self.bsz,
                device=gathered.state.device,
                dtype=gathered.state.dtype,
                inputs=gathered.state,
            )
            return circuit.expectation_ps(
                x=x_wires,
                y=y_wires,
                z=z_wires,
            )

        local_probabilities = self.shard_state.amplitudes.abs().square()
        if not z_wires:
            return torch.ones(
                self.bsz,
                dtype=local_probabilities.dtype,
                device=local_probabilities.device,
            )
        global_indices = self._storage_indices()
        mapping = self._logical_to_physical()
        parity = torch.zeros(
            global_indices.shape,
            dtype=torch.long,
            device=global_indices.device,
        )
        for wire in z_wires:
            parity ^= (global_indices >> (self.n_qubits - mapping[wire] - 1)) & 1
        eigenvalues = (1 - 2 * parity).to(local_probabilities.dtype)
        return self._reduce_probability_totals(local_probabilities @ eigenvalues)

    def sample(
        self,
        shots: int = 1,
        *,
        generator: torch.Generator | None = None,
        format: str = "bits",
    ) -> torch.Tensor:
        """Draw computational-basis samples from the distributed result."""

        if format not in {"bits", "index"}:
            raise ValueError("sample format must be 'bits' or 'index'.")
        if type(shots) is not int or shots <= 0:
            raise ValueError("sample shots must be a positive integer")
        probabilities = self.probabilities()
        probabilities = torch.clamp(probabilities, min=0)
        probabilities = probabilities / probabilities.sum(
            dim=-1,
            keepdim=True,
        )
        indices = torch.multinomial(
            probabilities,
            shots,
            replacement=True,
            generator=generator,
        )
        if format == "index":
            return indices
        shifts = torch.arange(
            self.n_qubits - 1,
            -1,
            -1,
            device=self.device,
        )
        return ((indices.unsqueeze(-1) >> shifts) & 1).to(torch.int64)

    def counts(
        self,
        shots: int,
        *,
        generator: torch.Generator | None = None,
        format: str = "bin",
    ) -> list[dict[str | int, int]]:
        """Return batched computational-basis histograms."""

        if format not in ("bin", "int"):
            raise ValueError("counts format must be 'bin' or 'int'.")
        from flagquantum.simulation._sample_counts import _counts_from_indices

        samples = self.sample(
            shots,
            generator=generator,
            format="index",
        )
        return _counts_from_indices(samples, self.n_qubits, format)
