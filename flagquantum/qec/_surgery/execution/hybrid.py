"""Component-wise stabilizer and matrix product trajectories for the patch VM."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery._arrays import _Bits
from flagquantum.simulation.mps.canonical import sweep_center_left
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.state import MPSState

_Rows = NDArray[np.int64]


def _partition(plan: dict[str, Any]) -> tuple[list[int], list[int]]:
    """A CX can entangle both endpoints even if the T occurs much later."""
    parent = list(range(plan["logical_qubits"]))

    def root(q: int) -> int:
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    for op in plan["operations"]:
        if op["gate"] == "cx":
            a, b = op["wires"]
            parent[root(a)] = root(b)
    magic = {root(op["wires"][0]) for op in plan["operations"] if op["gate"] == "t"}
    groups: dict[int, list[int]] = {}
    for q in range(len(parent)):
        groups.setdefault(root(q), []).append(q)
    # Keep disconnected components contiguous to avoid unnecessary routing.
    stabilizer: list[int] = []
    mps: list[int] = []
    for key, wires in groups.items():
        (mps if key in magic else stabilizer).extend(wires)
    return stabilizer, mps


class _Hybrid:
    """Keep one physical logical trajectory per shot and sample after frame correction."""

    def __init__(
        self, plan: dict[str, Any], shots: int, seed: int, max_bond: int
    ) -> None:
        import stim

        self.clifford, self.tensor = _partition(plan)
        self.index = {
            q: i for group in (self.clifford, self.tensor) for i, q in enumerate(group)
        }
        self.tensor_set = set(self.tensor)
        self.shots = shots
        self.max_bond = max_bond
        self.generator = torch.Generator(device="cpu").manual_seed(seed ^ 0x5EED)
        self.tableaux = []
        if self.clifford:
            for i in range(shots):
                sim = stim.TableauSimulator(seed=(1 << 63) | ((seed + i) % (1 << 63)))
                sim.set_num_qubits(len(self.clifford))
                self.tableaux.append(sim)
        self.mps = (
            MPSState.zero(
                len(self.tensor),
                bsz=shots,
                dtype=torch.complex128,
                config=MPSConfig(max_bond=max_bond, cutoff=1e-13),
            )
            if self.tensor
            else None
        )
        self.peak = int(bool(self.tensor))

    def h(self, q: int) -> None:
        j = self.index[q]
        if q in self.tensor_set:
            assert self.mps is not None
            self.mps.apply_one(
                torch.tensor([[1, 1], [1, -1]], dtype=torch.complex128) / np.sqrt(2), j
            )
        else:
            for sim in self.tableaux:
                sim.h(j)

    def cx(self, q: int, t: int) -> None:
        a, b = self.index[q], self.index[t]
        if q in self.tensor_set:
            assert self.mps is not None
            gate = torch.eye(4, dtype=torch.complex128)[[0, 1, 3, 2]]
            start = len(self.mps.truncation_records)
            self.mps.apply_two_remote(gate, (a, b))
            for record in self.mps.truncation_records[start:]:
                self.peak = max(self.peak, record.kept_rank)
                if not 0 <= record.discarded_weight <= 1e-22:
                    raise CapabilityError(
                        "MPS split lost significant weight. Increase max_bond or simplify the circuit."
                    )
        else:
            for sim in self.tableaux:
                sim.cx(a, b)

    def phase(self, q: int, rows: _Rows, one: _Bits, magic: bool) -> None:
        j = self.index[q]
        if q in self.tensor_set:
            assert self.mps is not None
            gates = torch.eye(2, dtype=torch.complex128).repeat(self.shots, 1, 1)
            angle = np.pi / (4 if magic else 2)
            gates[rows, 1, 1] = torch.from_numpy(
                np.exp(1j * angle * np.where(one, -1, 1))
            )
            self.mps.apply_one(gates, j)
        else:
            if magic:
                raise RuntimeError("T gate reached a stabilizer component")
            for row, bit in zip(rows, one, strict=True):
                sim = self.tableaux[row]
                (sim.s_dag if bit else sim.s)(j)

    def pauli(self, q: int, rows: _Rows, bits: _Bits) -> None:
        if not bits.any():
            return
        j = self.index[q]
        if q in self.tensor_set:
            assert self.mps is not None
            gates = torch.eye(2, dtype=torch.complex128).repeat(self.shots, 1, 1)
            gates[rows[(bits & 1) != 0], 1, 1] = -1
            flip = rows[(bits & 2) != 0]
            gates[flip] = gates[flip].flip(1)
            self.mps.apply_one(gates, j)
        else:
            for k in np.flatnonzero(bits):
                sim = self.tableaux[rows[k]]
                if bits[k] & 1:
                    sim.z(j)
                if bits[k] & 2:
                    sim.x(j)

    def _readout(self, frame: _Bits) -> tuple[_Bits, NDArray[np.float64]]:
        samples = np.empty(frame.T.shape, dtype=np.uint8)
        z = np.empty(frame.T.shape, dtype=np.float64)
        for i, sim in enumerate(self.tableaux):
            sites = range(len(self.clifford))
            z[i, self.clifford] = [sim.peek_z(k) for k in sites]
            samples[i, self.clifford] = sim.measure_many(*sites)
        if self.mps is not None:
            if not torch.allclose(
                self.mps.state_norm(),
                torch.ones(self.shots, dtype=torch.float64),
                rtol=0,
                atol=1e-9,
            ):
                raise RuntimeError("MPS trajectory lost normalization")
            z[:, self.tensor] = self.mps.expectation_z().real.numpy()
            # Start a full batched QR sweep at the right edge. Sampling an
            # invalid center directly can trigger a dense batch rebuild.
            canonical = MPSState(self.mps.tensors, config=self.mps.config)
            sweep_center_left(canonical, 0)
            samples[:, self.tensor] = canonical.sample(1, generator=self.generator)[
                :, 0, :
            ].numpy()
        # Z readout only sees the final X frame.
        flips = frame.T >> 1
        samples ^= flips
        z *= np.where(flips, -1, 1)
        return samples, z

    def result(self, frame: _Bits) -> dict[str, Any]:
        samples, z = self._readout(frame)
        histogram = Counter("".join(map(str, row)) for row in samples)
        return dict(
            sample_counts=dict(histogram),
            one_probabilities=np.clip((1 - z.mean(axis=0)) / 2, 0, 1).tolist(),
            stabilizer_wires=self.clifford,
            mps_wires=self.tensor,
            max_bond=self.max_bond,
            peak_bond=self.peak,
        )
