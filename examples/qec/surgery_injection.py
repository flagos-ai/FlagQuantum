"""Logical T injection by exact contraction of a sampled Clifford surgery branch."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import sqrt
from typing import TYPE_CHECKING

import torch

from examples.qec import surgery_phase
from examples.qec.encoded_surgery import _CODE, _logical, _product
from examples.qec.surgery_sequence import _append, _Frame

if TYPE_CHECKING:
    import stim

_DTYPE = torch.complex128
_I = torch.eye(2, dtype=_DTYPE)
_X = torch.tensor([[0, 1], [1, 0]], dtype=_DTYPE)
_Z = torch.diag(torch.tensor([1, -1], dtype=_DTYPE))
_PAULIS = (_I, _X, 1j * _X @ _Z, _Z)


@dataclass(frozen=True)
class _Pauli:
    """A resolved logical correction, with physical state X^x Z^z |logical>."""

    x: bool = False
    z: bool = False

    @classmethod
    def resolve(cls, frame: _Frame, block: int, records: list[bool]) -> _Pauli:
        """Resolve symbolic record parities before the non-Clifford boundary."""
        return cls(
            bool(sum(records[i] for i in frame.x[block]) % 2),
            bool(sum(records[i] for i in frame.z[block]) % 2),
        )

    def matrix(self) -> torch.Tensor:
        return (_X if self.x else _I) @ (_Z if self.z else _I)


@dataclass(frozen=True)
class _Branch:
    """An unnormalized map before removing the outgoing logical Pauli frame."""

    readout: int
    corrected_bit: int
    apply_s: bool
    incoming: _Pauli
    outgoing: _Pauli
    operator: torch.Tensor
    target_x: bool
    control_z: bool

    def logical(self) -> torch.Tensor:
        """Undo physical X^x Z^z in reverse order."""
        return self.outgoing.matrix().mH @ self.operator @ self.incoming.matrix()


def _references(seed: int) -> stim.TableauSimulator:
    """Entangle logical data and resource inputs with references 30 and 31."""
    import stim

    generators = []
    for base, ref in ((0, 30), (18, 31)):
        for check in _CODE.stabilizers:
            axis = "X" if check.x_qubits else "Z"
            support = tuple(base + i for i in check.x_qubits or check.z_qubits)
            generators.append(stim.PauliString(_product(axis, support)))
        for axis in ("X", "Z"):
            generators.append(stim.PauliString(f"{axis}{ref}*" + _logical(base, axis)))
    generators.extend(stim.PauliString(f"Z{i}") for i in (*range(9, 18), 27, 28, 29))
    sim = stim.TableauSimulator(seed=seed)
    sim.set_state_from_stabilizers(generators)
    return sim


def _amplitudes(sim: stim.TableauSimulator) -> torch.Tensor:
    """Reconstruct the pure three-qubit Choi vector in output, data, resource order."""
    import stim

    operators = []
    for x, z in ((_logical(0, "X"), _logical(0, "Z")), ("X30", "Z30"), ("X31", "Z31")):
        a, b = stim.PauliString(x), stim.PauliString(z)
        operators.append((stim.PauliString(34), a, 1j * a * b, b))
    density = torch.zeros((8, 8), dtype=_DTYPE)
    for i, j, k in product(range(4), repeat=3):
        observable = operators[0][i] * operators[1][j] * operators[2][k]
        sign = sim.peek_observable_expectation(observable)
        if sign:
            density += (
                sign * torch.kron(torch.kron(_PAULIS[i], _PAULIS[j]), _PAULIS[k]) / 8
            )
    # A pure density matrix column fixes a common phase for all input amplitudes.
    column = density[:, int(density.diagonal().real.argmax())]
    vector = column / column.norm()
    if not torch.allclose(
        density, torch.outer(vector, vector.conj()), atol=1e-12, rtol=0
    ):
        raise ValueError("branch is not a pure logical map")
    return vector.reshape(2, 2, 2)


def _instrument(
    magic: torch.Tensor,
    *,
    incoming: _Pauli = _Pauli(),
    seed: int = 42,
    phase_fault: bool = False,
    verified: bool = True,
) -> tuple[_Branch, ...]:
    """Enumerate both raw Z outcomes on a shared noiseless surgery trajectory."""
    import stim

    magic = magic.to(device="cpu", dtype=_DTYPE)
    if (
        magic.shape != (2,)
        or not torch.isfinite(magic).all()
        or abs(magic.norm().item() - 1) > 1e-7
    ):
        raise ValueError("expected one normalized logical resource state")
    magic = magic / magic.norm()
    sim = _references(seed)
    circuit = stim.Circuit()
    frame = _append(circuit, _Frame(), 0, 0)
    sim.do(circuit)
    records = sim.current_measurement_record()
    target_x = _Pauli.resolve(frame, 1, records).x
    data_z = _Pauli.resolve(frame, 0, records).z
    parity = stim.PauliString(_logical(18, "Z"))
    if sim.peek_observable_expectation(parity) != 0:
        raise RuntimeError("expected both resource readout branches")
    branches = []
    for raw in (0, 1):
        branch = sim.copy()
        branch.postselect_observable(parity, desired_value=bool(raw))
        bits = branch.measure_many(*range(18, 27))
        if sum(bits[:3]) % 2 != raw:
            raise RuntimeError("resource readout parity mismatch")
        bit = raw ^ target_x
        apply_s = bool(bit ^ incoming.x)
        if apply_s and verified:
            if not surgery_phase._apply(
                branch,
                surgery_phase._preparation(phase_fault=phase_fault),
                surgery_phase._transfer(),
            ):
                raise ValueError("Y resource rejected before data interaction")
        elif apply_s:
            # Compute logical Z parity, phase its odd sector, then uncompute.
            branch.do(stim.Circuit("CX 0 2 1 2\nS 2"))
            if phase_fault:
                branch.z(2)
            branch.do(stim.Circuit("CX 1 2 0 2"))
        for check in _CODE.stabilizers:
            axis = "X" if check.x_qubits else "Z"
            support = check.x_qubits or check.z_qubits
            if (
                branch.peek_observable_expectation(
                    stim.PauliString(_product(axis, support))
                )
                != 1
            ):
                raise RuntimeError("injection left the data code space")
        # Two Bell inputs give a factor 2, conditioning on raw removes sqrt(2).
        operator = sqrt(2) * torch.einsum("oij,j->oi", _amplitudes(branch), magic)
        # For pending X and bit zero, S T = Z T-dagger. Retain that extra Z.
        pending_z = incoming.z ^ data_z ^ (incoming.x and not bit)
        outgoing = _Pauli(incoming.x, pending_z)
        branches.append(
            _Branch(raw, bit, apply_s, incoming, outgoing, operator, target_x, data_z)
        )
    return tuple(branches)


def _magic() -> torch.Tensor:
    return torch.tensor([1, (1 + 1j) / sqrt(2)], dtype=_DTYPE) / sqrt(2)


def main() -> None:
    """Check an injected T on plus for all incoming frames."""
    plus = torch.ones(2, dtype=_DTYPE) / sqrt(2)
    for x, z in product((False, True), repeat=2):
        for branch in _instrument(_magic(), incoming=_Pauli(x, z), seed=5 if x else 0):
            state = branch.logical() @ plus
            probability = state.norm().square().item()
            fidelity = abs(torch.vdot(_magic(), state).item()) ** 2 / probability
            print(
                f"frame={int(x)}{int(z)} raw={branch.readout} "
                f"m={branch.corrected_bit} S={int(branch.apply_s)} "
                f"out={int(branch.outgoing.x)}{int(branch.outgoing.z)} "
                f"probability={probability:.6f} fidelity={fidelity:.12f}"
            )
            if abs(probability - 0.5) > 1e-12 or abs(fidelity - 1) > 1e-12:
                raise RuntimeError("T injection failed")


if __name__ == "__main__":
    main()
