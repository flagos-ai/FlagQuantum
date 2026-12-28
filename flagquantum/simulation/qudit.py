"""Experimental differentiable CPU statevectors on finite product spaces."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.core.ir.state_space import ProductStateSpace
from flagquantum.errors import CapabilityError, ValidationError


def _indices(values: Sequence[int], size: int) -> tuple[int, ...]:
    items = tuple(values)
    if (
        not items
        or any(type(i) is not int or not 0 <= i < size for i in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError("Expected distinct, in-range indices in a nonempty sequence")
    return items


def _rows(state: torch.Tensor, qudits: tuple[int, ...]) -> torch.Tensor:
    """Group selected axes in operand order, leaving spectators as columns."""
    width = math.prod(state.shape[i] for i in qudits)
    return state.movedim(qudits, tuple(range(len(qudits)))).reshape(width, -1)


@dataclass(frozen=True)
class QuditResult:
    """Pure state in qudit order with the first subsystem most significant."""

    _state: torch.Tensor

    @property
    def dimensions(self) -> tuple[int, ...]:
        return tuple(self._state.shape)

    def statevector(self) -> torch.Tensor:
        """Flatten the state without detaching its gradient graph."""
        return self._state.flatten()

    def probabilities(self, qudits: Sequence[int] | None = None) -> torch.Tensor:
        """Return flat Born probabilities in the requested qudit order."""
        weights = self._state.abs().square()
        if qudits is None:
            return weights.flatten()
        return _rows(weights, _indices(qudits, weights.ndim)).sum(dim=1)

    @torch.no_grad()
    def sample(self, shots: int, *, seed: int) -> torch.Tensor:
        """Draw terminal outcomes as a (shots, qudits) matrix of level indices."""
        if type(shots) is not int or shots < 1:
            raise ValueError("shots must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return self.draw(shots, generator=generator)

    @torch.no_grad()
    def draw(
        self, shots: int, *, generator: torch.Generator | None, flat: bool = False
    ) -> torch.Tensor:
        """Draw flat indices or mixed-radix digits using a caller-owned RNG."""
        if type(shots) is not int or shots < 1:
            raise ValueError("shots must be a positive integer")
        indices = torch.multinomial(
            self.probabilities(), shots, True, generator=generator
        )
        if flat:
            return indices
        digits = []
        for dim in reversed(self.dimensions):
            digits.append(indices % dim)
            indices = indices // dim
        return torch.stack(digits[::-1], dim=1)


class QuditCircuit:
    """Build local operations on ordered subsystems and run from the zero state.

    >>> from flagquantum.experimental.simulation import QuditCircuit
    >>> circuit = QuditCircuit((2, 3))
    >>> circuit.shift(1)
    >>> circuit.run().sample(1, seed=7).tolist()
    [[0, 1]]
    """

    def __init__(
        self, dimensions: Sequence[int], *, dtype: torch.dtype = torch.complex128
    ):
        self._space = ProductStateSpace(dimensions)
        if min(self.dimensions) < 2:
            raise ValueError("Each qudit needs at least two levels")
        if dtype not in (torch.complex64, torch.complex128):
            raise ValueError("Expected complex64 or complex128")
        self._dtype = dtype
        self._steps: list[
            tuple[tuple[int, ...], Callable[[torch.Tensor], torch.Tensor]]
        ] = []

    @property
    def dimensions(self) -> tuple[int, ...]:
        """Local dimensions in decreasing order of basis significance."""
        return self._space.dimensions

    def _dim(self, qudit: int) -> int:
        _indices((qudit,), len(self.dimensions))
        return self.dimensions[qudit]

    def shift(self, qudit: int) -> None:
        """Increment the level modulo the local dimension."""
        self._dim(qudit)
        self._steps.append(((qudit,), lambda rows: rows.roll(1, 0)))

    def clock(self, qudit: int) -> None:
        """Multiply level j by exp(2 pi i j / d)."""
        dim = self._dim(qudit)
        levels = torch.arange(dim, dtype=torch.float64, device="cpu")
        phase = torch.exp((2j * math.pi / dim) * levels).to(self._dtype)
        self._steps.append(((qudit,), lambda rows: phase[:, None] * rows))

    def fourier(self, qudit: int) -> None:
        """Apply the normalized positive-sign discrete Fourier transform."""
        self._dim(qudit)
        self._steps.append(
            ((qudit,), lambda rows: torch.fft.ifft(rows, dim=0, norm="ortho"))
        )

    def sum_gate(self, control: int, target: int) -> None:
        """Add the control level to an equally sized target modulo d."""
        dim = self._dim(control)
        if control == target or dim != self._dim(target):
            raise ValueError("SUM requires distinct qudits of equal dimension")
        # Gather from the inverse permutation, avoiding a d^2 by d^2 matrix.
        index = torch.arange(dim * dim, device="cpu")
        source = index // dim * dim + (index % dim - index // dim) % dim
        self._steps.append(
            ((control, target), lambda rows: rows.index_select(0, source))
        )

    def rxy(
        self,
        qudit: int,
        *,
        levels: tuple[int, int],
        theta: float | torch.Tensor,
        phi: float | torch.Tensor = 0.0,
    ) -> None:
        """Rotate an ordered pair about cos(phi) X + sin(phi) Y by theta radians."""
        dim = self._dim(qudit)
        a, b = _indices(levels, dim)
        real = torch.float64 if self._dtype == torch.complex128 else torch.float32

        def scalar(value: float | torch.Tensor) -> torch.Tensor:
            if isinstance(value, torch.Tensor):
                if (
                    value.device.type != "cpu"
                    or value.ndim
                    or not value.is_floating_point()
                ):
                    raise ValueError("Expected a real floating-point CPU scalar")
            elif type(value) not in (int, float):
                raise TypeError("Expected a real angle")
            angle = torch.as_tensor(value, dtype=real, device="cpu")
            if not torch.isfinite(angle):
                raise ValueError("Angles must be finite")
            return angle

        scalar(theta)
        scalar(phi)

        def rotate(rows: torch.Tensor) -> torch.Tensor:
            half = scalar(theta) / 2
            phase = torch.exp(1j * scalar(phi))
            c, s = half.cos(), -1j * half.sin()
            pair = torch.stack(
                (
                    c * rows[a] + s * phase.conj() * rows[b],
                    s * phase * rows[a] + c * rows[b],
                )
            )
            return rows.index_copy(0, torch.tensor([a, b], device="cpu"), pair)

        self._steps.append(((qudit,), rotate))

    def unitary(self, matrix: torch.Tensor, qudits: Sequence[int]) -> None:
        """Apply a dense CPU unitary with its first operand most significant."""
        axes = _indices(qudits, len(self.dimensions))
        size = math.prod(self.dimensions[i] for i in axes)

        def checked() -> torch.Tensor:
            if matrix.device.type != "cpu" or matrix.shape != (size, size):
                raise ValueError(f"Expected a {size} by {size} CPU matrix")
            gate = matrix.to(self._dtype)
            with torch.no_grad():
                tol = 1e-5 if self._dtype == torch.complex64 else 1e-10
                identity = torch.eye(size, dtype=self._dtype, device="cpu")
                if not torch.allclose(gate.mH @ gate, identity, atol=tol, rtol=0):
                    raise ValueError("Matrix must be finite and unitary")
            return gate

        checked()
        self._steps.append((axes, lambda rows: checked() @ rows))

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def __len__(self) -> int:
        return len(self._steps)

    def copy(self) -> QuditCircuit:
        """Copy the operation sequence, retaining live tensor bindings."""
        other = QuditCircuit(self.dimensions, dtype=self._dtype)
        other._steps = self._steps.copy()
        return other

    def append_qubit_gate(self, instruction: Instruction) -> None:
        """Use the existing gate matrix rules on two-level operands only."""
        from flagquantum.simulation.gate_matrix import gate_matrix

        axes = _indices(instruction.wires, len(self.dimensions))
        if any(self.dimensions[i] != 2 for i in axes):
            raise ValidationError(f"{instruction.name} requires two-level operands")
        width = 2 ** len(axes)

        def matrix() -> torch.Tensor:
            value = gate_matrix(instruction, bsz=1, device="cpu", dtype=self._dtype)
            if value.shape not in ((width, width), (1, width, width)):
                raise ValidationError(
                    "Batched qubit gates are unavailable on mixed circuits"
                )
            return value.reshape(width, width)

        matrix()
        self._steps.append((axes, lambda rows: matrix() @ rows))

    def run(self) -> QuditResult:
        """Evaluate the current parameters from the all-zero product state."""
        if self._space.dimension * self._dtype.itemsize >= 2**63:
            raise CapabilityError(
                "Qudit state exceeds the addressable tensor storage size"
            )
        state = torch.zeros(self.dimensions, dtype=self._dtype, device="cpu")
        state.flatten()[0] = 1
        for qudits, apply in self._steps:
            front = tuple(range(len(qudits)))
            shape = state.movedim(qudits, front).shape
            state = apply(_rows(state, qudits)).reshape(shape).movedim(front, qudits)
        return QuditResult(state)
