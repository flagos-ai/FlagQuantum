"""Experimental differentiable batched statevectors on finite product spaces."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.core.ir.mixed import CHANNELS, MixedCircuitIR, MixedGate, RegisterSpec
from flagquantum.core.ir.state_space import ProductStateSpace
from flagquantum.errors import CapabilityError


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
    axes = tuple(i + 1 for i in qudits)
    width = math.prod(state.size(i) for i in axes)
    return state.movedim(axes, tuple(range(1, len(axes) + 1))).reshape(
        state.size(0), width, -1
    )


@dataclass(frozen=True)
class QuditResult:
    """Pure state in qudit order with the first subsystem most significant."""

    _state: torch.Tensor
    batched: bool = False

    @property
    def dimensions(self) -> tuple[int, ...]:
        return tuple(self._state.shape[1:])

    def statevector(self) -> torch.Tensor:
        """Flatten the state without detaching its gradient graph."""
        return self._state.flatten(1) if self.batched else self._state.flatten()

    def probabilities(self, qudits: Sequence[int] | None = None) -> torch.Tensor:
        """Return flat Born probabilities in the requested qudit order."""
        weights = self._state.abs().square()
        probs = (
            weights.flatten(1)
            if qudits is None
            else _rows(weights, _indices(qudits, weights.ndim - 1)).sum(-1)
        )
        return probs if self.batched else probs[0]

    @torch.no_grad()
    def sample(self, shots: int, *, seed: int) -> torch.Tensor:
        """Draw terminal outcomes as a (shots, qudits) matrix of level indices."""
        if type(shots) is not int or shots < 1:
            raise ValueError("shots must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        generator = torch.Generator(device=self._state.device).manual_seed(seed)
        return self.draw(shots, generator=generator)

    @torch.no_grad()
    def draw(
        self, shots: int, *, generator: torch.Generator | None, flat: bool = False
    ) -> torch.Tensor:
        """Draw flat indices or mixed-radix digits using a caller-owned RNG."""
        if type(shots) is not int or shots < 1:
            raise ValueError("shots must be a positive integer")
        return draw_levels(
            self.probabilities(), self.dimensions, shots, generator, flat
        )


@torch.no_grad()
def draw_levels(
    weights: torch.Tensor,
    dims: tuple[int, ...],
    shots: int,
    generator: torch.Generator | None,
    flat: bool = False,
) -> torch.Tensor:
    indices = torch.multinomial(weights, shots, True, generator=generator)
    if flat:
        return indices
    digits = []
    for dim in reversed(dims):
        digits.append(indices % dim)
        indices = indices // dim
    return torch.stack(digits[::-1], dim=-1)


class QuditCircuit:
    """Build local operations on ordered subsystems with a zero-state default.

    >>> from flagquantum.experimental.simulation import QuditCircuit
    >>> circuit = QuditCircuit((2, 3))
    >>> circuit.shift(1)
    >>> circuit.run().sample(1, seed=7).tolist()
    [[0, 1]]
    """

    def __init__(
        self,
        dimensions: Sequence[int],
        *,
        dtype: torch.dtype = torch.complex128,
        batch_size: int = 1,
        device: str = "cpu",
        initial_state: torch.Tensor | None = None,
    ):
        self._space = ProductStateSpace(dimensions)
        if min(self.dimensions) < 2:
            raise ValueError("Each qudit needs at least two levels")
        if dtype not in (torch.complex64, torch.complex128):
            raise ValueError("Expected complex64 or complex128")
        self._dtype = dtype
        self._steps: list[MixedGate] = []
        self._registers: tuple[RegisterSpec, ...] = ()
        self.batch_size = batch_size
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise CapabilityError("Mixed execution supports CPU and CUDA")
        self.initial_state = initial_state
        if not self._space.is_qubit_space:
            self.to_ir()

    @property
    def dimensions(self) -> tuple[int, ...]:
        return self._space.dimensions

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def __len__(self) -> int:
        return len(self._steps)

    def copy(self) -> QuditCircuit:
        other = QuditCircuit(
            self.dimensions,
            dtype=self.dtype,
            batch_size=self.batch_size,
            device=str(self.device),
            initial_state=self.initial_state,
        )
        other._steps = self._steps.copy()
        other._registers = self._registers
        return other

    def to_ir(self, registers: tuple[RegisterSpec, ...] = ()) -> MixedCircuitIR:
        """Snapshot operation order while retaining tensor bindings."""
        return MixedCircuitIR(
            n_wires=len(self.dimensions),
            dimensions=self.dimensions,
            batch_size=self.batch_size,
            device=str(self.device),
            initial_state=self.initial_state,
            registers=registers or self._registers,
            dtype=str(self.dtype).removeprefix("torch."),
            instructions=tuple(self._steps),
        )

    @classmethod
    def from_ir(cls, ir: MixedCircuitIR) -> QuditCircuit:
        ir.validate()
        circuit = cls(
            ir.dimensions,
            dtype=getattr(torch, ir.dtype),
            batch_size=ir.batch_size,
            device=ir.device,
            initial_state=ir.initial_state,
        )
        circuit._registers = ir.registers
        for gate in ir.instructions:
            circuit._append(gate)
        return circuit

    def _append(self, gate: MixedGate) -> None:
        gate.validate(self.dimensions, self.batch_size)
        if gate.name in ("unitary", "controlled_unitary"):
            self._checked_matrix(gate)
        self._steps.append(gate)

    def shift(self, qudit: int) -> None:
        """Increment the level modulo the local dimension."""
        self._append(MixedGate("shift", (qudit,), {}))

    def clock(self, qudit: int) -> None:
        """Multiply level j by exp(2 pi i j / d)."""
        self._append(MixedGate("clock", (qudit,), {}))

    def fourier(self, qudit: int) -> None:
        """Apply the normalized positive-sign discrete Fourier transform."""
        self._append(MixedGate("fourier", (qudit,), {}))

    def sum_gate(self, control: int, target: int) -> None:
        """Add the control level to an equally sized target modulo d."""
        self._append(MixedGate("sum", (control, target), {}))

    def rxy(
        self,
        qudit: int,
        *,
        levels: tuple[int, int],
        theta: float | torch.Tensor,
        phi: float | torch.Tensor = 0.0,
    ) -> None:
        """Rotate two levels around an equatorial axis."""
        self._append(
            MixedGate(
                "rxy", (qudit,), {"levels": tuple(levels), "theta": theta, "phi": phi}
            )
        )

    def unitary(self, matrix: torch.Tensor, qudits: Sequence[int]) -> None:
        """Apply a dense unitary with its first operand most significant."""
        self._append(MixedGate("unitary", tuple(qudits), {}, matrix))

    def append_qubit_gate(self, instruction: Instruction) -> None:
        """Restrict built-in qubit operations to two-level operands."""
        self._append(
            MixedGate(instruction.name, instruction.wires, dict(instruction.params))
        )

    def _checked_matrix(self, gate: MixedGate) -> torch.Tensor:
        if not isinstance(gate.matrix, torch.Tensor):
            raise ValueError("Expected a tensor matrix")
        matrix = gate.matrix.to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            tol = 1e-5 if self.dtype == torch.complex64 else 1e-10
            eye = torch.eye(matrix.shape[0], dtype=self.dtype, device=self.device)
            if not torch.allclose(matrix.mH @ matrix, eye, atol=tol, rtol=0):
                raise ValueError("Matrix must be finite and unitary")
        return matrix

    def _apply(self, gate: MixedGate, rows: torch.Tensor) -> torch.Tensor:
        """Apply one operation to (batch, operand basis, spectator basis)."""
        batch, width, columns = rows.shape
        dim = self.dimensions[gate.targets[0]]
        device = rows.device
        if gate.name == "shift":
            return rows.roll(1, 1)
        if gate.name == "clock":
            levels = torch.arange(dim, dtype=torch.float64, device=device)
            return (
                torch.exp((2j * math.pi / dim) * levels).to(self.dtype)[None, :, None]
                * rows
            )
        if gate.name == "fourier":
            transformed: torch.Tensor = torch.fft.ifft(rows, dim=1, norm="ortho")
            return transformed
        if gate.name == "sum":
            index = torch.arange(width, device=device)
            source = index // dim * dim + (index % dim - index // dim) % dim
            return rows.index_select(1, source)
        if gate.name == "controlled_unitary":
            level = gate.params["control_level"]
            blocks = rows.reshape(batch, dim, -1, columns)
            updated = self._checked_matrix(gate) @ blocks[:, level]
            return blocks.index_copy(
                1, torch.tensor([level], device=device), updated[:, None]
            ).reshape_as(rows)
        if gate.name in ("phase", "rz", "cphase", "givens", "rxy"):
            theta = torch.as_tensor(
                gate.params["theta"], dtype=rows.real.dtype, device=device
            ).reshape(-1, 1)
            if gate.name in ("givens", "rxy"):
                a, b = gate.params["levels"]
                if gate.name == "givens":
                    c, s = theta.cos(), theta.sin()
                    upper, lower = -s, s
                else:
                    half = theta / 2
                    phase = torch.exp(
                        1j
                        * torch.as_tensor(
                            gate.params["phi"], dtype=rows.real.dtype, device=device
                        ).reshape(-1, 1)
                    )
                    c, s = half.cos(), -1j * half.sin()
                    upper, lower = s * phase.conj(), s * phase
                pair = torch.stack(
                    (
                        c * rows[:, a] + upper * rows[:, b],
                        lower * rows[:, a] + c * rows[:, b],
                    ),
                    dim=1,
                )
                return rows.index_copy(1, torch.tensor([a, b], device=device), pair)
            weights = rows.real.new_zeros(width)
            if gate.name == "phase":
                weights[gate.params.get("level", dim - 1)] = 1
            elif gate.name == "rz":
                a, b = gate.params.get("levels", (0, 1))
                weights[a], weights[b] = -0.5, 0.5
            elif "levels" in gate.params:
                a, b = gate.params["levels"]
                weights.reshape(dim, -1)[a, b] = 1
            else:
                ids = torch.arange(width, device=device)
                target = width // dim
                weights = (ids // target) * (ids % target)
            return torch.exp(1j * theta * weights)[:, :, None] * rows
        if gate.name == "unitary":
            return self._checked_matrix(gate) @ rows
        from flagquantum.simulation.gate_matrix import gate_matrix

        value = gate_matrix(gate.as_qubit(), bsz=batch, device=device, dtype=self.dtype)
        return value.reshape(-1, width, width) @ rows

    @property
    def requires_density(self) -> bool:
        return any(g.name in CHANNELS for g in self._steps) or (
            self.initial_state is not None and self.to_ir().density_input
        )

    def execute(self) -> QuditResult:
        """Evolve a batch with a leading sample axis throughout."""
        if self.requires_density:
            raise CapabilityError(
                "No statevector for noisy or mixed input states. Request density_matrix instead"
            )
        if self.batch_size * self._space.dimension * self.dtype.itemsize >= 2**63:
            raise CapabilityError(
                "Qudit state exceeds the addressable tensor storage size"
            )
        if self.initial_state is None:
            state = torch.zeros(
                (self.batch_size, *self.dimensions),
                dtype=self.dtype,
                device=self.device,
            )
            state.flatten(1)[:, 0] = 1
        else:
            self.to_ir()
            state = (
                self.initial_state.to(device=self.device, dtype=self.dtype)
                .expand(self.batch_size, -1)
                .reshape(self.batch_size, *self.dimensions)
            )
        for gate in self._steps:
            gate.validate(self.dimensions, self.batch_size)
            axes = tuple(i + 1 for i in gate.targets)
            if gate.name == "swap":
                state = state.transpose(*axes)
                continue
            front = tuple(range(1, len(axes) + 1))
            moved = state.movedim(axes, front)
            rows = moved.reshape(
                self.batch_size, math.prod(moved.shape[1 : 1 + len(axes)]), -1
            )
            state = self._apply(gate, rows).reshape(moved.shape).movedim(front, axes)
        return QuditResult(state, batched=True)

    def run(self) -> QuditResult:
        """Preserve the experimental single-state interface."""
        return QuditResult(self.execute()._state, batched=self.batch_size != 1)
