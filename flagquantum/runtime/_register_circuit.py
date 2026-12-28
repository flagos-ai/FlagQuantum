"""Addressing and gate routing shared by the Circuit constructor forms."""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch

from ..core._register import Register, RegisterIndex, register_layout
from ..core.ir.mixed import (
    CHANNELS,
    MixedCircuitIR,
    MixedGate,
    RegisterSpec,
    check_layout,
)
from ..core.ir.state_space import ProductStateSpace
from ..core.operators.schema import OPERATOR_ALIASES, OPERATOR_SCHEMAS
from ..core.runtime_config import RuntimeConfig
from ..errors import CapabilityError, ValidationError

if TYPE_CHECKING:
    from ..core._gate_typing import _BuiltinGateMethods
    from ..core.ir.circuit import Instruction
    from ..simulation.qudit import QuditCircuit
    from .results import ExecutionResult
else:
    _BuiltinGateMethods = object

_Builder = TypeVar("_Builder", bound="_RegisterCircuit")


def _count_argument(
    name: str,
    value: Any,
    *,
    minimum: int | None = 1,
    message: str | None = None,
) -> int:
    """Read __index__ counts without coercing floats, strings, or bool.

    NumPy integers and scalar integer tensors are accepted. ``minimum=None``
    permits negative composition powers; ``message`` preserves contract-specific
    refusal text.
    """

    opening = message or f"Circuit {name} must be an integer, got"
    if isinstance(value, bool):
        raise TypeError(f"{opening} {value!r}")
    try:
        count = operator.index(value)
    except TypeError:
        raise TypeError(f"{opening} {value!r}") from None
    if minimum is not None and count < minimum:
        raise ValidationError(f"Circuit {name} must be >= {minimum}, got {count}")
    return count


class _RegisterCircuit(_BuiltinGateMethods):
    """Internal layout and operand handling for the public circuit builder."""

    if TYPE_CHECKING:
        _instructions: list[Instruction]

        @staticmethod
        def _gate_instruction(
            name: str,
            qubits: Iterable[int] | int,
            *,
            n_qubits: int,
            params: Mapping[str, Any] | None,
            matrix: Any | None,
            **kwargs: Any,
        ) -> Instruction: ...

        def __init__(self, **kwargs: Any) -> None: ...
        def run(self, *, outputs: Any, noise_model: Any) -> ExecutionResult: ...
        def probabilities(self) -> torch.Tensor: ...

        def _invalidate_execution_cache(
            self, *, instructions_changed: bool
        ) -> None: ...

    def _init_layout(
        self,
        n_qubits: int | Register | None,
        registers: tuple[Register, ...],
        dimensions: Sequence[int] | None,
        legacy_width: int | None,
        nqubits: int | None,
        bsz: int,
        inputs: torch.Tensor | None,
        config: RuntimeConfig | None,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> tuple[torch.device | str | None, torch.dtype | None]:
        from ..core._qubit_aliases import warn_qubit_alias

        self._registers: tuple[Register, ...] = ()
        self._offsets: dict[Register, int] = {}
        self._qudit: QuditCircuit | None = None
        if isinstance(n_qubits, Register) or registers:
            if not isinstance(n_qubits, Register) or dimensions is not None:
                raise ValidationError(
                    "Pass only registers, a qubit count, or dimensions"
                )
            self._registers = (n_qubits, *registers)
            dimensions, self._offsets = register_layout(self._registers)
            n_qubits = None
        if dimensions is not None:
            if any(value is not None for value in (n_qubits, legacy_width, nqubits)):
                raise ValidationError(
                    "dimensions and qubit counts are mutually exclusive"
                )
            space = ProductStateSpace(dimensions)
            n_qubits = len(space.dimensions)
            if self._registers or not space.is_qubit_space:
                from ..simulation.qudit import QuditCircuit

                if config is not None:
                    raise CapabilityError("Specify mixed device and dtype directly")
                requested = torch.device("cpu" if device is None else device)
                if requested.type not in ("cpu", "cuda"):
                    raise CapabilityError("Mixed execution supports CPU and CUDA")
                if requested.type == "cuda" or requested.index is not None:
                    from ..compute.local import (
                        PlatformUnavailableError,
                        resolve_platform_device,
                    )

                    try:
                        requested = resolve_platform_device(requested)
                    except PlatformUnavailableError as exc:
                        raise CapabilityError(
                            f"CPU or CUDA device {requested} unavailable"
                        ) from exc
                device = str(requested)
                if dtype is None and space.is_qubit_space:
                    from ..core.runtime_config import get_runtime_config

                    dtype = getattr(torch, get_runtime_config().complex_dtype)
                dtype = torch.complex128 if dtype is None else dtype
                self._qudit = QuditCircuit(
                    space.dimensions,
                    dtype=dtype,
                    device=device,
                    batch_size=_count_argument("bsz", bsz),
                    initial_state=inputs,
                )
                self._qudit._registers = self._layout_specs()

        for alias, value in (("n_wires", legacy_width), ("nqubits", nqubits)):
            if value is not None:
                warn_qubit_alias(alias, "n_qubits")
        counts = {
            name: _count_argument(name, value)
            for name, value in (
                ("n_qubits", n_qubits),
                ("n_wires", legacy_width),
                ("nqubits", nqubits),
            )
            if value is not None
        }
        if not counts:
            raise ValidationError(
                "Circuit requires n_qubits (or legacy n_wires/nqubits)."
            )
        if len(set(counts.values())) != 1:
            rendered = ", ".join(f"{name}={value}" for name, value in counts.items())
            raise ValidationError(
                f"Circuit received conflicting qubit counts: {rendered}."
            )
        # Counts are validated; setters need caches that do not exist yet.
        self._n_qubits = next(iter(counts.values()))
        return device, dtype

    @property
    def registers(self) -> tuple[Register, ...]:
        """Registers in declaration order, or an empty tuple for raw dimensions."""
        return self._registers

    @property
    def dimensions(self) -> tuple[int, ...]:
        """Ordered local dimensions, with subsystem zero most significant."""
        return (
            self._qudit.dimensions if self._qudit is not None else (2,) * self._n_qubits
        )

    @property
    def state_space(self) -> ProductStateSpace:
        """Tensor-product ordering shared by qubit and mixed executors."""
        return ProductStateSpace(self.dimensions)

    @property
    def n_subsystems(self) -> int:
        return (
            len(self._qudit.dimensions) if self._qudit is not None else self._n_qubits
        )

    @property
    def dimension(self) -> int:
        """Total Hilbert-space dimension."""

        return (
            self.state_space.dimension
            if self._qudit is not None
            else 1 << self._n_qubits
        )

    @property
    def is_qubit(self) -> bool:
        return self._qudit is None or self.state_space.is_qubit_space

    def index(self, operand: int | RegisterIndex) -> int:
        """Resolve a register reference or validate a global subsystem index."""
        if isinstance(operand, RegisterIndex):
            if operand.register not in self._offsets:
                raise ValidationError("Register does not belong to this circuit")
            return self._offsets[operand.register] + operand.index
        index = _count_argument("index", operand, minimum=0)
        if index >= self.n_subsystems:
            raise ValidationError("Subsystem index outside circuit")
        return index

    def _layout_specs(self) -> tuple[RegisterSpec, ...]:
        return tuple(RegisterSpec(r.size, r.dim, r.name) for r in self._registers)

    def _restore_layout(self, specs: tuple[RegisterSpec, ...]) -> None:
        if specs:
            check_layout(specs, self.dimensions)
            self._registers = tuple(
                Register(r.size, dim=r.dim, name=r.name) for r in specs
            )
            _, self._offsets = register_layout(self._registers)

    @classmethod
    def _from_mixed(
        cls: type[_Builder], ir: MixedCircuitIR, kwargs: dict[str, Any]
    ) -> _Builder:
        from ..simulation.qudit import QuditCircuit

        if kwargs:
            raise CapabilityError("Mixed IR fixes its layout, dtype and device")
        circuit = cls(
            dimensions=ir.dimensions,
            dtype=getattr(torch, ir.dtype),
            bsz=ir.batch_size,
            device=ir.device,
            inputs=ir.initial_state,
        )
        circuit._qudit = QuditCircuit.from_ir(ir)
        circuit._restore_layout(ir.registers)
        return circuit

    def gate(
        self: _Builder,
        name: str,
        qubits: Iterable[int | RegisterIndex] | int | RegisterIndex,
        *,
        params: Mapping[str, Any] | None = None,
        matrix: Any | None = None,
        **kwargs: Any,
    ) -> _Builder:
        if isinstance(qubits, RegisterIndex):
            qubits = self.index(qubits)
        elif isinstance(qubits, Iterable) and not isinstance(
            qubits, (str, bytes, torch.Tensor)
        ):
            qubits = tuple(
                self.index(q) if isinstance(q, RegisterIndex) else q for q in qubits
            )
        resolved = cast("Iterable[int] | int", qubits)
        if self._qudit is not None and matrix is not None:
            if name in OPERATOR_SCHEMAS or name in OPERATOR_ALIASES:
                raise ValidationError(
                    "Use unitary(..., matrix=...) for custom mixed gates"
                )
            if params or kwargs or not isinstance(matrix, torch.Tensor):
                raise ValidationError("Supply only a dense tensor for a qudit unitary")
            axes = (resolved,) if isinstance(resolved, int) else tuple(resolved)
            self._qudit.unitary(matrix, axes)
            return self
        if self._qudit is not None and (
            name in CHANNELS or name in ("phase", "rz", "cphase", "swap")
        ):
            axes = (resolved,) if isinstance(resolved, int) else tuple(resolved)
            if params and set(params) & kwargs.keys():
                raise ValidationError("Repeated gate parameter")
            self._qudit._append(MixedGate(name, axes, {**(params or {}), **kwargs}))
            return self
        instruction = self._gate_instruction(
            name,
            resolved,
            n_qubits=self.n_subsystems,
            params=params,
            matrix=matrix,
            **kwargs,
        )
        if self._qudit is not None:
            self._qudit.append_qubit_gate(instruction)
            return self
        self._instructions.append(instruction)
        self._invalidate_execution_cache(instructions_changed=True)
        return self

    def kraus(
        self: _Builder, *targets: int | RegisterIndex, operators: Sequence[torch.Tensor]
    ) -> _Builder:
        """Apply a trace-preserving channel in the given mixed target order."""
        if self._qudit is None:
            raise CapabilityError("Use NoiseModel for custom qubit channels")
        return self.gate("kraus", targets, operators=tuple(operators))

    def dephasing(
        self: _Builder, target: int | RegisterIndex, probability: float | torch.Tensor
    ) -> _Builder:
        """Completely dephase one site with the given probability."""
        if self._qudit is None:
            return self.phase_flip(target, probability / 2)
        return self.gate("dephasing", target, probability=probability)

    def _mixed_density(self, noise_model: Any = None) -> torch.Tensor:
        from ..core.measurement import density_matrix

        return self.run(
            outputs=density_matrix(), noise_model=noise_model
        ).density_matrix

    def _mixed_sample(
        self, shots: int, generator: torch.Generator | None, format: str
    ) -> torch.Tensor:
        from ..simulation.qudit import draw_levels

        if format not in {"bits", "index", "levels"}:
            raise ValidationError("Expected levels or index sampling")
        if type(shots) is not int or shots < 1:
            raise ValidationError("shots must be a positive integer")
        return draw_levels(
            self.probabilities(), self.dimensions, shots, generator, format == "index"
        )

    def givens(
        self: _Builder,
        target: int | RegisterIndex,
        *,
        levels: tuple[int, int],
        theta: float | torch.Tensor,
    ) -> _Builder:
        """Apply a real plane rotation with first column (cos theta, sin theta)."""

        if self._qudit is not None:
            self._qudit._append(
                MixedGate(
                    "givens", (self.index(target),), {"theta": theta, "levels": levels}
                )
            )
            return self
        return self.rxy(target, levels=levels, theta=2 * theta, phi=math.pi / 2)

    def controlled_unitary(
        self: _Builder,
        control: int | RegisterIndex,
        target: int | RegisterIndex,
        *,
        matrix: torch.Tensor,
        control_level: int = 1,
    ) -> _Builder:
        """Apply a target unitary only when the control occupies control_level."""
        axes = (self.index(control), self.index(target))
        gate = MixedGate(
            "controlled_unitary", axes, {"control_level": control_level}, matrix
        )
        if self._qudit is not None:
            self._qudit._append(gate)
            return self
        gate.validate(self.dimensions)
        eye = torch.eye(2, dtype=matrix.dtype, device=matrix.device)
        if not torch.allclose(matrix.mH @ matrix, eye):
            raise ValidationError("Expected a unitary matrix")
        blocks = (eye, matrix) if control_level else (matrix, eye)
        zero = torch.zeros_like(eye)
        upper = torch.cat((blocks[0], zero), dim=1)
        lower = torch.cat((zero, blocks[1]), dim=1)
        return self.gate("any", axes, matrix=torch.cat((upper, lower)))

    def shift(self: _Builder, qudit: int | RegisterIndex) -> _Builder:
        """Increment a subsystem level modulo its dimension."""
        i = self.index(qudit)
        if self._qudit is None:
            return self.x(i)
        self._qudit.shift(i)
        return self

    def clock(self: _Builder, qudit: int | RegisterIndex) -> _Builder:
        """Apply the generalized Z gate."""
        i = self.index(qudit)
        if self._qudit is None:
            return self.z(i)
        self._qudit.clock(i)
        return self

    def fourier(self: _Builder, qudit: int | RegisterIndex) -> _Builder:
        """Apply the positive-sign local Fourier transform."""
        i = self.index(qudit)
        if self._qudit is None:
            return self.h(i)
        self._qudit.fourier(i)
        return self

    def sum_gate(
        self: _Builder, control: int | RegisterIndex, target: int | RegisterIndex
    ) -> _Builder:
        """Add the control to a distinct target of the same dimension."""
        a, b = self.index(control), self.index(target)
        if self._qudit is None:
            return self.cx(a, b)
        self._qudit.sum_gate(a, b)
        return self

    def rxy(
        self: _Builder,
        qudit: int | RegisterIndex,
        *,
        levels: tuple[int, int],
        theta: float | torch.Tensor,
        phi: float | torch.Tensor = 0.0,
    ) -> _Builder:
        """Rotate two levels through theta radians about an equatorial axis."""
        i = self.index(qudit)
        if self._qudit is None:
            if levels not in ((0, 1), (1, 0)):
                raise ValidationError("Qubit levels must be (0, 1) or (1, 0)")
            angle = phi if levels == (0, 1) else -phi
            return self.rz(i, -angle).rx(i, theta).rz(i, angle)
        self._qudit.rxy(i, levels=levels, theta=theta, phi=phi)
        return self
