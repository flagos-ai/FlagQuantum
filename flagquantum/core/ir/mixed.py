"""CircuitIR 2.0 for ordered finite products containing higher local levels."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from flagquantum.core.operators.schema import OPERATOR_SCHEMAS

from .circuit import (
    CircuitIR,
    Instruction,
    IRSerializationError,
    IRValidationError,
    _decode_value,
    _encode_value,
)
from .state_space import ProductStateSpace


@dataclass(frozen=True)
class RegisterSpec:
    """An ordered partition entry, separate from builder object identity."""

    size: int
    dim: int
    name: str | None

    def as_dict(self) -> dict[str, Any]:
        return {"size": self.size, "dim": self.dim, "name": self.name}


def check_layout(layout: Sequence[RegisterSpec], dims: tuple[int, ...]) -> None:
    names: set[str] = set()
    offset = 0
    for reg in layout:
        if (
            type(reg.size) is not int
            or reg.size < 1
            or type(reg.dim) is not int
            or reg.dim < 2
        ):
            raise IRValidationError("Invalid register size or dimension")
        if reg.name is not None:
            if (
                not isinstance(reg.name, str)
                or not reg.name.strip()
                or reg.name in names
            ):
                raise IRValidationError("Invalid or duplicate register name")
            names.add(reg.name)
        stop = offset + reg.size
        if stop > len(dims) or any(d != reg.dim for d in dims[offset:stop]):
            raise IRValidationError("Register layout disagrees with dimensions")
        offset = stop
    if layout and offset != len(dims):
        raise IRValidationError("Incomplete register layout")


def scalar(value: Any, batch_size: int | None = None) -> None:
    if type(value) in (int, float) and math.isfinite(value):
        return
    if (
        hasattr(value, "is_floating_point")
        and value.is_floating_point()
        and value.device.type in ("cpu", "cuda")
        and (
            value.ndim == 0 or (batch_size is not None and value.shape == (batch_size,))
        )
        and value.detach().isfinite().all().item()
    ):
        return
    raise IRValidationError("Expected a finite real scalar or an angle per batch item")


CHANNELS = frozenset(
    {
        "kraus",
        "amplitude_damping",
        "dephasing",
        "depolarizing",
        "bit_flip",
        "phase_flip",
    }
)


def _validate_channel(gate: MixedGate, sizes: tuple[int, ...], batch_size: int) -> None:
    if gate.matrix is not None:
        raise IRValidationError("Channels use parameters, not a gate matrix")
    params = gate.params
    if gate.name == "kraus":
        from flagquantum.core.operators.channels import KrausChannel

        if set(params) != {"operators"} or not isinstance(params["operators"], tuple):
            raise IRValidationError("Expected a tuple of Kraus operators")
        KrausChannel("kraus", params["operators"], dimensions=sizes)
        return
    if len(sizes) != 1 or (gate.name in ("bit_flip", "phase_flip") and sizes[0] != 2):
        raise IRValidationError("Invalid channel dimensions")
    if gate.name == "amplitude_damping":
        levels = params.get("levels", (1, 0))
        if (
            set(params) not in ({"gamma"}, {"gamma", "levels"})
            or not isinstance(levels, tuple)
            or len(levels) != 2
            or levels[0] == levels[1]
            or any(type(i) is not int or not 0 <= i < sizes[0] for i in levels)
        ):
            raise IRValidationError("Expected distinct source and destination levels")
        p = params["gamma"]
    else:
        if set(params) != {"probability"}:
            raise IRValidationError("Expected a channel probability")
        p = params["probability"]
    scalar(p, batch_size)
    invalid = (
        not 0 <= p <= 1 if type(p) in (float, int) else ((p < 0) | (p > 1)).any().item()
    )
    if invalid:
        raise IRValidationError("Channel probabilities must be in [0, 1]")


def _validate_density(x: Any) -> None:
    import torch

    with torch.no_grad():
        rho = x.detach().to(torch.complex128)
        if not torch.isfinite(rho).all() or not torch.allclose(
            rho, rho.mH, atol=1e-6, rtol=0
        ):
            raise IRValidationError("Expected finite Hermitian density matrices")
        if ((rho.diagonal(dim1=-2, dim2=-1).sum(-1) - 1).abs() > 1e-6).any() or (
            torch.linalg.eigvalsh(rho) < -1e-6
        ).any():
            raise IRValidationError(
                "Density matrices must be positive semidefinite with unit trace"
            )


@dataclass(frozen=True)
class MixedGate(Instruction):
    """One operation in operand order, retaining live tensors until encoding."""

    def __post_init__(self) -> None:
        # The enclosing product space supplies the arity and dimension checks.
        if self.metadata or type(self.name) is not str:
            raise IRValidationError("Invalid mixed instruction fields")

    @property
    def targets(self) -> tuple[int, ...]:
        return self.wires

    def validate(self, dims: tuple[int, ...], batch_size: int = 1) -> None:
        axes = self.targets
        if (
            not axes
            or any(type(i) is not int or not 0 <= i < len(dims) for i in axes)
            or len(set(axes)) != len(axes)
        ):
            raise IRValidationError("Invalid or duplicate mixed gate targets")
        sizes = tuple(dims[i] for i in axes)
        if self.name in CHANNELS:
            _validate_channel(self, sizes, batch_size)
            return
        if self.name in ("unitary", "controlled_unitary"):
            controlled = self.name == "controlled_unitary"
            if controlled:
                level = self.params.get("control_level")
                if (
                    len(axes) != 2
                    or set(self.params) != {"control_level"}
                    or type(level) is not int
                    or not 0 <= level < sizes[0]
                ):
                    raise IRValidationError("Invalid control level or operands")
            width = sizes[-1] if controlled else math.prod(sizes)
            if (
                (self.params and not controlled)
                or self.matrix is None
                or getattr(self.matrix, "shape", None) != (width, width)
                or self.matrix.device.type not in ("cpu", "cuda")
            ):
                raise IRValidationError("Invalid local unitary shape or device")
            return
        if self.matrix is not None:
            raise IRValidationError("Only unitary carries a matrix")
        if self.name in ("phase", "rz", "cphase"):
            pair = self.name == "cphase"
            key = "level" if self.name == "phase" else "levels"
            if len(axes) != (2 if pair else 1) or set(self.params) not in (
                {"theta"},
                {"theta", key},
            ):
                raise IRValidationError("Invalid phase operands")
            scalar(self.params["theta"], batch_size)
            if key in self.params:
                levels = (self.params[key],) if key == "level" else self.params[key]
                bounds = sizes * 2 if self.name == "rz" else sizes
                if (
                    not isinstance(levels, tuple)
                    or len(levels) != len(bounds)
                    or any(
                        type(i) is not int or not 0 <= i < d
                        for i, d in zip(levels, bounds, strict=True)
                    )
                    or (self.name == "rz" and levels[0] == levels[1])
                ):
                    raise IRValidationError("Invalid phase levels")
            return
        if self.name in ("rxy", "givens"):
            keys = (
                {"levels", "theta", "phi"}
                if self.name == "rxy"
                else {"levels", "theta"}
            )
            if len(axes) != 1 or set(self.params) != keys:
                raise IRValidationError("Invalid RXY operands")
            levels = self.params["levels"]
            if (
                not isinstance(levels, tuple)
                or len(levels) != 2
                or levels[0] == levels[1]
                or any(type(i) is not int or not 0 <= i < sizes[0] for i in levels)
            ):
                raise IRValidationError("Invalid RXY levels")
            scalar(self.params["theta"], batch_size)
            if self.name == "rxy":
                scalar(self.params["phi"], batch_size)
        elif self.name in ("shift", "clock", "fourier", "sum", "swap"):
            count = 2 if self.name in ("sum", "swap") else 1
            if self.params or len(axes) != count or len(set(sizes)) != 1:
                raise IRValidationError("Invalid generalized gate dimensions or arity")
        else:
            schema = OPERATOR_SCHEMAS.get(self.name)
            if not schema or not schema.unitary or any(d != 2 for d in sizes):
                raise IRValidationError(
                    "Expected a built-in unitary on two-level operands"
                )
            for value in self.params.values():
                scalar(value, batch_size)
            self.as_qubit()

    def as_qubit(self) -> Instruction:
        return Instruction(self.name, self.targets, dict(self.params))

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "targets": list(self.targets),
            "params": _encode_value(self.params),
            "matrix": _encode_value(self.matrix),
        }


@dataclass(frozen=True, kw_only=True)
class MixedCircuitIR(CircuitIR):
    """A versioned product-space circuit with an explicit subsystem layout."""

    instructions: tuple[MixedGate, ...]
    dimensions: tuple[int, ...]
    registers: tuple[RegisterSpec, ...] = ()
    version: str = "2.0"
    batch_size: int = 1
    device: str = "cpu"
    initial_state: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "dimensions", tuple(self.dimensions))
        object.__setattr__(self, "instructions", tuple(self.instructions))
        object.__setattr__(self, "registers", tuple(self.registers))
        object.__setattr__(self, "shape", (self.batch_size, math.prod(self.dimensions)))
        self.validate()

    @property
    def dimension(self) -> int:
        """Number of amplitudes, including layouts too large for execution."""
        return self.shape[1]

    @property
    def density_input(self) -> bool:
        shape = getattr(self.initial_state, "shape", None)
        d = self.dimension
        return shape == (self.batch_size, d, d) or (
            self.batch_size != d and shape == (d, d)
        )

    @property
    def requires_density(self) -> bool:
        return self.density_input or any(g.name in CHANNELS for g in self.instructions)

    @property
    def state_bytes(self) -> int:
        """Storage of a batch in the automatically selected representation."""
        return (
            self.batch_size
            * self.dimension
            * (self.dimension if self.requires_density else 1)
            * (8 if self.dtype == "complex64" else 16)
        )

    def validate(self) -> MixedCircuitIR:
        space = ProductStateSpace(self.dimensions)
        if (
            (space.is_qubit_space and not self.registers)
            or min(space.dimensions) < 2
            or type(self.n_wires) is not int
            or self.n_wires != len(self.dimensions)
        ):
            raise IRValidationError(
                "CircuitIR 2.0 requires a register layout or a higher-dimensional subsystem"
            )
        if (
            self.version != "2.0"
            or self.dtype not in ("complex64", "complex128")
            or self.metadata
            or self.observables
            or self.measurements
        ):
            raise IRValidationError("Unsupported mixed circuit fields")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise IRValidationError("Expected a positive batch size")
        if not isinstance(self.device, str) or not re.fullmatch(
            r"cpu|cuda(?::(?:0|[1-9][0-9]*))?", self.device
        ):
            raise IRValidationError("Expected cpu, cuda or cuda:N")
        if self.initial_state is not None:
            x = self.initial_state
            if (
                (
                    not self.density_input
                    and getattr(x, "shape", None) not in ((self.dimension,), self.shape)
                )
                or x.device.type not in ("cpu", "cuda")
                or not (x.is_complex() or x.is_floating_point())
            ):
                raise IRValidationError(
                    "Expected floating or complex amplitudes (D,) or (B,D), or density matrices (D,D) or (B,D,D)"
                )
            if self.density_input:
                _validate_density(x)
            else:
                norms = x.detach().abs().square().sum(-1)
                if not ((norms - 1).abs() <= 1e-5).all().item():
                    raise IRValidationError("Every initial state must have unit norm")
        check_layout(self.registers, self.dimensions)
        for gate in self.instructions:
            if not isinstance(gate, MixedGate):
                raise IRValidationError("Expected a mixed gate record")
            gate.validate(self.dimensions, self.batch_size)
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "kind": "flagquantum.circuit_ir",
            "version": "2.0",
            "dimensions": list(self.dimensions),
            **({"batch_size": self.batch_size} if self.batch_size != 1 else {}),
            **({"device": self.device} if self.device != "cpu" else {}),
            **(
                {"initial_state": _encode_value(self.initial_state)}
                if self.initial_state is not None
                else {}
            ),
            "registers": [r.as_dict() for r in self.registers],
            "dtype": self.dtype,
            "instructions": [g.as_dict() for g in self.instructions],
        }


def read_mixed(payload: Mapping[str, Any]) -> MixedCircuitIR:
    """Require the exact canonical data model, including nested tensor tags."""
    try:
        if (
            not isinstance(payload["dimensions"], (list, tuple))
            or not isinstance(payload["registers"], (list, tuple))
            or not isinstance(payload["instructions"], (list, tuple))
        ):
            raise IRValidationError(
                "Dimensions, registers and instructions must be arrays"
            )
        dims = tuple(payload["dimensions"])
        registers = tuple(RegisterSpec(**r) for r in payload["registers"])
        gates = []
        for row in payload["instructions"]:
            if set(row) != {"name", "targets", "params", "matrix"}:
                raise IRValidationError("Unexpected mixed instruction fields")
            if not isinstance(row["params"], Mapping) or not isinstance(
                row["name"], str
            ):
                raise IRValidationError("Invalid mixed gate fields")
            gates.append(
                MixedGate(
                    row["name"],
                    tuple(row["targets"]),
                    {key: _decode_value(value) for key, value in row["params"].items()},
                    _decode_value(row["matrix"]),
                )
            )
        ir = MixedCircuitIR(
            n_wires=len(dims),
            dimensions=dims,
            batch_size=payload.get("batch_size", 1),
            device=payload.get("device", "cpu"),
            initial_state=_decode_value(payload.get("initial_state")),
            registers=registers,
            dtype=payload["dtype"],
            instructions=tuple(gates),
        )
        if json.dumps(ir.to_dict(), sort_keys=True, allow_nan=False) != json.dumps(
            dict(payload), sort_keys=True, allow_nan=False
        ):
            raise IRValidationError("Noncanonical mixed circuit fields")
        return ir
    except (
        KeyError,
        AttributeError,
        TypeError,
        ValueError,
        RuntimeError,
        OverflowError,
    ) as exc:
        raise IRSerializationError(f"Invalid mixed CircuitIR: {exc}") from exc
