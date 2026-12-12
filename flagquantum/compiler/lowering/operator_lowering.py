"""Immutable operator-lowering capability registry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from flagquantum.core.ir.circuit import CircuitIR, ensure_circuit_ir
from flagquantum.core.operators.schema import (
    OPERATOR_SCHEMAS,
    OperatorSchema,
    canonical_opcode,
)

BACKENDS = (
    "pytorch",
    "jax",
    "mps",
    "tensor_network",
    "qasm",
    "qcis",
    "qir",
    "provider",
)


class UnsupportedLoweringError(ValueError):
    """Raised before execution when a backend lacks an opcode lowering."""


@dataclass(frozen=True)
class LoweringCapability:
    backend: str
    opcode: str
    strategy: str
    implementation: str
    supported: bool = True
    reason: str = ""


@dataclass(frozen=True)
class OperatorLoweringRegistry:
    schemas: Mapping[str, OperatorSchema] = field(
        default_factory=lambda: OPERATOR_SCHEMAS
    )
    capabilities: Mapping[tuple[str, str], LoweringCapability] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "schemas", MappingProxyType(dict(self.schemas)))
        object.__setattr__(
            self, "capabilities", MappingProxyType(dict(self.capabilities))
        )

    def with_operator(self, schema: OperatorSchema) -> "OperatorLoweringRegistry":
        opcode = str(schema.opcode).lower()
        if opcode in self.schemas:
            raise ValueError(f"operator schema {opcode!r} is already registered")
        updated = dict(self.schemas)
        updated[opcode] = schema
        return replace(self, schemas=updated)

    def with_capability(
        self,
        *,
        backend: str,
        opcode: str,
        strategy: str,
        implementation: str,
        supported: bool = True,
        reason: str = "",
    ) -> "OperatorLoweringRegistry":
        normalized_backend = str(backend).lower()
        if normalized_backend not in BACKENDS:
            raise ValueError(f"unknown lowering backend {backend!r}")
        normalized_opcode = canonical_opcode(opcode)
        if normalized_opcode not in self.schemas:
            raise ValueError(f"unknown operator schema {opcode!r}")
        updated = dict(self.capabilities)
        updated[(normalized_backend, normalized_opcode)] = LoweringCapability(
            backend=normalized_backend,
            opcode=normalized_opcode,
            strategy=str(strategy),
            implementation=str(implementation),
            supported=bool(supported),
            reason=str(reason),
        )
        return replace(self, capabilities=updated)

    def capability(self, backend: str, opcode: str) -> LoweringCapability | None:
        return self.capabilities.get((str(backend).lower(), canonical_opcode(opcode)))

    def validate(
        self, backend: str, opcodes: Sequence[str]
    ) -> tuple[LoweringCapability, ...]:
        normalized_backend = str(backend).lower()
        missing = []
        resolved = []
        for opcode in opcodes:
            canonical = canonical_opcode(opcode)
            capability = self.capability(normalized_backend, canonical)
            if capability is None or not capability.supported:
                detail = (
                    capability.reason if capability is not None else "not registered"
                )
                missing.append(f"{canonical} ({detail})")
            else:
                resolved.append(capability)
        if missing:
            raise UnsupportedLoweringError(
                f"backend {normalized_backend!r} cannot lower: {', '.join(missing)}"
            )
        return tuple(resolved)

    def validate_ir(self, backend: str, program: Any) -> tuple[LoweringCapability, ...]:
        ir: CircuitIR = ensure_circuit_ir(program)
        return self.validate(backend, tuple(item.name for item in ir.instructions))

    def manifest(self) -> dict[str, Any]:
        return {
            "backends": {
                backend: {
                    "supported": tuple(
                        sorted(
                            opcode
                            for (
                                item_backend,
                                opcode,
                            ), capability in self.capabilities.items()
                            if item_backend == backend and capability.supported
                        )
                    ),
                    "unsupported": tuple(
                        sorted(
                            opcode
                            for opcode in self.schemas
                            if not (
                                (capability := self.capability(backend, opcode))
                                and capability.supported
                            )
                        )
                    ),
                }
                for backend in BACKENDS
            }
        }


def _builtin_registry() -> OperatorLoweringRegistry:
    registry = OperatorLoweringRegistry(schemas=OPERATOR_SCHEMAS)
    qcis_supported = {
        "i",
        "x",
        "y",
        "z",
        "h",
        "s",
        "sdg",
        "t",
        "tdg",
        "sx",
        "sxdg",
        "rx",
        "ry",
        "rz",
        "phase",
        "u1",
        "u2",
        "u3",
        "cx",
        "cy",
        "cz",
        "swap",
        "iswap",
        "iswapdg",
        "ch",
        "csx",
        "csxdg",
        "dcx",
        "ecr",
        "rxx",
        "ryy",
        "rzz",
        "ccx",
    }
    for backend in BACKENDS:
        for opcode, schema in registry.schemas.items():
            supported = schema.unitary
            strategy = "native"
            implementation = f"flagquantum.{backend}.{opcode}"
            reason = ""
            if backend == "qcis":
                supported = opcode in qcis_supported
                strategy = "decomposition"
                implementation = "flagquantum.compiler.formats.qcis._decompose"
                reason = "no QCIS decomposition" if not supported else ""
            elif backend == "qasm":
                strategy = "serialization"
                implementation = "flagquantum.compiler.openqasm.emit_openqasm"
                reason = (
                    "channels require provider-specific lowering"
                    if not supported
                    else ""
                )
            elif backend == "qir":
                strategy = "lowering"
                implementation = "flagquantum.compiler.qir.emit_qir"
                reason = (
                    "channels require provider-specific lowering"
                    if not supported
                    else ""
                )
            elif backend == "provider":
                strategy = "serialization"
                reason = (
                    "channels require provider-specific lowering"
                    if not supported
                    else ""
                )
            elif schema.channel:
                supported = backend == "pytorch"
                strategy = "kraus"
                implementation = "flagquantum.simulation.density_matrix"
                reason = (
                    "channel lowering not implemented for this backend"
                    if not supported
                    else ""
                )
            registry = registry.with_capability(
                backend=backend,
                opcode=opcode,
                strategy=strategy,
                implementation=implementation,
                supported=supported,
                reason=reason,
            )
    return registry


DEFAULT_LOWERING_REGISTRY = _builtin_registry()


def validate_lowering(
    program: Any,
    backend: str,
    *,
    registry: OperatorLoweringRegistry = DEFAULT_LOWERING_REGISTRY,
) -> tuple[LoweringCapability, ...]:
    return registry.validate_ir(backend, program)


def require_static_gate_program(program: Any, *, language: str) -> CircuitIR:
    """Refuse a program whose semantics a static gate text cannot carry.

    :func:`validate_lowering` answers whether every opcode has a lowering. This
    answers the other half of the same question: whether the *instruction
    metadata* and the requested outputs are things a linear gate listing can
    express. A text language that emits one gate after another can carry
    neither a classical condition nor a runtime-dependent choice, so a program
    with either one is refused by index and opcode rather than emitted with the
    condition dropped, which would silently change what it computes.

    ``language`` names the emitter in the refusal, so a caller learns which
    target could not represent the instruction.
    """

    ir = ensure_circuit_ir(program)
    for index, instruction in enumerate(ir.instructions):
        metadata = instruction.metadata
        if (
            instruction.name in {"measure", "reset"}
            or metadata.get("is_dynamic")
            or metadata.get("is_channel")
            or "conditions" in metadata
            or "condition_clauses" in metadata
        ):
            raise UnsupportedLoweringError(
                f"{language} cannot represent instruction {index} "
                f"({instruction.name!r})."
            )
        if instruction.matrix is not None:
            raise UnsupportedLoweringError(
                f"{language} cannot represent the arbitrary matrix of "
                f"instruction {index} ({instruction.name!r})."
            )
    if ir.observables:
        raise UnsupportedLoweringError(
            f"{language} cannot represent observable expectations."
        )
    return ir


__all__ = [
    "BACKENDS",
    "DEFAULT_LOWERING_REGISTRY",
    "LoweringCapability",
    "OperatorLoweringRegistry",
    "UnsupportedLoweringError",
    "require_static_gate_program",
    "validate_lowering",
]
