"""Built-in Kraus channel specifications."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import product
from math import exp, fsum, prod, sqrt
from types import MappingProxyType
from typing import Any
from typing import get_type_hints as _class_type_hints

import torch

from flagquantum.core.ir.circuit import _normalize_angle
from flagquantum.core.runtime_config import get_runtime_config
from flagquantum.errors import ValidationError

from .schema import canonical_opcode, get_operator_schema


def _as_probability(value: float | torch.Tensor, name: str) -> torch.Tensor:
    """Read one probability or rate, refusing anything outside ``[0, 1]``.

    ``ValidationError`` is a ``ValueError``, so the class keeps the contract this
    helper has always had for a caller that catches ``ValueError`` while putting
    the failure in the category the errors module reserves for a bad user value.
    """

    tensor = torch.as_tensor(value)
    if tensor.numel() != 1:
        raise ValidationError(f"{name} must be a scalar probability.")
    if bool(torch.any(tensor < 0)) or bool(torch.any(tensor > 1)):
        raise ValidationError(f"{name} must be between 0 and 1.")
    return tensor


def _complex_dtype(dtype: torch.dtype | None = None) -> torch.dtype:
    return dtype or getattr(torch, get_runtime_config().complex_dtype)


def _real_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.complex128 else torch.float32


def _pauli_basis(
    *,
    dtype: torch.dtype,
    device: torch.device | str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the one-qubit Pauli basis owned by the noise model."""

    return (
        torch.tensor(((1, 0), (0, 1)), dtype=dtype, device=device),
        torch.tensor(((0, 1), (1, 0)), dtype=dtype, device=device),
        torch.tensor(((0, -1j), (1j, 0)), dtype=dtype, device=device),
        torch.tensor(((1, 0), (0, -1)), dtype=dtype, device=device),
    )


_UNITARY_TOLERANCE = 1e-6


def _scaled_unitary(
    matrix: torch.Tensor, tolerance: float = _UNITARY_TOLERANCE
) -> float | None:
    """Return the non-negative scale ``k`` with ``matrix == k * U``, or ``None``.

    ``U`` is unitary exactly when ``matrix.mH @ matrix`` is one non-negative real
    scalar times the identity, and that scalar is then ``k ** 2``. Requiring the
    *whole* Gram matrix to be that scalar is stricter than reading its first
    entry, and the strictness is the point: a matrix whose Gram matrix is
    ``diag(1, 4)`` passes a first-entry test and is not a scaled unitary, so
    accepting it would put a non-unitary branch into a mixture whose name and
    whose sampling both promise unitaries.

    The zero matrix is the scale ``0`` rather than a refusal. It is what a
    probability of exactly zero reads as once a factory has taken its square
    root, so a channel at the edge of its parameter range — every depolarizing
    channel at ``p = 1``, every bit flip at ``p = 0`` — would otherwise be called
    a general channel for a reason that says nothing about the channel.
    """

    if not bool(torch.any(matrix)):
        return 0.0
    gram = matrix.mH @ matrix
    if not bool(torch.all(torch.isfinite(gram))):
        return None
    diagonal = torch.diagonal(gram)
    if bool(torch.any(torch.abs(gram - torch.diag(diagonal)) > tolerance)):
        return None
    reference = float(torch.real(diagonal[0]))
    if reference <= 0.0:
        return None
    if bool(torch.any(torch.abs(diagonal - reference) > tolerance)):
        return None
    return sqrt(reference)


@dataclass(frozen=True)
class UnitaryMixture:
    """A channel written as a probability distribution over unitary operators.

    The distinction this type carries is executable rather than descriptive: each
    branch of the mixture is a pure unitary, so a branch can be sampled and
    applied as an error without holding a dense state for the channel. A general
    trace-preserving channel has no such reading, and the sampler that needs one
    has to fall back to a trajectory ensemble or a density matrix.

    ``probabilities`` is a real tensor and ``unitaries[i]`` fires with
    ``probabilities[i]``. A Kraus operator that is the zero matrix carries
    probability zero, so it is not a branch and is not returned here: the pair
    stays one probability per unitary, and no returned entry is a zero matrix
    that the name would misdescribe.
    """

    probabilities: torch.Tensor
    unitaries: tuple[torch.Tensor, ...]

    def __post_init__(self) -> None:
        if len(self.unitaries) != int(self.probabilities.numel()):
            raise ValueError(
                "a unitary mixture needs one probability per unitary, got "
                f"{int(self.probabilities.numel())} probabilities and "
                f"{len(self.unitaries)} unitaries"
            )


@dataclass(frozen=True)
class KrausChannel:
    """A completely-positive trace-preserving channel represented by Kraus ops."""

    name: str
    kraus: tuple[torch.Tensor, ...]
    parameters: tuple[tuple[str, str | float], ...] = ()
    dimensions: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("channel name must be non-empty")
        if not self.kraus:
            raise ValueError("Kraus channel must contain at least one operator")
        first = self.kraus[0]
        if not isinstance(first, torch.Tensor) or first.ndim != 2:
            raise ValueError("Kraus operators must be rank-2 tensors")
        if first.shape[0] != first.shape[1]:
            raise ValueError("Kraus operators must be square")
        size = int(first.shape[0])
        if self.dimensions is not None:
            if (
                not isinstance(self.dimensions, tuple)
                or not self.dimensions
                or any(type(d) is not int or d < 2 for d in self.dimensions)
                or prod(self.dimensions) != size
            ):
                raise ValueError("Kraus dimensions must match the operator shape")
        elif size <= 0 or size & (size - 1):
            raise ValueError("Kraus operator dimension must be a positive power of two")
        for op in self.kraus:
            if not isinstance(op, torch.Tensor) or op.shape != first.shape:
                raise ValueError("all Kraus operators must have the same square shape")
            if not bool(torch.isfinite(op).all()):
                raise ValueError("Kraus operators must contain only finite values")
        check_dtype = torch.complex128
        effect = torch.zeros((size, size), dtype=check_dtype)
        for op in self.kraus:
            checked = op.detach().to(device="cpu", dtype=check_dtype)
            effect += checked.mH @ checked
        identity = torch.eye(size, dtype=check_dtype)
        if not torch.allclose(effect, identity, atol=1e-6, rtol=1e-6):
            error = float(torch.max(torch.abs(effect - identity)).item())
            raise ValueError(
                "Kraus operators must define a trace-preserving channel; "
                f"max completeness error={error:.3e}"
            )

    @property
    def n_qubits(self) -> int:
        if self.dimensions is not None and any(d != 2 for d in self.dimensions):
            raise ValueError("A higher-dimensional channel has no qubit count")
        size = int(self.kraus[0].shape[-1])
        return size.bit_length() - 1

    def to(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> "KrausChannel":
        out_dtype = _complex_dtype(dtype)
        return KrausChannel(
            self.name,
            tuple(op.to(device=device, dtype=out_dtype) for op in self.kraus),
            self.parameters,
            self.dimensions,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a versioned, device-independent channel specification."""

        matrices = []
        for op in self.kraus:
            values = op.detach().to(device="cpu", dtype=torch.complex128)
            matrices.append(
                [
                    [[float(value.real), float(value.imag)] for value in row]
                    for row in values
                ]
            )
        return {
            "schema": "flagquantum.kraus_channel.v1",
            "name": self.name,
            "parameters": {key: value for key, value in self.parameters},
            "kraus": matrices,
            **({"dimensions": list(self.dimensions)} if self.dimensions else {}),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "KrausChannel":
        if payload.get("schema") != "flagquantum.kraus_channel.v1":
            raise ValueError("unsupported Kraus channel schema")
        matrices = []
        for encoded in payload.get("kraus", ()):
            matrices.append(
                torch.tensor(
                    [
                        [complex(float(value[0]), float(value[1])) for value in row]
                        for row in encoded
                    ],
                    dtype=torch.complex128,
                )
            )
        parameters = tuple(
            sorted(
                (str(key), str(value) if isinstance(value, str) else float(value))
                for key, value in dict(payload.get("parameters", {})).items()
            )
        )
        return cls(
            str(payload.get("name", "")),
            tuple(matrices),
            parameters,
            tuple(payload["dimensions"]) if "dimensions" in payload else None,
        )

    @property
    def identity(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    @property
    def unitary_mixture(self) -> UnitaryMixture | None:
        """Return this channel as a mixture of unitaries, or ``None``.

        ``None`` is the answer for a channel that is not a mixture of unitaries;
        it is not a verdict on the channel, which is trace preserving either way.
        The two conditions are that every Kraus operator is a non-negative real
        scale times a unitary and that the squared scales sum to one, and on a
        trace-preserving channel the second follows from the first: the
        completeness relation is what fixes the sum. Both are checked rather than
        inferred, because a channel can be built from raw matrices that never
        passed a factory.

        The classification is a property of the operators, not of the name, so a
        channel constructed by hand is classified by what it holds.
        """

        scales: list[float] = []
        for operator in self.kraus:
            scale = _scaled_unitary(operator)
            if scale is None:
                return None
            scales.append(scale)
        if abs(fsum(scale * scale for scale in scales) - 1.0) > _UNITARY_TOLERANCE:
            return None
        retained = [
            (operator, scale)
            for operator, scale in zip(self.kraus, scales, strict=True)
            if scale > 0.0
        ]
        probabilities = torch.tensor(
            [scale * scale for _, scale in retained],
            dtype=_real_dtype(self.kraus[0].dtype),
            device=self.kraus[0].device,
        )
        return UnitaryMixture(
            probabilities,
            tuple(operator / scale for operator, scale in retained),
        )

    @property
    def is_unitary_mixture(self) -> bool:
        """Whether :attr:`unitary_mixture` has a mixture to return."""

        return self.unitary_mixture is not None


def bit_flip_channel(
    probability: float | torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> KrausChannel:
    p = _as_probability(probability, "probability").to(
        dtype=_real_dtype(_complex_dtype(dtype)), device=device
    )
    identity, x, _, _ = _pauli_basis(dtype=_complex_dtype(dtype), device=device)
    return KrausChannel(
        "bit_flip",
        (torch.sqrt(1 - p) * identity, torch.sqrt(p) * x),
        (("probability", float(p.detach().cpu().item())),),
    )


def phase_flip_channel(
    probability: float | torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> KrausChannel:
    p = _as_probability(probability, "probability").to(
        dtype=_real_dtype(_complex_dtype(dtype)), device=device
    )
    identity, _, _, z = _pauli_basis(dtype=_complex_dtype(dtype), device=device)
    return KrausChannel(
        "phase_flip",
        (torch.sqrt(1 - p) * identity, torch.sqrt(p) * z),
        (("probability", float(p.detach().cpu().item())),),
    )


def y_flip_channel(
    probability: float | torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> KrausChannel:
    """The channel that applies ``Y`` with ``probability`` and the identity otherwise.

    ``bit_flip`` and ``phase_flip`` are named for the basis their error flips, so
    neither name reaches the third single-qubit Pauli error and the two together
    are not a substitute for it: a Y error is one branch carrying ``sqrt(p)``, not
    an X branch and a Z branch that fire independently of each other.
    """

    p = _as_probability(probability, "probability").to(
        dtype=_real_dtype(_complex_dtype(dtype)), device=device
    )
    identity, _, y, _ = _pauli_basis(dtype=_complex_dtype(dtype), device=device)
    return KrausChannel(
        "y_flip",
        (torch.sqrt(1 - p) * identity, torch.sqrt(p) * y),
        (("probability", float(p.detach().cpu().item())),),
    )


def depolarizing_channel(
    probability: float | torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> KrausChannel:
    p = _as_probability(probability, "probability").to(
        dtype=_real_dtype(_complex_dtype(dtype)), device=device
    )
    out_dtype = _complex_dtype(dtype)
    scale = torch.sqrt(p / 3)
    identity, x, y, z = _pauli_basis(dtype=out_dtype, device=device)
    return KrausChannel(
        "depolarizing",
        (
            torch.sqrt(1 - p) * identity,
            scale * x,
            scale * y,
            scale * z,
        ),
        (("probability", float(p.detach().cpu().item())),),
    )


def two_qubit_depolarizing_channel(
    probability: float | torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> KrausChannel:
    """Return the uniform two-qubit Pauli channel with total error ``p``.

    The identity occurs with probability ``1-p`` and each of the 15 nonidentity
    two-qubit Paulis occurs with probability ``p/15``.  Its average fidelity is
    ``1 - 4p/5``.
    """

    p = _as_probability(probability, "probability").to(
        dtype=_real_dtype(_complex_dtype(dtype)), device=device
    )
    out_dtype = _complex_dtype(dtype)
    paulis = _pauli_basis(dtype=out_dtype, device=device)
    identity = torch.kron(paulis[0], paulis[0])
    errors = tuple(
        torch.kron(left, right)
        for left, right in product(paulis, repeat=2)
        if not (left is paulis[0] and right is paulis[0])
    )
    scale = torch.sqrt(p / 15)
    return KrausChannel(
        "two_qubit_depolarizing",
        (torch.sqrt(1 - p) * identity, *(scale * op for op in errors)),
        (("probability", float(p.detach().cpu().item())),),
    )


def amplitude_damping_channel(
    gamma: float | torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> KrausChannel:
    damping = _as_probability(gamma, "gamma").to(
        dtype=_real_dtype(_complex_dtype(dtype)),
        device=device,
    )
    out_dtype = _complex_dtype(dtype)
    zero = torch.zeros((), dtype=_real_dtype(out_dtype), device=device)
    one = torch.ones((), dtype=_real_dtype(out_dtype), device=device)
    k0 = torch.stack(
        [
            torch.stack([one, zero]),
            torch.stack([zero, torch.sqrt(1 - damping)]),
        ]
    ).to(dtype=out_dtype)
    k1 = torch.stack(
        [
            torch.stack([zero, torch.sqrt(damping)]),
            torch.stack([zero, zero]),
        ]
    ).to(dtype=out_dtype)
    return KrausChannel(
        "amplitude_damping",
        (k0, k1),
        (("gamma", float(damping.detach().cpu().item())),),
    )


def phase_damping_channel(
    gamma: float | torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> KrausChannel:
    damping = _as_probability(gamma, "gamma").to(
        dtype=_real_dtype(_complex_dtype(dtype)), device=device
    )
    out_dtype = _complex_dtype(dtype)
    k0 = torch.diag(torch.stack((torch.ones_like(damping), torch.sqrt(1 - damping))))
    k1 = torch.diag(torch.stack((torch.zeros_like(damping), torch.sqrt(damping))))
    return KrausChannel(
        "phase_damping",
        (k0.to(out_dtype), k1.to(out_dtype)),
        (("gamma", float(damping.detach().cpu().item())),),
    )


def reset_error_channel(
    probability_zero: float | torch.Tensor,
    probability_one: float | torch.Tensor = 0.0,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> KrausChannel:
    p0 = _as_probability(probability_zero, "probability_zero")
    p1 = _as_probability(probability_one, "probability_one")
    if bool(torch.any(p0 + p1 > 1)):
        raise ValueError("reset probabilities must sum to at most 1")
    real_dtype = _real_dtype(_complex_dtype(dtype))
    p0, p1 = (
        p0.to(device=device, dtype=real_dtype),
        p1.to(device=device, dtype=real_dtype),
    )
    one = torch.ones((), device=device, dtype=real_dtype)
    zero = torch.zeros((), device=device, dtype=real_dtype)
    matrices = (
        torch.sqrt(1 - p0 - p1) * torch.stack((one, zero, zero, one)).reshape(2, 2),
        torch.sqrt(p0) * torch.stack((one, zero, zero, zero)).reshape(2, 2),
        torch.sqrt(p0) * torch.stack((zero, one, zero, zero)).reshape(2, 2),
        torch.sqrt(p1) * torch.stack((zero, zero, one, zero)).reshape(2, 2),
        torch.sqrt(p1) * torch.stack((zero, zero, zero, one)).reshape(2, 2),
    )
    return KrausChannel(
        "reset_error",
        tuple(item.to(_complex_dtype(dtype)) for item in matrices),
        (
            ("probability_one", float(p1.detach().cpu().item())),
            ("probability_zero", float(p0.detach().cpu().item())),
        ),
    )


def coherent_overrotation_channel(
    angle: float,
    *,
    axis: str = "x",
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> KrausChannel:
    axis = axis.lower()
    if axis not in {"x", "y", "z"}:
        raise ValueError("axis must be 'x', 'y', or 'z'")
    out_dtype = _complex_dtype(dtype)
    real_dtype = _real_dtype(out_dtype)
    identity, x, y, z = _pauli_basis(dtype=out_dtype, device=device)
    pauli = {"x": x, "y": y, "z": z}[axis]
    value = float(angle)
    half_angle = torch.tensor(value / 2, device=device, dtype=real_dtype)
    unitary = torch.cos(half_angle) * identity
    unitary = unitary - 1j * torch.sin(half_angle) * pauli
    return KrausChannel(
        "coherent_overrotation",
        (unitary.to(out_dtype),),
        (("angle", value), ("axis", axis)),
    )


def thermal_relaxation_channel(
    t1: float,
    t2: float,
    duration: float,
    *,
    excited_population: float = 0.0,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> KrausChannel:
    """Amplitude decay toward the equilibrium population, with dephasing.

    T1 sets how fast the state relaxes toward the thermal equilibrium, and T2
    sets the total dephasing. The pure-dephasing rate is what is left of 1/T2
    after the relaxation contributes its half, so the two are composed rather
    than applied one after the other as independent channels.

    `excited_population` is the equilibrium excited probability, so the default
    of zero is decay toward the ground state and 0.5 is an infinite-
    temperature bath. It is a parameter rather than an assumption because the
    difference is a real physical one that a caller may need to state.

    Raises:
        ValueError: if a time constant is not positive, if `duration` is
            negative, if `t2 > 2 * t1` (which would make the pure-dephasing
            rate negative), or if `excited_population` is outside [0, 1].
    """
    if t1 <= 0 or t2 <= 0 or duration < 0:
        raise ValueError("t1 and t2 must be positive and duration non-negative")
    if t2 > 2 * t1:
        raise ValueError("physical relaxation requires t2 <= 2 * t1")
    if not 0 <= excited_population <= 1:
        raise ValueError("excited_population must be between 0 and 1")
    decay = 1 - exp(-duration / t1)
    equilibrium_ground = 1 - excited_population
    real_dtype = _real_dtype(_complex_dtype(dtype))
    one = torch.ones((), device=device, dtype=real_dtype)
    zero = torch.zeros((), device=device, dtype=real_dtype)
    g = torch.tensor(decay, device=device, dtype=real_dtype)
    ground = torch.tensor(equilibrium_ground, device=device, dtype=real_dtype)
    excited = 1 - ground
    gad = (
        torch.sqrt(ground)
        * torch.stack((one, zero, zero, torch.sqrt(1 - g))).reshape(2, 2),
        torch.sqrt(ground)
        * torch.stack((zero, torch.sqrt(g), zero, zero)).reshape(2, 2),
        torch.sqrt(excited)
        * torch.stack((torch.sqrt(1 - g), zero, zero, one)).reshape(2, 2),
        torch.sqrt(excited)
        * torch.stack((zero, zero, torch.sqrt(g), zero)).reshape(2, 2),
    )
    inverse_tphi = max(0.0, 1 / t2 - 1 / (2 * t1))
    phase_gamma = 1 - exp(-2 * duration * inverse_tphi)
    phase = phase_damping_channel(phase_gamma, dtype=dtype, device=device).kraus
    composed = tuple(p @ a.to(_complex_dtype(dtype)) for p in phase for a in gad)
    return KrausChannel(
        "thermal_relaxation",
        tuple(item.to(_complex_dtype(dtype)) for item in composed),
        (
            ("duration", float(duration)),
            ("excited_population", float(excited_population)),
            ("t1", float(t1)),
            ("t2", float(t2)),
        ),
    )


CHANNEL_FACTORIES: Mapping[str, Callable[..., KrausChannel]] = MappingProxyType(
    {
        "bit_flip": bit_flip_channel,
        "phase_flip": phase_flip_channel,
        "depolarizing": depolarizing_channel,
        "amplitude_damping": amplitude_damping_channel,
    }
)


def channel_from_parameters(name: str, parameters: Mapping[str, Any]) -> KrausChannel:
    """Build a native channel from the parameter names its opcode declares.

    The declared names are read from the operator registry rather than from this
    module, so a factory and a schema that disagree are refused here instead of
    at execution time.  ``KrausChannel.parameters`` already recorded the values,
    and this is the reader that turns a user's ``probability=0.1`` into the Kraus
    operators for it.

    Every declared value is checked by the registry's own parameter rule before
    the factory sees it, so ``depolarizing(0, "0.1")`` and ``depolarizing(0, True)``
    are refused by the same one owner that refuses ``ry(0, "0.3")`` and ``ry(0,
    True)``.  Without that, a string reached ``torch.as_tensor`` and surfaced as
    ``TypeError: new(): invalid data type 'str'``, naming neither the channel nor
    the parameter, and ``True`` was read as the probability one.

    Raises:
        ValidationError: The opcode has no native factory here, an undeclared
            parameter was supplied, or a declared one is missing.  A value of the
            wrong type or magnitude is a ``TypeError`` or ``IRValidationError``
            from the registry rule, and a value outside ``[0, 1]`` is a
            ``ValidationError`` from the factory, which is where the number's
            physical meaning lives.
    """

    opcode = canonical_opcode(name)
    factory = CHANNEL_FACTORIES.get(opcode)
    if factory is None:
        known = ", ".join(sorted(CHANNEL_FACTORIES))
        raise ValidationError(
            f"unknown channel {name!r}; channels with a native factory: {known}"
        )
    schema = get_operator_schema(opcode)
    declared = schema.parameters if schema is not None else ()
    unexpected = tuple(sorted(set(parameters) - set(declared)))
    if unexpected:
        accepted = ", ".join(declared) if declared else "none"
        raise ValidationError(
            f"{opcode} does not accept parameter(s): {', '.join(unexpected)}; "
            f"accepted: {accepted}"
        )
    missing = tuple(key for key in declared if key not in parameters)
    if missing:
        raise ValidationError(f"{opcode} requires parameter(s): {', '.join(declared)}")
    values = {key: parameters[key] for key in declared}
    for key, value in values.items():
        _normalize_angle(value, opcode=opcode, parameter=key)
    return factory(**values)


__all__ = (
    "CHANNEL_FACTORIES",
    "KrausChannel",
    "UnitaryMixture",
    "amplitude_damping_channel",
    "bit_flip_channel",
    "channel_from_parameters",
    "coherent_overrotation_channel",
    "depolarizing_channel",
    "phase_damping_channel",
    "phase_flip_channel",
    "reset_error_channel",
    "thermal_relaxation_channel",
    "two_qubit_depolarizing_channel",
    "y_flip_channel",
)


# Resolve field types for public dataclass introspection.
# Dataclass constructor/field contracts stay unchanged; introspection needs no facade import.
for _public_hint_class in (
    KrausChannel,
    UnitaryMixture,
):
    _public_field_hints = _class_type_hints(_public_hint_class, include_extras=True)
    _public_hint_class.__annotations__ = {
        name: _public_field_hints[name] for name in _public_hint_class.__annotations__
    }
del _public_hint_class, _public_field_hints
