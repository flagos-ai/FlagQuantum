"""Exact local density-matrix simulation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any, cast

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.operators.channels import KrausChannel
from flagquantum.core.operators.embedding import (
    _validate_qubits as _validate_qubits,
)
from flagquantum.core.operators.embedding import (
    expand_operator as expand_operator,
)
from flagquantum.core.operators.superoperator import SuperOperator
from flagquantum.core.runtime_config import get_runtime_config
from flagquantum.errors import ValidationError
from flagquantum.simulation.density_matrix.dispatch import _density_bmm
from flagquantum.simulation.dynamics.problem import _require_density_matrices
from flagquantum.simulation.gate_matrix import gate_matrix
from flagquantum.simulation.kernels.catalog import KERNEL_DEVICES


def _resolve_device(
    device: torch.device | str | None, *, fallback: torch.device
) -> torch.device:
    """Resolve a requested device against the declared execution device axis.

    The axis is declared once, by the kernel catalog, so this simulator cannot
    drift into accepting a device no kernel record names. A device requested as
    a string must already spell a declared device: ``torch.device`` would accept
    ``"CUDA"``, while the catalog matches record fields by exact spelling.
    """
    if device is None:
        return fallback
    name = device.split(":", maxsplit=1)[0] if isinstance(device, str) else device.type
    if name not in KERNEL_DEVICES:
        raise ValueError(
            f"undeclared density-matrix device: {name}; declared devices are "
            + ", ".join(sorted(KERNEL_DEVICES))
        )
    return torch.device(device)


def _resolve_density_dtype(
    dtype: torch.dtype | None, *, fallback: torch.dtype
) -> torch.dtype:
    """Resolve a requested precision, refusing a silent downgrade to real."""
    if dtype is None:
        return fallback
    if not dtype.is_complex:
        raise ValueError(
            f"density matrix dtype must be complex, got {dtype}; a real dtype "
            "would discard the phase rather than record a downgrade"
        )
    return dtype


def density_matrix(circuit_or_state: Any) -> torch.Tensor:
    """Return a batched density matrix from a circuit or statevector.

    A program that carries a channel instruction is executed as a density matrix
    rather than read off a statevector: the outer product of a statevector is
    rank one, so it cannot represent the mixed state a channel produces, and the
    statevector route refuses a channel instead of approximating it. A program
    that carries a mid-circuit measurement, a reset, or a classically
    conditioned instruction is executed the same way, for the same reason and by
    the same route: reading one outcome of a measurement is a rank-one
    statevector, and the state after a measurement that nobody conditioned on is
    the mixture over both outcomes. A program carrying neither keeps the cheaper
    outer-product route.
    """

    to_ir = getattr(circuit_or_state, "to_ir", None)
    if to_ir is not None:
        ir = to_ir()
        if any(
            item.metadata.get("is_channel") or _is_dynamic_instruction(item)
            for item in ir
        ):
            return density_matrix_from_ir(circuit_or_state)
    state = (
        circuit_or_state.state()
        if hasattr(circuit_or_state, "state")
        else circuit_or_state
    )
    state = torch.as_tensor(state)
    if state.ndim == 1:
        state = state.reshape(1, -1)
    return state.unsqueeze(-1) * torch.conj(state).unsqueeze(-2)


def _projector(outcome: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return one outcome projector of a projective measurement on one qubit."""

    zero = ((1.0, 0.0), (0.0, 0.0))
    one = ((0.0, 0.0), (0.0, 1.0))
    return torch.tensor(
        zero if outcome == 0 else one, dtype=dtype, device=device
    ).reshape(1, 2, 2)


def _condition_clauses(
    instruction: Instruction,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Return the classical conditions of one instruction as disjunctive clauses.

    The flag lives in the instruction metadata, which is the IR's own vocabulary
    and the single source of truth for it: ``conditions`` is one conjunction and
    ``condition_clauses`` is a disjunction of them. Declaring both is refused
    rather than resolved by a precedence rule, because the two spellings disagree
    about what the program means.
    """

    metadata = instruction.metadata
    if "conditions" in metadata and "condition_clauses" in metadata:
        raise ValueError(
            "instruction cannot define both conditions and condition_clauses"
        )
    if "condition_clauses" in metadata:
        try:
            return tuple(
                tuple((int(bit), int(value)) for bit, value in clause)
                for clause in metadata["condition_clauses"]
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "condition_clauses must contain integer bit/value pairs"
            ) from exc
    conditions = metadata.get("conditions")
    if not conditions:
        return ()
    return (tuple((int(bit), int(value)) for bit, value in conditions),)


def _is_dynamic_instruction(instruction: Instruction) -> bool:
    """Whether one instruction needs a classical register to be interpreted."""

    metadata = instruction.metadata
    return bool(
        metadata.get("is_dynamic")
        or metadata.get("conditions")
        or metadata.get("condition_clauses")
    )


def _channel_operators(
    instruction: Instruction,
) -> KrausChannel | Sequence[torch.Tensor]:
    """Return the Kraus operators a channel instruction carries.

    A channel instruction with no operators is refused by name here rather than
    reaching ``tuple(None)``, which surfaces as a ``TypeError`` naming neither the
    instruction nor the repair. An IR assembled by hand can say ``is_channel``
    without carrying a matrix, so this is a reachable shape rather than a guard
    against a mistake only this module can make.
    """

    operators = instruction.matrix
    if isinstance(operators, KrausChannel):
        return operators
    if operators is None:
        raise ValueError(
            f"channel instruction {instruction.name!r} carries no Kraus operators"
        )
    return tuple(operators)


def _read_classical_bits(ir: CircuitIR) -> frozenset[int]:
    """Return every classical bit some instruction conditions on."""

    from flagquantum.core.classical.dataflow import parse_classical_xor

    return frozenset(
        bit
        for instruction in ir
        for clause in _condition_clauses(instruction)
        for bit, _value in clause
    ) | frozenset(
        bit
        for instruction in ir
        if instruction.name == "classical_xor"
        for bit in parse_classical_xor(instruction).sources
    )


def _execute_density(ir: CircuitIR, rho: torch.Tensor) -> torch.Tensor:
    """Execute ``ir`` on ``rho``, keeping one density matrix per classical record.

    A unitary acts on every branch the same way and a channel is already a
    mixture, so neither reads the register. A mid-circuit measurement does: an
    outcome nobody conditions on dephases the state by the non-selective channel,
    which is one density matrix, while an outcome some instruction reads splits
    the branch into both outcomes and records which one it was. The final state
    is the sum of the branches, weighted by the probability each one carried,
    because that is exactly the mixture a reader who never sees the register
    holds.

    A branch whose trace is exactly zero cannot happen, so it is dropped: it
    contributes nothing to the sum and keeping it would double the branch count
    at every dead outcome. The cut is exact rather than a threshold, so no
    probability is discarded.
    """

    if any(
        instruction.name == "classical_xor" and _condition_clauses(instruction)
        for instruction in ir
    ):
        from flagquantum.core.classical.control import validate_classical_control

        validate_classical_control(ir.instructions, n_qubits=ir.n_wires)
    tracked = _read_classical_bits(ir)
    if tracked and rho.shape[0] > 1:
        # Two batch rows that measure the same qubit can record different bits, so
        # a shared ensemble would have to split the batch axis and glue it back.
        # One row at a time keeps the rows independent and the record per row.
        return torch.cat(
            [
                _execute_density_ensemble(ir, rho[row : row + 1], tracked)
                for row in range(rho.shape[0])
            ],
            dim=0,
        )
    return _execute_density_ensemble(ir, rho, tracked)


def _condition_holds(
    record: dict[int, int], clauses: tuple[tuple[tuple[int, int], ...], ...]
) -> bool:
    return not clauses or any(
        all(record.get(bit) == value for bit, value in clause) for clause in clauses
    )


def _execute_density_ensemble(
    ir: CircuitIR,
    rho: torch.Tensor,
    tracked: frozenset[int],
) -> torch.Tensor:
    n_wires = ir.n_wires
    dtype = rho.dtype
    device = rho.device
    ensemble: list[tuple[torch.Tensor, dict[int, int]]] = [(rho, {})]
    for instruction in ir:
        metadata = instruction.metadata
        clauses = _condition_clauses(instruction)
        if clauses:
            for _item, record in ensemble:
                for bit in {bit for clause in clauses for bit, _value in clause}:
                    if bit not in record:
                        raise ValueError(
                            f"classical bit {bit} was read before measurement"
                        )
        if instruction.name == "classical_xor":
            from flagquantum.core.classical.dataflow import parse_classical_xor

            operation = parse_classical_xor(instruction)
            ensemble = [
                (
                    (item, {**record, operation.target: operation.evaluate(record)})
                    if _condition_holds(record, clauses)
                    else (item, record)
                )
                for item, record in ensemble
            ]
            continue
        if metadata.get("is_dynamic") and instruction.name == "measure":
            bit = int(metadata.get("classical_bit", instruction.wires[0]))
            if bit not in tracked:
                both = (_projector(0, dtype, device), _projector(1, dtype, device))
                ensemble = [
                    (
                        (
                            apply_kraus_density(item, both, instruction.wires, n_wires)
                            if _condition_holds(record, clauses)
                            else item
                        ),
                        record,
                    )
                    for item, record in ensemble
                ]
                continue
            spread: list[tuple[torch.Tensor, dict[int, int]]] = []
            for item, record in ensemble:
                if not _condition_holds(record, clauses):
                    spread.append((item, record))
                    continue
                for outcome in (0, 1):
                    selected = apply_kraus_density(
                        item,
                        (_projector(outcome, dtype, device),),
                        instruction.wires,
                        n_wires,
                    )
                    if float(selected.diagonal(dim1=-2, dim2=-1).sum().real) == 0.0:
                        continue
                    spread.append((selected, {**record, bit: outcome}))
            ensemble = spread
            continue
        if metadata.get("is_dynamic") and instruction.name == "reset":
            # Returning the qubit to |0> without saying which outcome it was is
            # the channel P0 . P0 + X P1 . P1 X, so one matrix covers both.
            flip = torch.tensor(
                ((0.0, 1.0), (0.0, 0.0)), dtype=dtype, device=device
            ).reshape(1, 2, 2)
            reset = (_projector(0, dtype, device), flip)
            ensemble = [
                (
                    (
                        apply_kraus_density(item, reset, instruction.wires, n_wires)
                        if _condition_holds(record, clauses)
                        else item
                    ),
                    record,
                )
                for item, record in ensemble
            ]
            continue
        if metadata.get("is_channel"):
            operators = _channel_operators(instruction)
            ensemble = [
                (
                    (
                        apply_kraus_density(item, operators, instruction.wires, n_wires)
                        if _condition_holds(record, clauses)
                        else item
                    ),
                    record,
                )
                for item, record in ensemble
            ]
            continue
        if clauses:
            matrix = gate_matrix(
                instruction, bsz=rho.shape[0], device=device, dtype=dtype
            )
            ensemble = [
                (
                    (
                        apply_unitary_density(item, matrix, instruction.wires, n_wires),
                        record,
                    )
                    if _condition_holds(record, clauses)
                    else (item, record)
                )
                for item, record in ensemble
            ]
            continue
        matrix = gate_matrix(instruction, bsz=rho.shape[0], device=device, dtype=dtype)
        ensemble = [
            (apply_unitary_density(item, matrix, instruction.wires, n_wires), record)
            for item, record in ensemble
        ]
    total = ensemble[0][0]
    for item, _record in ensemble[1:]:
        total = total + item
    return total


def apply_unitary_density(
    rho: torch.Tensor,
    matrix: torch.Tensor,
    qubits: Sequence[int],
    n_qubits: int,
) -> torch.Tensor:
    """Apply a unitary matrix to a batched density matrix."""

    if rho.ndim == 2:
        rho = rho.reshape(1, *rho.shape)
    full = expand_operator(matrix, qubits, n_qubits, dtype=rho.dtype, device=rho.device)
    if full.ndim == 2:
        full = full.expand(rho.shape[0], -1, -1)
    return _density_bmm(_density_bmm(full, rho), torch.conj(full).transpose(-1, -2))


def apply_kraus_density(
    rho: torch.Tensor,
    kraus: KrausChannel | Sequence[torch.Tensor],
    qubits: Sequence[int],
    n_qubits: int,
) -> torch.Tensor:
    """Apply Kraus operators to a batched density matrix."""

    if rho.ndim == 2:
        rho = rho.reshape(1, *rho.shape)
    ops = kraus.kraus if isinstance(kraus, KrausChannel) else tuple(kraus)
    if not ops:
        # `out` starts at zero, so an empty channel returned the zero map: a
        # trace-0 "state" that silently zeroed every later expectation.
        raise ValueError("Kraus channel must contain at least one operator")
    out = torch.zeros_like(rho)
    for op in ops:
        full = expand_operator(op, qubits, n_qubits, dtype=rho.dtype, device=rho.device)
        if full.ndim == 2:
            full = full.expand(rho.shape[0], -1, -1)
        out = out + _kraus_sandwich(rho, full)
    return out


def _kraus_sandwich(rho: torch.Tensor, operator: torch.Tensor) -> torch.Tensor:
    """Preserve matrix-first complex products for constant CPU row-sparse maps."""
    if (
        operator.device.type == "cpu"
        and operator.dtype in (torch.complex64, torch.complex128)
        and not operator.requires_grad
        and bool(torch.all(torch.count_nonzero(operator, dim=-1) <= 1))
        and bool(torch.all(torch.isfinite(rho)))
        and bool(torch.all(torch.isfinite(operator)))
    ):
        indices = operator.abs().argmax(dim=-1)
        coefficients = operator.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
        dimension = rho.shape[-1]
        selected = rho.gather(
            -2, indices.unsqueeze(-1).expand(-1, -1, dimension)
        ).gather(-1, indices.unsqueeze(-2).expand(-1, dimension, -1))
        # The source contracts the conjugated matrix into the column axes.
        # Reversing this complex product can change a later integer ceiling.
        left = coefficients.unsqueeze(-1) * selected
        return coefficients.conj().unsqueeze(-2) * left
    return _density_bmm(_density_bmm(operator, rho), operator.conj().transpose(-1, -2))


def _hadamard_density_axis(tensor: torch.Tensor, axis: int) -> torch.Tensor:
    # Adapted from Cirq HPowGate._apply_unitary_, Copyright 2018 The Cirq Developers.
    # Apache-2.0. Keep the source subtraction/scaling order on each density axis.
    zero = tensor.select(axis, 0)
    one = (tensor.select(axis, 1) - zero) * -0.5
    return torch.stack((zero - one, one), dim=axis) * math.sqrt(2)


def _product_density_prefix(
    ir: CircuitIR, batch_size: int, dtype: torch.dtype, device: torch.device
) -> tuple[int, torch.Tensor] | None:
    """Execute independent leading one-qubit gates on explicit zero factors."""
    if device.type != "cpu" or dtype not in (torch.complex64, torch.complex128):
        return None
    prefix = 0
    for instruction in ir:
        if (
            len(instruction.wires) != 1
            or instruction.metadata.get("is_channel")
            or _is_dynamic_instruction(instruction)
        ):
            break
        prefix += 1
    if not prefix:
        return None
    zero = torch.zeros(batch_size, 2, 2, dtype=dtype, device=device)
    zero[:, 0, 0] = 1
    factors = [zero.clone() for _ in range(ir.n_wires)]
    for instruction in ir.instructions[:prefix]:
        wire = instruction.wires[0]
        factor = factors[wire]
        if (
            instruction.name in {"h", "hadamard"}
            and instruction.matrix is None
            and not instruction.params
        ):
            factors[wire] = _hadamard_density_axis(_hadamard_density_axis(factor, 1), 2)
        else:
            matrix = gate_matrix(
                instruction, bsz=batch_size, device=device, dtype=dtype
            )
            factors[wire] = apply_unitary_density(factor, matrix, (0,), 1)
    product = factors[0]
    for factor in factors[1:]:
        dimension = product.shape[-1] * 2
        product = (product[:, :, None, :, None] * factor[:, None, :, None, :]).reshape(
            batch_size, dimension, dimension
        )
    return prefix, product


def density_matrix_from_ir(
    circuit_or_ir: Any,
    *,
    bsz: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Execute unitary and channel IR instructions as a density matrix.

    ``bsz``, ``device``, and ``dtype`` request the batch size, execution device,
    and precision of the result. A request is either honoured or refused; it is
    never ignored. Omitting one inherits what the input already declares: a
    ``Circuit`` supplies its own batch size, device, and dtype, and a
    :class:`CircuitIR` uses the runtime complex default. A ``Circuit`` whose
    state carries a different number of batch rows than a requested ``bsz`` is
    refused, because a fresh state of that size would not be that circuit's
    state.
    """

    if bsz is not None and bsz < 1:
        raise ValueError(f"density matrix batch size must be positive, got {bsz}")
    if hasattr(circuit_or_ir, "to_ir"):
        circuit = circuit_or_ir
        ir = circuit.to_ir()
        state = circuit.initial_state()
        target_device = _resolve_device(device, fallback=state.device)
        target_dtype = _resolve_density_dtype(dtype, fallback=state.dtype)
        if state.device != target_device or state.dtype != target_dtype:
            state = state.to(device=target_device, dtype=target_dtype)
        if bsz is not None and state.shape[0] != bsz:
            raise ValueError(
                "density matrix batch size mismatch: the circuit state carries "
                f"{state.shape[0]} batch rows but bsz={bsz} was requested"
            )
    elif isinstance(circuit_or_ir, CircuitIR):
        ir = circuit_or_ir
        target_device = _resolve_device(device, fallback=torch.device("cpu"))
        target_dtype = _resolve_density_dtype(
            dtype, fallback=getattr(torch, get_runtime_config().complex_dtype)
        )
        if bsz in {None, 1} and "construction_reset_repetitions" in ir.metadata:
            from .repeated_reset import repeated_reset_density

            compact = repeated_reset_density(ir, target_dtype, target_device)
            if compact is not None:
                return compact
        state = torch.zeros(
            bsz or 1,
            2**ir.n_wires,
            dtype=target_dtype,
            device=target_device,
        )
        state[:, 0] = 1
    else:
        raise TypeError("density_matrix_from_ir expects a Circuit or CircuitIR.")

    if (
        state.device.type == "cpu"
        and not state.requires_grad
        and state.ndim == 2
        and state.shape[-1] == 2**ir.n_wires
        and bool(torch.all(state[:, 0] == 1))
        and bool(torch.count_nonzero(state[:, 1:]) == 0)
    ):
        prepared = _product_density_prefix(
            ir, state.shape[0], target_dtype, target_device
        )
        if prepared is not None:
            prefix, rho = prepared
            remaining = replace(ir, instructions=ir.instructions[prefix:])
            return _execute_density(remaining, rho)
    rho = density_matrix(state)
    return _execute_density(ir, rho)


def reduced_density_matrix(
    rho: torch.Tensor,
    qubits: Iterable[int] | int | None = None,
) -> torch.Tensor:
    """Trace out every qubit the caller did not name.

    ``rho`` is a batched density matrix over ``n_qubits`` qubits whose axes are
    big-endian per qubit, the same convention ``density_matrix`` produces and
    ``expectation_z_density`` reads. The result is the reduced matrix over the
    named qubits, ordered as the caller named them: asking for ``(1, 0)``
    returns a matrix in that basis order rather than in ascending qubit order,
    which is a permutation of the same numbers and would otherwise be returned
    silently wrong rather than refused.

    The reduction is a trace, not a marginal. Summing a density matrix's row or
    column index instead of contracting its row index against its column index
    would return a matrix whose trace is the state's purity rather than one, so
    the two indices are split by ``n_qubits`` and consumed in pairs, from the
    highest traced qubit down so that no surviving ``dim1``/``dim2`` pair has
    already shifted under an earlier removal.
    """

    if rho.ndim == 2:
        rho = rho.reshape(1, *rho.shape)
    if rho.ndim != 3 or rho.shape[-1] != rho.shape[-2]:
        raise ValueError("a density matrix must be a square matrix per batch item")
    n_qubits = int(round(math.log2(rho.shape[-1])))
    if qubits is None:
        target_qubits = tuple(range(n_qubits))
    elif isinstance(qubits, int):
        target_qubits = (qubits,)
    else:
        target_qubits = tuple(int(qubit) for qubit in qubits)
    target_qubits = _validate_qubits(target_qubits, n_qubits)
    if len(set(target_qubits)) != len(target_qubits):
        raise ValueError("reduced density-matrix qubits must be unique")

    surviving = sorted(target_qubits)
    traced = [qubit for qubit in range(n_qubits - 1, -1, -1) if qubit not in surviving]
    tensor = rho.reshape((rho.shape[0],) + (2,) * (2 * n_qubits))
    remaining = n_qubits
    for qubit in traced:
        # The row axis of qubit ``q`` is ``1 + q`` and its column axis is
        # ``1 + n_qubits + q``; ``torch.diagonal`` removes both and appends the
        # shared index, so summing that last axis contracts them.
        tensor = torch.diagonal(tensor, dim1=1 + qubit, dim2=1 + remaining + qubit).sum(
            dim=-1
        )
        remaining -= 1
    order = (
        (0,)
        + tuple(1 + surviving.index(qubit) for qubit in target_qubits)
        + tuple(1 + len(surviving) + surviving.index(qubit) for qubit in target_qubits)
    )
    tensor = tensor.permute(order)
    return tensor.reshape(
        rho.shape[0], 2 ** len(target_qubits), 2 ** len(target_qubits)
    )


def expectation_z_density(
    rho: torch.Tensor,
    qubits: Iterable[int] | int | None = None,
) -> torch.Tensor:
    """Compute Z expectations from a density matrix."""

    if rho.ndim == 2:
        rho = rho.reshape(1, *rho.shape)
    n_qubits = int(torch.log2(torch.tensor(rho.shape[-1], dtype=torch.float32)).item())
    if qubits is None:
        target_qubits = tuple(range(n_qubits))
    elif isinstance(qubits, int):
        target_qubits = (qubits,)
    else:
        target_qubits = tuple(int(qubit) for qubit in qubits)

    probs = torch.real(torch.diagonal(rho, dim1=-2, dim2=-1))
    shaped = probs.reshape((rho.shape[0],) + (2,) * n_qubits)
    values = []
    for qubit in _validate_qubits(target_qubits, n_qubits):
        axes = tuple(axis for axis in range(1, n_qubits + 1) if axis != qubit + 1)
        marginal = shaped.sum(dim=axes) if axes else shaped
        values.append(marginal[:, 0] - marginal[:, 1])
    return torch.stack(values, dim=-1)


__all__ = (
    "apply_kraus_density",
    "apply_unitary_density",
    "density_matrix",
    "density_matrix_from_ir",
    "expectation_z_density",
    "expand_operator",
    "reduced_density_matrix",
)


def _draw_probability_indices(
    probabilities: torch.Tensor,
    shots: int,
    *,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Draw checked probabilities without changing caller-owned RNG policy."""

    return torch.multinomial(
        probabilities, shots, replacement=True, generator=generator
    )


class _DensityMatrixTarget:
    """Measurement adapter for an already-materialized density matrix."""

    def __init__(self, density: torch.Tensor, noise_model: Any | None) -> None:
        self.density = density
        self.noise_model = noise_model
        self.device = density.device
        self.n_wires = int(round(math.log2(density.shape[-1])))
        self.bsz = int(density.shape[0])

    def sample(
        self,
        shots: int = 1,
        *,
        generator: torch.Generator | None = None,
        format: str = "bits",
    ) -> torch.Tensor:
        if format not in {"bits", "index"}:
            raise ValueError("sample format must be 'bits' or 'index'.")
        if type(shots) is not int or shots <= 0:
            raise ValueError("sample shots must be a positive integer")
        probabilities = torch.real(torch.diagonal(self.density, dim1=-2, dim2=-1))
        probabilities = torch.clamp(probabilities, min=0)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
        indices = _draw_probability_indices(
            probabilities,
            shots,
            generator=generator,
        )
        if format == "index":
            return indices
        shifts = torch.arange(self.n_wires - 1, -1, -1, device=self.device)
        return ((indices.unsqueeze(-1) >> shifts) & 1).to(torch.int64)

    def expectation_z(self, wires: Sequence[int] | int | None = None) -> torch.Tensor:
        from flagquantum.simulation.density_matrix import expectation_z_density

        values = expectation_z_density(self.density, wires)
        if self.noise_model is not None:
            all_values = expectation_z_density(self.density)
            all_values = cast(
                torch.Tensor,
                self.noise_model.apply_readout_expectation_z(all_values),
            )
            if wires is None:
                return all_values
            selected = (wires,) if isinstance(wires, int) else tuple(wires)
            return all_values[..., list(selected)]
        return values

    def expectation_ps(
        self,
        *,
        z: Sequence[int] | None = None,
        x: Sequence[int] | None = None,
        y: Sequence[int] | None = None,
    ) -> torch.Tensor:
        if not x and not y and self.noise_model is not None:
            probabilities = torch.real(torch.diagonal(self.density, dim1=-2, dim2=-1))
            probabilities = cast(
                torch.Tensor,
                self.noise_model.apply_readout_probabilities(
                    probabilities,
                    n_qubits=self.n_wires,
                ),
            )
            indices = torch.arange(
                2**self.n_wires,
                device=self.device,
                dtype=torch.int64,
            )
            parity = torch.zeros_like(indices)
            for wire in z or ():
                parity ^= (indices >> (self.n_wires - int(wire) - 1)) & 1
            eigenvalue = (1 - 2 * parity).to(probabilities.dtype)
            return probabilities @ eigenvalue
        axes = {
            wire: axis
            for axis, wires in (("x", x), ("y", y), ("z", z))
            for wire in (wires or ())
        }
        matrices = {
            "i": torch.eye(2, dtype=self.density.dtype, device=self.device),
            "x": torch.tensor(
                ((0, 1), (1, 0)), dtype=self.density.dtype, device=self.device
            ),
            "y": torch.tensor(
                ((0, -1j), (1j, 0)), dtype=self.density.dtype, device=self.device
            ),
            "z": torch.tensor(
                ((1, 0), (0, -1)), dtype=self.density.dtype, device=self.device
            ),
        }
        operator = matrices[axes.get(0, "i")]
        for wire in range(1, self.n_wires):
            operator = torch.kron(operator, matrices[axes.get(wire, "i")])
        return torch.real(torch.einsum("bij,ji->b", self.density, operator))


def _instrument_probabilities(
    density_matrix: torch.Tensor,
    branches: list[tuple[str, tuple[torch.Tensor, ...]]],
    tolerance: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check physical inputs and retain original weights beside draw probabilities."""

    matrices = (density_matrix, *(k for _, ops in branches for k in ops))
    if any(not bool(torch.isfinite(matrix).all()) for matrix in matrices):
        raise ValidationError("density_matrix and all Kraus matrices must be finite")
    try:
        _require_density_matrices(density_matrix, tolerance=tolerance)
    except ValidationError as exc:
        raise ValidationError(f"density_matrix: {exc}") from exc
    identity = torch.eye(
        density_matrix.shape[-1],
        dtype=density_matrix.dtype,
        device=density_matrix.device,
    )
    effect = torch.zeros_like(identity)
    for _, operators in branches:
        for matrix in operators:
            effect = effect + matrix.mH @ matrix
    if not torch.allclose(effect, identity, atol=tolerance, rtol=0):
        raise ValidationError(
            "instrument must be complete: sum K^dagger K must equal I"
        )
    weights = torch.stack(
        [
            torch.diagonal(
                SuperOperator.from_kraus(ops).apply(density_matrix), dim1=-2, dim2=-1
            )
            .sum(-1)
            .real
            for _, ops in branches
        ],
        dim=-1,
    )
    if (
        not bool(torch.isfinite(weights).all())
        or bool((weights < -tolerance).any())
        or bool((weights.sum(-1) - 1).abs().gt(tolerance).any())
    ):
        raise ValidationError(
            "instrument branch probabilities must be nonnegative and sum to one"
        )
    probabilities = weights.clamp(min=0)
    probabilities = probabilities / probabilities.sum(-1, keepdim=True)
    return weights, probabilities
