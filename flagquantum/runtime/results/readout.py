"""Bounded named views over existing exact local execution results."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TypedDict

import torch

from flagquantum.core.ir.circuit import MeasurementNode
from flagquantum.runtime.measurements import execute_measurements
from flagquantum.runtime.planner.synthesis import CheckedExecution, _ValidatedProgram
from flagquantum.runtime.results import ExecutionResult
from flagquantum.runtime.results.adapters import native_mps


class _ReadDiagnostics(TypedDict):
    execution_path: str
    selected_bits: int
    scanned_amplitudes: int
    possible_keys: int
    materialized_keys: int
    omitted_probability: float
    probability_mass: float
    elapsed_seconds: float


class Distribution(Mapping[tuple[int, ...], float]):
    """Read-only probabilities with separate filtering and read-cost diagnostics."""

    def __init__(
        self,
        values: Mapping[tuple[int, ...], float],
        diagnostics: _ReadDiagnostics,
    ) -> None:
        self._values = MappingProxyType(dict(values))
        self.diagnostics = MappingProxyType(dict(diagnostics))

    def __getitem__(self, key: tuple[int, ...]) -> float:
        return self._values[key]

    def __iter__(self) -> Iterator[tuple[int, ...]]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


def probabilities(
    result: ExecutionResult,
    *,
    checked: CheckedExecution,
    registers: Sequence[str],
    max_bits: int,
    max_keys: int,
    max_amplitudes: int,
    threshold: float,
) -> Distribution:
    """Validate identity and size before requesting an existing dense marginal."""
    started = time.perf_counter()
    for name, limit in (
        ("max_bits", max_bits),
        ("max_keys", max_keys),
        ("max_amplitudes", max_amplitudes),
    ):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"{name} must be a positive Python integer")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold < 1
    ):
        raise ValueError("threshold must be finite and between zero and one")
    mapping = checked.registers
    _validate_registers(mapping, registers)
    resources = checked.verify_result(result)
    state = result.state
    selected = tuple(q for name in registers for q in mapping[name])
    bits = len(selected)
    mixed = checked.plan.state_mode == "density_matrix"
    native = native_mps(result) if checked.plan.state_mode == "mps" else None
    if native is not None:
        scanned = max(
            sum(t.numel() for t in native.tensors), (1 << bits) * native.max_bond**2
        )
    else:
        assert isinstance(state, torch.Tensor)
        scanned = state.shape[-1] if mixed else state.numel()
    if bits > max_bits or 1 << bits > max_keys or scanned > max_amplitudes:
        raise ValueError(
            f"readout budget exceeded: {bits} selected bits, {1 << bits} possible keys, "
            f"{scanned} amplitudes; limits are {max_bits}, {max_keys}, {max_amplitudes}. "
            "Select fewer registers or explicitly increase the appropriate read limit."
        )
    with torch.no_grad():
        if native is not None:
            from flagquantum.simulation.mps.marginal import marginal_probabilities

            marginal = marginal_probabilities(native, selected)
            tolerance = 1e-6 if native.dtype == torch.complex64 else 1e-10
            mass = float(marginal.sum().item())
            if (
                not math.isfinite(mass)
                or abs(mass - 1) > tolerance
                or torch.any(marginal < -tolerance)
            ):
                raise ValueError("MPS marginal must be normalized and nonnegative")
        else:
            assert isinstance(state, torch.Tensor)
            tolerance = 1e-6 if state.dtype == torch.complex64 else 1e-10
            if mixed:
                measurement_input = state.reshape(1, scanned, scanned)
                diagonal = measurement_input.diagonal(dim1=-2, dim2=-1)
                mass = diagonal.sum().item()
                if (
                    torch.any(diagonal.real < -tolerance)
                    or not math.isfinite(abs(mass))
                    or abs(mass - 1) > tolerance
                ):
                    raise ValueError(
                        "density matrix requires a normalized nonnegative diagonal"
                    )
            else:
                measurement_input = state.reshape(1, -1)
                mass = float(torch.linalg.vector_norm(state).square().item())
                if not math.isfinite(mass) or abs(mass - 1) > tolerance:
                    raise ValueError(
                        "statevector is not normalized; named reading will not repair or renormalize it"
                    )
            measured = execute_measurements(
                measurement_input,
                (
                    MeasurementNode(
                        "probabilities",
                        selected,
                        metadata={"max_marginal_wires": max_bits},
                    ),
                ),
                n_qubits=resources.n_qubits,
            )
            value = measured[0].value
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    "the existing probability reader did not return a tensor"
                )
            marginal = value
        probabilities = tuple(float(p) for p in marginal.reshape(-1).tolist())
    widths = tuple(len(mapping[name]) for name in registers)
    values: dict[tuple[int, ...], float] = {}
    omitted = 0.0
    for index, probability in enumerate(probabilities):
        if probability <= threshold:
            omitted += probability
            continue
        shift = bits
        key = []
        for width in widths:
            shift -= width
            key.append((index >> shift) & ((1 << width) - 1))
        values[tuple(key)] = probability
    diagnostics: _ReadDiagnostics = {
        "execution_path": checked.plan.state_mode,
        "selected_bits": bits,
        "scanned_amplitudes": scanned,
        "possible_keys": 1 << bits,
        "materialized_keys": len(values),
        "omitted_probability": omitted,
        "probability_mass": sum(probabilities),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return Distribution(values, diagnostics)


def _validate_registers(
    mapping: Mapping[str, tuple[int, ...]], registers: Sequence[str]
) -> None:
    if (
        not isinstance(registers, Sequence)
        or not registers
        or isinstance(registers, str)
        or any(not isinstance(name, str) for name in registers)
        or len(set(registers)) != len(registers)
        or any(name not in mapping for name in registers)
    ):
        raise ValueError(
            f"select distinct declared register names; available names are {tuple(mapping)!r}; "
            f"for example registers={tuple(mapping)[:1]!r}"
        )


def _sparse_probabilities(
    checked: CheckedExecution,
    validated: _ValidatedProgram,
    *,
    registers: Sequence[str],
    max_support: int,
    max_keys: int,
) -> Distribution:
    """Aggregate checked physical basis labels with no dense fallback."""
    from flagquantum.simulation.statevector.reversible_support import (
        uniform_permutation_indices,
    )

    started = time.perf_counter()
    mapping = checked.registers
    _validate_registers(mapping, registers)
    for name, limit in (("max_support", max_support), ("max_keys", max_keys)):
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{name} must be a positive Python integer")
    program = validated.circuit
    plan = checked.plan
    if plan.state_mode != "statevector" or validated.device not in ("cpu", "cuda:0"):
        raise ValueError("sparse readout requires a CPU or CUDA statevector plan")
    indices = uniform_permutation_indices(
        program.instructions,
        program.n_wires,
        torch.device(validated.device),
        max_support,
    )
    amplitudes = None
    if indices is None:
        from flagquantum.simulation.statevector.sparse_interference import sparse_state

        indices, amplitudes = sparse_state(
            program.instructions,
            program.n_wires,
            torch.device(validated.device),
            torch.complex64 if validated.precision == "complex64" else torch.complex128,
            max_support,
        )
    if str(indices.device) != validated.device:
        raise ValueError("support device differs from the checked plan")
    groups = tuple(
        tuple(program.n_wires - 1 - w for w in mapping[name]) for name in registers
    )
    count = indices.numel()
    values: dict[tuple[int, ...], float] = {}
    bits = sum(map(len, groups))
    if indices.is_cuda:
        from flagquantum.simulation.statevector.sparse_interference import marginal_rows

        rows = marginal_rows(indices, amplitudes, groups)
        if len(rows) > max_keys:
            raise ValueError("sparse marginal exceeds max_keys")
        for packed, probability in rows:
            shift = bits
            parts = []
            for group in groups:
                shift -= len(group)
                parts.append((int(packed) >> shift) & ((1 << len(group)) - 1))
            values[tuple(parts)] = probability
    else:
        weights = amplitudes.abs().square().tolist() if amplitudes is not None else None
        for position, label in enumerate(indices.tolist()):
            parts = []
            for shifts in groups:
                word = 0
                for shift in shifts:
                    word = (word << 1) | ((label >> shift) & 1)
                parts.append(word)
            key = tuple(parts)
            if key not in values and len(values) >= max_keys:
                raise ValueError("sparse marginal exceeds max_keys")
            values[key] = values.get(key, 0.0) + (
                1 / count if weights is None else weights[position]
            )
    tolerance = 1e-5 if validated.precision == "complex64" else 1e-10
    if not math.isclose(math.fsum(values.values()), 1.0, abs_tol=tolerance, rel_tol=0):
        raise ValueError("sparse state is not normalized")
    return Distribution(
        values,
        {
            "execution_path": "sparse",
            "selected_bits": bits,
            "scanned_amplitudes": count,
            "possible_keys": 1 << bits,
            "materialized_keys": len(values),
            "omitted_probability": 0.0,
            "probability_mass": sum(values.values()),
            "elapsed_seconds": time.perf_counter() - started,
        },
    )


def _prefer_sparse(
    checked: CheckedExecution,
    validated: _ValidatedProgram,
    registers: Sequence[str],
    *,
    max_dense_bytes: int,
    max_support: int,
    max_keys: int,
) -> bool:
    """Choose once before allocation. No runtime error triggers a dense retry."""
    from flagquantum.simulation.statevector.sparse_interference import support_bound

    _validate_registers(checked.registers, registers)
    for name, limit in (
        ("max_dense_bytes", max_dense_bytes),
        ("max_support", max_support),
        ("max_keys", max_keys),
    ):
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{name} must be a positive Python integer")
    program = validated.circuit
    plan = checked.plan
    if plan.state_mode != "statevector":
        raise ValueError("automatic readout requires a statevector plan")
    bound = (
        support_bound(program.instructions, program.n_wires)
        if validated.device in ("cpu", "cuda:0")
        else None
    )
    bits = sum(len(checked.registers[name]) for name in registers)
    dense_allowed = plan.state_bytes <= max_dense_bytes and 1 << bits <= max_keys
    if not dense_allowed:
        if bound is None:
            raise ValueError(
                "dense readout exceeds budget and sparse execution is unsupported"
            )
        return True
    return bound is not None and bound <= min(
        max_support, 65536, (1 << program.n_wires) // 4
    )
