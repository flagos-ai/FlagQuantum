"""Deterministic workloads and independent references for MPS forward scaling.

The reference implementations in this module use only PyTorch tensor
operations. They do not call FlagQuantum's gate, factorization, or execution
code, so agreement with the distributed executor tests two implementations of
the same fixed circuit.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

MANIFEST_SCHEMA = "flagquantum.mps_forward_strong_scaling.suite.v1"
SUPPORTED_FAMILIES = ("ghz", "brickwork", "tfim")
DENSE_REFERENCE_MAX_WIRES = 16

Gate = tuple[tuple[int, ...], torch.Tensor]


@dataclass(frozen=True)
class CircuitCase:
    """One fixed circuit declared by the strong-scaling manifest."""

    name: str
    family: str
    wires: int
    depth: int
    cap: int
    seed: int
    role: str


@dataclass(frozen=True)
class ReferenceState:
    """Independent reference amplitudes or MPS tensors."""

    method: str
    exact_circuit: bool
    cap_applied: bool
    tensors: tuple[torch.Tensor, ...]
    norm_squared: float
    discarded_weight: float
    max_bond_reached: int | None
    mode: str


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"manifest contains non-finite JSON constant: {token}")


def _exact_keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"{label} keys differ: missing={missing}, extra={extra}")
    return value


def _mapping_list(value: Any, label: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty list")
    if any(not isinstance(item, dict) for item in value):
        raise ValueError(f"{label} entries must be JSON objects")
    return value


def _integer(value: Any, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if value < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    return value


def _number(
    value: Any,
    *,
    label: str,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{label} must be finite")
    if strictly_positive and parsed <= 0.0:
        raise ValueError(f"{label} must be positive")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    return parsed


def _parse_case(
    raw: Any,
    *,
    label: str,
    expected_role: str | None = None,
) -> CircuitCase:
    required = {"name", "family", "wires", "depth", "cap", "seed"}
    if expected_role is None:
        required.add("role")
    value = _exact_keys(raw, required, label)
    name = value["name"]
    family = value["family"]
    if not isinstance(name, str) or not name:
        raise ValueError(f"{label}.name must be a non-empty string")
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"{label}.family is unsupported: {family!r}")
    wires = _integer(value["wires"], label=f"{label}.wires", minimum=2)
    depth = _integer(value["depth"], label=f"{label}.depth", minimum=1)
    cap = _integer(value["cap"], label=f"{label}.cap", minimum=1)
    seed = _integer(value["seed"], label=f"{label}.seed", minimum=0)
    role = expected_role or value["role"]
    if not isinstance(role, str) or not role:
        raise ValueError(f"{label}.role must be a non-empty string")
    expected_name = f"{family}-{wires}-d{depth}-c{cap}-s{seed}"
    if name != expected_name:
        raise ValueError(
            f"{label}.name must encode its parameters as {expected_name!r}, got {name!r}"
        )
    return CircuitCase(
        name=name,
        family=family,
        wires=wires,
        depth=depth,
        cap=cap,
        seed=seed,
        role=role,
    )


def validate_manifest(raw: Any) -> dict[str, Any]:
    """Validate one versioned strong-scaling suite and return it unchanged."""

    root = _exact_keys(
        raw,
        {
            "schema_version",
            "description",
            "dtype",
            "cutoff",
            "rebalance_threshold",
            "precision_cases",
            "workload",
            "tolerances",
            "timing",
            "world_sizes",
            "targets",
        },
        "manifest",
    )
    if root["schema_version"] != MANIFEST_SCHEMA:
        raise ValueError(
            f"manifest schema must be {MANIFEST_SCHEMA!r}, "
            f"got {root['schema_version']!r}"
        )
    if not isinstance(root["description"], str) or not root["description"]:
        raise ValueError("manifest.description must be a non-empty string")
    if root["dtype"] != "torch.complex64":
        raise ValueError("manifest.dtype must be 'torch.complex64'")
    _number(root["cutoff"], label="manifest.cutoff", minimum=0.0)
    if root["rebalance_threshold"] is not None:
        raise ValueError(
            "manifest.rebalance_threshold must be null to disable rebalancing "
            "identically at every world size"
        )

    precision = [
        _parse_case(item, label=f"precision_cases[{index}]", expected_role="precision")
        for index, item in enumerate(
            _mapping_list(root["precision_cases"], "manifest.precision_cases")
        )
    ]
    workload = _parse_case(root["workload"], label="manifest.workload")
    if workload.role != "primary":
        raise ValueError("manifest.workload.role must be 'primary'")
    names = [case.name for case in precision] + [workload.name]
    if len(names) != len(set(names)):
        raise ValueError("manifest circuit case names must be unique")

    tolerances = _exact_keys(
        root["tolerances"],
        {
            "fidelity_error",
            "norm_squared_error",
            "large_workload_fidelity_error",
            "large_workload_norm_squared_error",
        },
        "manifest.tolerances",
    )
    for key, value in tolerances.items():
        _number(value, label=f"manifest.tolerances.{key}", strictly_positive=True)

    timing = _exact_keys(
        root["timing"],
        {"warmup", "iterations", "min_iterations", "order", "statistic"},
        "manifest.timing",
    )
    _integer(timing["warmup"], label="manifest.timing.warmup", minimum=0)
    iterations = _integer(
        timing["iterations"], label="manifest.timing.iterations", minimum=3
    )
    min_iterations = _integer(
        timing["min_iterations"], label="manifest.timing.min_iterations", minimum=3
    )
    if iterations < min_iterations:
        raise ValueError("manifest.timing.iterations must be >= min_iterations")
    if timing["order"] != "sequential":
        raise ValueError("manifest.timing.order must be 'sequential'")
    if timing["statistic"] != "median":
        raise ValueError("manifest.timing.statistic must be 'median'")

    worlds_raw = root["world_sizes"]
    if not isinstance(worlds_raw, list) or not worlds_raw:
        raise ValueError("manifest.world_sizes must be a non-empty list")
    worlds = [
        _integer(value, label=f"manifest.world_sizes[{index}]", minimum=1)
        for index, value in enumerate(worlds_raw)
    ]
    if len(worlds) != len(set(worlds)):
        raise ValueError("manifest.world_sizes must be unique")
    if 1 not in worlds:
        raise ValueError("manifest.world_sizes must include world_size=1")
    if max(worlds) > workload.wires:
        raise ValueError("manifest world size exceeds the workload wire count")

    targets = _exact_keys(
        root["targets"],
        {
            "single_card_cuquantum_geomean_speedup",
            "certified_regression_fraction",
            "strong_scaling_efficiency",
            "weak_scaling_efficiency",
        },
        "manifest.targets",
    )
    _number(
        targets["single_card_cuquantum_geomean_speedup"],
        label="manifest.targets.single_card_cuquantum_geomean_speedup",
        strictly_positive=True,
    )
    regression = _number(
        targets["certified_regression_fraction"],
        label="manifest.targets.certified_regression_fraction",
        minimum=0.0,
    )
    if regression >= 1.0:
        raise ValueError("certified_regression_fraction must be less than 1")

    for target_name in ("strong_scaling_efficiency", "weak_scaling_efficiency"):
        mapping = targets[target_name]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"manifest.targets.{target_name} must be a non-empty object")
        for world_key, threshold in mapping.items():
            try:
                world = int(world_key)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"manifest.targets.{target_name} key must be an integer string"
                ) from error
            if str(world) != str(world_key) or world < 1:
                raise ValueError(
                    f"manifest.targets.{target_name} key is invalid: {world_key!r}"
                )
            efficiency = _number(
                threshold,
                label=f"manifest.targets.{target_name}.{world_key}",
                strictly_positive=True,
            )
            if efficiency > 1.0:
                raise ValueError(
                    f"manifest.targets.{target_name}.{world_key} must be <= 1"
                )
    return root


def load_manifest(path: Path) -> tuple[dict[str, Any], str]:
    """Load a strict manifest and its canonical SHA-256 digest."""

    raw = json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite_json,
    )
    manifest = validate_manifest(raw)
    return manifest, manifest_sha256(manifest)


def manifest_sha256(manifest: dict[str, Any]) -> str:
    """Return the digest of the canonical JSON representation."""

    encoded = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def precision_cases(manifest: dict[str, Any]) -> tuple[CircuitCase, ...]:
    """Return the validated precision cases in manifest order."""

    return tuple(
        _parse_case(item, label=f"precision_cases[{index}]", expected_role="precision")
        for index, item in enumerate(manifest["precision_cases"])
    )


def precision_cases_for_world(
    manifest: dict[str, Any], world_size: int
) -> tuple[CircuitCase, ...]:
    """Return precision cases that have at least one unique site per rank."""

    if world_size < 1:
        raise ValueError("world_size must be positive")
    return tuple(
        case for case in precision_cases(manifest) if case.wires >= world_size
    )


def primary_case(manifest: dict[str, Any]) -> CircuitCase:
    """Return the validated primary timing workload."""

    return _parse_case(manifest["workload"], label="manifest.workload")


def gates_for(case: CircuitCase) -> list[Gate]:
    """Build deterministic complex64 gate operands on CPU.

    GHZ starts with a Hadamard on wire zero followed by a CNOT ladder.
    Brickwork applies seeded local rotations and alternating adjacent CNOTs.
    TFIM applies seeded x rotations followed by a nearest-neighbour RZZ ladder
    in each Trotter layer. Every two-qubit operand is on adjacent, ascending
    wires and is emitted in the exact order consumed by the circuit IR.
    """

    real_dtype = torch.float64
    dtype = torch.complex64
    n = case.wires
    h = torch.tensor([[1, 1], [1, -1]], dtype=dtype) / math.sqrt(2)
    eye = torch.eye(2, dtype=dtype)
    x = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    cx = torch.block_diag(eye, x)
    rng = torch.Generator(device="cpu").manual_seed(case.seed)

    if case.family == "ghz":
        return [((0,), h)] + [((qubit, qubit + 1), cx) for qubit in range(n - 1)]

    if case.family == "brickwork":
        result: list[Gate] = []
        for layer in range(case.depth):
            for qubit in range(n):
                a, b = torch.randn(2, generator=rng, dtype=real_dtype) / 2
                ry = torch.stack(
                    [a.cos(), -a.sin(), a.sin(), a.cos()]
                ).reshape(2, 2)
                rz = torch.diag(torch.stack([(-1j * b).exp(), (1j * b).exp()]))
                result.append(((qubit,), (rz @ ry.to(torch.complex128)).to(dtype)))
            for qubit in range(layer % 2, n - 1, 2):
                result.append(((qubit, qubit + 1), cx))
        return result

    if case.family == "tfim":
        result: list[Gate] = []
        identity = torch.eye(2, dtype=dtype)
        pauli_x = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
        # ``exp(-i angle Z tensor Z / 2)`` has these four diagonal entries.
        zz_diagonal = torch.tensor(
            [-1j / 2, 1j / 2, 1j / 2, -1j / 2], dtype=torch.complex128
        )
        for _layer in range(case.depth):
            for qubit in range(n):
                theta = 0.34 * math.tan(1.37 * float(torch.rand((), generator=rng)))
                rx = theta / 2.0
                result.append(
                    (
                        (qubit,),
                        (
                            math.cos(rx) * identity
                            - 1j * math.sin(rx) * pauli_x
                        ).to(dtype),
                    )
                )
            for qubit in range(n - 1):
                angle = 0.28 * math.tan(1.19 * float(torch.rand((), generator=rng)))
                rzz = torch.diag(torch.exp(angle * zz_diagonal)).to(dtype)
                result.append(((qubit, qubit + 1), rzz))
        return result

    raise ValueError(f"unsupported circuit family: {case.family}")


def gate_digest(gates: list[Gate]) -> str:
    """Bind a measurement to ordered complex64 gate inputs."""

    digest = hashlib.sha256()
    for wires, matrix in gates:
        if matrix.dtype != torch.complex64 or matrix.shape != (2 ** len(wires),) * 2:
            raise ValueError("expected prebuilt complex64 gate matrices")
        digest.update(json.dumps(wires, separators=(",", ":")).encode("ascii"))
        digest.update(
            matrix.detach()
            .cpu()
            .resolve_conj()
            .contiguous()
            .numpy()
            .astype("<c8", copy=False)
            .tobytes()
        )
    return digest.hexdigest()


def _apply_dense_gate(state: torch.Tensor, wires: tuple[int, ...], matrix: torch.Tensor) -> torch.Tensor:
    n_qubits = state.ndim
    if len(wires) == 1:
        axis = wires[0]
        moved = state.movedim(axis, -1)
        tensor = moved.reshape(-1, 2)
        updated = torch.einsum("oi,si->so", matrix, tensor)
        return updated.reshape(moved.shape).movedim(-1, axis)
    if len(wires) != 2 or wires[1] != wires[0] + 1:
        raise ValueError("reference dense execution requires adjacent ordered wires")
    left, right = wires
    moved = state.movedim((left, right), (-2, -1))
    tensor = moved.reshape(-1, 4)
    updated = torch.einsum("oi,si->so", matrix, tensor).reshape(moved.shape)
    return updated.movedim((-2, -1), (left, right))


def evolve_dense_reference(case: CircuitCase, gates: list[Gate]) -> ReferenceState:
    """Evolve an exact complex128 statevector without calling FlagQuantum."""

    if case.wires > DENSE_REFERENCE_MAX_WIRES:
        raise ValueError(
            f"dense reference is limited to {DENSE_REFERENCE_MAX_WIRES} wires"
        )
    state = torch.zeros((2,) * case.wires, dtype=torch.complex128)
    state[(0,) * case.wires] = 1.0
    for wires, matrix in gates:
        state = _apply_dense_gate(
            state,
            wires,
            matrix.detach().cpu().to(torch.complex128),
        )
    dense = state.reshape(-1)
    norm_squared = float(torch.real(torch.vdot(dense, dense)).item())
    return ReferenceState(
        method="independent_dense_statevector_complex128",
        exact_circuit=True,
        cap_applied=False,
        tensors=(dense,),
        norm_squared=norm_squared,
        discarded_weight=0.0,
        max_bond_reached=None,
        mode="dense",
    )


def evolve_mps_reference(
    case: CircuitCase,
    gates: list[Gate],
    *,
    cutoff: float = 0.0,
) -> ReferenceState:
    """Evolve an independent complex128 capped MPS on CPU using full SVDs."""

    tensors = [
        torch.tensor([[[1.0], [0.0]]], dtype=torch.complex128)
        for _ in range(case.wires)
    ]
    discarded_total = 0.0
    max_bond_seen = 1
    for wires, matrix_cpu in gates:
        matrix = matrix_cpu.detach().cpu().to(torch.complex128)
        if len(wires) == 1:
            qubit = wires[0]
            tensor = tensors[qubit]
            tensors[qubit] = torch.einsum("oi,lir->lor", matrix, tensor)
            continue
        if len(wires) != 2 or wires[1] != wires[0] + 1:
            raise ValueError("reference MPS execution requires adjacent ordered wires")
        left, right = wires
        theta = torch.einsum(
            "lsm,mtr->lstr", tensors[left], tensors[right]
        )
        bond_left = theta.shape[0]
        bond_right = theta.shape[3]
        pair = torch.einsum("oi,lir->lor", matrix, theta.reshape(bond_left, 4, bond_right))
        pair_matrix = pair.reshape(bond_left * 2, 2 * bond_right)
        u, singular, vh = torch.linalg.svd(pair_matrix, full_matrices=False)
        full_rank = int(singular.shape[0])
        rank = min(case.cap, full_rank)
        if cutoff > 0.0:
            kept = int(torch.count_nonzero(singular > cutoff).item())
            rank = max(1, min(rank, kept))
        if rank < full_rank:
            tail = singular[rank:]
            discarded_total += float(torch.real(torch.vdot(tail, tail)).item())
        max_bond_seen = max(max_bond_seen, rank)
        retained = u[:, :rank]
        right_factor = singular[:rank, None] * vh[:rank, :]
        tensors[left] = retained.reshape(bond_left, 2, rank)
        tensors[right] = right_factor.reshape(rank, 2, bond_right)
    frozen = tuple(tensor.contiguous() for tensor in tensors)
    norm_squared = float(
        torch.real(mps_inner_product(frozen, frozen)).item()
    )
    return ReferenceState(
        method="independent_cpu_mps_complex128",
        exact_circuit=False,
        cap_applied=True,
        tensors=frozen,
        norm_squared=norm_squared,
        discarded_weight=discarded_total,
        max_bond_reached=max_bond_seen,
        mode="mps",
    )


def compute_reference_state(
    case: CircuitCase,
    gates: list[Gate],
    *,
    cutoff: float = 0.0,
) -> ReferenceState:
    """Select the exact dense reference or the capped high-precision MPS."""

    if case.wires <= DENSE_REFERENCE_MAX_WIRES:
        return evolve_dense_reference(case, gates)
    return evolve_mps_reference(case, gates, cutoff=cutoff)


def _normalize_mps_tensors(
    tensors: tuple[torch.Tensor, ...] | list[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    if not tensors:
        raise ValueError("MPS requires at least one site")
    normalized = tuple(
        tensor.detach().cpu().to(torch.complex128).contiguous() for tensor in tensors
    )
    for index, tensor in enumerate(normalized):
        if tensor.ndim != 3 or tensor.shape[1] != 2:
            raise ValueError(
                f"MPS site {index} must have shape [left, 2, right]"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"MPS site {index} contains a non-finite value")
        if index and tensor.shape[0] != normalized[index - 1].shape[2]:
            raise ValueError(
                f"MPS bond {index - 1} shapes do not match: "
                f"{normalized[index - 1].shape[2]} != {tensor.shape[0]}"
            )
    return normalized


def mps_inner_product(
    bra: tuple[torch.Tensor, ...] | list[torch.Tensor],
    ket: tuple[torch.Tensor, ...] | list[torch.Tensor],
) -> torch.Tensor:
    """Contract ``<bra|ket>`` without materializing a dense statevector."""

    bra_tensors = _normalize_mps_tensors(bra)
    ket_tensors = _normalize_mps_tensors(ket)
    if len(bra_tensors) != len(ket_tensors):
        raise ValueError("MPS states have different site counts")
    environment = torch.ones((1, 1), dtype=torch.complex128)
    for site, (left, right) in enumerate(zip(bra_tensors, ket_tensors, strict=True)):
        if left.shape[0] != environment.shape[0] or right.shape[0] != environment.shape[1]:
            raise ValueError(f"MPS bond mismatch at site {site}")
        updated = torch.zeros(
            (left.shape[2], right.shape[2]), dtype=torch.complex128
        )
        for physical in range(2):
            bra_slice = torch.conj(left[:, physical, :]).transpose(0, 1)
            ket_slice = right[:, physical, :]
            updated = updated + bra_slice @ environment @ ket_slice
        environment = updated
    if environment.shape != (1, 1):
        raise ValueError("MPS final bond dimensions must both be 1")
    return environment[0, 0]


def _mps_dense_overlap(
    dense: torch.Tensor,
    tensors: tuple[torch.Tensor, ...],
    n_qubits: int,
) -> torch.Tensor:
    """Return ``<dense|mps>`` by contracting one physical axis per site."""

    if len(tensors) != n_qubits:
        raise ValueError("MPS size does not match the dense reference wire count")
    if tensors[0].shape[0] != 1 or tensors[-1].shape[2] != 1:
        raise ValueError("open-boundary MPS edge bonds must both be one")
    dense_tensor = dense.reshape((2,) * n_qubits)
    environment = torch.tensordot(
        tensors[0][0],
        dense_tensor.conj(),
        dims=([0], [0]),
    )
    for site in range(1, n_qubits):
        tensor = tensors[site]
        remaining = n_qubits - site - 1
        reshaped = environment.reshape(tensor.shape[0], 2, 2**remaining)
        environment = torch.einsum("lpr,lpk->rk", tensor, reshaped)
    if environment.numel() != 1:
        raise ValueError("dense overlap contraction did not terminate in a scalar")
    return environment.reshape(())


def candidate_norm_squared(tensors: tuple[torch.Tensor, ...]) -> float:
    """Return the squared norm of an MPS candidate in complex128."""

    normalized = _normalize_mps_tensors(tensors)
    return float(torch.real(mps_inner_product(normalized, normalized)).item())


def compare_candidate_to_reference(
    *,
    candidate_tensors: tuple[torch.Tensor, ...] | list[torch.Tensor],
    reference: ReferenceState,
    fidelity_tolerance: float,
    norm_squared_tolerance: float,
) -> dict[str, Any]:
    """Compute fidelity and norm errors and apply fail-closed tolerances."""

    if not math.isfinite(fidelity_tolerance) or fidelity_tolerance < 0.0:
        raise ValueError("fidelity tolerance must be finite and non-negative")
    if not math.isfinite(norm_squared_tolerance) or norm_squared_tolerance < 0.0:
        raise ValueError("norm tolerance must be finite and non-negative")
    candidate = _normalize_mps_tensors(candidate_tensors)
    if reference.mode == "dense":
        dense = reference.tensors[0].detach().cpu().to(torch.complex128)
        if dense.ndim != 1 or dense.numel() != 2 ** len(candidate):
            raise ValueError("dense reference size does not match the candidate MPS")
        overlap = _mps_dense_overlap(dense, candidate, len(candidate))
        dense_norm = torch.real(torch.vdot(dense, dense))
        reference_norm = float(dense_norm.item())
    elif reference.mode == "mps":
        if len(reference.tensors) != len(candidate):
            raise ValueError("reference MPS size does not match the candidate MPS")
        overlap = mps_inner_product(reference.tensors, candidate)
        reference_norm = float(
            torch.real(mps_inner_product(reference.tensors, reference.tensors)).item()
        )
    else:
        raise ValueError(f"unknown reference mode: {reference.mode}")
    candidate_norm = candidate_norm_squared(candidate)
    overlap_squared = float(torch.abs(overlap).square().item())
    fidelity = overlap_squared / (reference_norm * candidate_norm)
    fidelity_error = abs(1.0 - fidelity)
    norm_absolute_error = abs(candidate_norm - reference_norm)
    norm_relative_error = norm_absolute_error / max(abs(reference_norm), 1.0e-30)
    finite = all(
        math.isfinite(value)
        for value in (
            overlap_squared,
            fidelity,
            fidelity_error,
            candidate_norm,
            reference_norm,
            norm_relative_error,
        )
    )
    norm_ok = (
        reference_norm > 0.0
        and candidate_norm > 0.0
        and norm_relative_error <= norm_squared_tolerance
    )
    fidelity_ok = (
        finite
        and 0.0 <= fidelity <= 1.0 + fidelity_tolerance
        and fidelity_error <= fidelity_tolerance
    )
    return {
        "passed": bool(finite and fidelity_ok and norm_ok),
        "all_values_finite": finite,
        "candidate_norm_squared": candidate_norm,
        "reference_norm_squared": reference_norm,
        "norm_squared_absolute_error": norm_absolute_error,
        "norm_squared_relative_error": norm_relative_error,
        "overlap_absolute_squared": overlap_squared,
        "state_fidelity": fidelity,
        "fidelity_error": fidelity_error,
        "tolerances": {
            "fidelity_error": fidelity_tolerance,
            "norm_squared_relative_error": norm_squared_tolerance,
        },
    }


def reference_metadata(reference: ReferenceState) -> dict[str, Any]:
    """Return JSON-safe reference identity and approximation metadata."""

    return {
        "method": reference.method,
        "independent": True,
        "exact_circuit": reference.exact_circuit,
        "cap_applied": reference.cap_applied,
        "discarded_weight": reference.discarded_weight,
        "max_bond_reached": reference.max_bond_reached,
        "norm_squared": reference.norm_squared,
    }


__all__ = [
    "CircuitCase",
    "DENSE_REFERENCE_MAX_WIRES",
    "Gate",
    "MANIFEST_SCHEMA",
    "ReferenceState",
    "SUPPORTED_FAMILIES",
    "candidate_norm_squared",
    "compare_candidate_to_reference",
    "compute_reference_state",
    "evolve_dense_reference",
    "evolve_mps_reference",
    "gate_digest",
    "gates_for",
    "load_manifest",
    "manifest_sha256",
    "mps_inner_product",
    "precision_cases",
    "primary_case",
    "reference_metadata",
    "validate_manifest",
]
