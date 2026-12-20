"""Local noiseless MPS numerical execution."""

from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.operators.schema import get_operator_schema

from ..gate_matrix import gate_matrix
from .models import CompiledMPSProgram
from .state import MPSState


_LOCAL_CONSTANT_CACHE: dict[tuple[str, str, torch.dtype], torch.Tensor] = {}
_SCALAR_ROTATION_NAMES = frozenset({"rx", "ry", "rz", "rxx", "ryy", "rzz"})
_STATIC_DIRECTIVES = frozenset({"measure", "reset", "barrier"})
_STATIC_MATRIX_CACHE_MAX_ENTRIES = 2048
_STATIC_MATRIX_CACHE_MAX_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class _StaticMatrixEntry:
    matrix: torch.Tensor
    retained_inputs: tuple[torch.Tensor, ...]
    nbytes: int


class _StaticMatrixCache:
    """Bounded per-program cache for matrices made from static operands."""

    def __init__(
        self,
        *,
        max_entries: int = _STATIC_MATRIX_CACHE_MAX_ENTRIES,
        max_bytes: int = _STATIC_MATRIX_CACHE_MAX_BYTES,
    ) -> None:
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self._entries: OrderedDict[tuple[Any, ...], _StaticMatrixEntry] = (
            OrderedDict()
        )
        self._lock = Lock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._size_bytes = 0

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    @property
    def size_bytes(self) -> int:
        with self._lock:
            return self._size_bytes

    def get(self, fingerprint: tuple[Any, ...]) -> torch.Tensor | None:
        with self._lock:
            entry = self._entries.get(fingerprint)
            if entry is None:
                self._misses += 1
                return None
            self._entries.move_to_end(fingerprint)
            self._hits += 1
            return entry.matrix

    def put(
        self,
        fingerprint: tuple[Any, ...],
        matrix: torch.Tensor,
        retained_inputs: tuple[torch.Tensor, ...],
    ) -> None:
        if (
            torch.is_inference_mode_enabled()
            or matrix.is_inference()
            or matrix.requires_grad
        ):
            return
        nbytes = _tensor_storage_bytes((matrix, *retained_inputs))
        if nbytes > self.max_bytes:
            return
        with self._lock:
            previous = self._entries.pop(fingerprint, None)
            if previous is not None:
                self._size_bytes -= previous.nbytes
            self._entries[fingerprint] = _StaticMatrixEntry(
                matrix=matrix,
                retained_inputs=retained_inputs,
                nbytes=nbytes,
            )
            self._size_bytes += nbytes
            while (
                len(self._entries) > self.max_entries
                or self._size_bytes > self.max_bytes
            ):
                _, evicted = self._entries.popitem(last=False)
                self._size_bytes -= evicted.nbytes
                self._evictions += 1


def _tensor_storage_bytes(tensors: tuple[torch.Tensor, ...]) -> int:
    total = 0
    seen: set[tuple[str, int, int]] = set()
    for tensor in tensors:
        try:
            storage = tensor.untyped_storage()
            nbytes = int(storage.nbytes())
            identity = (str(tensor.device), int(storage.data_ptr()), nbytes)
        except (AttributeError, RuntimeError):
            nbytes = int(tensor.numel() * tensor.element_size())
            identity = (str(tensor.device), int(tensor.data_ptr()), nbytes)
        if identity in seen:
            continue
        seen.add(identity)
        total += nbytes
    return total


def _static_tensor_key(tensor: Any) -> tuple[Any, ...] | None:
    if type(tensor) is not torch.Tensor:
        return None
    if (
        tensor.requires_grad
        or tensor.is_inference()
        or tensor.layout != torch.strided
        or tensor.device.type == "meta"
    ):
        return None
    try:
        return (
            "tensor",
            id(tensor),
            int(tensor._version),
            int(tensor.data_ptr()),
            tuple(int(size) for size in tensor.shape),
            tuple(int(stride) for stride in tensor.stride()),
            int(tensor.storage_offset()),
            str(tensor.device),
            tensor.dtype,
            bool(tensor.is_conj()),
            bool(tensor.is_neg()),
        )
    except (AttributeError, RuntimeError):
        return None


def _static_scalar_key(value: Any) -> tuple[Any, ...] | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return ("python_scalar", value)
        except (OverflowError, TypeError, ValueError):
            return None
    return None


def _static_parameter_key(
    value: Any,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[tuple[Any, ...], torch.Tensor | None] | None:
    scalar = _static_scalar_key(value)
    if scalar is not None:
        return scalar, None
    tensor_key = _static_tensor_key(value)
    if tensor_key is None:
        return None
    if dtype == torch.complex64:
        real_dtype = torch.float32
    elif dtype == torch.complex128:
        real_dtype = torch.float64
    else:
        return None
    if (
        value.ndim != 0
        or value.is_complex()
        or value.device != torch.device(device)
        or value.dtype != real_dtype
    ):
        return None
    return tensor_key, value


def _static_instruction_key(
    instruction: Instruction,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
) -> tuple[tuple[Any, ...], tuple[torch.Tensor, ...]] | None:
    metadata = instruction.metadata
    params = instruction.params
    if (
        parameter_bindings is not None
        or getattr(instruction, "parameter_slots", ())
        or type(params) is not dict
        or instruction.name in _STATIC_DIRECTIVES
        or bool(metadata.get("is_channel"))
        or bool(metadata.get("is_dynamic"))
        or "conditions" in metadata
        or "condition_clauses" in metadata
    ):
        return None

    wires = tuple(int(wire) for wire in instruction.wires)
    if instruction.matrix is not None:
        carried = getattr(instruction.matrix, "tensor", instruction.matrix)
        tensor_key = _static_tensor_key(carried)
        if (
            tensor_key is None
            or carried.device != torch.device(device)
            or carried.dtype != dtype
            or carried.numel() != 4 ** len(wires)
        ):
            return None
        return (
            ("matrix", instruction.name, wires, tensor_key),
            (carried,),
        )

    schema = get_operator_schema(instruction.name)
    if (
        schema is None
        or not schema.unitary
        or schema.channel
        or int(schema.arity) != len(wires)
    ):
        return None
    if not schema.parameters:
        if params:
            return None
        return ("fixed", schema.opcode, wires), ()

    if len(params) != len(schema.parameters) or set(params) != set(
        schema.parameters
    ):
        return None
    parameter_parts: list[tuple[str, tuple[Any, ...]]] = []
    retained: list[torch.Tensor] = []
    for parameter_name in schema.parameters:
        parameter_key = _static_parameter_key(
            params[parameter_name],
            device=device,
            dtype=dtype,
        )
        if parameter_key is None:
            return None
        key, tensor = parameter_key
        parameter_parts.append((parameter_name, key))
        if tensor is not None:
            retained.append(tensor)
    kind = (
        "rotation"
        if schema.opcode in _SCALAR_ROTATION_NAMES
        and instruction.name in _SCALAR_ROTATION_NAMES
        and schema.parameters == ("theta",)
        else "parameterized"
    )
    return (
        (kind, schema.opcode, wires, tuple(parameter_parts)),
        tuple(retained),
    )


def _matrix_cache_for_program(
    program_cache: dict[tuple[Any, ...], Any],
    signature: tuple[Any, ...],
) -> _StaticMatrixCache:
    key = ("mps_static_matrices", signature)
    cache = program_cache.get(key)
    if not isinstance(cache, _StaticMatrixCache):
        cache = _StaticMatrixCache()
        program_cache[key] = cache
    return cache


def _lookup_or_build_static_matrix(
    static_key: tuple[tuple[Any, ...], tuple[torch.Tensor, ...]] | None,
    *,
    matrix_cache: _StaticMatrixCache | None,
    build: Any,
) -> torch.Tensor | None:
    if static_key is None:
        return None
    fingerprint, retained_inputs = static_key
    if matrix_cache is not None:
        cached = matrix_cache.get(fingerprint)
        if cached is not None:
            return cached
    matrix = build()
    if matrix_cache is not None:
        matrix_cache.put(fingerprint, matrix, retained_inputs)
    return matrix


def _cached_local_gate_matrix(
    instruction: Instruction,
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    matrix_cache: _StaticMatrixCache | None,
) -> torch.Tensor | None:
    static_key = _static_instruction_key(
        instruction,
        device=device,
        dtype=dtype,
        parameter_bindings=parameter_bindings,
    )
    return _lookup_or_build_static_matrix(
        static_key,
        matrix_cache=matrix_cache,
        build=lambda: _local_gate_matrix(
            instruction,
            bsz=bsz,
            device=device,
            dtype=dtype,
            parameter_bindings=parameter_bindings,
        ),
    )


def _cached_combined_two_site_matrix(
    instruction: Instruction,
    absorbed_indices: tuple[int, ...],
    instructions: tuple[Instruction, ...],
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    matrix_cache: _StaticMatrixCache | None,
) -> torch.Tensor | None:
    main_key = _static_instruction_key(
        instruction,
        device=device,
        dtype=dtype,
        parameter_bindings=parameter_bindings,
    )
    if main_key is None:
        return None
    component_keys: list[tuple[Any, ...]] = [main_key[0]]
    retained_inputs: list[torch.Tensor] = list(main_key[1])
    for instruction_index in absorbed_indices:
        absorbed_key = _static_instruction_key(
            instructions[instruction_index],
            device=device,
            dtype=dtype,
            parameter_bindings=parameter_bindings,
        )
        if absorbed_key is None:
            return None
        component_keys.append(absorbed_key[0])
        retained_inputs.extend(absorbed_key[1])
    static_key = (
        ("combined_two_site", tuple(component_keys)),
        tuple(retained_inputs),
    )
    return _lookup_or_build_static_matrix(
        static_key,
        matrix_cache=matrix_cache,
        build=lambda: _combined_two_site_matrix(
            instruction,
            absorbed_indices,
            instructions,
            bsz=bsz,
            device=device,
            dtype=dtype,
            parameter_bindings=parameter_bindings,
        ),
    )


def _cached_fused_one_matrix(
    instructions: tuple[Instruction, ...],
    instruction_indices: tuple[int, ...],
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    matrix_cache: _StaticMatrixCache | None,
) -> torch.Tensor | None:
    component_keys: list[tuple[Any, ...]] = []
    retained_inputs: list[torch.Tensor] = []
    ordered: list[Instruction] = []
    for instruction_index in instruction_indices:
        instruction = instructions[instruction_index]
        static_key = _static_instruction_key(
            instruction,
            device=device,
            dtype=dtype,
            parameter_bindings=parameter_bindings,
        )
        if static_key is None:
            return None
        component_keys.append(static_key[0])
        retained_inputs.extend(static_key[1])
        ordered.append(instruction)
    static_key = (
        ("fused_one", tuple(component_keys)),
        tuple(retained_inputs),
    )

    def build() -> torch.Tensor:
        matrix = _local_gate_matrix(
            ordered[0],
            bsz=bsz,
            device=device,
            dtype=dtype,
            parameter_bindings=parameter_bindings,
        )
        for instruction in ordered[1:]:
            matrix = _compose_one_qubit_matrices(
                _local_gate_matrix(
                    instruction,
                    bsz=bsz,
                    device=device,
                    dtype=dtype,
                    parameter_bindings=parameter_bindings,
                ),
                matrix,
                bsz=bsz,
            )
        return matrix

    return _lookup_or_build_static_matrix(
        static_key,
        matrix_cache=matrix_cache,
        build=build,
    )


def _local_constant(
    name: str,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    target_device = torch.device(device)
    key = (name, str(target_device), dtype)
    cached = _LOCAL_CONSTANT_CACHE.get(key)
    if cached is not None:
        return cached
    if dtype == torch.complex64:
        real_dtype = torch.float32
    elif dtype == torch.complex128:
        real_dtype = torch.float64
    else:
        raise ValueError(f"Unsupported MPS gate dtype {dtype}.")

    if name in {"i2", "i4"}:
        value = torch.eye(
            2 if name == "i2" else 4,
            dtype=dtype,
            device=target_device,
        )
    else:
        eye = torch.eye(2, dtype=real_dtype, device=target_device)
        x = torch.tensor(
            [[0.0, 1.0], [1.0, 0.0]],
            dtype=real_dtype,
            device=target_device,
        )
        y = torch.tensor(
            [[0.0, -1.0], [1.0, 0.0]],
            dtype=real_dtype,
            device=target_device,
        )
        z = torch.tensor(
            [[1.0, 0.0], [0.0, -1.0]],
            dtype=real_dtype,
            device=target_device,
        )
        zero = torch.zeros_like(eye)
        if name == "rx":
            value = torch.complex(zero, -x)
        elif name == "ry":
            value = torch.complex(y, zero)
        elif name == "rz":
            value = torch.complex(zero, -z)
        else:
            if name == "rxx":
                pauli = torch.kron(x, x)
                imag = -pauli
            elif name == "ryy":
                pauli = torch.kron(y, y)
                imag = pauli
            elif name == "rzz":
                pauli = torch.kron(z, z)
                imag = -pauli
            else:
                raise ValueError(f"Unsupported local MPS constant {name!r}.")
            value = torch.complex(torch.zeros_like(pauli), imag)
    _LOCAL_CONSTANT_CACHE[key] = value
    return value


def _scalar_rotation_angle(
    instruction: Instruction,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
) -> torch.Tensor | None:
    if (
        instruction.matrix is not None
        or instruction.name not in _SCALAR_ROTATION_NAMES
        or instruction.metadata.get("is_channel")
        or getattr(instruction, "parameter_slots", ())
        or parameter_bindings is not None
        or "theta" not in instruction.params
    ):
        return None
    if dtype == torch.complex64:
        real_dtype = torch.float32
    elif dtype == torch.complex128:
        real_dtype = torch.float64
    else:
        return None
    theta = instruction.params["theta"]
    if isinstance(theta, torch.Tensor):
        if (
            theta.ndim != 0
            or theta.is_complex()
            or theta.requires_grad
            or theta.device != torch.device(device)
            or theta.dtype != real_dtype
        ):
            return None
        return theta
    if isinstance(theta, (int, float)) and not isinstance(theta, bool):
        return torch.as_tensor(theta, dtype=real_dtype, device=device)
    return None


def _local_gate_matrix(
    instruction: Instruction,
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
) -> torch.Tensor:
    angle = _scalar_rotation_angle(
        instruction,
        device=device,
        dtype=dtype,
        parameter_bindings=parameter_bindings,
    )
    if angle is None:
        return gate_matrix(
            instruction,
            bsz=bsz,
            device=device,
            dtype=dtype,
            parameter_bindings=parameter_bindings,
        )
    half = angle * 0.5
    generator = _local_constant(
        instruction.name,
        device=device,
        dtype=dtype,
    )
    identity = _local_constant(
        "i2" if len(instruction.wires) == 1 else "i4",
        device=device,
        dtype=dtype,
    )
    return torch.cos(half) * identity + torch.sin(half) * generator


def _compose_one_qubit_matrices(
    new_matrix: torch.Tensor,
    current_matrix: torch.Tensor,
    *,
    bsz: int,
) -> torch.Tensor:
    if new_matrix.ndim == 2 and current_matrix.ndim == 2:
        return new_matrix @ current_matrix
    if new_matrix.ndim == 2:
        new_matrix = new_matrix.expand(int(bsz), -1, -1)
    if current_matrix.ndim == 2:
        current_matrix = current_matrix.expand(int(bsz), -1, -1)
    return torch.bmm(new_matrix, current_matrix)


def _kron_one_qubit_matrices(
    left_matrix: torch.Tensor,
    right_matrix: torch.Tensor,
    *,
    bsz: int,
) -> torch.Tensor:
    if left_matrix.ndim == 2 and right_matrix.ndim == 2:
        return torch.kron(left_matrix, right_matrix)
    if left_matrix.ndim == 2:
        left_matrix = left_matrix.expand(int(bsz), -1, -1)
    if right_matrix.ndim == 2:
        right_matrix = right_matrix.expand(int(bsz), -1, -1)
    return (
        left_matrix[:, :, None, :, None] * right_matrix[:, None, :, None, :]
    ).reshape(int(bsz), 4, 4)


def _combined_two_site_matrix(
    instruction: Instruction,
    absorbed_indices: tuple[int, ...],
    instructions: tuple[Instruction, ...],
    *,
    bsz: int,
    device: torch.device | str,
    dtype: torch.dtype,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
) -> torch.Tensor:
    pair_left = min(int(wire) for wire in instruction.wires)
    pair_right = pair_left + 1
    per_wire: dict[int, torch.Tensor] = {}
    for instruction_index in absorbed_indices:
        one_site = instructions[instruction_index]
        if len(one_site.wires) != 1:
            raise ValueError("Absorbed MPS one-site operations must be single-qubit.")
        wire = int(one_site.wires[0])
        if wire not in {pair_left, pair_right}:
            raise ValueError("Absorbed MPS one-site operation targets another pair.")
        matrix = _local_gate_matrix(
            one_site,
            bsz=bsz,
            device=device,
            dtype=dtype,
            parameter_bindings=parameter_bindings,
        )
        current = per_wire.get(wire)
        per_wire[wire] = (
            matrix
            if current is None
            else _compose_one_qubit_matrices(matrix, current, bsz=bsz)
        )

    two_site_matrix = _local_gate_matrix(
        instruction,
        bsz=bsz,
        device=device,
        dtype=dtype,
        parameter_bindings=parameter_bindings,
    )
    if not per_wire:
        return two_site_matrix
    identity = _local_constant(
        "i2",
        device=two_site_matrix.device,
        dtype=two_site_matrix.dtype,
    )
    local = _kron_one_qubit_matrices(
        per_wire.get(pair_left, identity),
        per_wire.get(pair_right, identity),
        bsz=bsz,
    )
    return _compose_one_qubit_matrices(two_site_matrix, local, bsz=bsz)


def _apply_x_with_basis_controls(mps: MPSState, instruction: Instruction) -> bool:
    """Apply a controlled X without routing if its control values prove the branch."""
    if (
        mps.device.type != "cpu"
        or instruction.name not in {"cx", "ccx"}
        or instruction.matrix is not None
        or instruction.params
        or getattr(instruction, "parameter_slots", None)
        or instruction.metadata
        or len(instruction.wires) != (3 if instruction.name == "ccx" else 2)
        or len(set(instruction.wires)) != len(instruction.wires)
    ):
        return False
    *sources, target = instruction.wires
    for wire in instruction.wires:
        mps._validate_qubit(wire)
    controls = tuple(mps.tensors[q] for q in sources)
    if torch.is_grad_enabled() and any(site.requires_grad for site in controls):
        return False
    # A zero physical slice proves the control value even at nontrivial bonds.
    if any(not torch.count_nonzero(site[:, :, 1, :]).item() for site in controls):
        return True
    if any(torch.count_nonzero(site[:, :, 0, :]).item() for site in controls):
        return False
    mps.apply_one(mps._fixed_gate_matrix("x"), target)
    return True


def run_local_mps(
    ir: CircuitIR,
    mps: MPSState,
    *,
    parameter_bindings: tuple[torch.Tensor, ...] | None = None,
    program_cache: dict[tuple[Any, ...], Any] | None = None,
    fuse_single_qubit: bool = True,
    spatial_bucket: bool = True,
    absorb_one_site: bool = False,
) -> MPSState:
    """Apply one validated IR to an initialized local MPS."""

    instructions = tuple(ir)
    # Narrow basis programs can also carry a rank-one storage proof.
    # Leave ordinary narrow rotation and entangling workloads unchanged.
    basis_controls = mps.device.type == "cpu" and (
        mps.n_qubits > 32
        or all(g.name in {"i", "x", "z", "cx", "ccx"} for g in instructions)
    )
    effective_absorb_one_site = (
        bool(absorb_one_site) and spatial_bucket and not basis_controls
    )
    signature = (
        mps.n_qubits,
        mps.bsz,
        str(mps.device),
        mps.dtype,
        mps.config.max_bond,
        float(mps.config.cutoff),
        bool(fuse_single_qubit),
        effective_absorb_one_site,
    )
    program_key = ("mps", signature)
    program = None if program_cache is None else program_cache.get(program_key)
    if program is None:
        program = CompiledMPSProgram.compile(
            instructions,
            signature=signature,
            fuse_single_qubit=fuse_single_qubit,
            absorb_one_site=effective_absorb_one_site,
        )
        if program_cache is not None:
            program_cache[program_key] = program

    matrix_cache = (
        None
        if parameter_bindings is not None or program_cache is None
        else _matrix_cache_for_program(program_cache, signature)
    )
    warned_dense_fallback = False
    for operation in program.operations:
        group = operation.instruction_indices
        instruction = instructions[group[0]]
        if operation.kind == "dense_fallback":
            if _apply_x_with_basis_controls(mps, instruction):
                continue
            # The program labelled this operation before execution, and the state
            # applies it by expanding to the full dense state vector and
            # re-factorising, so the cost is 2**n rather than chi**3. Rule 3
            # requires that fallback to be reported rather than silent; warn once
            # per program so a long circuit does not flood the caller.
            if not warned_dense_fallback:
                warnings.warn(
                    f"MPS execution applies {len(instruction.wires)}-qubit "
                    f"instruction {instruction.name!r} by expanding the state to "
                    f"the full 2**{mps.n_qubits} dense vector and re-factorising; "
                    "bond dimension does not bound this step.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                warned_dense_fallback = True
            mps.apply_instruction(instruction, parameter_bindings)
            continue
        if basis_controls and operation.kind in {
            "adjacent_two",
            "remote_two",
            "adjacent_two_bucket",
        }:
            # A spatial bucket operates on disjoint pairs. Apply proven
            # branches directly and keep all other pairs on the usual path.
            group = tuple(
                index
                for index in group
                if not _apply_x_with_basis_controls(mps, instructions[index])
            )
            if not group:
                continue
            instruction = instructions[group[0]]
        if operation.kind == "adjacent_two_bucket":
            if not spatial_bucket:
                for index in group:
                    item = instructions[index]
                    matrix = _cached_local_gate_matrix(
                        item,
                        bsz=mps.bsz,
                        device=mps.device,
                        dtype=mps.dtype,
                        parameter_bindings=parameter_bindings,
                        matrix_cache=matrix_cache,
                    )
                    if matrix is not None and len(item.wires) == 2:
                        mps.apply_two(
                            matrix,
                            min(item.wires),
                            reverse=item.wires[0] > item.wires[1],
                        )
                    else:
                        mps.apply_instruction(item, parameter_bindings)
                continue
            absorbed = operation.absorbed_one_site_indices
            matrices: list[torch.Tensor] = []
            for position, index in enumerate(group):
                item = instructions[index]
                if absorbed:
                    matrix = _cached_combined_two_site_matrix(
                        item,
                        absorbed[position],
                        instructions,
                        bsz=mps.bsz,
                        device=mps.device,
                        dtype=mps.dtype,
                        parameter_bindings=parameter_bindings,
                        matrix_cache=matrix_cache,
                    )
                    if matrix is None:
                        matrix = _combined_two_site_matrix(
                            item,
                            absorbed[position],
                            instructions,
                            bsz=mps.bsz,
                            device=mps.device,
                            dtype=mps.dtype,
                            parameter_bindings=parameter_bindings,
                        )
                else:
                    matrix = _cached_local_gate_matrix(
                        item,
                        bsz=mps.bsz,
                        device=mps.device,
                        dtype=mps.dtype,
                        parameter_bindings=parameter_bindings,
                        matrix_cache=matrix_cache,
                    )
                    if matrix is None:
                        matrix = gate_matrix(
                            item,
                            bsz=mps.bsz,
                            device=mps.device,
                            dtype=mps.dtype,
                            parameter_bindings=parameter_bindings,
                        )
                matrices.append(matrix)
            mps.apply_two_bucket(
                matrices,
                [min(instructions[index].wires) for index in group],
            )
            continue
        if operation.kind == "adjacent_two" and operation.absorbed_one_site_indices:
            absorbed_indices = operation.absorbed_one_site_indices[0]
            matrix = _cached_combined_two_site_matrix(
                instruction,
                absorbed_indices,
                instructions,
                bsz=mps.bsz,
                device=mps.device,
                dtype=mps.dtype,
                parameter_bindings=parameter_bindings,
                matrix_cache=matrix_cache,
            )
            if matrix is None:
                matrix = _combined_two_site_matrix(
                    instruction,
                    absorbed_indices,
                    instructions,
                    bsz=mps.bsz,
                    device=mps.device,
                    dtype=mps.dtype,
                    parameter_bindings=parameter_bindings,
                )
            mps.apply_two(matrix, min(instruction.wires))
            continue
        if len(group) == 1:
            qubits = tuple(int(wire) for wire in instruction.wires)
            matrix = _cached_local_gate_matrix(
                instruction,
                bsz=mps.bsz,
                device=mps.device,
                dtype=mps.dtype,
                parameter_bindings=parameter_bindings,
                matrix_cache=matrix_cache,
            )
            if matrix is not None:
                if len(qubits) == 1:
                    mps.apply_one(matrix, qubits[0])
                    continue
                if len(qubits) == 2 and abs(qubits[0] - qubits[1]) == 1:
                    mps.apply_two(
                        matrix,
                        min(qubits),
                        reverse=qubits[0] > qubits[1],
                    )
                    continue
                if len(qubits) == 2:
                    mps.apply_two_remote(matrix, qubits)
                    continue
            mps.apply_instruction(instruction, parameter_bindings)
            continue
        matrix = _cached_fused_one_matrix(
            instructions,
            group,
            bsz=mps.bsz,
            device=mps.device,
            dtype=mps.dtype,
            parameter_bindings=parameter_bindings,
            matrix_cache=matrix_cache,
        )
        if matrix is None:
            matrix = gate_matrix(
                instruction,
                bsz=mps.bsz,
                device=mps.device,
                dtype=mps.dtype,
                parameter_bindings=parameter_bindings,
            )
            for index in group[1:]:
                matrix = _compose_one_qubit_matrices(
                    gate_matrix(
                        instructions[index],
                        bsz=mps.bsz,
                        device=mps.device,
                        dtype=mps.dtype,
                        parameter_bindings=parameter_bindings,
                    ),
                    matrix,
                    bsz=mps.bsz,
                )
        mps.apply_one(matrix, int(instruction.wires[0]))
    return mps
