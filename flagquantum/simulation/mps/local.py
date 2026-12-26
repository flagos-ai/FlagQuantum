"""Local noiseless MPS numerical execution."""

from __future__ import annotations

import warnings
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction

from ..gate_matrix import gate_matrix
from ..kernels.dispatch import (
    _opt_in_environment_flag,
    _scope_environment_flags_for_call,
)
from ..matrices import ry_mat, rz_mat
from .exact_routing import exact_route, run_exact_route
from .models import CompiledMPSProgram
from .one_site_dispatch import _apply_mps_one_site
from .state import MPSState
from .training_policy import _auto_enabled, _training_mode, cuda_stream_is_capturing
from .training_rotations import _training_rotations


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


def _product_swaps(instructions: tuple[Instruction, ...], mps: MPSState) -> bool:
    """Prove every pair merely permutes two independent site factors."""
    if (
        torch.is_grad_enabled()
        or not _opt_in_environment_flag("FQ_MPS_PRODUCT_PERMUTATIONS")
        or mps.config.cutoff != 0
        or mps.device.type not in ("cpu", "cuda")
        or mps.dtype not in (torch.complex64, torch.complex128)
        or any(width != 1 for width in mps.bond_dims)
    ):
        return False

    matrices: list[torch.Tensor] = []
    native = False
    for gate in instructions:
        if len(gate.wires) == 1 and not gate.metadata.get("is_channel"):
            continue
        if (
            len(gate.wires) != 2
            or gate.wires[0] == gate.wires[1]
            or gate.metadata
            or gate.params
            or getattr(gate, "parameter_slots", {})
        ):
            return False
        if gate.name == "swap" and gate.matrix is None:
            native = True
        elif (
            gate.name in ("prebuilt", "swap")
            and type(gate.matrix) is torch.Tensor
            and gate.matrix.shape == (4, 4)
            and gate.matrix.layout == torch.strided
            and gate.matrix.dtype == mps.dtype
            and gate.matrix.device == mps.device
        ):
            matrices.append(gate.matrix)
        else:
            return False
    if not native and not matrices:
        return False
    if mps.device.type == "cuda" and cuda_stream_is_capturing(mps.device):
        return False
    # Recheck carried values on every invocation, including cached programs.
    # The fixed gate registry can also be overridden by the caller.
    if native:
        fixed = mps._fixed_gate_matrix("swap")
        if fixed.shape != (4, 4) or fixed.layout != torch.strided:
            return False
        matrices.append(fixed)
    expected = (
        torch.eye(4, dtype=mps.dtype, device=mps.device)
        .view(2, 2, 4)
        .transpose(0, 1)
        .reshape(4, 4)
    )
    for start in range(0, len(matrices), 1024):
        block = torch.stack(matrices[start : start + 1024])
        if not torch.equal(block, expected.expand_as(block)):
            return False
    return True


def _product_forward(
    instructions: tuple[Instruction, ...],
    mps: MPSState,
    *,
    parameter_bindings: tuple[torch.Tensor, ...] | None = None,
) -> bool:
    """Fold product-state gates into one batched action per logical factor."""
    if (
        torch.is_grad_enabled()
        or not _opt_in_environment_flag("FQ_MPS_PRODUCT_FORWARD")
        or mps.config.cutoff != 0
        or mps.device.type not in ("cpu", "cuda")
        or mps.dtype not in (torch.complex64, torch.complex128)
        or any(width != 1 for width in mps.bond_dims)
        or len(instructions) * mps.bsz > 1_048_576
    ):
        return False
    if mps.device.type == "cuda" and cuda_stream_is_capturing(mps.device):
        return False

    order = list(range(mps.n_qubits))
    histories: list[list[torch.Tensor]] = [[] for _ in order]
    swap_matrices: list[torch.Tensor] = []
    native_swap = False
    swap_count = 0
    for gate in instructions:
        if len(gate.wires) == 1:
            wire = gate.wires[0]
            mps._validate_qubit(wire)
            if gate.metadata:
                return False
            try:
                matrix = gate_matrix(
                    gate,
                    bsz=mps.bsz,
                    device=mps.device,
                    dtype=mps.dtype,
                    parameter_bindings=parameter_bindings,
                )
            except Exception:  # Let the ordinary path own refusal.
                return False
            if matrix.ndim == 2 and matrix.shape == (2, 2):
                matrix = matrix.unsqueeze(0).expand(mps.bsz, 2, 2)
            elif matrix.shape != (mps.bsz, 2, 2):
                return False
            histories[order[int(wire)]].append(matrix)
            continue
        if (
            len(gate.wires) != 2
            or gate.wires[0] == gate.wires[1]
            or gate.metadata
            or gate.params
            or getattr(gate, "parameter_slots", {})
        ):
            return False
        a, b = (int(wire) for wire in gate.wires)
        mps._validate_qubit(a)
        mps._validate_qubit(b)
        if gate.name == "swap" and gate.matrix is None:
            native_swap = True
        elif (
            gate.name in ("prebuilt", "swap")
            and type(gate.matrix) is torch.Tensor
            and gate.matrix.shape == (4, 4)
            and gate.matrix.layout == torch.strided
            and gate.matrix.dtype == mps.dtype
            and gate.matrix.device == mps.device
        ):
            swap_matrices.append(gate.matrix)
        else:
            return False
        order[a], order[b] = order[b], order[a]
        swap_count += 1
    if swap_count == 0:
        return False
    if native_swap:
        fixed = mps._fixed_gate_matrix("swap")
        if fixed.shape != (4, 4) or fixed.layout != torch.strided:
            return False
        swap_matrices.append(fixed)
    expected = (
        torch.eye(4, dtype=mps.dtype, device=mps.device)
        .view(2, 2, 4)
        .transpose(0, 1)
        .reshape(4, 4)
    )
    for start in range(0, len(swap_matrices), 1024):
        block = torch.stack(swap_matrices[start : start + 1024])
        if not torch.equal(block, expected.expand_as(block)):
            return False

    if not any(histories):
        mps.tensors[:] = [mps.tensors[factor] for factor in order]
    else:
        depth = max(len(gates) for gates in histories)
        if depth * mps.n_qubits * mps.bsz > 1_048_576:
            return False
        identity = (
            torch.eye(2, dtype=mps.dtype, device=mps.device)
            .unsqueeze(0)
            .expand(mps.bsz, 2, 2)
        )
        sites = torch.stack(
            [tensor.reshape(mps.bsz, 2) for tensor in mps.tensors], dim=0
        ).reshape(mps.n_qubits * mps.bsz, 2, 1)
        accumulated = (
            identity.unsqueeze(0)
            .expand(mps.n_qubits, -1, -1, -1)
            .reshape(mps.n_qubits * mps.bsz, 2, 2)
        )
        for level in range(depth):
            step = torch.stack(
                [
                    gates[level] if level < len(gates) else identity
                    for gates in histories
                ],
                dim=0,
            ).reshape(mps.n_qubits * mps.bsz, 2, 2)
            accumulated = step @ accumulated
        output = (accumulated @ sites).reshape(mps.n_qubits, mps.bsz, 2)
        factors = [
            output[factor].reshape(mps.bsz, 1, 2, 1) for factor in range(mps.n_qubits)
        ]
        mps.tensors[:] = [factors[factor] for factor in order]
    mps.eager_two_site_regions += swap_count
    mps._canonical_center_valid = False
    mps.orthogonality_center = None
    return True


def _packed_rotations(
    instructions: tuple[Instruction, ...],
    program: CompiledMPSProgram,
    mps: MPSState,
) -> dict[int, torch.Tensor]:
    """Build scalar RY/RZ pairs in one batch, without retaining device tensors."""
    if (
        mps.device.type != "cuda"
        or mps.bsz != 1
        or mps.dtype != torch.complex64
        or not _opt_in_environment_flag("FQ_MPS_PACK_ROTATIONS")
        or cuda_stream_is_capturing(mps.device)
    ):
        return {}
    indices = []
    angles: list[tuple[float, float]] = []
    scalars: list[torch.Tensor] = []
    for op in program.operations:
        if op.kind != "fused_one" or len(op.instruction_indices) != 2:
            continue
        first, second = op.instruction_indices
        y, z = instructions[first], instructions[second]
        if y.name != "ry" or z.name != "rz":
            continue
        if any(
            gate.matrix is not None
            or gate.metadata
            or bool(getattr(gate, "parameter_slots", ()))
            or len(gate.params) != 1
            or "theta" not in gate.params
            for gate in (y, z)
        ):
            continue
        a, b = y.params["theta"], z.params["theta"]
        if not scalars and type(a) is float and type(b) is float:
            angles.append((a, b))
        elif not angles and all(
            isinstance(value, torch.Tensor)
            and value.ndim == 0
            and value.device == mps.device
            and value.dtype == torch.float32
            and not value.requires_grad
            for value in (a, b)
        ):
            scalars.extend((a, b))
        else:
            continue
        indices.append(first)
    if len(indices) < 2:
        return {}
    params = (
        torch.stack(scalars).view(-1, 2)
        if scalars
        else torch.tensor(angles, device=mps.device, dtype=torch.float32)
    )
    combined = torch.bmm(rz_mat(params[:, 1:]), ry_mat(params[:, :1]))
    return dict(zip(indices, combined.unbind(), strict=True))


def _rotate_disjoint_sites(
    instructions: tuple[Instruction, ...],
    program: CompiledMPSProgram,
    start: int,
    mps: MPSState,
) -> int:
    """Consume a run of independent scalar rotations without crossing fusion."""
    buckets: dict[tuple[str, torch.Size], list[int]] = {}
    seen: set[int] = set()
    for pos in range(start, len(program.operations)):
        op = program.operations[pos]
        if op.kind != "one":
            break
        index = op.instruction_indices[0]
        gate = instructions[index]
        wire = gate.wires[0]
        if (
            wire in seen
            or gate.name not in ("rx", "ry", "rz")
            or gate.matrix is not None
            or gate.metadata
            or getattr(gate, "parameter_slots", {})
            or len(gate.params) != 1
            or type(gate.params.get("theta")) is not float
        ):
            break
        mps._validate_qubit(wire)
        seen.add(wire)
        buckets.setdefault((gate.name, mps.tensors[wire].shape), []).append(index)
    if len(seen) < 4:
        return start

    for (name, shape), indices in buckets.items():
        # Limit temporary site storage even when outer bonds grow.
        width = min(128, max(1, 65536 // shape.numel()))
        for offset in range(0, len(indices), width):
            chunk = indices[offset : offset + width]
            if len(chunk) == 1:
                mps.apply_instruction(instructions[chunk[0]])
                continue
            wires = [instructions[i].wires[0] for i in chunk]
            angles = torch.tensor(
                [instructions[i].params["theta"] for i in chunk],
                dtype=torch.float32,
                device=mps.device,
            )
            sites = torch.cat([mps.tensors[q] for q in wires])
            out = mps._rotate_sites(name, sites, angles)
            for q, site in zip(wires, out.unbind(), strict=True):
                mps.tensors[q] = site.unsqueeze(0)
    return start + len(seen)


def _apply_spatial_one_sites(
    instructions: tuple[Instruction, ...],
    program: CompiledMPSProgram,
    start: int,
    mps: MPSState,
) -> int:
    """Batch disjoint explicit one-site matrices without crossing a barrier."""
    buckets: dict[torch.Size, list[int]] = {}
    seen: set[int] = set()
    cursor = start
    while cursor < len(program.operations):
        operation = program.operations[cursor]
        if operation.kind != "one" or len(operation.instruction_indices) != 1:
            break
        index = operation.instruction_indices[0]
        gate = instructions[index]
        wire = gate.wires[0]
        if (
            wire in seen
            or not isinstance(gate.matrix, torch.Tensor)
            or gate.matrix.shape != (2, 2)
            or gate.matrix.layout != torch.strided
            or gate.metadata
            or gate.params
            or getattr(gate, "parameter_slots", {})
        ):
            break
        mps._validate_qubit(wire)
        seen.add(wire)
        buckets.setdefault(mps.tensors[wire].shape, []).append(index)
        cursor += 1
    if cursor - start < 4:
        return start

    for shape, indices in buckets.items():
        # Bound temporary site storage when outer bonds grow.
        width = min(128, 65536 // max(1, shape.numel()))
        if width < 2 or len(indices) == 1:
            for index in indices:
                mps.apply_instruction(instructions[index])
            continue
        for offset in range(0, len(indices), width):
            chunk = indices[offset : offset + width]
            if len(chunk) == 1:
                mps.apply_instruction(instructions[chunk[0]])
                continue
            wires = [instructions[index].wires[0] for index in chunk]
            gates = torch.stack(
                [
                    gate_matrix(
                        instructions[index],
                        bsz=1,
                        device=mps.device,
                        dtype=mps.dtype,
                    )
                    for index in chunk
                ]
            )
            sites = torch.cat([mps.tensors[wire] for wire in wires])
            output, routed = _apply_mps_one_site(sites, gates)
            for wire, site in zip(wires, output.unbind(0), strict=True):
                mps.tensors[wire] = site.unsqueeze(0)
            mps.triton_one_site_regions += int(routed)
            mps.spatial_one_site_bucket_count += 1
            mps.spatial_one_site_bucketed_gate_count += len(chunk)
    return cursor


@_scope_environment_flags_for_call
def run_local_mps(
    ir: CircuitIR,
    mps: MPSState,
    *,
    parameter_bindings: tuple[torch.Tensor, ...] | None = None,
    program_cache: dict[tuple[Any, ...], Any] | None = None,
    fuse_single_qubit: bool = True,
    spatial_bucket: bool = True,
) -> MPSState:
    """Apply one validated IR to an initialized local MPS."""

    instructions = tuple(ir)
    if (
        spatial_bucket
        and 10 <= mps.n_qubits <= 32
        and _opt_in_environment_flag("FQ_MPS_DIAGONAL_LAYERS")
        and _auto_enabled(mps.device)
    ):
        from .diagonal_layers import try_diagonal_layers

        if try_diagonal_layers(instructions, mps):
            return mps.orthogonalize_left()
    if (
        spatial_bucket
        and 10 <= mps.n_qubits <= 64
        and mps.n_qubits < len(instructions) <= 256
        and _opt_in_environment_flag("FQ_MPS_PRODUCT_LAYERS")
        and _auto_enabled(mps.device)
    ):
        from .product_layers import try_product_layers

        if try_product_layers(instructions, mps, fuse=fuse_single_qubit):
            return mps
    if _product_forward(instructions, mps, parameter_bindings=parameter_bindings):
        return mps
    product_swaps = _product_swaps(instructions, mps)
    # Narrow basis programs can also carry a rank-one storage proof.
    # Leave ordinary narrow rotation and entangling workloads unchanged.
    basis_controls = mps.device.type == "cpu" and (
        mps.n_qubits > 32
        or all(g.name in {"i", "x", "z", "cx", "ccx"} for g in instructions)
    )
    signature = (
        mps.n_qubits,
        mps.bsz,
        str(mps.device),
        mps.dtype,
        mps.config.max_bond,
        float(mps.config.cutoff),
        bool(fuse_single_qubit),
    )
    program_key = ("mps", signature)
    program = None if program_cache is None else program_cache.get(program_key)
    if program is None:
        program = CompiledMPSProgram.compile(
            instructions,
            signature=signature,
            fuse_single_qubit=fuse_single_qubit,
        )
        if program_cache is not None:
            program_cache[program_key] = program

    packed = _packed_rotations(instructions, program, mps)
    if mps.device.type == "cuda" and (
        mode := _training_mode("FQ_MPS_TRAINING_ROTATIONS", mps.device)
    ) in ("torch", "triton"):
        packed.update(
            _training_rotations(instructions, program, mps, mode, parameter_bindings)
        )
    batch_rotations = (
        spatial_bucket
        and not torch.is_grad_enabled()
        and mps.bsz == 1
        and mps.dtype == torch.complex64
        and mps.n_qubits >= 256
        and _auto_enabled(mps.device)
        and _opt_in_environment_flag("FQ_MPS_ROTATION_BUCKETS", "1")
    )
    batch_one = (
        spatial_bucket
        and not torch.is_grad_enabled()
        and mps.bsz == 1
        and _opt_in_environment_flag("FQ_MPS_SPATIAL_ONE_SITE")
    )
    route = None if product_swaps else exact_route(instructions, mps)
    consumed = 0
    warned_dense_fallback = False
    for position, operation in enumerate(program.operations):
        if position < consumed:
            continue
        group = operation.instruction_indices
        instruction = instructions[group[0]]
        if route is not None and group[0] == route.start:
            run_exact_route(instructions, mps, route)
            break
        if group[0] in packed:
            mps.apply_one(packed[group[0]], int(instruction.wires[0]))
            continue
        if (
            batch_rotations
            and operation.kind == "one"
            and instruction.name in ("rx", "ry", "rz")
        ):
            consumed = _rotate_disjoint_sites(instructions, program, position, mps)
            if consumed > position:
                continue
        if batch_one and operation.kind == "one" and instruction.matrix is not None:
            consumed = _apply_spatial_one_sites(instructions, program, position, mps)
            if consumed > position:
                continue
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
        if product_swaps and len(instruction.wires) == 2:
            for index in group:
                a, b = instructions[index].wires
                mps._validate_qubit(a)
                mps._validate_qubit(b)
                mps.tensors[a], mps.tensors[b] = mps.tensors[b], mps.tensors[a]
            mps.eager_two_site_regions += len(group)
            mps._canonical_center_valid = False
            mps.orthogonality_center = None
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
                    mps.apply_instruction(instructions[index], parameter_bindings)
                continue
            matrices = [
                gate_matrix(
                    instructions[index],
                    bsz=mps.bsz,
                    device=mps.device,
                    dtype=mps.dtype,
                    parameter_bindings=parameter_bindings,
                )
                for index in group
            ]
            mps.apply_two_bucket(
                matrices,
                [min(instructions[index].wires) for index in group],
            )
            continue
        if len(group) == 1:
            mps.apply_instruction(instruction, parameter_bindings)
            continue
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
