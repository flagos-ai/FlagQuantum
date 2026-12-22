"""Local noiseless MPS numerical execution."""

from __future__ import annotations

import os
import warnings
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction

from ..gate_matrix import gate_matrix
from ..kernels.dispatch import _opt_in_environment_flag
from ..matrices import ry_mat, rz_mat
from .controlled import (
    bridge_controlled_site,
    controlled_fits,
    diagonal_cycle_closure,
    expand_controlled_site,
)
from .exact_routing import exact_route, run_exact_route
from .models import CompiledMPSProgram
from .one_site_dispatch import _apply_mps_one_site
from .state import MPSState, _balanced_forward
from .svd_dispatch import _DOUBLE_JACOBI_SCOPE, _jacobi_dtype_enabled
from .swap_reports import try_adjacent_run
from .training_policy import _auto_enabled, _training_mode
from .training_rotations import _training_rotations


def _cycle_rank_enabled(
    device: torch.device, dtype: torch.dtype, svd_driver: str | None
) -> bool:
    """Respect explicit overrides before consulting the measured A800 policy."""
    if os.getenv("FQ_MPS_CYCLE_RANK", "auto") != "auto":
        return _opt_in_environment_flag("FQ_MPS_CYCLE_RANK")
    # Avoid growing roundoff-only directions before later capped splits.
    # The rank-four proof is checked separately against the actual gates.
    if (
        device.type == "cpu"
        and dtype == torch.complex64
        and svd_driver == "gesvd"
        and os.getenv("FQ_MPS_PRECISE_FORWARD") == "1"
    ):
        return True
    return (
        dtype in (torch.complex64, torch.complex128)
        and svd_driver == "gesvd"
        and _auto_enabled(device)
    )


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
        or not _opt_in_environment_flag("FQ_MPS_STRUCTURAL_RANK")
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
            or getattr(gate, "parameter_slots", ())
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
    if mps.device.type == "cuda":
        with torch.cuda.device(mps.device):
            if torch.cuda.is_current_stream_capturing():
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


def _inactive_controls(
    instructions: tuple[Instruction, ...], mps: MPSState
) -> set[int]:
    """Prove a whole product circuit consists of local gates, swaps and no-ops.

    Only tiny boolean masks cross the device boundary. Reject the entire
    plan before mutation if even one two-site gate lacks a proof.
    """
    if (
        torch.is_grad_enabled()
        or not _opt_in_environment_flag("FQ_MPS_STRUCTURAL_RANK")
        or mps.config.cutoff != 0
        or mps.device.type not in ("cpu", "cuda")
        or mps.dtype not in (torch.complex64, torch.complex128)
        or any(w != 1 for w in mps.bond_dims)
    ):
        return set()
    matrices = []
    remote = False
    for gate in instructions:
        if len(gate.wires) == 1 and not gate.metadata.get("is_channel"):
            continue
        if (
            len(gate.wires) != 2
            or gate.wires[0] == gate.wires[1]
            or gate.name != "prebuilt"
            or gate.metadata
            or gate.params
            or getattr(gate, "parameter_slots", ())
            or type(gate.matrix) is not torch.Tensor
            or gate.matrix.shape != (4, 4)
            or gate.matrix.layout != torch.strided
            or gate.matrix.dtype != mps.dtype
            or gate.matrix.device != mps.device
            or len(matrices) >= 1024
        ):
            return set()
        remote |= abs(gate.wires[0] - gate.wires[1]) > 1
        matrices.append(gate.matrix)
    if not remote:
        return set()
    if mps.device.type == "cuda":
        with torch.cuda.device(mps.device):
            if torch.cuda.is_current_stream_capturing():
                return set()

    block = torch.stack(matrices)
    eye = torch.eye(4, device=mps.device, dtype=mps.dtype)
    swap = eye.view(2, 2, 4).transpose(0, 1).reshape(4, 4)
    swaps = (block == swap).flatten(1).all(1)
    # A zero on the first wire permits columns 0,1. On the second
    # wire it permits columns 0,2. Test the full output of each column.
    columns = (block == eye).all(1)
    finite = torch.isfinite(block).flatten(1).all(1)
    first = finite & columns[:, 0] & columns[:, 1]
    second = finite & columns[:, 0] & columns[:, 2]
    zero = (torch.stack(mps.tensors) == 0)[:, :, :, 1, :].flatten(1).all(1)
    flags = torch.cat((zero, swaps, first, second)).tolist()
    n, k = mps.n_qubits, len(matrices)
    known = flags[:n]
    skipped = set()
    pos = n
    for index, gate in enumerate(instructions):
        if len(gate.wires) == 1:
            known[gate.wires[0]] = False
            continue
        a, b = gate.wires
        if flags[pos]:
            known[a], known[b] = known[b], known[a]
        elif (known[a] and flags[pos + k]) or (known[b] and flags[pos + 2 * k]):
            skipped.add(index)
        else:
            return set()
        pos += 1
    return skipped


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
        or torch.cuda.is_current_stream_capturing()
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
            or getattr(gate, "parameter_slots", ())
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


def _expand_diagonal_run(
    instructions: tuple[Instruction, ...],
    start: int,
    mps: MPSState,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
) -> int:
    """Fuse target and subsequent control for a directed diagonal path."""
    first = instructions[start].wires[0]
    step = instructions[start].wires[1] - first
    if abs(step) != 1:
        return start
    end = start
    wire = first
    while end < len(instructions):
        gate = instructions[end]
        if gate.name not in ("prebuilt", "rzz") or gate.wires != (wire, wire + step):
            break
        wire += step
        end += 1
    if end - start < 4:
        return start
    mps._validate_qubit(first)
    mps._validate_qubit(wire)
    phases = [
        gate_matrix(
            gate,
            bsz=1,
            device=mps.device,
            dtype=mps.dtype,
            parameter_bindings=parameter_bindings,
        )
        .diagonal(dim1=-2, dim2=-1)
        .reshape(4)
        for gate in instructions[start:end]
    ]
    mps.tensors[first] = expand_controlled_site(
        mps.tensors[first], control=True, left=step > 0, gate="cz"
    )
    groups: dict[torch.Size, list[int]] = {}
    for q in range(first + step, wire, step):
        groups.setdefault(mps.tensors[q].shape, []).append(q)
    for wires in groups.values():
        for pos in range(0, len(wires), 32):
            batch = wires[pos : pos + 32]
            sites = torch.cat([mps.tensors[q] for q in batch])
            diagonal = torch.stack([phases[abs(q - first) - 1] for q in batch])
            result = expand_controlled_site(
                sites,
                control=False,
                left=step < 0,
                gate="prebuilt",
                diagonal=diagonal,
                project_opposite=True,
            )
            for q, site in zip(batch, result.split(1), strict=True):
                mps.tensors[q] = site
    mps.tensors[wire] = expand_controlled_site(
        mps.tensors[wire],
        control=False,
        left=step < 0,
        gate="prebuilt",
        diagonal=phases[-1],
    )
    mps.eager_two_site_regions += end - start
    mps.controlled_expansion_count += end - start
    mps._canonical_center_valid = False
    mps.orthogonality_center = None
    return end


def _expand_adjacent_run(
    instructions: tuple[Instruction, ...], start: int, mps: MPSState
) -> int:
    """Batch endpoint maps of a proven exact adjacent CX/CZ run.

    The virtual branch is appended independently at each endpoint.
    Preserve each site's gate order even when successive gates share
    a wire. Only pack along the virtual axis the map leaves unchanged.
    """
    layers: list[list[tuple[int, bool, bool, str]]] = []
    depths: dict[int, int] = {}
    end = start
    while end < len(instructions):
        gate = instructions[end]
        if gate.name not in ("cx", "cz") or len(gate.wires) != 2:
            break
        a, b = gate.wires
        if abs(a - b) != 1:
            break
        for wire in (a, b):
            depth = depths.get(wire, 0)
            if depth == len(layers):
                layers.append([])
            layers[depth].append((wire, wire == a, wire == min(a, b), gate.name))
            depths[wire] = depth + 1
        end += 1
    if end - start < 4:
        return start
    for wire in depths:
        mps._validate_qubit(wire)
    for layer in layers:
        groups: dict[tuple[bool, bool, str, torch.Size], list[int]] = {}
        for wire, control, left, name in layer:
            key = (control, left, name, mps.tensors[wire].shape)
            groups.setdefault(key, []).append(wire)
        for (control, left, name, shape), wires in groups.items():
            axis = 1 if left else 3
            for pos in range(0, len(wires), 32):
                batch = wires[pos : pos + 32]
                sites = [mps.tensors[q] for q in batch]
                packed = sites[0] if len(batch) == 1 else torch.cat(sites, dim=axis)
                result = expand_controlled_site(
                    packed, control=control, left=left, gate=name
                )
                for q, site in zip(
                    batch, result.split(shape[axis], dim=axis), strict=True
                ):
                    mps.tensors[q] = site
    mps.eager_two_site_regions += end - start
    mps.controlled_expansion_count += end - start
    mps._canonical_center_valid = False
    mps.orthogonality_center = None
    return end


def _apply_spatial_one_sites(
    instructions: tuple[Instruction, ...],
    program: CompiledMPSProgram,
    position: int,
    mps: MPSState,
    *,
    pack: bool = False,
    inactive: set[int] | None = None,
) -> int:
    """Batch disjoint explicit matrices without crossing a fusion boundary."""
    by_shape: dict[torch.Size, list[int]] = {}
    seen: set[int] = set()
    start = program.operations[position].instruction_indices[0]
    end = start
    for cursor in range(position, len(program.operations)):
        op = program.operations[cursor]
        if op.instruction_indices[0] != end:
            break
        # Only cross complete operations proved to be identities on this
        # invocation. A real swap changes wire ownership and ends the batch.
        if (
            inactive
            and end in inactive
            and all(
                i == end + offset and i in inactive
                for offset, i in enumerate(op.instruction_indices)
            )
        ):
            end += len(op.instruction_indices)
            continue
        if op.kind != "one":
            break
        gate = instructions[end]
        wire = gate.wires[0]
        if (
            wire in seen
            or not isinstance(gate.matrix, torch.Tensor)
            or gate.matrix.shape != (2, 2)
            or gate.matrix.layout != torch.strided
            or gate.metadata
            or gate.params
            or getattr(gate, "parameter_slots", ())
        ):
            break
        mps._validate_qubit(wire)
        seen.add(wire)
        by_shape.setdefault(mps.tensors[wire].shape, []).append(end)
        end += 1
    if len(seen) < 4:
        return start
    skipped = end - start - len(seen)
    if skipped:
        mps.eager_two_site_regions += skipped
        mps._canonical_center_valid = False
        mps.orthogonality_center = None
    for shape, indices in by_shape.items():
        # Limit each packed operand to 65536 complex elements. Large sites
        # already qualify for the standard per-site contraction.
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
            gates = None
            if pack:
                from .rank_local import _packed_site_matrices

                gates = _packed_site_matrices(
                    [instructions[index] for index in chunk], mps.tensors[wires[0]]
                )
            if gates is None:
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
            sites = torch.cat([mps.tensors[q] for q in wires])
            output, routed = _apply_mps_one_site(sites, gates)
            for wire, site in zip(wires, output.split(1), strict=True):
                mps.tensors[wire] = site
            mps.triton_one_site_regions += int(routed)
            mps.spatial_one_site_bucket_count += 1
            mps.spatial_one_site_bucketed_gate_count += len(chunk)
    return end


def _group_adjacent_enabled(mps: MPSState) -> bool:
    """Restrict deferred reports to the measured short-bond Jacobi path."""
    return (
        mps.config.max_bond in range(2, 9)
        and mps.device.type == "cuda"
        and _jacobi_dtype_enabled(mps.dtype)
        and mps.bsz == 1
        and mps.config.svd_driver == "gesvd"
        and not mps._structural_rank
        and _balanced_forward(mps.config, mps._cap_may_bind)
        and (
            _auto_enabled(mps.device)
            if os.getenv("FQ_MPS_GROUP_ADJACENT_REPORTS", "auto") == "auto"
            else _opt_in_environment_flag("FQ_MPS_GROUP_ADJACENT_REPORTS")
        )
        and _training_mode("FQ_TRITON_MPS_JACOBI", mps.device) == "1"
        and not torch.cuda.is_current_stream_capturing()
    )


def _adjacent_run(
    instructions: tuple[Instruction, ...],
    program: CompiledMPSProgram,
    position: int,
    mps: MPSState,
) -> int:
    """Do not cross disjoint buckets, reversed operands or dynamic gates."""
    start = program.operations[position].instruction_indices[0]
    route = []
    matrices = []
    for cursor in range(position, min(position + 64, len(program.operations))):
        op = program.operations[cursor]
        index = start + len(route)
        if op.kind != "adjacent_two" or op.instruction_indices != (index,):
            break
        gate = instructions[index]
        left, right = gate.wires
        if (
            right != left + 1
            or not isinstance(gate.matrix, torch.Tensor)
            or gate.matrix.shape != (4, 4)
            or gate.matrix.layout != torch.strided
            or gate.matrix.requires_grad
            or gate.metadata
            or gate.params
            or getattr(gate, "parameter_slots", ())
        ):
            break
        mps._validate_qubit(left)
        mps._validate_qubit(right)
        route.append(left)
        matrices.append(gate_matrix(gate, bsz=1, device=mps.device, dtype=mps.dtype))
    if len(route) < 3:
        return start
    if not try_adjacent_run(mps, tuple(route), matrices):
        for bond, matrix in zip(route, matrices, strict=True):
            mps.apply_two(matrix, bond)
    return start + len(route)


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
    # Opt in only from a product state. Expanding an existing nontrivial
    # bond could exceed the cap proved for the circuit alone.
    expand_controls = (
        _opt_in_environment_flag("FQ_MPS_CONTROLLED_EXPANSION")
        and not torch.is_grad_enabled()
        and mps.bsz == 1
        and mps.config.cutoff == 0
        and mps.config.max_bond is not None
        and all(width == 1 for width in mps.bond_dims)
        and controlled_fits(instructions, mps.config.max_bond, local=True)
    )
    if (
        expand_controls
        and spatial_bucket
        and 10 <= mps.n_qubits <= 32
        and _opt_in_environment_flag("FQ_MPS_DIAGONAL_LAYERS", "1")
        and _opt_in_environment_flag("FQ_MPS_SPATIAL_ONE_SITE")
        and _opt_in_environment_flag("FQ_TRITON_MPS_CONTROLLED")
        and _auto_enabled(mps.device)
    ):
        from .diagonal_layers import try_diagonal_layers

        if try_diagonal_layers(instructions, mps):
            return mps._orthogonalize_left_single(
                small_qr=_opt_in_environment_flag("FQ_MPS_DIAGONAL_QR")
                and _opt_in_environment_flag("FQ_TRITON_MPS_QR")
            )
    if (
        expand_controls
        and spatial_bucket
        and 512 <= mps.n_qubits <= 1024
        and (
            (mps.config.max_bond == 32 and len(instructions) <= 16384)
            or (mps.config.max_bond == 64 and len(instructions) <= 20480)
        )
        and mps.dtype == torch.complex64
        and _opt_in_environment_flag("FQ_MPS_SPATIAL_ONE_SITE")
        and _opt_in_environment_flag("FQ_TRITON_MPS_CONTROLLED")
        and _auto_enabled(mps.device)
        and _opt_in_environment_flag("FQ_MPS_LOCAL_EXPANSION", "1")
        and torch.cuda.current_stream(mps.device)
        == torch.cuda.default_stream(mps.device)
    ):
        from .expansion_graph import local_expansion

        grouped = local_expansion(instructions, mps.tensors)
        if grouped is not None:
            mps.tensors, pairs = grouped
            mps.controlled_expansion_count += pairs
            mps.eager_two_site_regions += pairs
            mps._canonical_center_valid = False
            mps.orthogonality_center = None
            with torch.cuda.device(mps.device):
                return mps._orthogonalize_left_single(
                    local_prefix=_opt_in_environment_flag("FQ_MPS_LOCAL_PREFIX", "1")
                )
    if (
        not expand_controls
        and spatial_bucket
        and 10 <= mps.n_qubits <= 64
        and mps.n_qubits < len(instructions) <= 256
        and _opt_in_environment_flag("FQ_MPS_STRUCTURAL_RANK")
        and _opt_in_environment_flag("FQ_MPS_SPATIAL_ONE_SITE")
        and _opt_in_environment_flag("FQ_MPS_LOCAL_PACK", "1")
        and _opt_in_environment_flag("FQ_MPS_PRODUCT_LAYERS", "1")
        and _auto_enabled(mps.device)
    ):
        from .product_layers import try_product_layers

        if try_product_layers(instructions, mps, fuse=fuse_single_qubit):
            return mps
    product_swaps = not expand_controls and _product_swaps(instructions, mps)
    inactive = (
        _inactive_controls(instructions, mps)
        if not expand_controls and not product_swaps
        else set()
    )
    closure = None
    if (
        not (expand_controls or product_swaps or inactive)
        and mps.bsz == 1
        and mps.config.max_bond is not None
        and mps.config.max_bond > 4
        and _balanced_forward(mps.config, mps._cap_may_bind)
        and _cycle_rank_enabled(mps.device, mps.dtype, mps.config.svd_driver)
        and all(width == 1 for width in mps.bond_dims)
        and not (mps.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
    ):
        closure = diagonal_cycle_closure(instructions, mps.n_qubits)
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
    batch_controls = (
        expand_controls
        and spatial_bucket
        and _opt_in_environment_flag("FQ_TRITON_MPS_CONTROLLED")
    )
    batch_one = (
        spatial_bucket
        and not torch.is_grad_enabled()
        and mps.bsz == 1
        and _opt_in_environment_flag("FQ_MPS_SPATIAL_ONE_SITE")
    )
    pack_local = (
        mps.n_qubits >= 10
        and mps.bsz == 1
        and mps.dtype == torch.complex64
        and not torch.is_grad_enabled()
        and _auto_enabled(mps.device)
        and _opt_in_environment_flag("FQ_MPS_LOCAL_PACK", "1")
    )
    group_adjacent = not (
        expand_controls or product_swaps or inactive
    ) and _group_adjacent_enabled(mps)
    route = (
        None
        if expand_controls or product_swaps or inactive or packed
        else exact_route(instructions, mps)
    )
    double_start = mps._double_start
    consumed = 0
    warned_dense_fallback = False
    for position, operation in enumerate(program.operations):
        group = operation.instruction_indices
        if group[-1] < consumed:
            continue
        if group[0] < consumed:
            group = tuple(i for i in group if i >= consumed)
            if not group:
                continue
        if double_start is not None and group[0] >= double_start:
            # run_mps owns the outer token and restores it even on failure.
            _DOUBLE_JACOBI_SCOPE.set(True)
            double_start = None
        instruction = instructions[group[0]]
        if route is not None and group[0] == route.start:
            run_exact_route(instructions, mps, route)
            break
        if group[0] in packed:
            mps.apply_one(packed[group[0]], int(instruction.wires[0]))
            continue
        if batch_one and operation.kind == "one" and instruction.matrix is not None:
            consumed = _apply_spatial_one_sites(
                instructions,
                program,
                position,
                mps,
                pack=pack_local,
                inactive=inactive if pack_local else None,
            )
            if consumed > group[0]:
                continue
        if group_adjacent and operation.kind == "adjacent_two":
            consumed = _adjacent_run(instructions, program, position, mps)
            if consumed > group[0]:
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
        if (product_swaps or inactive) and len(instruction.wires) == 2:
            for index in group:
                if index in inactive:
                    continue
                a, b = instructions[index].wires
                mps._validate_qubit(a)
                mps._validate_qubit(b)
                mps.tensors[a], mps.tensors[b] = mps.tensors[b], mps.tensors[a]
            mps.eager_two_site_regions += len(group)
            mps._canonical_center_valid = False
            mps.orthogonality_center = None
            continue
        if expand_controls and len(instruction.wires) == 2:
            for index in group:
                if index < consumed:
                    continue
                gate = instructions[index]
                # A disjoint bucket can start with a different gate type.
                # Check each unconsumed index for a new directed run.
                if batch_controls:
                    if gate.name in ("cx", "cz"):
                        consumed = _expand_adjacent_run(instructions, index, mps)
                    else:
                        consumed = _expand_diagonal_run(
                            instructions, index, mps, parameter_bindings
                        )
                    if consumed > index:
                        continue
                left, right = sorted(gate.wires)
                mps._validate_qubit(left)
                mps._validate_qubit(right)
                diagonal = None
                if gate.name in ("rzz", "prebuilt"):
                    diagonal = gate_matrix(
                        gate,
                        bsz=mps.bsz,
                        device=mps.device,
                        dtype=mps.dtype,
                        parameter_bindings=parameter_bindings,
                    ).diagonal(dim1=-2, dim2=-1)
                for wire in range(left + 1, right):
                    mps.tensors[wire] = bridge_controlled_site(mps.tensors[wire])
                for wire in gate.wires:
                    mps.tensors[wire] = expand_controlled_site(
                        mps.tensors[wire],
                        control=wire == gate.wires[0],
                        left=wire == left,
                        gate=gate.name,
                        diagonal=diagonal,
                    )
                mps.eager_two_site_regions += 1
                mps.controlled_expansion_count += 1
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
            # Fixed gates share one lookup within this bucket only. A carried
            # matrix or binding always takes the usual per-instruction path.
            shared = (
                pack_local
                and instruction.name in ("cx", "cz")
                and all(
                    g.name == instruction.name
                    and g.matrix is None
                    and not g.params
                    and not g.metadata
                    and not getattr(g, "parameter_slots", ())
                    for g in (instructions[i] for i in group)
                )
            )
            matrices = [
                gate_matrix(
                    instructions[index],
                    bsz=mps.bsz,
                    device=mps.device,
                    dtype=mps.dtype,
                    parameter_bindings=parameter_bindings,
                )
                for index in (group[:1] if shared else group)
            ]
            if shared:
                matrices *= len(group)
            mps.apply_two_bucket(
                matrices,
                [min(instructions[index].wires) for index in group],
            )
            continue
        if group[0] == closure:
            mps._cycle_rank = True
            try:
                mps.apply_instruction(instruction, parameter_bindings)
            finally:
                mps._cycle_rank = False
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
    return mps.orthogonalize_left() if expand_controls else mps
