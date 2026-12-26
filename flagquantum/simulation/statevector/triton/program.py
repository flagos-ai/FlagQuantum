"""Differentiable matrix evolution with Triton kernels."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any, cast

import torch
from torch.autograd.function import once_differentiable

from . import schedule as triton_schedule
from . import tiles as triton_tiles
from .cost import cuda_launch_costs, cuda_wide_matrix_costs
from .dense import PRECOMPOSED_GATE
from .product import (
    ProductPrefix,
    materialize_product_prefix,
    try_finish_indexed_product,
)
from .schedule import (
    _MAX_GATES_FOR_DIAGONAL_SEARCH,
    _MIN_AUTO_TILE_GATES,
    _TWO_QUBIT_DIAGONALS,
    _can_fuse_diagonal,
    _factor_pair_steps,
    _factor_steps,
    _matrix_program_steps,
    _MatrixApplication,
    _single_qubit_launches,
)


def _launch(
    state: torch.Tensor, matrix: torch.Tensor, qubits: tuple[int, ...]
) -> torch.Tensor:
    kernel: Any = import_module(
        "flagquantum.simulation.kernels.triton.statevector.program"
    )
    module: Any = getattr(torch, state.device.type)
    with module.device(state.device):
        return cast(
            torch.Tensor,
            kernel.launch_matrix(state.contiguous(), matrix.contiguous(), qubits),
        )


def _launch_two_local_matrices(
    state: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    first_qubit: int,
    second_qubit: int,
) -> torch.Tensor:
    kernel: Any = import_module(
        "flagquantum.simulation.kernels.triton.statevector.program"
    )
    with torch.accelerator.device_index(state.device.index):
        return cast(
            torch.Tensor,
            kernel.launch_two_local_matrices(
                state,
                first.contiguous(),
                second.contiguous(),
                first_qubit,
                second_qubit,
            ),
        )


def _launch_diagonal_region(
    state: torch.Tensor,
    matrices: tuple[torch.Tensor, ...],
    qubits: tuple[tuple[int, ...], ...],
) -> torch.Tensor:
    from ...kernels.triton.statevector.diagonal import launch_two_qubit_diagonal_region

    with torch.accelerator.device_index(state.device.index):
        return launch_two_qubit_diagonal_region(state, matrices, qubits)


def _launch_cx_region(
    state: torch.Tensor, qubits: tuple[tuple[int, ...], ...], n_qubits: int
) -> torch.Tensor:
    from ..cx_sequence_dispatch import (
        _apply_cataloged_cx_sequence,
        _build_cx_sequence_masks,
    )

    controls, targets = zip(*qubits, strict=True)
    control_masks, target_masks, reverse_controls, reverse_targets = (
        _build_cx_sequence_masks(
            controls,
            targets,
            n_qubits=n_qubits,
            device=state.device,
            non_blocking=True,
        )
    )
    return _apply_cataloged_cx_sequence(
        state,
        control_masks=control_masks,
        target_masks=target_masks,
        reverse_control_masks=reverse_controls,
        reverse_target_masks=reverse_targets,
        n_wires=n_qubits,
    )


def _launch_rz_cx_ry_cx(
    state: torch.Tensor,
    rz: torch.Tensor,
    ry: torch.Tensor,
    rz_qubit: int,
    control: int,
    target: int,
) -> torch.Tensor:
    kernel: Any = import_module(
        "flagquantum.simulation.kernels.triton.statevector.program"
    )
    module: Any = getattr(torch, state.device.type)
    with module.device(state.device):
        return cast(
            torch.Tensor,
            kernel.launch_rz_cx_ry_cx(state, rz, ry, rz_qubit, control, target),
        )


class _ApplyMatrix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, state: torch.Tensor, matrix: torch.Tensor, qubits: tuple[int, ...]
    ) -> torch.Tensor:
        ctx.save_for_backward(state, matrix)
        ctx.save_for_forward(state, matrix)
        ctx.qubits = qubits
        return _launch(state, matrix, qubits)

    @staticmethod
    def jvp(
        ctx: Any,
        state_t: torch.Tensor | None,
        matrix_t: torch.Tensor | None,
        qubits_t: tuple[int, ...] | None,
    ) -> torch.Tensor | None:
        state, matrix = ctx.saved_tensors
        state_tangent = (
            None if state_t is None else _launch(state_t, matrix, ctx.qubits)
        )
        matrix_tangent = (
            None if matrix_t is None else _launch(state, matrix_t, ctx.qubits)
        )
        if state_tangent is None:
            return matrix_tangent
        if matrix_tangent is None:
            return state_tangent
        return state_tangent + matrix_tangent

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, upstream: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        state, matrix = ctx.saved_tensors
        state_gradient = matrix_gradient = None
        if ctx.needs_input_grad[0]:
            state_gradient = _launch(upstream, matrix.mH.resolve_conj(), ctx.qubits)
        if ctx.needs_input_grad[1]:
            n_qubits = state.numel().bit_length() - 1
            order = (*ctx.qubits, *(w for w in range(n_qubits) if w not in ctx.qubits))
            # The gate-matrix VJP uses Torch; reverse state evolution uses Triton.
            before = (
                state.reshape((2,) * n_qubits)
                .permute(order)
                .reshape(matrix.shape[0], -1)
            )
            after = (
                upstream.reshape((2,) * n_qubits)
                .permute(order)
                .reshape(matrix.shape[0], -1)
            )
            matrix_gradient = after @ before.mH
        return state_gradient, matrix_gradient, None


def _launch_dense_region(
    state: torch.Tensor,
    matrix: torch.Tensor,
    qubits: tuple[int, ...],
    *,
    allow_inplace: bool = False,
) -> torch.Tensor:
    from ...kernels.triton.statevector.tiles.amplitude import (
        launch_shared_dense_region,
        try_launch_dense_tile_aot,
    )

    with torch.accelerator.device_index(state.device.index):
        if len(qubits) == 2 and state.numel() > 1 << 27:
            return _launch(state, matrix, qubits)
        if (
            len(qubits) == 2
            and state.numel() <= 1 << 30
            and matrix.device == state.device
            and matrix.dtype == state.dtype == torch.complex64
            and matrix.is_contiguous()
            and not (matrix.is_conj() or matrix.is_neg())
        ):
            from ...kernels.triton.statevector.aot.launch import launch_small_matrix_aot
            from ...kernels.triton.statevector.runtime_tile_aot import (
                small_matrix_aot_functions,
            )

            functions = small_matrix_aot_functions(state.device, (2,))
            if functions is not None:
                output = torch.empty_like(state)
                n_qubits = state.numel().bit_length() - 1
                bits = tuple(n_qubits - wire - 1 for wire in qubits)
                launch_small_matrix_aot(functions[2], state, matrix, output, bits)
                return output
            return _launch(state, matrix, qubits)
        offline = try_launch_dense_tile_aot(
            state, matrix, qubits, allow_inplace=allow_inplace
        )
        if offline is not None:
            return offline
        result = launch_shared_dense_region(state, matrix, qubits)
    triton_tiles.record_tile_launch(state.device, len(qubits))
    return result


def _launch_dense_matmul(state: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply a small matrix on the contiguous low bits of the state index."""
    dim = matrix.shape[0]
    return torch.mm(state.view(-1, dim), matrix.T).view_as(state)


def evolve_matrix_program(
    matrices: tuple[torch.Tensor, ...],
    *,
    qubits: tuple[tuple[int, ...], ...],
    n_qubits: int,
    device: str,
    gate_names: tuple[str, ...] = (),
    capturing: bool = False,
    tile_fusion: bool | None = None,
    dependency_tiles: bool = False,
    runtime_tile_gates: bool = False,
    initial_product: ProductPrefix | None = None,
    dense_matmul: bool = False,
    offline_matrices: _MatrixApplication | None = None,
    inplace_dense_regions: bool = False,
    factor_triples: bool = False,
    state_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if len(matrices) != len(qubits):
        raise ValueError("Triton matrix and qubit counts must match")
    needs_gradients = torch.is_grad_enabled() and any(
        matrix.requires_grad for matrix in matrices
    )
    allow_inplace = inplace_dense_regions and not (needs_gradients or capturing)
    if (
        allow_inplace
        and not dense_matmul
        and len(matrices) == 1
        and gate_names == (PRECOMPOSED_GATE,)
    ):
        finished = try_finish_indexed_product(
            initial_product, n_qubits, matrices[0], qubits[0]
        )
        if finished is not None:
            return finished
    resolved_dtype = state_dtype or (matrices[0].dtype if matrices else torch.complex64)
    if initial_product is None:
        state = torch.zeros((1, 2**n_qubits), dtype=resolved_dtype, device=device)
        state[0, :1].fill_(1)
    else:
        state = materialize_product_prefix(initial_product, n_qubits, device)
    can_tile = (
        state.is_cuda
        and state.dtype == torch.complex64
        and 3 <= n_qubits <= 30
        and not (needs_gradients or capturing)
    )
    auto_costs = (
        cuda_launch_costs(state.device, n_qubits)
        if tile_fusion is None
        and can_tile
        and _MIN_AUTO_TILE_GATES <= len(qubits) <= _MAX_GATES_FOR_DIAGONAL_SEARCH
        else None
    )
    if (
        state.dtype == torch.complex64
        and not _TWO_QUBIT_DIAGONALS.isdisjoint(gate_names)
        and _can_fuse_diagonal(
            n_qubits,
            cuda=state.is_cuda,
            gradients=needs_gradients,
            capturing=capturing,
        )
    ):
        schedule = triton_schedule._select_matrix_schedule(
            qubits,
            gate_names,
            n_qubits=n_qubits,
            cuda=True,
            gradients=False,
            device=state.device,
        )
        matrices = tuple(matrices[index] for index in schedule.order)
        if tile_fusion or auto_costs is not None:
            gate_names = tuple(gate_names[index] for index in schedule.order)
        qubits = schedule.qubits
        steps = iter(schedule.steps)
    elif state.dtype == torch.complex128:
        steps = (("matrix", index, index + 1) for index in range(len(qubits)))
    else:
        steps = _matrix_program_steps(
            qubits,
            gate_names,
            n_qubits=n_qubits,
            cuda=state.is_cuda,
            gradients=needs_gradients,
            capturing=capturing,
        )
    if can_tile and (tile_fusion or auto_costs is not None):
        if not gate_names:
            gate_names = ("",) * len(qubits)
        baseline_steps = tuple(steps)
        tiled = None
        if auto_costs is not None:
            tiled = triton_tiles._select_runtime_tiles(
                baseline_steps, qubits, gate_names, n_qubits, state.device, auto_costs
            )
            runtime_tile_gates = tiled is not None
        elif dependency_tiles:
            tiled = triton_tiles._dependency_tile_schedule(
                baseline_steps, qubits, gate_names, n_qubits
            )
        elif tile_fusion:
            baseline_steps = tuple(
                triton_tiles._tile_matrix_steps(baseline_steps, qubits)
            )
        steps = iter(tiled.steps if tiled is not None else baseline_steps)
        if tiled is not None and tiled.order:
            matrices = tuple(matrices[index] for index in tiled.order)
            gate_names = tuple(gate_names[index] for index in tiled.order)
            qubits = tiled.qubits
    record_tile_launches = runtime_tile_gates and (
        auto_costs is not None or cuda_launch_costs(state.device, n_qubits) is not None
    )
    apply_matrix = offline_matrices or cast(
        Callable[..., torch.Tensor], _ApplyMatrix.apply
    )
    if allow_inplace and not dense_matmul:
        wide_costs = cuda_wide_matrix_costs(state.device, n_qubits)
        if wide_costs is not None and wide_costs.factor_pair:
            if factor_triples:
                steps = _factor_steps(
                    steps, qubits, n_qubits, wide_costs, factor_quads=True
                )
            else:
                steps = _factor_pair_steps(steps, qubits, n_qubits, wide_costs)
    for kind, start, end in steps:
        if kind == "factor_quad":
            from ...kernels.triton.statevector.factors.quad import launch_factor_quad

            with torch.accelerator.device_index(state.device.index):
                state = launch_factor_quad(
                    state, matrices[start:end], qubits[start:end]
                )
        elif kind == "factor_triple":
            from ...kernels.triton.statevector.factors.triple import (
                launch_factor_triple,
            )

            with torch.accelerator.device_index(state.device.index):
                state = launch_factor_triple(
                    state,
                    (matrices[start], matrices[start + 1], matrices[start + 2]),
                    (qubits[start], qubits[start + 1], qubits[start + 2]),
                )
        elif kind == "factor_pair":
            from ...kernels.triton.statevector.factors.pair import launch_factor_pair

            with torch.accelerator.device_index(state.device.index):
                state = launch_factor_pair(
                    state,
                    (matrices[start], matrices[start + 1]),
                    (qubits[start], qubits[start + 1]),
                )
        elif kind == "dense_region":
            if dense_matmul:
                state = _launch_dense_matmul(state, matrices[start])
            else:
                state = _launch_dense_region(
                    state, matrices[start], qubits[start], allow_inplace=allow_inplace
                )
        elif kind == "amplitude_tile":
            from ...kernels.triton.statevector.tiles.amplitude import (
                launch_amplitude_tile,
            )

            with torch.accelerator.device_index(state.device.index):
                state = launch_amplitude_tile(
                    state,
                    matrices[start:end],
                    qubits[start:end],
                    gate_names[start:end],
                    runtime_gates=runtime_tile_gates,
                )
            if record_tile_launches and all(
                matrix.dtype == state.dtype for matrix in matrices[start:end]
            ):
                width = len(
                    {wire for operands in qubits[start:end] for wire in operands}
                )
                triton_tiles.record_tile_launch(state.device, width)
        elif kind == "rz_cx_ry_cx":
            control, target = qubits[start + 1]
            state = _launch_rz_cx_ry_cx(
                state,
                matrices[start],
                matrices[start + 2],
                qubits[start][0],
                control,
                target,
            )
        elif kind == "cx_region":
            with torch.accelerator.device_index(state.device.index):
                state = _launch_cx_region(state, qubits[start:end], n_qubits)
        elif kind == "diagonal_region":
            state = _launch_diagonal_region(
                state, matrices[start:end], qubits[start:end]
            )
        elif kind == "single_qubit_region":
            region: dict[tuple[int, ...], torch.Tensor] = {}
            for gate_qubits, matrix in zip(
                qubits[start:end], matrices[start:end], strict=True
            ):
                if gate_qubits in region:
                    matrix = matrix @ region[gate_qubits]
                region[gate_qubits] = matrix
            for launch_qubits in _single_qubit_launches(
                tuple(region), n_qubits, needs_gradients
            ):
                if len(launch_qubits) == 1:
                    state = apply_matrix(state, region[launch_qubits], launch_qubits)
                else:
                    first, second = launch_qubits
                    state = _launch_two_local_matrices(
                        state, region[(first,)], region[(second,)], first, second
                    )
        else:
            state = apply_matrix(state, matrices[start], qubits[start])
    return state
