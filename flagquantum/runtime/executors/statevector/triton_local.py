"""Single-device Triton execution on CUDA and FlagOS."""

from __future__ import annotations

from functools import lru_cache

import torch

from flagquantum.compute.local.pytorch import cuda_stream_is_capturing
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.simulation.gate_matrix import gate_matrix
from flagquantum.simulation.kernels.provenance import require_nvidia_triton_target
from flagquantum.simulation.statevector.triton_cost import cuda_launch_costs
from flagquantum.simulation.statevector.triton_dense import (
    PRECOMPOSED_GATE,
    prepare_dense_instructions,
)
from flagquantum.simulation.statevector.triton_product import (
    materialize_product_subsystem,
    prepare_product_subsystem,
    prepare_product_tables,
    product_prefix_word,
)
from flagquantum.simulation.statevector.triton_program import (
    evolve_matrix_program,
    matrix_program_gate_names,
    select_precomposed_regions,
)


@lru_cache(maxsize=1024)
def _constant_cuda_gate_matrix(
    name: str,
    arity: int,
    parameters: tuple[tuple[str, int | float], ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    instruction = Instruction(name, tuple(range(arity)), params=dict(parameters))
    # The blocking upload publishes an immutable matrix to callers on any stream.
    # Inference-mode tensors cannot be saved by the training executor.
    with torch.inference_mode(False), torch.no_grad():
        return gate_matrix(instruction, bsz=1, device="cpu", dtype=dtype).to(device)


def execute_local_triton(
    program: CircuitIR,
    *,
    device: str,
    precision: str,
    dense_fusion: bool = True,
    product_prefix: bool = True,
) -> torch.Tensor:
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.accelerator.current_device_index())
    capturing = target.type == "cuda" and cuda_stream_is_capturing(target)
    dtype = getattr(torch, precision)
    instructions = program.instructions
    initial_product = None
    if (
        product_prefix
        and dtype == torch.complex64
        and target.type == "cuda"
        and not capturing
        and cuda_launch_costs(target, program.n_wires) is not None
    ):
        prefix = product_prefix_word(instructions)
        if prefix:
            instructions = instructions[len(prefix) :]
            if dense_fusion:
                subsystem = prepare_product_subsystem(
                    prefix, instructions, program.n_wires, target
                )
                if subsystem is not None:
                    return materialize_product_subsystem(
                        subsystem, program.n_wires, str(target)
                    )
            initial_product = prepare_product_tables(program.n_wires, prefix, target)
    positions: frozenset[int] = frozenset()
    dense_matmul = False
    if (
        dense_fusion
        and dtype == torch.complex64
        and target.type == "cuda"
        and not capturing
    ):
        selection = select_precomposed_regions(instructions, program.n_wires, target)
        if selection is not None:
            dense_matmul = selection.matmul
            if selection.order:
                instructions = tuple(instructions[index] for index in selection.order)
            instructions, positions = prepare_dense_instructions(
                instructions, selection.regions, target
            )
    # CUDA BLAS and the offline tile do not use the Triton CUDA launcher.
    if (
        target.type == "cuda"
        and instructions
        and (not dense_matmul or len(positions) != len(instructions))
    ):
        offline = False
        if len(positions) == len(instructions) and all(
            len(instruction.wires) == 3 for instruction in instructions
        ):
            from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
                runtime_tile_aot_function,
            )

            offline = runtime_tile_aot_function(target, 3) is not None
        if not offline:
            require_nvidia_triton_target(target)
    matrices = []
    for item in instructions:
        arity = len(item.wires)
        if (
            target.type == "cuda"
            and not capturing
            and arity <= 2
            and item.matrix is None
            and item.params
            and all(type(value) in (int, float) for value in item.params.values())
        ):
            matrix = _constant_cuda_gate_matrix(
                item.name, arity, tuple(sorted(item.params.items())), target, dtype
            )
        else:
            matrix = gate_matrix(item, bsz=1, device=target, dtype=dtype)
        matrices.append(matrix.reshape(2**arity, -1))
    names = matrix_program_gate_names(instructions)
    if positions:
        names = tuple(
            PRECOMPOSED_GATE if index in positions else name
            for index, name in enumerate(names)
        )
    return evolve_matrix_program(
        tuple(matrices),
        qubits=tuple(item.wires for item in instructions),
        n_qubits=program.n_wires,
        device=str(target),
        gate_names=names,
        capturing=capturing,
        initial_product=initial_product,
        dense_matmul=dense_matmul,
    )
