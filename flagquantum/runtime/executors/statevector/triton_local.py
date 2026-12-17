"""Single-device Triton execution on CUDA and FlagOS."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial

import torch

from flagquantum.compute.local.pytorch import cuda_stream_is_capturing
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.simulation.gate_matrix import gate_matrix
from flagquantum.simulation.kernels.provenance import require_nvidia_triton_target
from flagquantum.simulation.statevector.triton.cost import (
    cuda_ampere_factor_costs,
    cuda_launch_costs,
    cuda_wide_matrix_costs,
)
from flagquantum.simulation.statevector.triton.dense import (
    PRECOMPOSED_GATE,
    dense_basis_matrices,
    prepare_dense_instructions,
)
from flagquantum.simulation.statevector.triton.product import (
    ProductPrefix,
    ProductWord,
    _IndexedProduct,
    absorb_product_prefix_regions,
    materialize_product_subsystem,
    prepare_product_subsystem,
    prepare_product_tables,
    product_prefix_word,
)
from flagquantum.simulation.statevector.triton.program import evolve_matrix_program
from flagquantum.simulation.statevector.triton.schedule import (
    matrix_program_gate_names,
    prepare_small_matrix_aot,
    prepare_wide_factor_aot,
)
from flagquantum.simulation.statevector.triton.tiles import select_precomposed_regions


@dataclass(frozen=True)
class _PreparedTritonReplay:
    product: ProductPrefix | None
    matrices: tuple[torch.Tensor, ...] = ()
    qubits: tuple[tuple[int, ...], ...] = ()
    names: tuple[str, ...] = ()

    def execute(self, n_qubits: int, target: torch.device) -> torch.Tensor:
        if not self.matrices:
            assert self.product is not None and not isinstance(self.product, complex)
            return materialize_product_subsystem(self.product, n_qubits, str(target))
        return evolve_matrix_program(
            self.matrices,
            qubits=self.qubits,
            n_qubits=n_qubits,
            device=str(target),
            gate_names=self.names,
            initial_product=self.product,
            inplace_dense_regions=True,
        )

    def is_available(self, target: torch.device) -> bool:
        if isinstance(self.product, _IndexedProduct):
            from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
                indexed_product_aot_function,
            )

            if indexed_product_aot_function(target) != self.product.function:
                return False
        return not self.matrices or _has_dense_aot(
            target, {len(wires) for wires in self.qubits}
        )


def _has_dense_aot(target: torch.device, widths: set[int]) -> bool:
    from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
        runtime_tile_aot_function,
        small_matrix_aot_functions,
    )

    return (
        2 not in widths or small_matrix_aot_functions(target, (2,)) is not None
    ) and (
        3 not in widths
        or runtime_tile_aot_function(target, 3, kind="dense") is not None
        or runtime_tile_aot_function(target, 3) is not None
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
    replay: dict[torch.device, _PreparedTritonReplay | None] | None = None,
) -> torch.Tensor:
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.accelerator.current_device_index())
    capturing = target.type == "cuda" and cuda_stream_is_capturing(target)
    dtype = getattr(torch, precision)
    if capturing or dtype != torch.complex64 or not (dense_fusion and product_prefix):
        replay = None
    replaying = replay is not None and target in replay
    if replay is not None:
        cached = replay.get(target)
        if cached is not None and cached.is_available(target):
            return cached.execute(program.n_wires, target)
    # Replay is supplied only for a sealed scalar program. Cached operands are
    # immutable, and every execution materializes its own output on its stream.
    instructions = program.instructions
    # A compact product can avoid every full-state pass. Check it before
    # considering factor schedules, which need the original unary prefix.
    initial_product: ProductPrefix | None = None
    prefix: ProductWord = ()
    if (
        product_prefix
        and dtype == torch.complex64
        and target.type == "cuda"
        and not capturing
        and cuda_launch_costs(target, program.n_wires) is not None
    ):
        prefix = product_prefix_word(instructions)
        if prefix and dense_fusion:
            subsystem = prepare_product_subsystem(
                prefix, instructions[len(prefix) :], program.n_wires, target
            )
            if subsystem is not None:
                result = materialize_product_subsystem(
                    subsystem, program.n_wires, str(target)
                )
                if replay is not None:
                    replay[target] = _PreparedTritonReplay(subsystem)
                return result
    if (
        dense_fusion
        and product_prefix
        and not capturing
        and dtype == torch.complex64
        and target.type == "cuda"
        and len(instructions) >= 32
        and (
            profile := cuda_wide_matrix_costs(target, program.n_wires)
            or cuda_ampere_factor_costs(target, program.n_wires)
        )
        is not None
        and profile.phase_layers
    ):
        from flagquantum.simulation.statevector.triton.cut import (
            try_cut,
            try_full_factors,
        )
        from flagquantum.simulation.statevector.triton.layers import try_layers

        if profile.independent_tables:
            cut = try_cut(instructions, program.n_wires, target)
            if cut is not None:
                return cut
        layered = try_layers(instructions, program.n_wires, target)
        if layered is not None:
            return layered
        if profile.full_factors:
            fused = try_full_factors(instructions, program.n_wires, target)
            if fused is not None:
                return fused
    if prefix:
        instructions = instructions[len(prefix) :]
    basis_matrices = None
    wide_profile = False
    positions: frozenset[int] = frozenset()
    dense_matmul = False
    if (
        dense_fusion
        and dtype == torch.complex64
        and target.type == "cuda"
        and not capturing
    ):
        selection = select_precomposed_regions(
            instructions,
            program.n_wires,
            target,
            replaying=replaying,
        )
        if selection is not None:
            dense_matmul = selection.matmul
            if selection.order:
                instructions = tuple(instructions[index] for index in selection.order)
            regions = selection.regions
            if prefix:
                consumed, initial_product = absorb_product_prefix_regions(
                    prefix, instructions, regions, program.n_wires, target
                )
                if consumed:
                    instructions = instructions[consumed:]
                    regions = tuple(
                        (start - consumed, stop - consumed, wires)
                        for start, stop, wires in regions
                        if start >= consumed
                    )
            wide_profile = cuda_wide_matrix_costs(target, program.n_wires) is not None
            if wide_profile and not prefix and not dense_matmul:
                basis_matrices = partial(dense_basis_matrices, instructions, regions)
            instructions, positions = prepare_dense_instructions(
                instructions, regions, target
            )
    if prefix and initial_product is None:
        initial_product = prepare_product_tables(program.n_wires, prefix, target)
    qubits = tuple(item.wires for item in instructions)
    names = matrix_program_gate_names(instructions)
    if positions:
        names = tuple(
            PRECOMPOSED_GATE if index in positions else name
            for index, name in enumerate(names)
        )
    offline_matrices = None
    if not capturing and dtype == torch.complex64 and not positions:
        offline_matrices = prepare_small_matrix_aot(
            qubits, names, program.n_wires, target
        )
    wide_aot = None
    if (
        not capturing
        and not dense_matmul
        and dtype == torch.complex64
        and wide_profile
        and initial_product is None
        and positions
    ):
        wide_aot = prepare_wide_factor_aot(
            qubits,
            names,
            program.n_wires,
            target,
            factor_triples=replaying,
            basis_matrices=basis_matrices,
        )
    # CUDA BLAS and offline kernels do not use the Triton CUDA launcher.
    dense_offline = False
    if (
        target.type == "cuda"
        and instructions
        and (not dense_matmul or len(positions) != len(instructions))
    ):
        offline = offline_matrices is not None or wide_aot is not None
        widths = {len(instruction.wires) for instruction in instructions}
        if (
            len(positions) == len(instructions)
            and widths <= {2, 3}
            and not (2 in widths and program.n_wires > 27)
        ):
            dense_offline = _has_dense_aot(target, widths)
            offline = dense_offline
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
    if (
        offline_matrices is not None
        and torch.is_grad_enabled()
        and any(matrix.requires_grad for matrix in matrices)
    ):
        require_nvidia_triton_target(target)
        offline_matrices = None
    if wide_aot is not None:
        result = wide_aot(tuple(matrices))
        if replay is not None:
            replay.setdefault(target, None)
        return result
    if replay is not None and dense_offline and not dense_matmul:
        prepared = _PreparedTritonReplay(
            initial_product, tuple(matrices), qubits, names
        )
        result = prepared.execute(program.n_wires, target)
        replay[target] = prepared
        return result
    result = evolve_matrix_program(
        tuple(matrices),
        qubits=qubits,
        n_qubits=program.n_wires,
        device=str(target),
        gate_names=names,
        capturing=capturing,
        initial_product=initial_product,
        dense_matmul=dense_matmul,
        offline_matrices=offline_matrices,
        inplace_dense_regions=bool(positions),
        factor_triples=replaying,
    )
    if replay is not None:
        # Repeated fixed-plan execution can amortize the reusable two-qubit JIT.
        replay.setdefault(target, None)
    return result
