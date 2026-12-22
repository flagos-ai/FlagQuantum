"""One-instruction-at-a-time dispatch over a sharded statevector."""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from flagquantum.compute.local import resolve_platform_device
from flagquantum.core.ir.circuit import Instruction, ensure_circuit_ir
from flagquantum.runtime.distributed import placement as _placement
from flagquantum.runtime.executors.statevector.forward import (
    StatevectorExchangeWorkspace,
    TorchDistributedStatevectorResult,
    _cross_shard_cx_packing_enabled,
    _ket_checkpoint_mode,
    _local_block_fusion_enabled,
    _local_block_fusion_width,
    _single_process_cpu_direct_enabled,
    _vectorized_cross_shard_cx,
    _vectorized_local_cx_gate,
    _vectorized_local_diagonal_gate,
    _vectorized_local_gate,
    _vectorized_pair_exchange_gate,
    _vectorized_subgroup_exchange_gate,
    communication_aware_qubit_layout,
)
from flagquantum.simulation.gate_matrix import _tensor_product_matrices
from flagquantum.simulation.kernels.dispatch import _load_cataloged_tensor_kernel
from flagquantum.simulation.statevector.adjoint import _is_diagonal_instruction

from ....core.runtime_config import get_runtime_config, runtime_config
from ....simulation.kernels.native_cpu import (
    compact_cx_permutation_images,
    fused_compact_cx_gather_out,
    fused_cx_gather_out,
    fused_rotation_block_forward_,
    native_cpu_cx_gather_available,
    native_cpu_one_qubit_layer_available,
    use_compact_cpu_cx_mapping,
)
from ....simulation.kernels.native_cpu.rotation import (
    native_cpu_forward_rotation_tile_qubits,
)
from ....simulation.statevector import operations as _statevector_operations
from ....simulation.statevector.operations import (
    _apply_cx_sequence_gather,
    _cx_sequence_permutation_index,
    _instruction_matrix,
)
from ...distributed.flagos_runtime import current_flagos_device
from .cx_segment_dispatch import _triton_local_cx_segment_tensor_decision
from .environment import get_bool
from .forward_rzz_segment import apply_native_rzz_segment
from .kernel_dispatch import KernelDecision, KernelDispatchEvidence
from .layout import (
    distributed_swap_rank_local_bits,
    plan_persistent_statevector_layout,
    schedule_statevector_dependency_dag,
)
from .local_gate_dispatch import (
    _flat_local_address_supported,
    _prefer_separate_local_gates,
    _shard_fusion_shard,
    _streaming_shard,
    _triton_local_1q_decision,
    _triton_local_cx_decision,
)
from .planning import plan_distributed_statevector
from .program_cache import remap_instruction_qubits
from .sharding.communication.topology import joint_mode
from .sharding.execution.cache import PreparedForward, preparation_key, recent
from .sharding.execution.layers import (
    LayerCache,
    layer_options,
    try_shard_layers,
)
from .sharding.execution.replay import literal_matrices, run_steps
from .sharding.planning.partition import partition_width, try_partition
from .sharding.planning.policy import select_forward_layout
from .transpose_dispatch import _triton_transpose_1q_tensor_decision

if TYPE_CHECKING:
    from flagquantum.simulation.statevector.triton.sharding import Functions

    from .models import StatevectorShardState
    from .sharding.communication.exchange import Exchange
    from .sharding.communication.hierarchical import HierarchicalExchange
    from .sharding.communication.joint import JointExchange


class _ShardedForwardSweep:
    """Execute a validated IR, keeping only this rank's shard."""

    # prepare_storage binds these to fresh or graph-owned buffers.
    shard_state: StatevectorShardState
    borrowed_graph: bool
    layout_send_buffer: torch.Tensor | None
    layout_receive_buffer: torch.Tensor | None
    layout_slots: torch.Tensor | None
    hierarchical_send_buffer: torch.Tensor | None
    hierarchical_receive_buffer: torch.Tensor | None
    hierarchical_quant_buffers: tuple[torch.Tensor, ...] | None
    last_exchange: Exchange | HierarchicalExchange | JointExchange | None

    def __init__(
        self,
        circuit_or_ir: Any,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.complex64,
        local_world_size: int | None = None,
        exchange_buffer_bytes: int = 512 * 1024 * 1024,
        compact_index_threshold: int = 1 << 24,
        process_group: Any | None = None,
        fuse_cross_shard_gates: bool = True,
        pipeline_pair_exchange: bool = True,
        wire_layout: str = "canonical",
        preferred_local_wires: Sequence[int] = (),
        persistent_wire_layout: bool | None = None,
        require_product_graph: bool = False,
    ) -> None:
        """Resolve the plan, the layout, and every buffer the sweep needs."""

        self.device = device
        self.dtype = dtype
        self.exchange_buffer_bytes = exchange_buffer_bytes
        self.compact_index_threshold = compact_index_threshold
        self.process_group = process_group
        self.fuse_cross_shard_gates = fuse_cross_shard_gates
        self.pipeline_pair_exchange = pipeline_pair_exchange
        self.wire_layout = wire_layout
        self.preferred_local_wires = preferred_local_wires
        self.persistent_wire_layout = bool(persistent_wire_layout)

        full_requested = get_bool("FQ_STATEVECTOR_CUT_FULL_GRAPH", False)
        self.ir = None
        if full_requested and recent.entry is not None:
            snapshot = recent.entry[1].layers.cut_snapshot
            if snapshot is not None:
                self.ir = snapshot.validated_structure(circuit_or_ir)
        if self.ir is None:
            self.ir = ensure_circuit_ir(circuit_or_ir)
        self.world_size = (
            dist.get_world_size(self.process_group) if dist.is_initialized() else 1
        )
        self.rank = dist.get_rank(self.process_group) if dist.is_initialized() else 0
        self.backend = (
            dist.get_backend(self.process_group)
            if dist.is_initialized()
            else "single_process"
        )
        if self.world_size > 1 and os.getenv(
            "FQ_STATEVECTOR_PERSISTENT_WIRE_LAYOUT", "1"
        ).strip().lower() in {"0", "false", "off", "no"}:
            warnings.warn(
                "FlagQuantum distributed statevector is running in baseline mode; "
                "set FQ_STATEVECTOR_PERSISTENT_WIRE_LAYOUT=1 (the default) to enable "
                "persistent layout and dependency scheduling.",
                RuntimeWarning,
                stacklevel=2,
            )
        if local_world_size is None:
            local_world_size = _placement.resolve_local_world_size(
                self.world_size, subgroup=self.process_group is not None
            )
        # Resolved before the layout, not after: which qubit carries the rank bit
        # depends on whether more than one node is involved, and that is the
        # same placement the plan is built on.
        self.local_world_size = local_world_size
        if self.wire_layout not in {"canonical", "communication_aware"}:
            raise ValueError("wire_layout must be 'canonical' or 'communication_aware'")
        if self.device is None:
            if self.backend == "nccl":
                self.device = resolve_platform_device("cuda")
            elif self.backend == "flagos":
                self.device = current_flagos_device()
            else:
                self.device = torch.device("cpu")
        self.resolved_device = torch.device(self.device)
        if self.backend == "nccl" and self.resolved_device.type != "cuda":
            raise ValueError("NCCL execution requires a CUDA device")
        if self.backend == "flagos" and self.resolved_device.type != "flagos":
            raise ValueError("FlagOS execution requires a flagos device")
        self.auto_layout = (
            persistent_wire_layout is None
            and (
                (
                    self.world_size == self.local_world_size
                    and self.world_size in (2, 4, 8)
                )
                or (self.world_size, self.local_world_size) == (16, 8)
            )
            and self.backend == "nccl"
            and self.dtype == torch.complex64
            and self.wire_layout == "canonical"
            and not self.preferred_local_wires
            and 20 <= self.ir.n_wires - (self.world_size.bit_length() - 1) <= 30
            and self.ir.n_wires <= 32
            and not torch.is_grad_enabled()
            and self.fuse_cross_shard_gates
            and get_bool("FQ_STATEVECTOR_PERSISTENT_WIRE_LAYOUT", True)
            and get_bool("FQ_STATEVECTOR_AUTO_LAYOUT", True)
        )
        self.chain_directions = ()
        self.product_plan = None
        self.complex_cut = False
        enable_wide = get_bool("FQ_STATEVECTOR_WINDOW_CUT", False)
        enable_complex = get_bool("FQ_STATEVECTOR_COMPLEX_CUT", False)
        checked_program = None
        fast_cut = get_bool("FQ_STATEVECTOR_CUT_FAST_PREP", True)
        auto_cut = get_bool("FQ_STATEVECTOR_AUTO_CUT", False)
        if (
            self.auto_layout and (auto_cut or get_bool("FQ_STATEVECTOR_CHAIN_CUT", False))
            and self.world_size in (8, 16) and self.process_group is None
            and _ket_checkpoint_mode() != "all"
            and not torch.is_autocast_enabled("cuda")
        ):
            from .sharding.execution.chain_cut import directions

            prefer_graph = False
            snapshot = (recent.entry[1].layers.cut_snapshot
                        if fast_cut and auto_cut and recent.entry is not None else None)
            if (snapshot is not None and snapshot.matches(self.ir)
                    and (enable_complex or not snapshot.plan.complex_path)
                    and (enable_wide or not snapshot.plan.tail)):
                self.product_plan = snapshot.plan
                checked_program = snapshot.program
            else:
                prefer_graph = (
                    auto_cut and full_requested and fast_cut
                    and get_bool("FQ_STATEVECTOR_CUT_GRAPH", False)
                )
                if not require_product_graph and not prefer_graph:
                    self.chain_directions = directions(self.ir)
            if auto_cut and not self.chain_directions and not self.product_plan:
                from .sharding.execution.auto_cut import select

                self.product_plan = select(self.ir, wide=enable_wide)
                if self.product_plan is None and not require_product_graph and prefer_graph:
                    self.chain_directions = directions(self.ir)
                if (enable_complex and not self.chain_directions and self.product_plan is None
                        and 24 <= self.ir.n_wires <= 30 and not self.ir.measurements
                        and not self.ir.observables and 1 <= len(self.ir.instructions) <= 256):
                    from .sharding.execution.complex_cut import select_complex

                    self.product_plan = select_complex(self.ir)
            self.complex_cut = bool(self.product_plan and self.product_plan.complex_path)
            if self.chain_directions or self.product_plan:
                self.auto_layout = False
        self.merge_layout = self.auto_layout and get_bool(
            "FQ_STATEVECTOR_MERGE_EXCHANGES", True
        )
        key = preparation_key(
            self.ir,
            self.resolved_device,
            self.dtype,
            self.world_size,
            self.local_world_size,
            self.persistent_wire_layout,
            self.wire_layout,
            checked_program=checked_program,
        )
        source_ir = self.ir
        if key is not None:
            cost_enabled = get_bool("FQ_STATEVECTOR_SHARD_COST", True)
            fusion = get_bool("FQ_STATEVECTOR_PLAN_FUSION", True)
            key += (self.auto_layout, self.merge_layout, cost_enabled, fusion, self.chain_directions, self.product_plan)
            if self.world_size > 2:
                key += (
                    os.getenv("FQ_STATEVECTOR_RANK_COSTS"),
                    joint_mode(),
                )
        self.cut_vector_write = bool(
            self.product_plan and self.product_plan.paths <= 4
            and get_bool("FQ_STATEVECTOR_CUT_VECTOR_WRITE", True)
        )
        self.cut_graph = bool(self.product_plan and key is not None
                              and get_bool("FQ_STATEVECTOR_CUT_GRAPH", False))
        self.cut_fusion = bool(self.product_plan and get_bool("FQ_STATEVECTOR_CUT_FUSION", True))
        self.full_cut = self.cut_graph and full_requested
        self.product_init = self.cut_fusion and get_bool("FQ_STATEVECTOR_PRODUCT_INIT", True)
        if self.product_plan and key is not None:
            key += (self.cut_graph, self.cut_fusion, self.full_cut, self.product_init)
            if self.full_cut:
                key += (self.rank, self.cut_vector_write)
        cached = recent.entry if key is not None else None
        if cached is not None and cached[0] == key:
            prepared = cached[1]
            self.ir = prepared.ir
            self.logical_to_physical = prepared.mapping
            self.persistent_plan = prepared.layout
            self.plan = prepared.plan
            self.validation = prepared.validation
            self.matrices = prepared.matrices
            self.layers = prepared.layers
        else:
            if key is not None:
                # Isolate the cached instruction dictionaries from source edits.
                self.ir = replace(
                    self.ir,
                    instructions=tuple(replace(item) for item in self.ir.instructions),
                )
            self._prepare()
            self.layers = LayerCache()
            if key is not None:
                recent.entry = (
                    key,
                    PreparedForward(
                        self.ir,
                        self.logical_to_physical,
                        self.persistent_plan,
                        self.plan,
                        self.validation,
                        self.matrices,
                        self.layers,
                    ),
                )
        if fast_cut and self.product_plan and key is not None and checked_program is None:
            from .sharding.execution.auto_cut import ProductSnapshot

            self.layers.cut_snapshot = ProductSnapshot.create(source_ir, self.product_plan, key[0])
        if self.auto_layout and self.logical_to_physical != tuple(
            range(self.ir.n_wires)
        ):
            self.wire_layout = "communication_aware"
        if fast_cut and self.product_plan:
            # Product execution does not consume exchange queues, layout swaps,
            # local partition decisions or the conventional CX scratch buffer.
            self.exchange_workspace = None
            self._allocate_cut_shard()
            self._reset_counts()
            return
        self.persistent_mapping = list(range(self.ir.n_wires))
        self.local_compilation = (
            self.persistent_plan is not None or self.world_size == 1
        )
        self.swaps_before: dict[int, list[Any]] = {}
        if self.persistent_plan is not None:
            for swap in self.persistent_plan.swaps:
                self.swaps_before.setdefault(swap.before_instruction, []).append(swap)
            self.fuse_cross_shard_gates = False
        self.exchange_workspace = (
            StatevectorExchangeWorkspace(
                local_world_size=self.local_world_size,
                rank=self.rank,
                node_count=self.plan.node_count,
            )
            if not any(matrix.requires_grad for matrix in self.matrices)
            else None
        )
        self.chunk_amplitudes = max(
            1,
            self.exchange_buffer_bytes
            // (self.plan.bsz * torch.empty((), dtype=self.dtype).element_size() * 4),
        )
        # A rank-local gate reads and writes every amplitude it owns, and the
        # chunks it works in are disjoint, so the state buffer is its own output
        # buffer whenever no matrix in this program needs a gradient. Without
        # this the sharded path reserved a second shard-sized buffer per local
        # gate, which made a two-rank run hold more device memory than the
        # single-device run it is supposed to expand -- the opposite of what a
        # capacity claim is about. In-place writes are exact for a local gate
        # because each chunk's write set is exactly its read set; a program that
        # trains has to keep the old amplitudes for the backward pass, so it
        # keeps the separate buffer.
        self.local_output_in_place = not any(
            matrix.requires_grad for matrix in self.matrices
        )
        from .sharding.execution.graph import prepare_storage

        if self.chain_directions or self.product_plan:
            self._allocate_cut_shard()
        else:
            prepare_storage(self)
        state = self.shard_state.amplitudes
        self.shard_fusion = (
            self.world_size > 1
            and self.local_output_in_place
            and state.device.type == "cuda"
            and state.dtype == torch.complex64
            and _shard_fusion_shard(tuple(state.shape))
            and get_bool("FQ_STATEVECTOR_SHARD_FUSION", True)
        )
        self.layer_options = layer_options(self)
        self.partition_width = partition_width(self)
        self.partition_end = 0
        self.shard_functions: Functions = {}
        self.auto_cx_segment = (
            self.shard_fusion
            and not os.getenv("FQ_STATEVECTOR_TRITON_CX_SEGMENT")
            and self._local_cx.accelerated
        )
        self.cx_segment_decision = _triton_local_cx_segment_tensor_decision(
            self.ir,
            self.shard_state.amplitudes,
            runtime_supported=self.local_compilation or self.auto_cx_segment,
            sharded_forward=self.auto_cx_segment,
        )
        self.cx_segment_scratch = (
            torch.empty_like(self.shard_state.amplitudes)
            if self.cx_segment_decision.accelerated and not self.auto_cx_segment
            else None
        )
        self._reset_counts()

    def _allocate_cut_shard(self) -> None:
        from .local_execution import _wrap_shard

        self.shard_state = _wrap_shard(
            self.plan, self.rank,
            torch.empty((1, (1 << self.ir.n_wires) // self.world_size),
                        device=self.resolved_device, dtype=self.dtype),
            compact_global_indices=True,
        )

    def _reset_counts(self) -> None:
        self.local_count = self.distributed_count = self.communication_count = 0
        self.communication_bytes = 0
        self.kernel_dispatch_evidence = KernelDispatchEvidence()
        self.local_diagonal_count = self.executed_distributed_segments = 0
        self.fused_cross_shard_regions = self.fused_cross_shard_gate_count = 0
        self.peak_scratch = 0
        self.persistent_inter_node_ket_checkpoints: list[
            tuple[int, int, torch.Tensor]
        ] = []
        self.local_rank_bits = int(self.local_world_size).bit_length() - 1
        self.index = 0

    def _prepare(self) -> None:
        self.logical_to_physical = tuple(range(self.ir.n_wires))
        if self.wire_layout == "communication_aware":
            self.ir, self.logical_to_physical = communication_aware_qubit_layout(
                self.ir,
                world_size=self.world_size,
                local_world_size=self.local_world_size,
                preferred_local_qubits=self.preferred_local_wires,
            )
        if self.persistent_wire_layout and self.world_size > 1:
            self.ir = schedule_statevector_dependency_dag(
                self.ir, world_size=self.world_size
            )
        self.persistent_plan = (
            plan_persistent_statevector_layout(self.ir, world_size=self.world_size)
            if self.persistent_wire_layout and self.world_size > 1
            else None
        )
        if self.auto_layout:
            self.ir, self.logical_to_physical, self.persistent_plan = (
                select_forward_layout(
                    self.ir,
                    merge=self.merge_layout,
                    world_size=self.world_size,
                    local_world_size=self.local_world_size,
                )
            )
        self.plan = plan_distributed_statevector(
            self.ir,
            world_size=self.world_size,
            local_world_size=self.local_world_size,
            bsz=1,
            complex_bytes=torch.empty((), dtype=self.dtype).element_size(),
        )
        self.validation = self.plan.validate()
        if not self.validation.valid:
            raise ValueError(
                "invalid distributed statevector plan: "
                + "; ".join(self.validation.errors)
            )
        if (
            self.plan.world_size > 1
            and self.plan.distribution != "qubit_address_sharded"
        ):
            # The planner describes an arbitrary shard count as
            # `contiguous_amplitude_range` and plans an `indexed_all_to_all` for
            # every gate, but this sweep implements qubit-address sharding only:
            # with no sharded qubits every gate resolves to a local kernel, no
            # exchange is issued, and each rank would return its own contiguous
            # slice of a gate it never applied -- wrong amplitudes reported as a
            # successful distributed run. Refuse instead, and name the shape.
            raise NotImplementedError(
                "the PyTorch-native distributed statevector executor requires a "
                f"power-of-two world_size (received {self.plan.world_size}); the "
                f"planned {self.plan.distribution!r} distribution with "
                "'indexed_all_to_all' gate exchange is available through "
                "simulate_distributed_statevector_local, not on multiple devices"
            )
        precision = get_runtime_config().with_overrides(
            complex_dtype=str(self.dtype).removeprefix("torch.")
        )
        with runtime_config(precision):
            batched = (
                literal_matrices(self.ir.instructions, self.resolved_device)
                if self.auto_layout or self.chain_directions or self.product_plan
                else ()
            )
            self.matrices = batched or tuple(
                _instruction_matrix(item, device=self.resolved_device, dtype=self.dtype)
                for item in self.ir.instructions
            )

    def run(self) -> TorchDistributedStatevectorResult:
        """Execute the instruction stream and build the result."""

        if self.chain_directions or self.product_plan:
            from flagquantum.simulation.kernels.triton.statevector.sharding import chain_cut

            execute = chain_cut.execute_product if self.product_plan else chain_cut.execute

            if self.product_plan:
                from .sharding.execution.auto_cut import fuse_steps

                if self.layers.cut_runs is None:
                    steps = self.product_plan.steps
                    if self.cut_fusion:
                        self.layers.cut_runs = fuse_steps(
                            steps, complex_runs=getattr(self, "fuse_complex", False)
                        )
                    else:
                        self.layers.cut_runs = tuple((step, 1) for step in steps)
                    if self.product_init:
                        from .sharding.execution.auto_cut import product_prefix

                        left = self.product_plan.split
                        self.layers.cut_runs = product_prefix(
                            self.layers.cut_runs, left, self.ir.n_wires - left
                        )
                self.cut_runs = self.layers.cut_runs
                if self.full_cut and getattr(self, "window_sectors", False):
                    from .sharding.execution.auto_cut import window_masks

                    self.layers.window_sectors = window_masks(
                        self.product_plan, self.world_size, self.ir.n_wires
                    )
            launches, self.peak_scratch = execute(self)
            reason = "exact_real_cx_expansion"
            if self.product_plan and self.layers.factor_graph is not None:
                reason = ("exact_real_cx_full_graph" if self.full_cut
                          else "exact_real_cx_factor_graph")
            self.local_count = self.index = len(self.ir.instructions)
            if self.product_plan and self.product_plan.tail:
                reason = reason.replace("real_cx", "window_cx")
            if self.complex_cut:
                reason = reason.replace("real_cx", "complex_parity")
            self.kernel_dispatch_evidence.record(
                KernelDecision("auto_cut" if self.product_plan else "chain_cut", "triton", reason),
                count=launches,
            )
        else:
            run_steps(self)
        return self._result()

    def _apply_swaps(self, index: int) -> int:
        instruction_swaps = self.swaps_before.get(index, ())
        instruction = self.ir.instructions[index]
        matrix = self.matrices[index]
        transpose_decision = _triton_transpose_1q_tensor_decision(
            self.shard_state.amplitudes,
            runtime_supported=bool(
                self.local_compilation
                and not torch.is_grad_enabled()
                and len(instruction_swaps) == 1
                and len(instruction.wires) == 1
                and instruction_swaps[0].sharded_logical_qubit
                == int(instruction.wires[0])
                and matrix.shape == (2, 2)
                and matrix.dtype == self.shard_state.amplitudes.dtype
                and matrix.device == self.shard_state.amplitudes.device
                and matrix.is_contiguous()
            ),
        )
        self.last_exchange = None
        if self.persistent_plan is not None and len(instruction_swaps) == 4:
            from .sharding.communication.hierarchical import bind_hierarchical

            self.last_exchange = bind_hierarchical(self, tuple(instruction_swaps))
            if self.last_exchange is not None:
                self.last_exchange.submit(self)
                return self.last_exchange.consumed
        if (
            self.persistent_plan is not None
            and len(instruction_swaps) > 1
            and self.world_size in (4, 8, 16)
            and _ket_checkpoint_mode() != "all"
        ):
            from .sharding.communication.joint import bind_joint
            from .sharding.communication.topology import joint_boundary
            from .sharding.planning.cost import ShardCost

            bits = self.plan.rank_address_bits
            if (
                joint_boundary(
                    ShardCost.for_topology(
                        self.ir.n_wires - bits,
                        world_size=self.world_size,
                        local_world_size=self.local_world_size,
                    ),
                    bits,
                    instruction_swaps,
                )
                is not None
            ):
                self.last_exchange = bind_joint(
                    self, tuple(instruction_swaps), fuse=True
                )
            if self.last_exchange is not None:
                self.last_exchange.submit(self)
                return self.last_exchange.consumed
        if self.persistent_plan is not None and len(instruction_swaps) == 1:
            from .sharding.communication.exchange import bind

            self.last_exchange = bind(self, instruction_swaps[0], transpose_decision)
            if self.last_exchange is not None:
                self.last_exchange.submit(self)
                return self.last_exchange.consumed
        fused_swap_gate = transpose_decision.accelerated
        for swap_index, swap in enumerate(instruction_swaps):
            rank_bit_position = self.ir.n_wires - swap.sharded_physical_qubit - 1
            checkpoint_mode = _ket_checkpoint_mode()
            if checkpoint_mode == "all" or (
                checkpoint_mode == "inter_node"
                and self.world_size > self.local_world_size
                and rank_bit_position >= self.local_rank_bits
            ):
                self.persistent_inter_node_ket_checkpoints.append(
                    (
                        index,
                        swap_index,
                        self.shard_state.amplitudes.detach().clone(),
                    )
                )
            swapped, count, byte_count = distributed_swap_rank_local_bits(
                self.shard_state.amplitudes,
                rank=self.rank,
                n_qubits=self.ir.n_wires,
                rank_bits=self.plan.rank_address_bits,
                local_physical_qubit=swap.local_physical_qubit,
                sharded_physical_qubit=swap.sharded_physical_qubit,
                process_group=self.process_group,
                output=self.shard_state.amplitudes,
                send_buffer=self.layout_send_buffer,
                receive_buffer=self.layout_receive_buffer,
                collective_slots=self.layout_slots,
                fused_gate=(
                    (matrix, transpose_decision.require_implementation())
                    if fused_swap_gate
                    else None
                ),
                tag=index * max(1, self.plan.rank_address_bits) + swap_index,
                pipeline=(
                    self.pipeline_pair_exchange
                    and self.backend == "nccl"
                    and self.world_size == self.local_world_size == 2
                    and get_bool("FQ_STATEVECTOR_OVERLAP_TRANSPOSE", False)
                ),
            )
            self.shard_state = replace(self.shard_state, amplitudes=swapped)
            self.communication_count += count
            self.communication_bytes += byte_count
            record = getattr(self.exchange_workspace, "record_peer_exchange", None)
            if callable(record) and count > 0:
                peer = self.rank ^ (1 << rank_bit_position)
                if self.process_group is not None:
                    peer = dist.get_global_rank(self.process_group, peer)
                sent_per_message = byte_count // count
                for _ in range(count):
                    record(peer, sent_per_message)
            if count > 1 and self.exchange_workspace is not None:
                self.exchange_workspace.pipeline_prefetch_count += count - 1
                self.exchange_workspace.pipelined_gate_count += 1
            if fused_swap_gate:
                self.kernel_dispatch_evidence.record(transpose_decision)
            (
                self.persistent_mapping[swap.local_logical_qubit],
                self.persistent_mapping[swap.sharded_logical_qubit],
            ) = (
                self.persistent_mapping[swap.sharded_logical_qubit],
                self.persistent_mapping[swap.local_logical_qubit],
            )
            self.peak_scratch = max(
                self.peak_scratch,
                swapped.numel() * swapped.element_size() + 2 * byte_count,
            )
        return int(fused_swap_gate)

    def step(self, index: int) -> int:
        """Run one instruction's dispatch step and return the index to resume at."""

        if index in self.swaps_before and (count := self._apply_swaps(index)):
            self.local_count += count
            return index + count
        return self.after_swap(index)

    def after_swap(self, index: int) -> int:
        matrix = self.matrices[index]
        original_instruction = self.ir.instructions[index]
        instruction = remap_instruction_qubits(
            original_instruction, self.persistent_mapping
        )
        touched = any(wire in self.plan.sharded_qubits for wire in instruction.wires)
        if not touched and self.partition_width and index >= self.partition_end:
            cursor = try_partition(self, index)
            if cursor is not None:
                return cursor
        cursor = self._cx_segment(index, instruction, touched)
        if cursor is not None:
            return cursor
        cursor = apply_native_rzz_segment(
            self,
            index,
            instruction,
            touched=touched,
            cpu_direct=_single_process_cpu_direct_enabled(),
        )
        if cursor is not None:
            return cursor
        cursor = self._native_rotation_block(index, instruction, touched)
        if cursor is not None:
            return cursor
        if not touched and len(instruction.wires) == 1 and self.shard_fusion:
            cursor = try_shard_layers(self, index)
            if cursor is not None:
                return cursor
        cursor = self._same_wire_fusion(index, instruction, matrix, touched)
        if cursor is not None:
            return cursor
        if not touched and len(instruction.wires) == 1:
            cursor = self._shard_rotations(index, instruction)
            if cursor is not None:
                return cursor
        cursor = self._local_block_fusion(index, instruction, matrix, touched)
        if cursor is not None:
            return cursor
        cursor = index + 1
        if touched:
            while cursor < len(self.ir.instructions):
                candidate = self.ir.instructions[cursor]
                if tuple(candidate.wires) != tuple(instruction.wires):
                    break
                cursor += 1
        if self._cross_shard_fusion(index, instruction, matrix, touched, cursor):
            return cursor
        if self._diagonal(index, instruction, matrix):
            return index + 1
        if self._local(index, instruction, matrix, touched):
            return index + 1
        self._cross_shard(index, instruction, matrix)
        return index + 1

    def _cx_segment(
        self,
        index: int,
        instruction: Instruction,
        touched: bool,
    ) -> int | None:
        """Fuse a contiguous run of local CX gates, or report it cannot."""

        cpu_gather = bool(
            self.local_compilation
            and self.world_size == 1
            and self.resolved_device.type == "cpu"
            and _single_process_cpu_direct_enabled()
        )
        if (
            self.cx_segment_scratch is not None
            or cpu_gather
            or (
                self.resolved_device.type == "cuda"
                and self.auto_cx_segment
                and self.cx_segment_decision.accelerated
            )
        ) and (instruction.name == "cx" and not touched):
            segment_wires = [instruction.wires]
            segment_cursor = index + 1
            while segment_cursor < len(self.ir.instructions):
                if self.auto_cx_segment and len(segment_wires) >= 512:
                    break
                if self.swaps_before.get(segment_cursor):
                    break
                candidate = self.ir.instructions[segment_cursor]
                if candidate.name != "cx" or (
                    self.auto_cx_segment
                    and (candidate.metadata or candidate.matrix is not None)
                ):
                    break
                mapped = tuple(
                    self.persistent_mapping[int(wire)] for wire in candidate.wires
                )
                if any(wire in self.plan.sharded_qubits for wire in mapped):
                    break
                segment_wires.append(mapped)
                segment_cursor += 1
            if self.auto_cx_segment and (
                instruction.metadata or instruction.matrix is not None
            ):
                return None
            if len(segment_wires) > 1:
                if self.resolved_device.type == "cpu":
                    previous = self.shard_state.amplitudes
                    controls = tuple(wires[0] for wires in segment_wires)
                    targets = tuple(wires[1] for wires in segment_wires)
                    if native_cpu_cx_gather_available():
                        if self.cx_segment_scratch is None:
                            self.cx_segment_scratch = torch.empty_like(previous)
                        gathered = self.cx_segment_scratch
                        compact_applied = False
                        if use_compact_cpu_cx_mapping(self.plan.n_qubits):
                            images = compact_cx_permutation_images(
                                controls,
                                targets,
                                self.plan.n_qubits,
                            )
                            compact_applied = fused_compact_cx_gather_out(
                                previous,
                                images,
                                gathered,
                            )
                        if compact_applied:
                            self.cx_segment_scratch = previous
                        else:
                            index_table = _cx_sequence_permutation_index(
                                controls,
                                targets,
                                self.plan.n_qubits,
                                device=previous.device,
                                dtype=previous.dtype,
                            )
                            if fused_cx_gather_out(previous, index_table, gathered):
                                self.cx_segment_scratch = previous
                            else:
                                gathered = _apply_cx_sequence_gather(
                                    previous,
                                    controls,
                                    targets,
                                    self.plan.n_qubits,
                                )
                    else:
                        gathered = _apply_cx_sequence_gather(
                            previous,
                            controls,
                            targets,
                            self.plan.n_qubits,
                        )
                    self.shard_state = replace(self.shard_state, amplitudes=gathered)
                    self.local_count += len(segment_wires)
                    self.peak_scratch = max(
                        self.peak_scratch,
                        gathered.numel() * gathered.element_size(),
                    )
                    return segment_cursor
                from .sharding.execution.cx import try_network

                return try_network(self, index, segment_wires)
        return None

    def _native_rotation_block(
        self,
        index: int,
        instruction: Instruction,
        touched: bool,
    ) -> int | None:
        """Apply consecutive local one-qubit groups in one native CPU block."""

        if not (
            self.local_compilation
            and self.world_size == 1
            and self.resolved_device.type == "cpu"
            and _single_process_cpu_direct_enabled()
            and len(instruction.wires) == 1
            and not touched
        ):
            return None

        block_wires: list[int] = []
        block_matrices: list[torch.Tensor] = []
        generic_layer = native_cpu_one_qubit_layer_available()
        if not generic_layer and instruction.name not in {"rx", "ry", "rz"}:
            return None
        max_block_wires = native_cpu_forward_rotation_tile_qubits(self.plan.n_qubits)
        cursor = index
        active_wire: int | None = None
        while cursor < len(self.ir.instructions):
            if self.swaps_before.get(cursor):
                break
            candidate = self.ir.instructions[cursor]
            if (
                len(candidate.wires) != 1
                or self.matrices[cursor].ndim != 2
                or (not generic_layer and candidate.name not in {"rx", "ry", "rz"})
            ):
                break
            wire = self.persistent_mapping[int(candidate.wires[0])]
            if wire in self.plan.sharded_qubits:
                break
            if wire == active_wire:
                block_matrices[-1] = _statevector_operations._compose_gate_matrices(
                    (block_matrices[-1], self.matrices[cursor])
                )
            else:
                if wire in block_wires or len(block_wires) == max_block_wires:
                    break
                block_wires.append(wire)
                block_matrices.append(self.matrices[cursor])
                active_wire = wire
            cursor += 1

        if (
            len(block_wires) < 2
            or (not generic_layer and cursor - index == len(block_wires))
            or any(matrix.ndim != 2 for matrix in block_matrices)
        ):
            return None
        matrices = torch.stack(block_matrices).contiguous()
        wires = torch.tensor(block_wires, dtype=torch.int64)
        if not fused_rotation_block_forward_(
            self.shard_state.amplitudes,
            matrices,
            wires,
            n_qubits=self.plan.n_qubits,
        ):
            return None
        self.local_count += cursor - index
        self.peak_scratch = max(
            self.peak_scratch,
            matrices.numel() * matrices.element_size()
            + wires.numel() * wires.element_size(),
        )
        return cursor

    def _local_decision(self, *, cx: bool) -> KernelDecision:
        state = self.shard_state.amplitudes
        select = _triton_local_cx_decision if cx else _triton_local_1q_decision
        return select(
            runtime_supported=state.is_contiguous(),
            device_type=state.device.type,
            dtype=str(state.dtype).removeprefix("torch."),
            addressable=_flat_local_address_supported(state),
            shape=(int(state.shape[0]), int(state.shape[1])),
            sharded_forward=(
                self.world_size > 1
                and self.local_output_in_place
                and state.device.type == "cuda"
                and state.dtype == torch.complex64
            ),
        )

    # Device, dtype and shard shape are invariant within this forward sweep.
    # Resolve the live overrides again for each new execution.
    @cached_property
    def _local_1q(self) -> KernelDecision:
        return self._local_decision(cx=False)

    @cached_property
    def _local_cx(self) -> KernelDecision:
        return self._local_decision(cx=True)

    def _same_wire_fusion(
        self,
        index: int,
        instruction: Instruction,
        matrix: torch.Tensor,
        touched: bool,
    ) -> int | None:
        """Compose adjacent gates on one local qubit before scanning the state."""

        if not (
            self.local_compilation
            and _local_block_fusion_enabled()
            and len(instruction.wires) == 1
            and not touched
        ):
            return None
        wire = instruction.wires[0]
        matrices = [matrix]
        cursor = index + 1
        while cursor < len(self.ir.instructions):
            if self.swaps_before.get(cursor):
                break
            candidate = self.ir.instructions[cursor]
            if len(candidate.wires) != 1:
                break
            candidate_wire = self.persistent_mapping[int(candidate.wires[0])]
            if candidate_wire != wire:
                break
            matrices.append(self.matrices[cursor])
            cursor += 1
        if len(matrices) == 1:
            return None
        combined = _statevector_operations._compose_gate_matrices(matrices)
        self.shard_state, scratch = _vectorized_local_gate(
            self.shard_state,
            combined,
            (wire,),
            plan=self.plan,
            chunk_amplitudes=self.chunk_amplitudes,
            output=self.shard_state.amplitudes,
            local_1q=self._local_1q,
            kernel_dispatch_evidence=self.kernel_dispatch_evidence,
        )
        self.peak_scratch = max(self.peak_scratch, scratch)
        self.local_count += len(matrices)
        return cursor

    def _shard_rotations(self, index: int, instruction: Instruction) -> int | None:
        """Fuse a local run without crossing a layout swap or rank bit."""
        state = self.shard_state.amplitudes
        if (
            not self.shard_fusion
            or not self._local_1q.accelerated
            or _is_diagonal_instruction(instruction)
            or "FQ_STATEVECTOR_LOCAL_BLOCK_FUSION" in os.environ
        ):
            return None
        wires = [instruction.wires[0]]
        for cursor in range(index + 1, min(index + 4, len(self.ir.instructions))):
            item = self.ir.instructions[cursor]
            if (
                cursor in self.swaps_before
                or len(item.wires) != 1
                or _is_diagonal_instruction(item)
            ):
                break
            wire = self.persistent_mapping[item.wires[0]]
            if wire in wires or wire in self.plan.sharded_qubits:
                break
            wires.append(wire)
        if len(wires) < 2:
            return None
        width = 4 if len(wires) == 4 else 2
        local_bits = self.ir.n_wires - len(self.plan.sharded_qubits)
        following = tuple(
            (local_bits - 1 - wires[j], self.matrices[index + j])
            for j in range(1, width)
        )
        if any(
            not m.is_contiguous() or m.shape != (2, 2)
            for m in self.matrices[index : index + width]
        ):
            return None
        apply = _load_cataloged_tensor_kernel(self._local_1q.require_implementation())
        apply(
            state,
            self.matrices[index],
            bit_position=local_bits - 1 - wires[0],
            following=following,
            output=state,
        )
        self.kernel_dispatch_evidence.record(
            replace(self._local_1q, feature=f"local_1q_block_{width}")
        )
        self.local_count += width
        self.peak_scratch = max(self.peak_scratch, state.numel() * state.element_size())
        return index + width

    def _local_block_fusion(
        self,
        index: int,
        instruction: Instruction,
        matrix: torch.Tensor,
        touched: bool,
    ) -> int | None:
        """Fuse a run of adjacent local one-qubit gates, or report it cannot."""

        if (
            self.local_compilation
            and _local_block_fusion_enabled()
            and len(instruction.wires) == 1
            and not touched
        ):
            block_instructions = [instruction]
            block_matrices = [matrix]
            block_wires = [instruction.wires[0]]
            block_cursor = index + 1
            while block_cursor < min(
                index + _local_block_fusion_width(), len(self.ir.instructions)
            ):
                if self.swaps_before.get(block_cursor):
                    break
                candidate_original = self.ir.instructions[block_cursor]
                if len(candidate_original.wires) != 1:
                    break
                candidate_wire = self.persistent_mapping[
                    int(candidate_original.wires[0])
                ]
                if (
                    candidate_wire in self.plan.sharded_qubits
                    or candidate_wire in block_wires
                ):
                    break
                block_instructions.append(
                    remap_instruction_qubits(
                        candidate_original, self.persistent_mapping
                    )
                )
                block_matrices.append(self.matrices[block_cursor])
                block_wires.append(candidate_wire)
                block_cursor += 1
            if len(block_instructions) > 1:
                if (
                    self.world_size > 1
                    and self.local_output_in_place
                    and _streaming_shard(tuple(self.shard_state.amplitudes.shape))
                    and _prefer_separate_local_gates(
                        len(block_matrices), self._local_1q
                    )
                    and not any(
                        _is_diagonal_instruction(item) for item in block_instructions
                    )
                ):
                    return None
                combined = _tensor_product_matrices(block_matrices)
                self.shard_state, scratch = _vectorized_local_gate(
                    self.shard_state,
                    combined,
                    tuple(block_wires),
                    plan=self.plan,
                    chunk_amplitudes=self.chunk_amplitudes,
                    output=self.shard_state.amplitudes,
                    kernel_dispatch_evidence=self.kernel_dispatch_evidence,
                )
                self.peak_scratch = max(self.peak_scratch, scratch)
                self.local_count += len(block_instructions)
                return block_cursor
        return None

    def _cross_shard_fusion(
        self,
        index: int,
        instruction: Instruction,
        matrix: torch.Tensor,
        touched: bool,
        cursor: int,
    ) -> bool:
        """Apply a fused cross-shard region, or report it cannot."""

        if self.fuse_cross_shard_gates and touched and cursor - index > 1:
            group = self.ir.instructions[index:cursor]
            matrix = _statevector_operations._compose_gate_matrices(
                self.matrices[index:cursor]
            )
            diagonal_count = sum(_is_diagonal_instruction(item) for item in group)
            non_diagonal_count = len(group) - diagonal_count
            if non_diagonal_count == 0:
                self.shard_state, scratch = _vectorized_local_diagonal_gate(
                    self.shard_state,
                    matrix,
                    instruction.wires,
                    plan=self.plan,
                    chunk_amplitudes=self.chunk_amplitudes,
                )
                self.local_count += len(group)
                self.local_diagonal_count += len(group)
            elif len(instruction.wires) == 1:
                self.shard_state, count, byte_count, scratch = (
                    _vectorized_pair_exchange_gate(
                        self.shard_state,
                        matrix,
                        instruction.wires[0],
                        plan=self.plan,
                        chunk_amplitudes=self.chunk_amplitudes,
                        process_group=self.process_group,
                        workspace=self.exchange_workspace,
                        pipeline=self.pipeline_pair_exchange,
                    )
                )
                self.local_count += diagonal_count
                self.local_diagonal_count += diagonal_count
                if count > 0:
                    self.distributed_count += non_diagonal_count
                    self.executed_distributed_segments += 1
                else:
                    self.local_count += non_diagonal_count
                self.communication_count += count
                self.communication_bytes += byte_count
                self.fused_cross_shard_regions += 1
                self.fused_cross_shard_gate_count += len(group)
            else:
                self.shard_state, count, byte_count, scratch = (
                    _vectorized_subgroup_exchange_gate(
                        self.shard_state,
                        matrix,
                        instruction.wires,
                        plan=self.plan,
                        chunk_amplitudes=self.chunk_amplitudes,
                        process_group=self.process_group,
                        workspace=self.exchange_workspace,
                        pipeline=self.pipeline_pair_exchange,
                    )
                )
                self.local_count += diagonal_count
                self.local_diagonal_count += diagonal_count
                if count > 0:
                    self.distributed_count += non_diagonal_count
                    self.executed_distributed_segments += 1
                else:
                    self.local_count += non_diagonal_count
                self.communication_count += count
                self.communication_bytes += byte_count
                self.fused_cross_shard_regions += 1
                self.fused_cross_shard_gate_count += len(group)
            self.peak_scratch = max(self.peak_scratch, scratch)
            return True
        return False

    def _diagonal(
        self,
        index: int,
        instruction: Instruction,
        matrix: torch.Tensor,
    ) -> bool:
        """Apply a diagonal gate locally, or report it cannot."""

        if _is_diagonal_instruction(instruction):
            self.shard_state, scratch = _vectorized_local_diagonal_gate(
                self.shard_state,
                matrix,
                instruction.wires,
                plan=self.plan,
                chunk_amplitudes=self.chunk_amplitudes,
                output=(
                    self.shard_state.amplitudes if self.local_output_in_place else None
                ),
            )
            self.peak_scratch = max(self.peak_scratch, scratch)
            self.local_count += 1
            self.local_diagonal_count += 1
            return True
        return False

    def _local(
        self,
        index: int,
        instruction: Instruction,
        matrix: torch.Tensor,
        touched: bool,
    ) -> bool:
        """Apply a rank-local gate, or report it cannot."""

        if not touched or self.world_size == 1:
            local_output = (
                self.shard_state.amplitudes if self.local_output_in_place else None
            )
            cx_decision = self._local_cx if instruction.name == "cx" else None
            if cx_decision is not None:
                self.kernel_dispatch_evidence.record(cx_decision)
            if cx_decision is not None and cx_decision.accelerated:
                self.shard_state, scratch = _vectorized_local_cx_gate(
                    self.shard_state,
                    instruction.wires,
                    plan=self.plan,
                    decision=cx_decision,
                    output=local_output,
                )
            else:
                self.shard_state, scratch = _vectorized_local_gate(
                    self.shard_state,
                    matrix,
                    instruction.wires,
                    plan=self.plan,
                    chunk_amplitudes=self.chunk_amplitudes,
                    output=local_output,
                    local_1q=self._local_1q if len(instruction.wires) == 1 else None,
                    kernel_dispatch_evidence=self.kernel_dispatch_evidence,
                )
            self.peak_scratch = max(self.peak_scratch, scratch)
            self.local_count += 1
            return True
        return False

    def _cross_shard(
        self,
        index: int,
        instruction: Instruction,
        matrix: torch.Tensor,
    ) -> None:
        """Apply one gate across shards, by the cheapest exchange it fits."""

        local_output = (
            self.shard_state.amplitudes if self.local_output_in_place else None
        )
        if (
            _cross_shard_cx_packing_enabled()
            and instruction.name == "cx"
            and sum(wire in self.plan.sharded_qubits for wire in instruction.wires) == 1
        ):
            self.shard_state, count, byte_count, scratch = _vectorized_cross_shard_cx(
                self.shard_state,
                instruction.wires,
                plan=self.plan,
                chunk_amplitudes=self.chunk_amplitudes,
                process_group=self.process_group,
                workspace=self.exchange_workspace,
                output=local_output,
                kernel_dispatch_evidence=self.kernel_dispatch_evidence,
            )
        elif (
            len(instruction.wires) == 1
            and instruction.wires[0] in self.plan.sharded_qubits
        ):
            self.shard_state, count, byte_count, scratch = (
                _vectorized_pair_exchange_gate(
                    self.shard_state,
                    matrix,
                    instruction.wires[0],
                    plan=self.plan,
                    chunk_amplitudes=self.chunk_amplitudes,
                    process_group=self.process_group,
                    workspace=self.exchange_workspace,
                    pipeline=self.pipeline_pair_exchange,
                    output=local_output,
                )
            )
        else:
            self.shard_state, count, byte_count, scratch = (
                _vectorized_subgroup_exchange_gate(
                    self.shard_state,
                    matrix,
                    instruction.wires,
                    plan=self.plan,
                    chunk_amplitudes=self.chunk_amplitudes,
                    process_group=self.process_group,
                    workspace=self.exchange_workspace,
                    pipeline=self.pipeline_pair_exchange,
                    output=local_output,
                )
            )
        if count > 0:
            self.distributed_count += 1
            self.executed_distributed_segments += 1
        else:
            self.local_count += 1
        self.communication_count += count
        self.communication_bytes += byte_count
        self.peak_scratch = max(self.peak_scratch, scratch)

    def _result(self) -> TorchDistributedStatevectorResult:
        from .sweep_result import sweep_result

        return sweep_result(self)
