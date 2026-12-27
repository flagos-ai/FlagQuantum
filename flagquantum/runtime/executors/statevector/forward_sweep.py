"""One-instruction-at-a-time dispatch over a sharded statevector."""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch

from flagquantum.compute.local import resolve_platform_device
from flagquantum.core.ir.circuit import Instruction, ensure_circuit_ir
from flagquantum.runtime.distributed import placement as _placement
from flagquantum.runtime.distributed.scope_state import (
    _collective_backend,
    _collective_rank,
    _collective_world_size,
    _group_global_rank,
    _resolve_process_group,
)
from flagquantum.runtime.executors.statevector.forward import (
    StatevectorExchangeWorkspace,
    TorchDistributedStatevectorResult,
    _cross_shard_cx_packing_enabled,
    _exchange_swap_sectors,
    _ket_checkpoint_mode,
    _runtime_index_validation_enabled,
    _single_process_cpu_direct_enabled,
    _vectorized_cross_shard_cx,
    _vectorized_local_cx_gate,
    _vectorized_local_gate,
    _vectorized_pair_exchange_gate,
    _vectorized_subgroup_exchange_gate,
    communication_aware_qubit_layout,
)
from flagquantum.simulation.gate_matrix import (
    _PARAMETER_BATCH_WINDOW,
)
from flagquantum.simulation.statevector.adjoint import _is_diagonal_instruction

from ....core.runtime_config import get_runtime_config, runtime_config
from ....simulation.kernels.native_cpu.rotation import (
    apply_cx_then_matrix_,
)
from ....simulation.statevector import operations as _statevector_operations
from ....simulation.statevector.operations import (
    _instruction_matrix,
)
from ...distributed.flagos_runtime import current_flagos_device
from . import forward_fusion
from .cx_segment_dispatch import _triton_local_cx_segment_tensor_decision
from .environment import DEFAULT_CUT_FULL_GRAPH, get_bool
from .forward_rzz_segment import apply_native_rzz_segment
from .kernel_dispatch import KernelDecision, KernelDispatchEvidence
from .layout import (
    distributed_swap_rank_local_bits,
    plan_persistent_statevector_layout,
    schedule_statevector_dependency_dag,
)
from .local_gate_dispatch import (
    _local_kernel_decision,
    _shard_fusion_shard,
)
from .planning import plan_distributed_statevector
from .program_cache import remap_instruction_qubits
from .sharded_fp64 import routes as fp64_routes
from .sharded_fp64 import try_matrix as try_fp64
from .sharding.execution import product
from .sharding.execution.cache import (
    CPUPreparation,
    PreparedForward,
    cached_ir,
    cpu_preparation_key,
    recent,
)
from .sharding.execution.layers import (
    LayerCache,
    layer_options,
    try_shard_layers,
)
from .sharding.execution.replay import literal_matrices, run_steps
from .sharding.planning.partition import partition_width, try_partition
from .sharding.planning.policy import (
    _local_phase_program,
    apply_order,
    is_controlled_pair,
    literal_control_pair,
    plan_product_suffix,
    product_rank_order,
    select_forward_layout,
)
from .transpose_dispatch import _triton_transpose_1q_tensor_decision

if TYPE_CHECKING:
    from flagquantum.simulation.statevector.triton.sharding import Functions

    from .models import StatevectorShardState
    from .sharding.communication.exchange import Exchange
    from .sharding.communication.hierarchical import HierarchicalExchange
    from .sharding.communication.joint import JointExchange
    from .sharding.execution.auto_cut import Cut, Runs


def _small_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Multiply tiny gate blocks without reserving a CUDA BLAS workspace."""
    return (left.unsqueeze(-1) * right.unsqueeze(-3)).sum(dim=-2)


class _ShardedForwardSweep:
    """Execute a validated IR, keeping only this rank's shard."""

    _fp64_routes = cached_property(fp64_routes)
    bidirectional: bool
    window_sectors: bool
    wide_rotations: bool
    streaming_store: bool
    origin_workspace: bool
    local_end: bool
    compact_columns: bool
    packed_complex: bool
    fuse_complex: bool
    pair_layers: bool
    chain_directions: tuple[bool, ...]
    product_order: tuple[int, ...] | None = None
    product_prefix: bool = False
    _consider_suffix: bool = False
    _literal_inference: bool = False
    product_plan: Cut | None
    cut_runs: Runs
    complex_cut: bool
    cut_vector_write: bool
    cut_fusion: bool
    cut_graph: bool
    full_cut: bool
    product_init: bool
    merge_layout: bool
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
        infer_literals: bool = False,
    ) -> None:
        """Resolve the plan, the layout, and every buffer the sweep needs."""

        self.forward_only = infer_literals
        self.device = device
        self.dtype = dtype
        self.exchange_buffer_bytes = exchange_buffer_bytes
        self.compact_index_threshold = compact_index_threshold
        self.process_group = _resolve_process_group(process_group)
        self.fuse_cross_shard_gates = fuse_cross_shard_gates
        self.pipeline_pair_exchange = pipeline_pair_exchange
        self.wire_layout = wire_layout
        self.preferred_local_wires = preferred_local_wires
        self.persistent_wire_layout = bool(persistent_wire_layout)
        self.require_product_graph = require_product_graph

        full_requested = get_bool(
            "FQ_STATEVECTOR_CUT_FULL_GRAPH", DEFAULT_CUT_FULL_GRAPH
        )
        cached_structure = cached_ir(circuit_or_ir)
        self.ir = (
            cached_structure
            if cached_structure is not None
            else ensure_circuit_ir(circuit_or_ir)
        )
        self.world_size = _collective_world_size(self.process_group)
        self.rank = _collective_rank(self.process_group)
        self.backend = _collective_backend(self.process_group) or "single_process"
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
        local_bits = self.ir.n_wires - (self.world_size.bit_length() - 1)
        automatic = (
            persistent_wire_layout is None
            and self.backend == "nccl"
            and self.dtype in (torch.complex64, torch.complex128)
            and self.wire_layout == "canonical"
            and not self.preferred_local_wires
            and 20 <= local_bits <= 30
            and self.ir.n_wires <= 32
            and self.fuse_cross_shard_gates
            and get_bool("FQ_STATEVECTOR_PERSISTENT_WIRE_LAYOUT", True)
            and get_bool("FQ_STATEVECTOR_AUTO_LAYOUT", True)
        )
        # All rank factors can be selected before the first entangling
        # phase. Moving a rank bit cannot save a subsequent exchange.
        product_eligible = (
            automatic
            and self.world_size > 1
            and infer_literals
            and not require_product_graph
            and not torch.is_autocast_enabled("cuda")
            and _PARAMETER_BATCH_WINDOW.get() is None
            and exchange_buffer_bytes
            >= 4 * self.dtype.itemsize * (1 << ((local_bits + 1) // 2))
        )
        self.local_phases = product_eligible and _local_phase_program(self.ir)
        self.auto_layout = (
            automatic
            and not self.local_phases
            and (
                (
                    self.world_size == self.local_world_size
                    and self.world_size in (2, 4, 8)
                )
                or (self.world_size, self.local_world_size) in ((8, 4), (16, 8))
            )
        )
        # A tensor can carry forward-mode tangents even when requires_grad
        # is false. Admit only plain scalar gates on the forward entry point.
        self._literal_inference = self.local_phases and torch.is_grad_enabled()
        if self.auto_layout and torch.is_grad_enabled():
            self.auto_layout = self._literal_inference = (
                infer_literals
                and not torch.is_autocast_enabled("cuda")
                and _PARAMETER_BATCH_WINDOW.get() is None
                and not self.ir.observables
                and not self.ir.measurements
                and 0 < len(self.ir.instructions) <= 4096
                and all(
                    gate.matrix is None
                    and not gate.metadata
                    and len(gate.wires) <= 2
                    and all(
                        type(value) in (int, float) for value in gate.params.values()
                    )
                    for gate in self.ir.instructions
                )
            )
        self.product_order = (
            product_rank_order(
                self.ir,
                self.ir.n_wires - local_bits,
                # On one host, large FP32 tiles can cost less than a separate
                # shard pass for each rank control. Preserve the tiled plan
                # unless the suffix leaves every chosen rank wire idle.
                idle_only=(
                    self.dtype == torch.complex64
                    and self.world_size == self.local_world_size
                    and local_bits >= 26
                ),
            )
            if product_eligible and self.auto_layout
            else None
        )
        self._consider_suffix = (
            product_eligible
            and self.auto_layout
            and self.product_order is None
            and self.world_size == 2 * self.local_world_size
            and _ket_checkpoint_mode() != "all"
        )
        if self._literal_inference:
            with torch.no_grad():
                self._initialize_execution(full_requested)
        else:
            self._initialize_execution(full_requested)

    def _initialize_execution(self, full_requested: bool) -> None:
        require_product_graph = self.require_product_graph
        source_ir = self.ir
        key, fast_cut, checked_program = product.configure(
            self, full_requested, require_product_graph
        )
        # Existing cut plans take precedence. A static product layout needs
        # neither rank swaps nor graph buffers for their replay.
        if self.auto_layout and self.product_order is not None:
            self.auto_layout = False
            self.wire_layout = "communication_aware"
            if key is not None:
                key += (self.product_order,)
        else:
            self.product_order = None
        if (
            key is not None
            and self._consider_suffix
            and self.auto_layout
            and self.merge_layout
        ):
            key += ("product_suffix",)
        factors = get_bool("FQ_STATEVECTOR_CUT_CACHE_FACTORS", False)
        eligible = self.cut_graph and self.full_cut and not require_product_graph
        self.factor_cache_enabled = bool(eligible and factors)
        cached_entry = recent.entry if key is not None else None
        if cached_entry is not None and cached_entry[0] == key:
            prepared = cached_entry[1]
            self.ir = prepared.ir
            self.logical_to_physical = prepared.mapping
            self.persistent_plan = prepared.layout
            self.plan = prepared.plan
            self.validation = prepared.validation
            self.matrices = prepared.matrices
            self.layers = prepared.layers
            self.product_prefix = prepared.product_prefix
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
                        self.product_prefix,
                    ),
                )
        if (
            fast_cut
            and self.product_plan
            and key is not None
            and checked_program is None
        ):
            from .sharding.execution.auto_cut import ProductSnapshot

            assert isinstance(key[0], tuple)
            self.layers.cut_snapshot = ProductSnapshot.create(
                source_ir, self.product_plan, key[0]
            )
        if self.auto_layout and self.logical_to_physical != tuple(
            range(self.ir.n_wires)
        ):
            self.wire_layout = "communication_aware"
        if fast_cut and self.product_plan:
            # Product execution does not consume exchange queues, layout swaps,
            # local partition decisions or the conventional CX scratch buffer.
            self.exchange_workspace = None
            product.allocate(self)
            self._reset_counts()
            return
        if self.product_prefix:
            # Cached replay assumes instruction zero starts from the zero state.
            self.auto_layout = False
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
                direct_gloo=(
                    self.forward_only
                    and self.backend == "gloo"
                    and self.resolved_device.type == "cpu"
                ),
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
            product.allocate(self)
        else:
            prepare_storage(self)
        state = self.shard_state.amplitudes
        self.phase_width = 0
        if (
            self.world_size > 1
            and self.local_output_in_place
            and (state.device.type == "cpu" or self.local_phases)
            and state.is_contiguous()
            and state.shape[1] >= 4096
            and self.fuse_cross_shard_gates
        ):
            self.phase_width = min(8, self.chunk_amplitudes.bit_length() - 1)
        self.shard_fusion = (
            self.world_size > 1
            and self.local_output_in_place
            and state.device.type == "cuda"
            and state.dtype == torch.complex64
            and _shard_fusion_shard(tuple(state.shape))
            and get_bool("FQ_STATEVECTOR_SHARD_FUSION", True)
        )
        self.layer_options = layer_options(self)
        self.partition_width = 0 if self.local_phases else partition_width(self)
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
        if self.product_order is not None:
            self.ir, self.logical_to_physical = apply_order(self.ir, self.product_order)
        elif self.wire_layout == "communication_aware":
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
            source = self.ir
            self.ir, self.logical_to_physical, self.persistent_plan = (
                select_forward_layout(
                    self.ir,
                    merge=self.merge_layout,
                    world_size=self.world_size,
                    local_world_size=self.local_world_size,
                )
            )
            if self._consider_suffix and self.merge_layout:
                candidate = plan_product_suffix(
                    source, self.persistent_plan, self.world_size, self.local_world_size
                )
                if candidate is not None:
                    self.ir, self.logical_to_physical, self.persistent_plan = candidate
                    self.product_prefix = True
        cpu_key = None
        if (
            self.forward_only
            and self.resolved_device.type == "cpu"
            and self.persistent_plan is None
        ):
            cpu_key = cpu_preparation_key(
                self.ir,
                self.resolved_device,
                self.dtype,
                self.world_size,
                self.local_world_size,
            )
            previous = recent.cpu
            if cpu_key is not None and previous is not None and previous.key == cpu_key:
                self.plan = previous.plan
                self.validation = previous.validation
                self.matrices = previous.matrices
                return
        self.plan = plan_distributed_statevector(
            self.ir,
            world_size=self.world_size,
            local_world_size=self.local_world_size,
            bsz=1,
            complex_bytes=torch.empty((), dtype=self.dtype).element_size(),
        )
        # A changed literal needs fresh matrices, but a hit in the structural
        # plan cache returns the exact frozen object already traced.
        prior = recent.cpu if cpu_key is not None else None
        self.validation = (
            prior.validation
            if prior is not None and self.plan is prior.plan
            else self.plan.validate()
        )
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
        refresh = (
            prior.changed_indices(cpu_key)
            if cpu_key is not None and prior is not None and self.plan is prior.plan
            else ()
        )
        instructions = self.ir.instructions
        if refresh:
            instructions = tuple(instructions[i] for i in refresh)
        precision = get_runtime_config().with_overrides(
            complex_dtype=str(self.dtype).removeprefix("torch.")
        )
        with runtime_config(precision):
            batched = (
                literal_matrices(
                    instructions,
                    self.resolved_device,
                    dtype=self.dtype,
                )
                if (
                    self.auto_layout
                    or self.chain_directions
                    or self.product_plan
                    or (
                        self.world_size > 1
                        and len(instructions) > 1
                        and self.resolved_device.type in {"cpu", "cuda"}
                        and self.dtype in (torch.complex64, torch.complex128)
                        and not torch.is_autocast_enabled(self.resolved_device.type)
                    )
                )
                else ()
            )
            prepared = batched or tuple(
                _instruction_matrix(item, device=self.resolved_device, dtype=self.dtype)
                for item in instructions
            )

        if refresh and prior is not None:
            merged = list(prior.matrices)
            for i, matrix in zip(refresh, prepared, strict=True):
                merged[i] = matrix
            self.matrices = tuple(merged)
        else:
            self.matrices = prepared

        if cpu_key is not None and all(
            type(matrix) is torch.Tensor and not matrix.requires_grad
            for matrix in self.matrices
        ):
            recent.cpu = CPUPreparation(
                cpu_key, self.plan, self.validation, self.matrices
            )

    def run(self) -> TorchDistributedStatevectorResult:
        """Execute the instruction stream and build the result."""

        if self._literal_inference:
            with torch.no_grad():
                return self._execute()
        return self._execute()

    def _execute(self) -> TorchDistributedStatevectorResult:
        if self.chain_directions or self.product_plan:
            product.run_with_replay(self)
        else:
            if self.product_prefix or (
                not self.auto_layout and self.persistent_plan is None
            ):
                self._initialize_product_layer()
            run_steps(self)
        return self._result()

    def _initialize_product_layer(self) -> None:
        """Consume an independent first layer only on a fresh eager shard."""
        width = self.ir.n_wires
        bits = len(self.plan.sharded_qubits)
        local = width - bits
        if (
            not self.forward_only
            or (not self.fuse_cross_shard_gates and not self.product_prefix)
            or not self.local_output_in_place
            or self.index
            or not bits
            or local < 10
            or len(self.ir.instructions) < width
            or self.resolved_device.type not in {"cpu", "cuda"}
            or self.dtype not in (torch.complex64, torch.complex128)
            or (1 << ((local + 1) // 2)) > self.chunk_amplitudes
        ):
            return
        columns: dict[int, torch.Tensor] = {}
        diagonal = 0
        consumed = 0
        for i, gate in enumerate(self.ir.instructions):
            if self.product_prefix and i == width:
                break
            matrix = self.matrices[i]
            if (
                len(gate.wires) != 1
                or gate.matrix is not None
                or gate.metadata
                or not all(type(v) in (int, float) for v in gate.params.values())
                or matrix.shape != (2, 2)
                or matrix.dtype != self.dtype
            ):
                break
            wire = gate.wires[0]
            if wire in columns:
                if i < width:
                    return
                # The state is still separable. Even a rank-bit rotation can
                # be composed before selecting this rank's product factors.
                matrix = _statevector_operations._compose_gate_matrices(
                    (columns[wire], matrix)
                )
            columns[wire] = matrix
            diagonal += int(_is_diagonal_instruction(gate))
            consumed += 1
        if consumed < width:
            return
        scratch = _statevector_operations._initialize_sharded_product(
            self.shard_state.amplitudes,
            [columns[i] for i in range(width)],
            rank_bits=bits,
            rank=self.rank,
        )
        composed_bytes = min(width, consumed - width) * columns[0].nbytes
        self.peak_scratch = max(self.peak_scratch, scratch + composed_bytes)
        self.local_diagonal_count += diagonal
        self.local_count += consumed
        self.index = consumed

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
                        state_dtype=self.dtype,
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
                peer = _group_global_rank(
                    self.process_group, self.rank ^ (1 << rank_bit_position)
                )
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
        cursor = forward_fusion._cx_segment(self, index, instruction, touched)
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
        cursor = forward_fusion._native_rotation_block(
            self, index, instruction, touched
        )
        if cursor is not None:
            return cursor
        if not touched and len(instruction.wires) == 1 and self.shard_fusion:
            cursor = try_shard_layers(self, index)
            if cursor is not None:
                return cursor
        cursor = forward_fusion._same_wire_fusion(
            self, index, instruction, matrix, touched
        )
        if cursor is not None:
            return cursor
        if not touched and len(instruction.wires) == 1:
            cursor = forward_fusion._shard_rotations(self, index, instruction)
            if cursor is not None:
                return cursor
        cursor = forward_fusion._local_block_fusion(
            self, index, instruction, matrix, touched
        )
        if cursor is not None:
            return cursor
        cursor = index + 1
        if touched and self.fuse_cross_shard_gates:
            while cursor < len(self.ir.instructions) and not self.swaps_before.get(
                cursor
            ):
                candidate = self.ir.instructions[cursor]
                if candidate.wires != original_instruction.wires:
                    break
                cursor += 1
            if (
                len(instruction.wires) == 2
                and instruction.wires[1] in self.plan.sharded_qubits
            ):
                stop = forward_fusion._target_tail(
                    self, index, cursor, instruction.wires
                )
                if stop is not None:
                    return stop
        if forward_fusion._cross_shard_fusion(
            self, index, instruction, matrix, touched, cursor
        ):
            return cursor
        if self.phase_width and _is_diagonal_instruction(instruction):
            cursor = forward_fusion._phase_block(self, index)
            if cursor is not None:
                return cursor
        if forward_fusion._diagonal(self, index, instruction, matrix):
            return index + 1
        consumed = self._local(index, instruction, matrix, touched)
        if consumed:
            return index + consumed
        if instruction.name != "cx" and forward_fusion._rank_controlled(
            self, instruction.wires, (instruction,), matrix
        ):
            return index + 1
        self._cross_shard(index, instruction, matrix)
        return index + 1

    def _local_decision(self, *, cx: bool) -> KernelDecision:
        return _local_kernel_decision(self, cx=cx)

    # Device, dtype and shard shape are invariant within this forward sweep.
    # Resolve the live overrides again for each new execution.
    @cached_property
    def _local_1q(self) -> KernelDecision:
        return self._local_decision(cx=False)

    @cached_property
    def _local_cx(self) -> KernelDecision:
        return self._local_decision(cx=True)

    def _try_local_cx_tail(
        self, index: int, qubits: tuple[int, ...], state: torch.Tensor
    ) -> bool:
        """Fuse a literal CX with one local gate on either operand."""
        gates = self.ir.instructions
        tail = index + 1
        if (
            tail >= len(gates)
            or self.swaps_before.get(tail)
            or not literal_control_pair(gates[index])
            or _runtime_index_validation_enabled()
        ):
            return False
        gate = gates[tail]
        if (
            len(gate.wires) != 1
            or gate.wires[0] not in gates[index].wires
            or gate.matrix is not None
            or gate.metadata
            or _is_diagonal_instruction(gate)
            or any(type(v) not in (int, float) for v in gate.params.values())
            or (tail + 1 < len(gates) and gates[tail + 1].wires == gate.wires)
        ):
            return False
        matrix = self.matrices[tail]
        if not _statevector_operations._can_update_pair_in_place(state, matrix):
            return False
        # The gate is identified by logical qubit. Address the same operand
        # through the current physical mapping, without crossing a layout swap.
        local_bits = self.plan.n_qubits - len(self.plan.sharded_qubits)
        return apply_cx_then_matrix_(
            state,
            matrix,
            control_stride=1 << (local_bits - 1 - qubits[0]),
            target_stride=1 << (local_bits - 1 - qubits[1]),
            on_control=gate.wires[0] == gates[index].wires[0],
        )

    def _local_control_end(self, index: int) -> int:
        """Fuse only identical ordered control/target pairs with identity off-blocks."""
        end = index + 1
        if not self.forward_only or not self.fuse_cross_shard_gates:
            return end
        gates = self.ir.instructions
        first = gates[index]
        if (
            end >= len(gates)
            or gates[end].wires != first.wires
            or not literal_control_pair(first)
        ):
            return end
        while end < min(len(gates), index + 32):
            gate = gates[end]
            matrix = self.matrices[end]
            if (
                gate.wires != first.wires
                or not literal_control_pair(gate)
                or self.swaps_before.get(end)
                or matrix.shape != (4, 4)
                or matrix.dtype != self.dtype
                or matrix.device != self.shard_state.amplitudes.device
            ):
                break
            end += 1
        return end

    def _local_pair_block(self, index: int, physical: tuple[int, ...]) -> int:
        """Compose a local ordered pair and one trailing rotation before a swap."""
        gates = self.ir.instructions
        logical = gates[index].wires
        stop = index + 1
        limit = min(len(gates), index + 32)
        while (
            stop < limit
            and not self.swaps_before.get(stop)
            and gates[stop].wires == logical
        ):
            stop += 1
        tail = (
            stop < limit
            and not self.swaps_before.get(stop)
            and len(gates[stop].wires) == 1
            and gates[stop].wires[0] in logical
            and self.matrices[stop].shape == (2, 2)
        )
        if not tail and stop == index + 1:
            return 0
        matrices = self.matrices[index:stop]
        if any(m.shape != (4, 4) for m in matrices):
            return 0
        block = matrices[0]
        for gate in matrices[1:]:
            block = _small_product(gate, block)
        if tail:
            # Rows are output bits in logical operand order. The first operand
            # selects a row half, the second selects a row within each half.
            rows = (
                block.reshape(2, 8)
                if gates[stop].wires[0] == logical[0]
                else block.reshape(2, 2, 4)
            )
            block = _small_product(self.matrices[stop], rows).reshape(4, 4)
            stop += 1
        if not try_fp64(self, physical, block, stop - index):
            return 0
        self.local_diagonal_count += sum(
            _is_diagonal_instruction(g) for g in gates[index:stop]
        )
        return stop - index

    def _local(
        self,
        index: int,
        instruction: Instruction,
        matrix: torch.Tensor,
        touched: bool,
    ) -> int:
        """Return the number of local gates executed, or zero for a rank gate."""

        if not touched or self.world_size == 1:
            consumed = 1
            local_output = (
                self.shard_state.amplitudes if self.local_output_in_place else None
            )
            if (
                self.dtype == torch.complex128
                and len(instruction.wires) == 2
                and (
                    self.product_order is not None
                    or self.product_prefix
                    or (self._literal_inference and self.auto_layout)
                )
                and self._fp64_routes
                and not _runtime_index_validation_enabled()
            ):
                if count := self._local_pair_block(index, instruction.wires):
                    return count
            if try_fp64(self, instruction.wires, matrix):
                return 1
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
            elif (
                cx_decision is not None
                and self.world_size > 1
                and self.forward_only
                and self.fuse_cross_shard_gates
                and local_output is not None
                and local_output.device.type == "cpu"
                and matrix.shape == (4, 4)
                and self._try_local_cx_tail(index, instruction.wires, local_output)
            ):
                consumed = 2
                scratch = local_output.nbytes
            elif (
                self.world_size > 1
                and is_controlled_pair(instruction)
                and not instruction.metadata
                and local_output is not None
                and local_output.device.type in {"cpu", "cuda"}
                and local_output.is_contiguous()
                and local_output.shape[1] // 4 <= self.chunk_amplitudes
                and matrix.shape == (4, 4)
                and matrix.device == local_output.device
                and matrix.dtype == local_output.dtype
                and _statevector_operations._can_update_pair_in_place(
                    local_output, matrix
                )
            ):
                end = self._local_control_end(index)
                if end > index + 1:
                    consumed = end - index
                    matrix = _statevector_operations._compose_gate_matrices(
                        self.matrices[index:end]
                    )
                    self.local_diagonal_count += sum(
                        _is_diagonal_instruction(item)
                        for item in self.ir.instructions[index + 1 : end]
                    )
                scratch = _statevector_operations._apply_local_controlled_(
                    local_output,
                    instruction.wires,
                    self.plan.n_qubits - len(self.plan.sharded_qubits),
                    target_matrix=(
                        None
                        if cx_decision is not None and consumed == 1
                        else matrix[2:, 2:]
                    ),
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
            self.local_count += consumed
            return consumed
        return 0

    def _swap_exchange(
        self, instruction: Instruction, matrix: torch.Tensor
    ) -> tuple[int, int, int] | None:
        """Use the physical SWAP permutation without changing the qubit layout."""
        state = self.shard_state.amplitudes
        if (
            not self.forward_only
            or instruction.matrix is not None
            or instruction.metadata
            or len(instruction.wires) != 2
            or not self.local_output_in_place
            or self.exchange_workspace is None
            or not state.is_contiguous()
            or _runtime_index_validation_enabled()
            or not _statevector_operations._can_update_pair_in_place(state, matrix)
            or (
                self.backend != "gloo"
                and all(q in self.plan.sharded_qubits for q in instruction.wires)
            )
        ):
            return None
        return _exchange_swap_sectors(
            self.shard_state,
            instruction.wires,
            plan=self.plan,
            workspace=self.exchange_workspace,
            chunk_amplitudes=self.chunk_amplitudes,
            process_group=self.process_group,
            pipeline=self.pipeline_pair_exchange,
        )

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
        swap = (
            self._swap_exchange(instruction, matrix)
            if instruction.name == "swap"
            else None
        )
        if swap is not None:
            count, byte_count, scratch = swap
        elif (
            _cross_shard_cx_packing_enabled()
            and instruction.name == "cx"
            and instruction.matrix is None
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
                    preserves_control=is_controlled_pair(instruction),
                    preserves_parity=(
                        instruction.name in {"rxx", "ryy"}
                        and instruction.matrix is None
                        and not instruction.metadata
                    ),
                    inactive_identity=literal_control_pair(instruction),
                    kernel_dispatch_evidence=self.kernel_dispatch_evidence,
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
