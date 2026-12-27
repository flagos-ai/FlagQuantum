"""Product planning, preparation keys and dispatch for one sharded sweep."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, cast

import torch

from flagquantum.simulation.statevector import operations as _statevector_operations
from flagquantum.simulation.statevector.adjoint import _is_diagonal_instruction
from flagquantum.simulation.statevector.shard_operations import _sharded_product_factors

from ...environment import (
    DEFAULT_AUTO_CUT,
    DEFAULT_COMPLEX_CUT,
    DEFAULT_CUT_GRAPH,
    DEFAULT_PAIR_LAYERS,
    DEFAULT_WINDOW_CUT,
    get_bool,
)
from ...forward import _ket_checkpoint_mode
from ...kernel_dispatch import KernelDecision
from ..communication.topology import joint_mode
from . import product_graph
from .cache import preparation_key, recent
from .product_policy import ProductPolicy, signature

if TYPE_CHECKING:
    from flagquantum.compute.local.pytorch import CUDAGraphReplay

    from ...forward_sweep import _ShardedForwardSweep


_PRODUCT_DECISIONS: dict[tuple[str, str], KernelDecision] = {}


def configure(
    self: _ShardedForwardSweep, full_requested: bool, require_product_graph: bool
) -> tuple[tuple[object, ...] | None, bool, tuple[object, ...] | None]:
    cached = recent.entry
    if not (
        full_requested
        and self.auto_layout
        and not require_product_graph
        and cached is not None
    ):
        return _configure(self, full_requested, require_product_graph)
    layers = cached[1].layers
    snapshot = layers.cut_snapshot
    if (
        snapshot is None
        or snapshot.source is not self.ir
        or not hasattr(layers, "product_policy")
    ):
        return _configure(self, full_requested, require_product_graph)
    context = signature(self)
    policy = layers.product_policy
    if policy is not None and policy.context == context and snapshot.matches(self.ir):
        self.chain_directions = ()
        self.product_plan = snapshot.plan
        self.complex_cut = snapshot.plan.complex_path
        self.auto_layout = self.merge_layout = False
        self.cut_vector_write = policy.vector
        self.cut_graph = self.full_cut = True
        self.cut_fusion = policy.fusion
        self.pair_layers = self.bidirectional = policy.pair
        self.product_init = policy.initialize
        return cached[0], True, snapshot.program
    result = _configure(self, full_requested, require_product_graph)
    key, fast, program = result
    if (
        context is not None
        and fast
        and self.full_cut
        and program is snapshot.program
        and self.product_plan is snapshot.plan
        and key == cached[0]
        and context == signature(self)
    ):
        layers.product_policy = ProductPolicy(
            context,
            self.cut_vector_write,
            self.cut_fusion,
            self.pair_layers,
            self.product_init,
        )
    return result


def _configure(
    self: _ShardedForwardSweep, full_requested: bool, require_product_graph: bool
) -> tuple[tuple[object, ...] | None, bool, tuple[object, ...] | None]:
    self.chain_directions = ()
    self.product_plan = None
    self.complex_cut = False
    enable_wide = get_bool("FQ_STATEVECTOR_WINDOW_CUT", DEFAULT_WINDOW_CUT)
    enable_complex = get_bool("FQ_STATEVECTOR_COMPLEX_CUT", DEFAULT_COMPLEX_CUT)
    checked_program = None
    graph_enabled = False
    fast_cut = get_bool("FQ_STATEVECTOR_CUT_FAST_PREP", True)
    auto_cut = get_bool("FQ_STATEVECTOR_AUTO_CUT", DEFAULT_AUTO_CUT)
    if (
        self.auto_layout
        and self.dtype in (torch.complex64, torch.complex128)
        and (auto_cut or get_bool("FQ_STATEVECTOR_CHAIN_CUT", False))
        and self.world_size in (8, 16)
        and self.process_group is None
        and _ket_checkpoint_mode() != "all"
        and not torch.is_autocast_enabled("cuda")
    ):
        from .chain_cut import directions

        graph_enabled = auto_cut and get_bool(
            "FQ_STATEVECTOR_CUT_GRAPH", DEFAULT_CUT_GRAPH
        )
        # Resolve the live policy before reusing a previous graph plan.
        prefer_graph = auto_cut and full_requested and fast_cut and graph_enabled
        if not require_product_graph and not prefer_graph:
            self.chain_directions = directions(self.ir)
        snapshot = (
            recent.entry[1].layers.cut_snapshot
            if fast_cut and auto_cut and recent.entry is not None
            else None
        )
        if (
            not self.chain_directions
            and snapshot is not None
            and snapshot.matches(self.ir)
            and (enable_complex or not snapshot.plan.complex_path)
            and (enable_wide or not snapshot.plan.tail)
        ):
            self.product_plan = snapshot.plan
            checked_program = snapshot.program
        if auto_cut and not self.chain_directions and not self.product_plan:
            from .auto_cut import select

            self.product_plan = select(self.ir, wide=enable_wide)
            if self.product_plan is None and not require_product_graph and prefer_graph:
                self.chain_directions = directions(self.ir)
            if (
                enable_complex
                and not self.chain_directions
                and self.product_plan is None
                and 24 <= self.ir.n_wires <= 30
                and not self.ir.measurements
                and not self.ir.observables
                and 1 <= len(self.ir.instructions) <= 256
            ):
                from .complex_cut import select_complex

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
    if key is not None:
        cost_enabled = get_bool("FQ_STATEVECTOR_SHARD_COST", True)
        fusion = get_bool("FQ_STATEVECTOR_PLAN_FUSION", True)
        key += (
            self.auto_layout,
            self.merge_layout,
            cost_enabled,
            fusion,
            self.chain_directions,
            self.product_plan,
        )
        if self.world_size > 2:
            key += (
                os.getenv("FQ_STATEVECTOR_RANK_COSTS"),
                joint_mode(),
            )
    self.cut_vector_write = bool(
        self.product_plan
        and (self.product_plan.paths <= 4 or self.product_plan.paths == 16)
        and get_bool("FQ_STATEVECTOR_CUT_VECTOR_WRITE", True)
    )
    self.cut_graph = bool(self.product_plan and key is not None and graph_enabled)
    self.cut_fusion = bool(
        self.product_plan and get_bool("FQ_STATEVECTOR_CUT_FUSION", True)
    )
    # Pair only full real layers. The schedule rejects unsupported gate orders.
    self.pair_layers = bool(
        self.product_plan
        and not self.product_plan.tail
        and not self.complex_cut
        and self.cut_fusion
        and get_bool("FQ_STATEVECTOR_PAIR_LAYERS", DEFAULT_PAIR_LAYERS)
    )
    self.bidirectional = self.pair_layers
    self.full_cut = self.cut_graph and full_requested
    self.product_init = self.cut_fusion and get_bool(
        "FQ_STATEVECTOR_PRODUCT_INIT", True
    )
    if self.product_plan and key is not None:
        key += (self.cut_graph, self.cut_fusion, self.full_cut, self.product_init)
        key += (self.pair_layers,)
        if self.full_cut:
            key += (self.rank, self.cut_vector_write)
    return key, fast_cut, checked_program


def allocate(self: _ShardedForwardSweep) -> None:
    from ...local_execution import _wrap_shard

    self.shard_state = _wrap_shard(
        self.plan,
        self.rank,
        torch.empty(
            (1, (1 << self.ir.n_wires) // self.world_size),
            device=self.resolved_device,
            dtype=self.dtype,
        ),
        compact_global_indices=True,
    )
    product_graph.bind_cut_replay(self)


def _saved_replay(
    self: _ShardedForwardSweep,
    saved: tuple[object, int, int] | None,
) -> bool | None:
    """Return whether saved accounting is a factor or cached-writer replay."""
    layers = self.layers
    if (
        saved is None
        or not self.full_cut
        or not self.cut_graph
        or layers.product_policy is None
        or layers.cut_destination is None
        or layers.cut_runs is None
    ):
        return None
    if saved[0] is None:
        if (
            getattr(layers, "factor_graph", None) is not None
            or getattr(layers, "factor_output", None) is None
            or not product_graph._cache_factors(self)
        ):
            return None
        return True
    if getattr(layers, "factor_graph", None) is saved[0]:
        return False
    if getattr(layers, "cut_writer_graph", None) is saved[0]:
        if getattr(
            layers, "factor_output", None
        ) is None or not product_graph._cache_factors(self):
            return None
        return False
    return None


def _execute(self: _ShardedForwardSweep) -> tuple[int, int]:
    if not self.product_plan:
        from flagquantum.simulation.statevector.triton.sharding_execution import (
            execute_chain,
        )

        return execute_chain(self)

    layers = self.layers
    fast = getattr(layers, "cut_fast_accounting", None)
    if (
        fast is not None
        and self.full_cut
        and self.cut_graph
        and self.factor_cache_enabled
        and layers.product_policy is not None
        and layers.factor_output is not None
    ):
        runner, slot, launches, scratch = fast
        state = self.shard_state.amplitudes
        assert state.shape == (1, (1 << self.ir.n_wires) // self.world_size)
        assert state.is_contiguous()
        cut_runs = layers.cut_runs
        assert cut_runs is not None
        self.cut_runs = cut_runs
        product_graph._replay_full(layers, runner, slot, state)
        layers.cut_replays += 1
        return launches, scratch

    saved = layers.cut_accounting
    cached_writer = _saved_replay(self, saved)
    if cached_writer is not None:
        assert saved is not None and layers.cut_destination is not None
        # The stream-local preparation already validated the circuit and
        # graph options. Rebind a fresh output using the usual stream fences.
        state = self.shard_state.amplitudes
        assert state.shape == (1, (1 << self.ir.n_wires) // self.world_size)
        assert state.is_contiguous()
        cut_runs = layers.cut_runs
        assert cut_runs is not None
        self.cut_runs = cut_runs
        if cached_writer:
            factor_output = getattr(layers, "factor_output", None)
            assert factor_output is not None
            launches = product_graph._replay_cached_product(self, factor_output, state)
            if layers.cut_writer_graph is not None:
                # Promote the writer graph to the ordinary captured path. It
                # then needs only the same runner check and replay as a full
                # factor graph, without repeating cache predicates or counts.
                layers.cut_accounting = (
                    layers.cut_writer_graph,
                    saved[1],
                    saved[2],
                )
                layers.cut_fast_accounting = (
                    layers.cut_writer_graph,
                    layers.cut_destination,
                    saved[1],
                    saved[2],
                )
        else:
            replay_runner = cast("CUDAGraphReplay", saved[0])
            product_graph._replay_full(
                layers, replay_runner, layers.cut_destination, state
            )
            launches = saved[1]
        layers.cut_replays += 1
        return launches, saved[2]

    from .auto_cut import fuse_steps

    if self.layers.cut_runs is None:
        steps = self.product_plan.steps
        if self.cut_fusion:
            self.layers.cut_runs = fuse_steps(
                steps, complex_runs=getattr(self, "fuse_complex", False)
            )
        else:
            self.layers.cut_runs = tuple((step, 1) for step in steps)
        if self.product_init:
            from .auto_cut import product_prefix

            left = self.product_plan.split
            self.layers.cut_runs = product_prefix(
                self.layers.cut_runs, left, self.ir.n_wires - left
            )
    self.cut_runs = self.layers.cut_runs
    if self.full_cut and getattr(self, "window_sectors", False):
        from .auto_cut import window_masks

        self.layers.window_sectors = window_masks(
            self.product_plan, self.world_size, self.ir.n_wires
        )
    launches, scratch = product_graph.execute_product(self)
    runner = layers.factor_graph
    if (
        self.full_cut
        and self.cut_graph
        and layers.product_policy is not None
        and (runner is not None or getattr(layers, "factor_output", None) is not None)
    ):
        layers.cut_accounting = (runner, launches, scratch)
    return launches, scratch


def finish_run(self: _ShardedForwardSweep, launches: int, scratch: int) -> None:
    self.peak_scratch = scratch
    reason = "exact_real_cx_expansion"
    if self.product_plan and self.layers.factor_graph is not None:
        reason = (
            "exact_real_cx_full_graph"
            if self.full_cut
            else "exact_real_cx_factor_graph"
        )
    elif (
        self.product_plan
        and getattr(self.layers, "factor_output", None) is not None
        and getattr(self.layers, "cut_replays", 0) > 0
    ):
        reason = "exact_real_cx_reused_factors"
    self.local_count = self.index = len(self.ir.instructions)
    if self.product_plan and self.product_plan.tail:
        reason = reason.replace("real_cx", "window_cx")
    if self.complex_cut:
        reason = reason.replace("real_cx", "complex_parity")
    feature = "auto_cut" if self.product_plan else "chain_cut"
    key = (feature, reason)
    decision = _PRODUCT_DECISIONS.get(key)
    if decision is None:
        decision = KernelDecision(feature, "triton", reason)
        _PRODUCT_DECISIONS[key] = decision
    evidence = self.kernel_dispatch_evidence
    if evidence.decisions:
        evidence.record(decision, count=launches)
    else:
        evidence.decisions[decision] = int(launches)


def run(self: _ShardedForwardSweep) -> None:
    launches, scratch = _execute(self)
    finish_run(self, launches, scratch)


def run_with_replay(self: _ShardedForwardSweep) -> None:
    """Prefer a bound cut replay, then restore ordinary dispatch state."""
    fast = getattr(self, "_fast_cut_replay", None)
    if fast is not None:
        dispatched = fast.run(self)
        if dispatched is not None:
            launches, scratch = dispatched
            finish_run(self, launches, scratch)
            return
    run(self)
    if getattr(self.layers, "cut_origin", None) is not None:
        product_graph.bind_cut_replay(self)


def initialize_product_layer(sweep: _ShardedForwardSweep) -> None:
    """Consume an independent first layer only on a fresh eager shard."""
    width = sweep.ir.n_wires
    bits = len(sweep.plan.sharded_qubits)
    local = width - bits
    if (
        not sweep.forward_only
        or (not sweep.fuse_cross_shard_gates and not sweep.product_prefix)
        or not sweep.local_output_in_place
        or sweep.index
        or not bits
        or local < 10
        or len(sweep.ir.instructions) < width
        or sweep.resolved_device.type not in {"cpu", "cuda"}
        or sweep.dtype not in (torch.complex64, torch.complex128)
        or (1 << ((local + 1) // 2)) > sweep.chunk_amplitudes
    ):
        return
    # Only the immutable stream-local preparation can share factors.
    # A new rank must reselect its own first-column entries.
    cacheable = (
        recent.entry is not None
        and recent.entry[1].layers is sweep.layers
        and (
            sweep.product_order is not None
            or sweep.product_prefix
            or sweep.local_phases
        )
    )
    saved = sweep.layers.initial_product if cacheable else None
    if saved is None or saved[0] != sweep.rank:
        saved = _prepare_product(sweep, width, bits)
        if saved is None:
            return
        if cacheable:
            sweep.layers.initial_product = saved
    _, consumed, diagonal, left, right = saved
    scratch = _statevector_operations._initialize_sharded_product(
        sweep.shard_state.amplitudes, left, right
    )
    composed_bytes = min(width, consumed - width) * sweep.matrices[0].nbytes
    sweep.peak_scratch = max(sweep.peak_scratch, scratch + composed_bytes)
    sweep.local_diagonal_count += diagonal
    sweep.local_count += consumed
    sweep.index = consumed


def _prepare_product(
    sweep: _ShardedForwardSweep, width: int, bits: int
) -> tuple[int, int, int, torch.Tensor, torch.Tensor] | None:
    columns: dict[int, torch.Tensor] = {}
    diagonal = 0
    consumed = 0
    for i, gate in enumerate(sweep.ir.instructions):
        if sweep.product_prefix and i == width:
            break
        matrix = sweep.matrices[i]
        if (
            len(gate.wires) != 1
            or gate.matrix is not None
            or gate.metadata
            or not all(type(v) in (int, float) for v in gate.params.values())
            or matrix.shape != (2, 2)
            or matrix.dtype != sweep.dtype
        ):
            break
        wire = gate.wires[0]
        if wire in columns:
            if i < width and sweep.product_order is None:
                return None
            # The state is still separable. Even a rank-bit rotation can
            # be composed before selecting this rank's product factors.
            matrix = _statevector_operations._compose_gate_matrices(
                (columns[wire], matrix)
            )
        columns[wire] = matrix
        diagonal += int(_is_diagonal_instruction(gate))
        consumed += 1
    if len(columns) != width:
        return None
    left, right = _sharded_product_factors(
        [columns[i] for i in range(width)], rank_bits=bits, rank=sweep.rank
    )
    return sweep.rank, consumed, diagonal, left, right
