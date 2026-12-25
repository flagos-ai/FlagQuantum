"""Explicit, single-worker inference handle for repeated product-cut sweeps."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flagquantum.compute.local.pytorch import CUDAGraphReplay

    from .sharding.execution.layers import LayerCache
import os
import sys
from dataclasses import fields
from threading import current_thread

import torch
import torch.distributed as dist

from flagquantum.compute.local.pytorch import (
    CUDAEvent,
    CUDAPlatformRuntime,
    CUDAStream,
    cuda_current_device,
    cuda_current_stream,
    cuda_stream_is_capturing,
)
from flagquantum.core.runtime_config import get_runtime_config
from flagquantum.runtime.distributed.scope_state import has_active_distributed_context

from .environment import (
    DEFAULT_AUTO_CUT,
    DEFAULT_COMPLEX_CUT,
    DEFAULT_CUT_FULL_GRAPH,
    DEFAULT_CUT_GRAPH,
    DEFAULT_PAIR_LAYERS,
    DEFAULT_WINDOW_CUT,
    get_bool,
)
from .forward import TorchDistributedStatevectorResult, _ket_checkpoint_mode
from .forward_sweep import _ShardedForwardSweep
from .kernel_dispatch import KernelDispatchEvidence
from .local_execution import _wrap_shard
from .models import StatevectorShardState
from .sharding.execution.cache import recent

_REQUIRED = (
    ("AUTO_CUT", DEFAULT_AUTO_CUT),
    ("CUT_GRAPH", DEFAULT_CUT_GRAPH),
    ("CUT_FULL_GRAPH", DEFAULT_CUT_FULL_GRAPH),
    ("CUT_FAST_PREP", True),
    ("PLAN_CACHE", True),
    ("AUTO_LAYOUT", True),
    ("PERSISTENT_WIRE_LAYOUT", True),
)
_PLAN = (
    ("PAIR_LAYERS", DEFAULT_PAIR_LAYERS),
    ("WINDOW_CUT", DEFAULT_WINDOW_CUT),
    ("COMPLEX_CUT", DEFAULT_COMPLEX_CUT),
    ("PRODUCT_INIT", True),
    ("CUT_FUSION", True),
    ("CUT_VECTOR_WRITE", True),
)
_KEYS = tuple(
    b"FQ_STATEVECTOR_" + name.encode("ascii") for name, _ in _REQUIRED + _PLAN
)
_KEYS += (b"FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS",)


def _raw_flags() -> tuple[bytes | None, ...] | None:
    # Optional CPython POSIX shortcut. Read only the relevant entries of
    # the same bytes dictionary used by environ and environb. Never cache
    # the mapping itself. Other runtimes use the public parsers on each call.
    if (
        sys.implementation.name == "cpython"
        and os.name == "posix"
        and type(os.environ) is getattr(os, "_Environ", None)
    ):
        data: object = getattr(os.environ, "_data", None)
        if type(data) is not dict:
            return None
        shared: object = getattr(getattr(os, "environb", None), "_data", None)
        if data is shared:
            return tuple(map(data.get, _KEYS))
    return None


def _parse_flags() -> tuple[bool, ...]:
    if _ket_checkpoint_mode() == "all":
        raise RuntimeError("Unsupported resident execution context")
    if not all(
        get_bool("FQ_STATEVECTOR_" + name, default) for name, default in _REQUIRED
    ):
        raise RuntimeError(
            "Resident execution requires cached automatic full cut graphs"
        )
    return (
        get_bool("FQ_STATEVECTOR_PAIR_LAYERS", DEFAULT_PAIR_LAYERS),
        get_bool("FQ_STATEVECTOR_WINDOW_CUT", DEFAULT_WINDOW_CUT),
        get_bool("FQ_STATEVECTOR_COMPLEX_CUT", DEFAULT_COMPLEX_CUT),
        get_bool("FQ_STATEVECTOR_PRODUCT_INIT", True),
        get_bool("FQ_STATEVECTOR_CUT_FUSION", True),
        get_bool("FQ_STATEVECTOR_CUT_VECTOR_WRITE", True),
    )


def _result_factory(
    result: TorchDistributedStatevectorResult,
) -> Callable[[torch.Tensor], TorchDistributedStatevectorResult]:
    """Bind only invariant metadata. Never retain a previous output shard."""
    shard = result.shard_state.shard
    rank = result.shard_state.rank
    indices = result.shard_state.global_indices.new_empty(0).new_empty
    decisions = result.kernel_dispatch_evidence.decisions.copy()
    # Follow the dataclass constructor order, including optional trailing
    # fields, without rebuilding a keyword dictionary on every inference.
    names = [f.name for f in fields(TorchDistributedStatevectorResult) if f.init]
    if names[0] != "shard_state":
        raise RuntimeError("Unexpected distributed result field order")
    split = names.index("kernel_dispatch_evidence")
    before = tuple(getattr(result, name) for name in names[1:split])
    after = tuple(getattr(result, name) for name in names[split + 1 :])

    construct: Callable[..., TorchDistributedStatevectorResult] = (
        TorchDistributedStatevectorResult
    )

    def wrap(state: torch.Tensor) -> TorchDistributedStatevectorResult:
        current = StatevectorShardState(rank, shard, state, indices(0))
        evidence = KernelDispatchEvidence(decisions.copy())
        return construct(current, *before, evidence, *after)

    return wrap


class _DestinationBindings:
    """FIFO of graph slots, never of output tensors. All writes use one stream."""

    def __init__(self, entries: list[tuple[torch.Tensor, Callable[[], None]]]) -> None:
        self.free = list(entries)
        self.bound: dict[int, tuple[torch.Tensor, Callable[[], None]]] = {}
        self.hits = 0

    def bind(self, address: int) -> Callable[[], None]:
        entry = self.bound.get(address)
        if entry is None:
            if not self.free:
                entry = self.bound.pop(next(iter(self.bound)))
            else:
                entry = self.free.pop()
            slot, launch = entry
            # A failed update must leave this slot unbound.
            try:
                slot.fill_(address)
            except BaseException:
                self.free.append(entry)
                raise
            self.bound[address] = entry
            return launch
        self.hits += 1
        return entry[1]


class ResidentCutExecutor:
    """Own one private warmed product graph and return fresh rank-local results.

    Construct with the current GPU selected and NCCL initialized. Use one handle
    per worker thread, before process-group teardown. Calls are inference-only.
    Changes to the circuit, stream or precision trigger a new preparation.
    With origin_replay=True, launch directly on the preparing caller stream
    and fence the capture pool before it can be reused. With fuse_complex=True,
    group adjacent rotations of a complex product cut when fusion is enabled.
    fast_context reuses parsed flags only while the underlying environment
    entries match and uses a zero-length tensor to allocate fresh shards.
    window_sectors skips provably zero terms of wide real product cuts.
    local_end joins both initial factors and projects the final right
    factor directly to rank columns on paired, compact 8/16-way cuts.
    reserve_output keeps one additional shard on the preparing stream.
    It allocates and binds the next fresh destination after each single
    launch. Requires origin_replay and fast_context. Use a stable allocator
    and memory pool for the lifetime of this handle.
    cache_destinations captures four additional graphs for recurring allocation
    addresses. Each replay still requires a newly allocated live destination.
    wide_rotations widens the high-bit pass for long right factors.
    streaming_store requests streaming writes for compact local products.
    origin_workspace keeps paired local scratch on the guarded replay stream.
    bind_reserved prebinds the guarded overlap_context launch for the current stream.
    overlap_context permits private, reserved graph launches before checking
    plan settings. Stream, device, worker, group and capture guards remain
    mandatory before launch. A changed setting discards the speculative output.
    bidirectional also pairs reverse CX chains and target-side chains after a cut.
    compact_columns gathers rank-local factor columns before the outer product
    and packs real dot products into one store per complex64 element.
    packed_complex combines each real/imaginary pair in one 64-bit store.
    overlap_validation checks mutable inputs during a single forward. A changed
    input can cost one discarded private launch followed by a fresh preparation.
    """

    _bound_replay: Callable[[ResidentCutExecutor], torch.Tensor | None] | None = None
    _fast_result: Callable[[torch.Tensor], TorchDistributedStatevectorResult] | None = (
        None
    )
    _launch: Callable[
        [CUDAGraphReplay | None, torch.Tensor | None, torch.Tensor | None], None
    ]
    _bind_reserved = False
    _origin_workspace = False
    _streaming_store = False
    _wide_rotations = False
    _cache_destinations = False
    _bindings: _DestinationBindings | None = None
    _pending_launch: Callable[[], None] | None = None

    def __init__(
        self,
        circuit_or_ir: Any,
        *,
        local_world_size: int = 8,
        origin_replay: bool = False,
        fuse_complex: bool = False,
        overlap_validation: bool = False,
        packed_complex: bool = False,
        compact_columns: bool = False,
        bidirectional: bool = False,
        fast_context: bool = False,
        reserve_output: bool = False,
        local_end: bool = False,
        window_sectors: bool = False,
        overlap_context: bool = False,
        bind_reserved: bool = False,
        origin_workspace: bool = False,
        streaming_store: bool = False,
        wide_rotations: bool = False,
        cache_destinations: bool = False,
    ) -> None:
        if has_active_distributed_context():
            raise RuntimeError(
                "Resident execution does not support an active fq.distributed scope"
            )
        if not dist.is_initialized() or dist.get_backend() != "nccl":
            raise RuntimeError("Resident execution requires an initialized NCCL group")
        if reserve_output and not (origin_replay and fast_context):
            raise ValueError("reserve_output requires origin_replay and fast_context")
        if overlap_context and not (reserve_output and overlap_validation):
            raise ValueError(
                "overlap_context requires reserve_output and overlap_validation"
            )
        if bind_reserved and not overlap_context:
            raise ValueError("bind_reserved requires overlap_context")
        if origin_workspace and not bind_reserved:
            raise ValueError("origin_workspace requires bind_reserved")
        if cache_destinations and not origin_workspace:
            raise ValueError("cache_destinations requires origin_workspace")
        self._cache_destinations = cache_destinations
        self._origin_workspace = origin_workspace
        self._streaming_store = streaming_store
        self._wide_rotations = wide_rotations
        self._bind_reserved = bind_reserved
        self._overlap_context = overlap_context
        self._window_sectors = window_sectors
        self._local_end = local_end
        self._reserve_output = reserve_output
        self._pending: torch.Tensor | None = None
        self._fast_context = fast_context
        self._flag_key: tuple[bytes | None, ...] | None = None
        self._overlap_validation = overlap_validation
        self._packed_complex = packed_complex
        self._compact_columns = compact_columns
        self._bidirectional = bidirectional
        self.discarded_replays = 0
        self._fuse_complex = fuse_complex
        self._origin_replay = origin_replay
        self._owner = current_thread()
        self._group = dist.group.WORLD
        self._local_world_size = local_world_size
        self._device = torch.device("cuda", cuda_current_device())
        self._program = circuit_or_ir
        self._layers: LayerCache | None = None
        self.preparations = 0
        self.replays = 0
        self.batch_captures = 0
        self.batch_replays = 0
        self._batch: tuple[int, CUDAGraphReplay, torch.Tensor] | None = None

    def _prepare(self, context: tuple[Any, ...]) -> None:
        # Leave the ordinary executor's thread-local entry untouched, even
        # when validation, allocation or graph capture fails.
        # A reservation belongs to one graph, inference mode and stream.
        self._pending = None
        self._bound_replay = None
        self._bindings = self._pending_launch = None
        saved, recent.entry = recent.entry, None
        try:
            for _ in range(2):
                sweep = _ShardedForwardSweep(
                    self._program,
                    device=self._device,
                    local_world_size=self._local_world_size,
                    require_product_graph=True,
                )
                if not sweep.full_cut or sweep.layers.cut_snapshot is None:
                    raise ValueError("A cacheable automatic product cut is required")
                sweep.bidirectional = getattr(self, "_bidirectional", False)
                sweep.window_sectors = getattr(self, "_window_sectors", False)
                sweep.wide_rotations = self._wide_rotations
                sweep.streaming_store = self._streaming_store
                sweep.origin_workspace = self._origin_workspace
                sweep.local_end = getattr(self, "_local_end", False)
                sweep.compact_columns = getattr(self, "_compact_columns", False)
                sweep.packed_complex = getattr(self, "_packed_complex", False)
                sweep.fuse_complex = getattr(self, "_fuse_complex", False)
                sweep.pair_layers = get_bool(
                    "FQ_STATEVECTOR_PAIR_LAYERS", DEFAULT_PAIR_LAYERS
                )
                result = sweep.run()
            if sweep.layers.factor_graph is None:
                raise RuntimeError("Full product graph was not captured")
        finally:
            recent.entry = saved
        from .sharding.execution.product_graph import _replay_to

        self._launch = _replay_to
        if self._origin_replay:
            completion = CUDAPlatformRuntime().event(self._device)
            record: Callable[[CUDAStream], None] = completion.record
            origin = context[0]

            def replay(
                runner: CUDAGraphReplay | None,
                slot: torch.Tensor | None,
                state: torch.Tensor | None,
            ) -> None:
                # _ready checked stream identity. The preparation replay on
                # the private stream has already ordered its work on origin.
                # New outputs and the pointer slot belong to origin. Only the
                # captured workspace needs fencing on the capture stream.
                assert runner is not None and slot is not None
                if state is not None:
                    slot.fill_(state.data_ptr())
                try:
                    runner.graph.replay()
                finally:
                    record(origin)
                    runner.stream.wait_event(completion)

            self._launch = replay
        self._batch = None
        self._vector = sweep.cut_vector_write
        self._world = sweep.world_size
        self._rank = sweep.rank
        self._shape = result.shard_state.amplitudes.shape
        if getattr(self, "_fast_context", False):
            self._allocate = result.shard_state.amplitudes.new_empty(0).new_empty
        self._fields = {
            f.name: getattr(result, f.name)
            for f in fields(result)
            if f.name not in ("shard_state", "kernel_dispatch_evidence")
        }
        self._decisions = result.kernel_dispatch_evidence.decisions.copy()
        if getattr(self, "_fast_context", False):
            self._fast_result = _result_factory(result)
        self._context = context
        self._layers = sweep.layers
        self.preparations += 1
        if self._bind_reserved:
            self._bound_replay = self._bind_launch(context, completion)

        if (
            self._cache_destinations
            and self._bound_replay is not None
            and getattr(self._layers, "origin_scratch", None) is not None
        ):
            self._bindings = self._capture_destinations(self._layers)

    def _capture_destinations(self, layers: LayerCache) -> _DestinationBindings | None:
        from flagquantum.compute.local.pytorch import capture_cuda_graph
        from flagquantum.simulation.statevector.triton.sharding_execution import (
            local_product,
        )

        snapshot = layers.cut_snapshot
        assert snapshot is not None
        plan = snapshot.plan
        m = 1 << plan.split
        n = 1 << (snapshot.source.n_wires - plan.split)
        matrices = layers.chain_coefficients
        runs = layers.cut_runs
        assert matrices is not None and runs is not None
        scratch = layers.origin_scratch
        assert scratch is not None and layers.cut_destination is not None
        entries = []
        for _ in range(4):
            slot = torch.empty_like(layers.cut_destination)

            def compute(slot: torch.Tensor = slot) -> torch.Tensor:
                return local_product(
                    runs,
                    layers.paired_stages,
                    matrices,
                    plan.paths,
                    m,
                    n,
                    self._rank,
                    self._world,
                    self._vector,
                    slot,
                    scratch=scratch,
                    streaming=self._streaming_store,
                    wide=self._wide_rotations,
                )

            runner = capture_cuda_graph(
                self._device, (matrices, slot, *scratch), compute, warmed=True
            )
            if runner is None:
                return None
            # All operands and scratch are owned by the guarded origin stream.
            # Capturing records kernels only, without reading the unbound slot.
            entries.append((slot, runner.graph.replay))
        return _DestinationBindings(entries)

    def _bind_launch(
        self, context: tuple[Any, ...], completion: CUDAEvent
    ) -> Callable[[ResidentCutExecutor], torch.Tensor | None] | None:
        """Bind only one private graph, without retaining the owning executor."""
        origin, inference = context[:2]
        raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
        device_of_thread = getattr(torch._C, "_cuda_getDevice", None)
        if (
            raw is None
            or device_of_thread is None
            or not isinstance(origin, CUDAStream)
        ):
            return None
        group, owner = self._group, self._owner
        device, stream = self._device.index, origin.cuda_stream
        assert self._layers is not None
        graph = self._layers.factor_graph
        assert graph is not None
        # Only the guarded origin replay can omit the per-call fence.
        # Preparation already ordered the private replay before this stream.
        owned = getattr(self._layers, "origin_scratch", None) is not None
        launch = graph.graph.replay
        record: Callable[[CUDAStream], None] = completion.record
        wait = graph.stream.wait_event
        capture_device = self._device
        autocast, mode = torch.is_autocast_enabled, torch.is_inference_mode_enabled

        def submit(handle: ResidentCutExecutor) -> torch.Tensor | None:
            if (
                current_thread() is not owner
                or dist.group.WORLD is not group
                or device_of_thread() != device
                or raw(device) != stream
                or cuda_stream_is_capturing(capture_device)
                or autocast("cuda")
                or mode() != inference
            ):
                return None
            state, handle._pending = handle._pending, None
            if owned:
                (handle._pending_launch or launch)()
                return state
            try:
                launch()
            finally:
                record(origin)
                wait(completion)
            return state

        return submit

    def _ready(self, *, defer: bool = False) -> LayerCache:
        if current_thread() is not self._owner or dist.group.WORLD is not self._group:
            raise RuntimeError("Resident executor worker or process group changed")
        device = self._device
        fast = self._fast_context
        if (
            cuda_current_device() != device.index
            or torch.is_autocast_enabled("cuda")
            or (cuda_stream_is_capturing(device))
        ):
            raise RuntimeError("Unsupported resident execution context")
        if fast:
            key = _raw_flags()
            if key is None or key != self._flag_key:
                flags = _parse_flags()
                self._flag_values = flags
                self._flag_key = (
                    key if key is not None and key == _raw_flags() else None
                )
            else:
                flags = self._flag_values
        else:
            flags = _parse_flags()
        # Avoid constructing an equivalent Python stream object on each
        # launch. Only reuse the already retained stream on the same device.
        stream = None
        if fast and self._layers is not None:
            raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
            saved = self._context[0]
            if (
                raw is not None
                and isinstance(saved, CUDAStream)
                and saved.cuda_stream == raw(device.index)
            ):
                stream = saved
        if stream is None:
            stream = cuda_current_stream(device)
        context = (
            stream,
            torch.is_inference_mode_enabled(),
            torch.get_default_dtype(),
            get_runtime_config(),
            *flags,
        )
        layers = self._layers
        if (
            layers is None
            or context != self._context
            or (not defer and not self._matches(layers))
        ):
            self._prepare(context)
            layers = self._layers
        assert layers is not None
        return layers

    def _matches(self, layers: LayerCache) -> bool:
        snapshot = layers.cut_snapshot
        assert snapshot is not None
        return snapshot.matches(snapshot.validated_structure(self._program))

    def __call__(self) -> TorchDistributedStatevectorResult:
        # Do not enter a second grad-mode context for inference workers.
        if not torch.is_grad_enabled():
            if self._bound_replay is not None and self._pending is not None:
                previous = self._layers
                state = self._bound_replay(self)
                if state is not None:
                    layers = self._ready(defer=True)
                    if layers is previous:
                        return self._finish_single(layers, state, True, True)
                    self.discarded_replays += 1
            return self._single()
        with torch.no_grad():
            return self._single()

    def _can_submit_reserved(self) -> bool:
        # Only an already bound, private destination may be written before
        # checking settings. Do not speculate on an unfamiliar CUDA stream.
        raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
        stream, inference = self._context[:2]
        return (
            raw is not None
            and isinstance(stream, CUDAStream)
            and current_thread() is self._owner
            and dist.group.WORLD is self._group
            and cuda_current_device() == self._device.index
            and stream.cuda_stream == raw(self._device.index)
            and not cuda_stream_is_capturing(self._device)
            and not torch.is_autocast_enabled("cuda")
            and torch.is_inference_mode_enabled() == inference
        )

    def _single(self) -> TorchDistributedStatevectorResult:
        defer = self._overlap_validation and self._layers is not None
        reserve = getattr(self, "_reserve_output", False)
        state = None
        if (
            defer
            and reserve
            and self._pending is not None
            and getattr(self, "_overlap_context", False)
            and self._can_submit_reserved()
        ):
            previous = self._layers
            assert previous is not None
            state, self._pending = self._pending, None
            self._launch(
                previous.factor_graph,
                previous.cut_destination,
                state if self._bindings is not None else None,
            )
            layers = self._ready(defer=True)
            if layers is not previous:
                self.discarded_replays += 1
                state = None
            del previous
        else:
            layers = self._ready(defer=defer)
        if state is None:
            if reserve and self._pending is not None:
                state, self._pending = self._pending, None
                self._launch(
                    layers.factor_graph,
                    layers.cut_destination,
                    state if self._bindings is not None else None,
                )
            else:
                state = (
                    self._allocate(self._shape)
                    if getattr(self, "_fast_context", False)
                    else torch.empty(
                        self._shape, device=self._device, dtype=torch.complex64
                    )
                )
                self._launch(layers.factor_graph, layers.cut_destination, state)
        return self._finish_single(layers, state, defer, reserve)

    def _finish_single(
        self, layers: LayerCache, state: torch.Tensor, defer: bool, reserve: bool
    ) -> TorchDistributedStatevectorResult:
        if reserve:
            # Batch replays have their own pointer slot. Publish the new
            # reservation only after the pointer update was submitted.
            pending = self._allocate(self._shape)
            if self._bindings is None:
                assert layers.cut_destination is not None
                layers.cut_destination.fill_(pending.data_ptr())
            else:
                # The allocator alone decides when an old address may be reused.
                # A cached graph has no authority to write until allocated again.
                self._pending_launch = self._bindings.bind(pending.data_ptr())
            self._pending = pending
        # The capture reads only private, detached literal coefficients and
        # writes to a fresh shard. Never expose it until validation succeeds.
        if defer and not self._matches(layers):
            self.discarded_replays += 1
            self._pending = None
            del state, layers
            layers = self._ready()
            state = torch.empty(self._shape, device=self._device, dtype=torch.complex64)
            self._launch(layers.factor_graph, layers.cut_destination, state)
        self.replays += 1
        return (self._fast_result or self._result)(state)

    def _result(self, state: torch.Tensor) -> TorchDistributedStatevectorResult:
        return TorchDistributedStatevectorResult(
            **self._fields,
            shard_state=_wrap_shard(self._fields["plan"], self._rank, state, True),
            kernel_dispatch_evidence=KernelDispatchEvidence(self._decisions.copy()),
        )

    def _capture_batch(
        self, count: int, layers: LayerCache, output: torch.Tensor
    ) -> None:
        from flagquantum.compute.local.pytorch import capture_cuda_graph
        from flagquantum.simulation.statevector.triton.sharding_execution import (
            chain_factors,
            local_product,
            write_product,
        )

        snapshot = layers.cut_snapshot
        assert snapshot is not None
        plan = snapshot.plan
        m = 1 << plan.split
        n = 1 << (snapshot.source.n_wires - plan.split)
        matrices = layers.chain_coefficients
        runs = layers.cut_runs
        assert matrices is not None and runs is not None
        slot = torch.empty((), device=self._device, dtype=torch.int64)
        stride = output.stride(0) * output.element_size()

        def compute() -> torch.Tensor:
            # The graph receives a fresh base address on each replay. Move the
            # private pointer by one complex64 shard between complete sweeps.
            for i in range(count):
                if i:
                    slot.add_(stride)
                if getattr(layers, "local_end", False):
                    factors = local_product(
                        runs,
                        layers.paired_stages,
                        matrices,
                        plan.paths,
                        m,
                        n,
                        self._rank,
                        self._world,
                        self._vector,
                        slot,
                        streaming=self._streaming_store,
                        wide=self._wide_rotations,
                    )
                    continue
                factors = chain_factors(
                    runs,
                    matrices,
                    plan.paths,
                    m,
                    n,
                    getattr(layers, "paired_stages", None),
                )
                write_product(
                    factors,
                    None,
                    self._rank,
                    m,
                    n,
                    self._world,
                    plan.paths,
                    self._vector,
                    slot,
                    plan.tail,
                    self._packed_complex,
                    self._compact_columns,
                    getattr(layers, "window_sectors", None),
                )
            return factors

        # Warm the scalar pointer increment outside capture.
        slot.zero_().add_(stride)
        graph = capture_cuda_graph(self._device, (matrices, slot), compute, warmed=True)
        if graph is None:
            raise RuntimeError("Batch graph capture failed")
        self._batch = (count, graph, slot)
        self.batch_captures += 1

    @torch.no_grad()
    def run_many(self, count: int) -> tuple[TorchDistributedStatevectorResult, ...]:
        """Repeat the same inference in one graph and return disjoint shard views.

        Outputs share one allocation. Keeping a single view keeps the whole
        batch alive. Only the most recently used batch size is cached.
        """
        if type(count) is not int or count < 1:
            raise ValueError("count must be a positive integer")
        if count == 1:
            return (self(),)
        layers = self._ready()
        output = torch.empty(
            (count, *self._shape), device=self._device, dtype=torch.complex64
        )
        if self._batch is None or self._batch[0] != count:
            self._capture_batch(count, layers, output)
        assert self._batch is not None
        _, graph, slot = self._batch
        self._launch(graph, slot, output)
        self.batch_replays += 1
        wrap = self._fast_result or self._result
        return tuple(wrap(state) for state in output.unbind(0))
