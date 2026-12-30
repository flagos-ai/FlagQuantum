"""Pack fixed training slices directly from differentiable gate batches."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from flagquantum.compute.local.pytorch import (
    CUDAGraphReplay,
    capture_cuda_graph,
    cuda_current_stream_handle,
    cuda_free_bytes,
    cuda_graph_device,
    cuda_warmup_stream,
)
from flagquantum.simulation.tensor_network.models import (
    TensorNetworkExpectationPlan,
    TensorNetworkSlicingPlan,
)

from .slice_replay import (
    _PACKED_TAPE_LIMIT,
    _SMALL_TAPE_LIMIT,
    _packed_pullback,
    _replay_enabled,
    _run_packed,
    _shared_slice_inputs,
    _warmup,
)
from .sliced_reverse import (
    SlicedTNExplicitReverseResult,
    _last_schedule,
    _SliceSchedule,
)
from .training_cone import TrainingCone, _GridLayout
from .training_cuts import _training_layout

if TYPE_CHECKING:
    from .branch_replay import _BranchReplay
    from .staged_replay import _StageReplay


@dataclass(frozen=True)
class _GridPacking:
    """Offsets into [zero states, observables, ket, bra, target traces]."""

    constants: torch.Tensor
    indices: tuple[torch.Tensor, ...]
    selectors: torch.Tensor | None = None
    rotations: tuple[torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def build(
        cls,
        grid: _GridLayout,
        plan: TensorNetworkExpectationPlan,
        assignments: tuple[tuple[tuple[int, int], ...], ...],
        indices: tuple[torch.Tensor, ...] | None = None,
    ) -> _GridPacking:
        nodes = plan.nodes
        count = len(grid.permutation)
        initial = grid.initial
        tail = 2 * count + 1 + len(grid.observables)
        fixed = (*nodes[:initial], *nodes[2 * count : tail])
        constants = torch.cat([n.tensor.flatten() for n in fixed])
        rotations = None
        if len(grid.rotations) > 1:
            # Keep -i times each Pauli matrix in producer order. This
            # avoids gathering and scattering angle families on every step.
            generators = {
                "rx": ((0, -1j), (-1j, 0)),
                "ry": ((0, -1), (1, 0)),
                "rz": ((-1j, 0), (0, 1j)),
            }
            ordered = [generators[grid.key[1][i][0]] for i in grid.order]
            rotations = (
                torch.eye(2, dtype=torch.complex128, device=constants.device),
                torch.tensor(ordered, dtype=torch.complex128, device=constants.device),
            )
        if indices is not None:
            return cls(constants, indices, rotations=rotations)
        # Invert the slot permutation to follow the producer batches, then
        # read the resulting offsets in the contraction's original leaf order.
        order = [0] * count
        for slot, source in enumerate(grid.permutation):
            order[source] = slot
        offsets = [0] * len(nodes)
        size = 0
        live = order[initial:]
        for i in (
            *range(initial),
            *range(2 * count, tail),
            *live,
            *(count + j for j in live),
            *range(tail, len(nodes)),
        ):
            offsets[i] = size
            size += nodes[i].tensor.numel()
        # The bra of each computational zero state uses the same real data.
        offsets[count : count + initial] = offsets[:initial]
        rows: list[list[int]] = [[] for _ in assignments]
        cuts = {label for label, _ in assignments[0]}
        for node, start in zip(nodes, offsets, strict=True):
            stop = start + node.tensor.numel()
            if cuts.isdisjoint(node.labels):
                for row in rows:
                    row.extend(range(start, stop))
                continue
            base = torch.arange(start, stop, device="cpu").reshape(node.tensor.shape)
            for row, assignment in zip(rows, assignments, strict=True):
                view = base
                selection = dict(assignment)
                for axis in reversed(range(len(node.labels))):
                    label = node.labels[axis]
                    if label in selection:
                        view = view.select(axis, selection[label])
                row.extend(view.flatten().tolist())
        table = torch.tensor(rows, dtype=torch.long, device=constants.device)
        return cls(constants, table.unbind(), rotations=rotations)

    def pack(
        self,
        grid: _GridLayout,
        cone: TrainingCone,
        angles: torch.Tensor,
        *,
        capture: bool = False,
    ) -> torch.Tensor:
        blocks, targets = grid.blocks(
            cone.program,
            cone.device,
            angles,
            packing=True,
            rotations=self.rotations,
            capture=capture,
        )
        ket = torch.cat([t.flatten() for t in blocks])
        bra = ket.conj_physical() if ket.is_complex() else ket
        flat = torch.cat((self.constants, ket, bra, targets.flatten()))
        # Gather each assignment separately so repeated source indices
        # across rows do not contend in one scatter-add during backward.
        if len(self.indices) == 1:
            row = flat.index_select(0, self.indices[0]).unsqueeze(0)
            return (
                row
                if self.selectors is None
                else torch.cat((row, self.selectors), dim=-1)
            )
        return torch.stack([flat.index_select(0, row) for row in self.indices])


@dataclass(frozen=True)
class _GateGraphs:
    """Independent snapshots for gate preparation and its angle pullback."""

    inputs: torch.Tensor
    forward: CUDAGraphReplay
    payload: torch.Tensor
    reverse: CUDAGraphReplay

    @classmethod
    def capture(
        cls,
        packing: _GridPacking,
        grid: _GridLayout,
        cone: TrainingCone,
        angles: torch.Tensor,
    ) -> _GateGraphs | None:
        inputs = angles.detach().clone()

        def prepare() -> torch.Tensor:
            return packing.pack(grid, cone, inputs, capture=True)

        payload = packing.constants.new_zeros(len(inputs) + packing.indices[0].numel())

        def pullback() -> torch.Tensor:
            # Recompute from this step's angles so the reverse graph neither
            # aliases forward scratch nor depends on a live autograd tape.
            current = payload[: len(inputs)].real.contiguous().requires_grad_()
            packed = packing.pack(grid, cone, current, capture=True)
            seed = payload[len(inputs) :]
            (gradient,) = torch.autograd.grad(
                (seed.conj() * packed.flatten()).real.sum(), (current,)
            )
            return gradient

        # Both captures use the same gate shapes. Reuse one warmup
        # stream across grids to bound per-stream library workspaces.
        device = angles.device
        warm = _warmup.for_device(device)
        with cuda_warmup_stream(warm):
            prepare()
            pullback()
            warm.synchronize()
        forward = capture_cuda_graph(device, (inputs,), prepare, warmed=True)
        if forward is None:
            return None
        reverse = capture_cuda_graph(device, (payload,), pullback, warmed=True)
        return None if reverse is None else cls(inputs, forward, payload, reverse)

    def pack(self, angles: torch.Tensor) -> torch.Tensor:
        return self.forward.replay(upload=(self.inputs, angles.detach()))

    def vjp(self, angles: torch.Tensor, seeds: torch.Tensor) -> torch.Tensor:
        values = torch.cat((angles.detach(), seeds.flatten()))
        return self.reverse.replay(upload=(self.payload, values))


@dataclass(frozen=True)
class _GridCache:
    """Structural replay data and fixed constants, never angles or live gates."""

    grid: _GridLayout
    schedule: _SliceSchedule
    assignments: tuple[tuple[tuple[int, int], ...], ...]
    stream: int | None
    packing: _GridPacking
    slicing: TensorNetworkSlicingPlan
    shared: frozenset[str]
    placement: tuple[int, int] | None

    gates: _GateGraphs | None = None
    attempted: bool = False

    def bind(self, cone: TrainingCone) -> _GridReplay:
        return _GridReplay(cone, self.grid, self.schedule, self.packing, self.shared)


_last_grid_cache: ContextVar[_GridCache | None] = ContextVar(
    "tn_grid_indices", default=None
)


@dataclass(frozen=True)
class _GridReplay:
    """Rank-local assignments, scoped to one public training call."""

    cone: TrainingCone
    grid: _GridLayout
    schedule: _SliceSchedule
    packing: _GridPacking
    shared: frozenset[str]
    stages: _StageReplay | None = None
    branches: _BranchReplay | None = None

    @staticmethod
    def cached(
        grid: _GridLayout, rank: int, world: int, device: torch.device
    ) -> _GridCache | None:
        cached = _last_grid_cache.get()
        if (
            cached is not None
            and cached.grid is grid
            and cached.schedule is _last_schedule.get()
            and cached.placement == (rank, world)
            and cached.packing.constants.device == device
            and cached.stream
            == (cuda_current_stream_handle(device) if device.type == "cuda" else None)
        ):
            return cached
        return None

    @classmethod
    def prepare(
        cls,
        cone: TrainingCone,
        grid: _GridLayout,
        plan: TensorNetworkExpectationPlan,
        slicing: TensorNetworkSlicingPlan,
        assignments: tuple[tuple[tuple[int, int], ...], ...],
        *,
        placement: tuple[int, int] | None = None,
    ) -> _GridReplay | None:
        schedule = _last_schedule.get()
        if (
            schedule is None
            or schedule.batch_size != 1
            or schedule.objective != "quality_multistart"
            or len(assignments) * schedule.layout.elements > 262144
            or slicing.canonicalize_unit_extent_labels
            or slicing.contraction_path_source != "native_training"
            or schedule.path != slicing.contraction_path
            or schedule.outputs != plan.output_labels
            or not assignments
            or any(
                tuple(k for k, _ in row) != slicing.sliced_labels for row in assignments
            )
            or not schedule.matches_source(
                plan.nodes, _training_layout(plan.nodes), slicing.sliced_labels
            )
        ):
            return None
        # matches_source checked all labels, extents, names and dtypes.
        # Reuse offsets only for the same producer order and local cuts.
        # Keep CUDA buffers on their originating device and stream.
        device = plan.nodes[0].tensor.device
        stream = cuda_current_stream_handle(device) if device.type == "cuda" else None
        cached = _last_grid_cache.get()
        indices = None
        if (
            cached is not None
            and cached.grid is grid
            and cached.schedule is schedule
            and cached.assignments == assignments
            and cached.packing.indices[0].device == device
            and cached.stream == stream
        ):
            indices = cached.packing.indices
        packing = _GridPacking.build(grid, plan, assignments, indices)
        if packing.indices[0].numel() != schedule.layout.elements:
            return None
        shared = _shared_slice_inputs(
            plan.nodes, (schedule.compact or schedule).layout, assignments
        )
        if not packing.constants.requires_grad:
            _last_grid_cache.set(
                _GridCache(
                    grid,
                    schedule,
                    assignments,
                    stream,
                    packing,
                    slicing,
                    shared,
                    placement,
                )
            )
        return cls(cone, grid, schedule, packing, shared)

    def _gate_graphs(self, angles: torch.Tensor, tape_bytes: int) -> _GateGraphs | None:
        cached = _last_grid_cache.get()
        if (
            cached is None
            or cached.packing is not self.packing
            or self.stages is not None
            or self.packing.rotations is None
            or len(self.packing.indices) != 1
            or tape_bytes > _PACKED_TAPE_LIMIT
            or not angles.is_cuda
            or angles.dtype != torch.float64
            or cached.stream != cuda_current_stream_handle(angles.device)
        ):
            return None
        if cached.attempted:
            return cached.gates
        # Leave the full contraction capture budget available after
        # allocating the two small gate graphs.
        reserve = 64 * tape_bytes if tape_bytes > _SMALL_TAPE_LIMIT else 0
        if cuda_free_bytes(angles.device) < reserve + 256 * 1024**2:
            return None
        with cuda_graph_device(angles.device, "cannot nest TN gate replay"):
            gates = _GateGraphs.capture(self.packing, self.grid, self.cone, angles)
        _last_grid_cache.set(replace(cached, gates=gates, attempted=True))
        return gates

    def run(self, angles: torch.Tensor) -> SlicedTNExplicitReverseResult | None:
        sch = self.schedule.compact or self.schedule
        layout = sch.layout
        segments = self.stages or self.branches
        if segments is None and (
            not torch.is_grad_enabled()
            or not _replay_enabled(
                sch.dag,
                self.packing.constants,
                (self.packing.constants,),
                layout.tape_bytes,
            )
        ):
            return None
        gates = self._gate_graphs(angles, layout.tape_bytes)
        packed = (
            self.packing.pack(self.grid, self.cone, angles)
            if gates is None
            else gates.pack(angles)
        )
        if segments is not None:
            with torch.no_grad():
                snapshot = segments.snapshot
                real = not segments.graphs.buffer.is_complex()
                payload = packed.detach()
                results = segments.run(payload.real.contiguous() if real else payload)
            width = self.stages.cuts.local_rows if self.stages else 1
        else:
            replay = _run_packed(
                sch.dag,
                sch.reverse,
                layout.keys,
                layout.shapes,
                packed.detach(),
                self.shared,
            )
            if replay is None:
                return None
            snapshot, results, real, width = replay
        count = len(packed)
        value, gradients, bad, bad_grad, _ = _packed_pullback(
            snapshot,
            results,
            packed,
            (angles,),
            gate_vjp=None if gates is None else gates.vjp,
        )
        local = self.branches.operations if self.branches else None
        return SlicedTNExplicitReverseResult(
            value=value.reshape(self.schedule.dag.values[-1].shape),
            parameter_gradients=gradients,
            slice_count=count,
            forward_operation_count=local or count * len(self.schedule.dag.operations),
            reverse_operation_count=local or count * len(self.schedule.reverse.records),
            nonfinite_cotangent_count=bad,
            nonfinite_parameter_gradient_count=bad_grad,
            saved_tape_bytes=0,
            rematerialized_operation_count=0,
            peak_slice_tensor_bytes=width * self.schedule.layout.input_bytes,
            packed_gate_pullbacks=1,
            cuda_graph_replays=(
                count // width if segments is None else len(segments.graphs.graphs)
            ),
            real_batches=count // width if real else 0,
        )
