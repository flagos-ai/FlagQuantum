"""Pack a fixed training slice directly from differentiable gate batches."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from flagquantum.simulation.tensor_network.models import (
    TensorNetworkExpectationPlan,
    TensorNetworkSlicingPlan,
)

from .slice_replay import _packed_pullback, _replay_enabled, _run_packed
from .sliced_reverse import (
    SlicedTNExplicitReverseResult,
    _last_schedule,
    _SliceSchedule,
)
from .training_cone import TrainingCone, _GridLayout
from .training_cuts import _training_layout


@dataclass(frozen=True)
class _GridPacking:
    """Offsets into [zero states, observables, ket, bra, target traces]."""

    constants: torch.Tensor
    indices: torch.Tensor

    @classmethod
    def build(
        cls,
        grid: _GridLayout,
        plan: TensorNetworkExpectationPlan,
        assignment: tuple[tuple[int, int], ...],
    ) -> _GridPacking:
        nodes = plan.nodes
        count = len(grid.permutation)
        initial = grid.initial
        tail = 2 * count + 1 + len(grid.observables)
        fixed = (*nodes[:initial], *nodes[2 * count : tail])
        constants = torch.cat([n.tensor.flatten() for n in fixed])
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
        cuts = dict(assignment)
        selected: list[int] = []
        for node, start in zip(nodes, offsets, strict=True):
            stop = start + node.tensor.numel()
            if cuts.keys().isdisjoint(node.labels):
                selected.extend(range(start, stop))
            else:
                view = torch.arange(start, stop, device="cpu").reshape(
                    node.tensor.shape
                )
                for axis in reversed(range(len(node.labels))):
                    label = node.labels[axis]
                    if label in cuts:
                        view = view.select(axis, cuts[label])
                selected.extend(view.flatten().tolist())
        return cls(
            constants, torch.tensor(selected, dtype=torch.long, device=constants.device)
        )

    def pack(
        self, grid: _GridLayout, cone: TrainingCone, angles: torch.Tensor
    ) -> torch.Tensor:
        blocks, targets = grid.blocks(cone.program, cone.device, angles)
        ket = torch.cat([t.flatten() for t in blocks])
        flat = torch.cat((self.constants, ket, ket.conj_physical(), targets.flatten()))
        return flat.index_select(0, self.indices).unsqueeze(0)


@dataclass(frozen=True)
class _GridReplay:
    """A single rank-local assignment, scoped to one public training call."""

    cone: TrainingCone
    grid: _GridLayout
    schedule: _SliceSchedule
    packing: _GridPacking

    @classmethod
    def prepare(
        cls,
        cone: TrainingCone,
        grid: _GridLayout,
        plan: TensorNetworkExpectationPlan,
        slicing: TensorNetworkSlicingPlan,
        assignment: tuple[tuple[int, int], ...],
    ) -> _GridReplay | None:
        schedule = _last_schedule.get()
        if (
            schedule is None
            or schedule.batch_size != 1
            or slicing.canonicalize_unit_extent_labels
            or slicing.contraction_path_source != "native_training"
            or schedule.path != slicing.contraction_path
            or schedule.outputs != plan.output_labels
            or tuple(k for k, _ in assignment) != slicing.sliced_labels
            or not schedule.matches_source(
                plan.nodes, _training_layout(plan.nodes), slicing.sliced_labels
            )
        ):
            return None
        packing = _GridPacking.build(grid, plan, assignment)
        if packing.indices.numel() != schedule.layout.elements:
            return None
        return cls(cone, grid, schedule, packing)

    def run(self, angles: torch.Tensor) -> SlicedTNExplicitReverseResult | None:
        sch = self.schedule.compact or self.schedule
        layout = sch.layout
        if not torch.is_grad_enabled() or not _replay_enabled(
            sch.dag,
            self.packing.constants,
            (self.packing.constants,),
            layout.tape_bytes,
        ):
            return None
        packed = self.packing.pack(self.grid, self.cone, angles)
        replay = _run_packed(
            sch.dag, sch.reverse, layout.keys, layout.shapes, packed.detach()
        )
        if replay is None:
            return None
        snapshot, results, real, _ = replay
        value, gradients, bad, bad_grad, _ = _packed_pullback(
            snapshot, results, packed, (angles,)
        )
        return SlicedTNExplicitReverseResult(
            value=value.reshape(self.schedule.dag.values[-1].shape),
            parameter_gradients=gradients,
            slice_count=1,
            forward_operation_count=len(self.schedule.dag.operations),
            reverse_operation_count=len(self.schedule.reverse.records),
            nonfinite_cotangent_count=bad,
            nonfinite_parameter_gradient_count=bad_grad,
            saved_tape_bytes=0,
            rematerialized_operation_count=0,
            peak_slice_tensor_bytes=self.schedule.layout.input_bytes,
            packed_gate_pullbacks=1,
            cuda_graph_replays=1,
            real_batches=int(real),
        )
