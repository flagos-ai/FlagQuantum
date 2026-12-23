"""Bounded inference replay for explicit single-device Triton tensor networks."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from math import prod
from threading import local
from typing import TYPE_CHECKING

import torch

from flagquantum.compute.local.pytorch import (
    CUDAGraphReplay,
    capture_cuda_graph,
    cuda_current_stream_handle,
    cuda_device_context,
    cuda_free_bytes,
    cuda_stream_is_capturing,
    current_cuda_device,
)
from flagquantum.compute.local.registry import get_platform_runtime
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.errors import CapabilityError
from flagquantum.simulation.tensor_network.local import build_local_tensor_network
from flagquantum.simulation.tensor_network.models import TensorNetworkContractionPlan
from flagquantum.simulation.tensor_network.triton.execution import (
    Schedule,
    prepare,
    refresh_inputs,
)
from flagquantum.simulation.tensor_network.triton.rotations import RotationBatch

if TYPE_CHECKING:
    from flagquantum.runtime._runtime_inputs import RotationInputs


@dataclass
class _Entry:
    schedule: Schedule
    buffer: torch.Tensor | None = None
    graph: CUDAGraphReplay | None = None
    staging: torch.Tensor | None = None
    slots: tuple[tuple[int, torch.Tensor], ...] = ()
    rotations: RotationBatch | None = None
    warmed: bool = False
    declined: bool = False


class _Cache(local):
    def __init__(self) -> None:
        self.entries: OrderedDict[tuple[object, ...], _Entry] = OrderedDict()


_cache = _Cache()


def _graph_memory_limit(device: torch.device, output_bytes: int) -> int:
    """Bound retained private-pool bytes for one captured graph."""
    total_bytes = get_platform_runtime(device.type).memory_snapshot(device).total_bytes
    if total_bytes is None:
        raise RuntimeError(f"Platform did not report total memory for {device}")
    floor = min(2 * 1024**3, total_bytes // 3)
    # Forced captures retained at most 4.25 times the output state. Five times
    # leaves headroom for allocator block rounding while the absolute cap and
    # the live free-memory guard below still bound unrelated memory pressure.
    return min(max(floor, 5 * output_bytes), 20 * 1024**3)


def _graph_memory_estimate(schedule: Schedule, element_size: int) -> int:
    """Estimate a graph pool from the peak live set, including pair copies."""
    sizes = [prod(shape) for shape in schedule.shapes]
    live_bytes = sum(sizes)
    peak_bytes = live_bytes
    for (left_index, right_index), layout in zip(
        schedule.path, schedule.layouts, strict=True
    ):
        left = sizes[left_index]
        right = sizes[right_index]
        output = prod(layout[2])
        # A pair may hold both permuted operands and its output together with
        # all unrelated live intermediates.
        peak_bytes = max(peak_bytes, live_bytes + left + right + output)
        live_bytes += output - left - right
        sizes.pop(max(left_index, right_index))
        sizes.pop(min(left_index, right_index))
        sizes.append(output)
    # Across the forced A800 captures, allocator rounding and fragmentation
    # held the private pool within 1.42 times this peak. Round up with 1.5x.
    return 3 * peak_bytes * element_size // 2


def _lookup(
    plan: TensorNetworkContractionPlan,
    key: tuple[object, ...],
    memory_limit: int | None = None,
) -> tuple[_Entry, bool]:
    entries = _cache.entries
    if key in entries:
        entries.move_to_end(key)
        return entries[key], True
    if len(entries) >= 2:
        entries.popitem(last=False)
    entry = _Entry(prepare(plan, memory_limit=memory_limit))
    entries[key] = entry
    return entry, False


def _inference(
    entry: _Entry,
    operands: tuple[torch.Tensor, ...],
    dynamic: tuple[int, ...] | None,
    width: int,
) -> tuple[torch.Tensor, str]:
    schedule = entry.schedule
    device = operands[0].device
    if entry.declined:
        return schedule.contract(operands), "declined"
    if not schedule.path:
        return schedule.contract(operands), "no_pairs"
    # Packing normalizes input strides and conjugation. Capture only after an
    # eager call with identical alignment, shapes and contiguous storage.
    packed = torch.cat([t.reshape(-1) for t in operands])
    if entry.graph is not None:
        assert entry.buffer is not None
        return (
            entry.graph.replay(upload=(entry.buffer, packed), contiguous=True),
            "replay",
        )
    sizes = [t.numel() for t in operands]
    views = tuple(
        t.view(shape)
        for t, shape in zip(torch.split(packed, sizes), schedule.shapes, strict=True)
    )
    if not entry.warmed:
        state = schedule.contract(views)
        entry.warmed = True
        return state, "warmup"
    # Avoid retaining large private pools. This is an admission estimate, not
    # a memory guarantee. Memory-limited requests never enter this path.
    estimate = _graph_memory_estimate(schedule, packed.element_size())
    # Allow output-dominated graphs, reserving room for independent clones.
    # Forced captures showed moderate pools cut eager latency by 8-20x and
    # remain bounded by both the output-relative limit and live free memory.
    output_bytes = packed.element_size() * prod(schedule.layouts[-1][2])
    limit = _graph_memory_limit(device, output_bytes)
    if estimate > min(limit, cuda_free_bytes(device) // 3):
        entry.declined = True
        return schedule.contract(operands), "memory"
    graph = capture_cuda_graph(
        device, (packed,), lambda: schedule.contract(views), warmed=True
    )
    if graph is None:
        entry.declined = True
        return schedule.contract(operands), "declined"
    if dynamic is not None:
        # The local builder emits one zero-state node per qubit before the gates.
        # Keep the upload source separate from the captured addresses.
        entry.staging = packed.clone()
        slices = torch.split(entry.staging, sizes)
        entry.slots = tuple((index, slices[width + index]) for index in dynamic)
    entry.buffer = packed
    entry.graph = graph
    return graph.replay(contiguous=True), "capture"


def _result(
    entry: _Entry, state: torch.Tensor, phase: str, hit: bool, fast: bool = False
) -> tuple[torch.Tensor, dict[str, object]]:
    schedule = entry.schedule
    return state.reshape(1, -1), {
        "tn_compute_precision": (
            "float64" if state.dtype == torch.complex128 else "float32"
        ),
        "tn_path_strategy": schedule.strategy,
        "tn_triton_pairs": schedule.pair_calls,
        "tn_shared_pairs": len(schedule.work.shared) if schedule.work else 0,
        "tn_batched_pairs": len(schedule.work.packed) if schedule.work else 0,
        "tn_slice_batch": (
            schedule.work.lanes if schedule.work and schedule.work.packed else 1
        ),
        "tn_slices": schedule.slices,
        "tn_sliced_labels": schedule.cuts,
        "tn_unsliced_peak_elements": schedule.unsliced_peak,
        "tn_native_pairs": 0,
        "tn_peak_intermediate_elements": schedule.peak_elements,
        "tn_schedule_hit": hit,
        "tn_graph_phase": phase,
        "tn_constants_reused": fast,
        "tn_batched_rotations": (
            entry.rotations.positions.numel() // 4
            if fast and entry.rotations is not None
            else 0
        ),
    }


def execute_circuit(
    program: CircuitIR,
    device: str,
    memory_limit: int | None,
    *,
    gradients: bool,
    binding: tuple[str, tuple[int, ...]] | None,
    rotation_inputs: RotationInputs | None = None,
    dtype: torch.dtype = torch.complex64,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Reuse shape-only schedules while keeping autograd outside captured execution."""
    with cuda_device_context(torch.device(device)):
        target = current_cuda_device()
        prefix = (
            target,
            dtype,
            cuda_current_stream_handle(target),
            torch.is_inference_mode_enabled(),
        )
        phase = None
        if gradients:
            phase = "autograd"
        elif memory_limit is not None:
            phase = "budget"
        elif cuda_stream_is_capturing(target):
            phase = "external_capture"
        key: tuple[object, ...] = (*prefix, binding)
        if (
            binding is not None
            and memory_limit is None
            and phase in (None, "autograd")
            and not cuda_stream_is_capturing(target)
        ):
            cached = _cache.entries.get(key)
            if (
                cached is not None
                and cached.rotations is not None
                and cached.staging is not None
            ):
                _cache.entries.move_to_end(key)
                packed = cached.rotations.update(
                    program,
                    cached.staging,
                    angles_by_index=(
                        rotation_inputs.by_instruction()
                        if rotation_inputs is not None
                        else None
                    ),
                )
                if gradients or packed.requires_grad:
                    tensors = tuple(
                        t.view(shape)
                        for t, shape in zip(
                            torch.split(packed, list(cached.rotations.sizes)),
                            cached.schedule.shapes,
                            strict=True,
                        )
                    )
                    return _result(
                        cached,
                        cached.schedule.contract(tensors),
                        "autograd",
                        True,
                        True,
                    )
                assert cached.graph is not None and cached.buffer is not None
                state = cached.graph.replay(
                    upload=(cached.buffer, packed), contiguous=True
                )
                return _result(cached, state, "replay", True, True)
            if (
                phase is None
                and rotation_inputs is None
                and cached is not None
                and cached.graph is not None
                and cached.staging is not None
                and cached.buffer is not None
            ):
                if refresh_inputs(program, cached.slots):
                    _cache.entries.move_to_end(key)
                    state = cached.graph.replay(
                        upload=(cached.buffer, cached.staging), contiguous=True
                    )
                    return _result(cached, state, "replay", True, True)
                phase = "autograd"

        if rotation_inputs is not None:
            program = rotation_inputs.materialize(program)
        plan = build_local_tensor_network(program, device=target, dtype=dtype)
        operands = tuple(n.tensor for n in plan.nodes)
        if not operands:
            raise CapabilityError("Triton TN requires at least one operand")
        if binding is None:
            # Unsealed values must all be uploaded even on a topology hit.
            key = (
                *prefix,
                plan.output_labels,
                tuple(
                    (n.labels, tuple(n.tensor.shape), n.tensor.dtype)
                    for n in plan.nodes
                ),
            )
        if memory_limit is not None:
            key = (*key, "budget", memory_limit)
        entry, hit = _lookup(plan, key, memory_limit)
        schedule = entry.schedule
        if schedule.cuts:
            phase = "sliced"
        if any(t.requires_grad for t in operands):
            phase = "autograd"
        if phase is None:
            state, phase = _inference(
                entry, operands, binding[1] if binding else None, program.n_wires
            )
        else:
            state = schedule.contract(operands)
        if (
            binding is not None
            and memory_limit is None
            and (phase == "capture" or (gradients and not hit))
            and not cuda_stream_is_capturing(target)
        ):
            entry.rotations = RotationBatch.compile(
                program, binding[1], schedule.shapes, target
            )
            if entry.rotations is not None and gradients:
                entry.staging = torch.cat([x.detach().flatten() for x in operands])
    return _result(entry, state, phase, hit)
