"""Matched single-node PyTorch autograd controls for the default TN training job."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextvars import copy_context
from importlib.metadata import PackageNotFoundError, version
from statistics import median
from time import perf_counter
from typing import Any

import torch
import torch.distributed as dist

from benchmarks.runners.tn.default_distributed_training import (
    _measure_pair,
    _reference,
    _training_case,
)
from flagquantum.runtime.executors.tensor_network.distributed_optimizer import (
    execute_rank_owned_tn_sgd_step,
    plan_tn_parameter_owners,
)
from flagquantum.runtime.executors.tensor_network.distributed_sliced_reverse import (
    _reduce_scalars,
)
from flagquantum.runtime.executors.tensor_network.graph_replay import _capture
from flagquantum.runtime.executors.tensor_network.slice_replay import (
    _pack_expectation_slices,
)
from flagquantum.runtime.executors.tensor_network.sliced_tasks import (
    plan_distributed_tn_slice_tasks,
)
from flagquantum.runtime.executors.tensor_network.training import _default_sliced_labels
from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
from flagquantum.runtime.executors.tensor_network.training_cuts import (
    automatic_training_cuts,
)
from flagquantum.runtime.executors.tensor_network.training_fusion import (
    factor_cx_layers,
)
from flagquantum.simulation.tensor_network.contraction import (
    _dynamic_path_from_pair_steps,
    _slice_nodes,
)
from flagquantum.simulation.tensor_network.local import ensure_local_tensor_network_plan
from flagquantum.simulation.tensor_network.models import (
    PairContractionStep,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)
from flagquantum.simulation.tensor_network.stages import (
    batched_pair_equation,
    pair_equation,
)


def _contractor(
    sample: Sequence[TensorNetworkNode],
    steps: Sequence[PairContractionStep],
    outputs: tuple[int, ...],
    width: int,
    cotengra: bool,
) -> Callable[[list[torch.Tensor]], torch.Tensor]:
    """Use the native pair order with an extra leading axis for local slices."""
    path = _dynamic_path_from_pair_steps(sample, steps)
    if cotengra:
        import cotengra as ctg

        batch = 1 + max(k for node in sample for k in node.labels)
        expression = ctg.array_contract_expression(
            [(batch, *node.labels) for node in sample],
            (batch, *outputs),
            shapes=[(width, *node.tensor.shape) for node in sample],
            optimize=path,
            cache=True,
        )
        return lambda arrays: expression(*arrays, backend="torch")

    equations = [
        batched_pair_equation(
            pair_equation(s.left_labels, s.right_labels, s.output_labels)
        )
        for s in steps
    ]

    def contract(arrays: list[torch.Tensor]) -> torch.Tensor:
        for (i, j), equation in zip(path, equations, strict=True):
            result = torch.einsum(equation, arrays[i], arrays[j])
            arrays.pop(max(i, j))
            arrays.pop(min(i, j))
            arrays.append(result)
        return arrays[0]

    return contract


def _prepare(
    payload: torch.Tensor,
    sample: Sequence[TensorNetworkNode],
    steps: Sequence[PairContractionStep],
    outputs: tuple[int, ...],
    cotengra: bool,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Capture the full local forward and PyTorch VJP together, without collectives."""
    width = len(payload)
    contract = _contractor(sample, steps, outputs, width, cotengra)
    sizes = [n.tensor.numel() for n in sample]
    shapes = [(width, *n.tensor.shape) for n in sample]

    def run(rows: torch.Tensor) -> torch.Tensor:
        x = rows.detach().requires_grad_()
        parts = x.split_with_sizes(sizes, dim=1)
        values = contract(
            [part.view(shape) for part, shape in zip(parts, shapes, strict=True)]
        )
        loss = values.sum()
        (seed,) = torch.autograd.grad(loss.real, x)
        return torch.cat((loss.detach().reshape(1), seed.reshape(-1)))

    if not payload.is_cuda:
        return run
    buffer = payload.clone()
    graph = _capture(buffer, lambda: run(buffer))
    return lambda rows: graph.replay(upload=(buffer, rows))


def _trajectory(
    device: torch.device,
    group: Any,
    native: dict[str, Any],
    cotengra: bool,
    *,
    prepare: Callable[..., Callable[[torch.Tensor], torch.Tensor]] = _prepare,
    method: str | None = None,
) -> dict[str, Any]:
    n, layers, rx = native["qubits"], native["layers"], native["rx_readout"]
    z_wires = tuple(native.get("z_wires", (0,)))
    circuit, params = _training_case(n, layers, device, rx)
    reference = torch.stack(params).detach().cpu()
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    errors = dict(loss=0.0, gradient=0.0, parameter=0.0)
    times = []
    peaks = []
    initial = []
    run = None
    replays = 0
    for _ in range(7):
        loss, grad = _reference(reference, n, layers, rx)
        before = torch.stack(params).detach().cpu()
        dist.barrier(group=group)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            initial.append(torch.cuda.memory_allocated(device))
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        default = native["requested_slice_count"] == 2
        cone = training_cone(circuit, ((), (), z_wires), world) if default else None
        if cone is not None:
            plan, ket_count = cone.bind_expectation()
        else:
            ket = ensure_local_tensor_network_plan(circuit, training=True)
            if default:
                ket = factor_cx_layers(ket)
            plan = build_tensor_network_expectation(ket, z=z_wires)
            ket_count = len(ket.nodes)
        cuts = _default_sliced_labels(
            plan, slice_count=native["requested_slice_count"], world_size=world
        )
        slicing = automatic_training_cuts(plan, cuts, materialize=cone is not None)
        tasks = plan_distributed_tn_slice_tasks(
            slicing, world_size=world, local_world_size=world
        )
        owned = [t for t in tasks.tasks if t.owner_rank == rank]
        if (
            tasks.identity != native["task_plan_identity"]
            or slicing.sliced_labels != tuple(native["slice_labels"])
            or not slicing.contraction_path
            or len(owned) * world != slicing.n_slices
        ):
            raise RuntimeError(
                "matched training needs the same evenly distributed projected plan"
            )
        packed = _pack_expectation_slices(
            plan.nodes, [t.assignments for t in owned], ket_count
        )
        payload = packed.detach()
        if not rx:
            if not bool(torch.isfinite(payload.real).all() & (payload.imag == 0).all()):
                raise RuntimeError("expected a finite, real training circuit")
            payload = payload.real.contiguous()
        if run is None:
            sample = _slice_nodes(plan.nodes, dict(owned[0].assignments))
            run = prepare(
                payload, sample, slicing.contraction_path, plan.output_labels, cotengra
            )
            del sample
        output = run(payload).to(packed.dtype)
        replays += int(payload.is_cuda)
        # Match the native stream ordering. Queue the gate VJP before
        # reading the finite flag but still fail before any SGD update.
        finite = torch.isfinite(output).all()
        local = torch.autograd.grad(
            torch.vdot(output[1:], packed.flatten()).real,
            params,
            allow_unused=cone is not None,
        )
        if cone is not None:
            local = tuple(
                torch.zeros_like(p) if g is None else g
                for p, g in zip(params, local, strict=True)
            )
        if not bool(finite):
            raise RuntimeError("nonfinite autograd control")
        owners = plan_tn_parameter_owners(len(params), world)
        reduced = _reduce_scalars(
            output[0], local, owners, rank, group, owner_only=True
        )
        if reduced is None:
            raise RuntimeError("expected a packed scalar reduction")
        total, gradients = reduced
        step = execute_rank_owned_tn_sgd_step(
            params,
            gradients,
            learning_rate=0.05,
            gradient_reduction="owner_reduce",
            process_group=group,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peaks.append(torch.cuda.max_memory_allocated(device))
        duration = torch.tensor(
            (perf_counter() - start) * 1000, dtype=torch.float64, device=device
        )
        dist.all_reduce(duration, op=dist.ReduceOp.MAX, group=group)
        times.append(duration.item())
        after = torch.stack(params).detach().cpu()
        reference = reference - 0.05 * grad
        for key, actual, target in (
            ("loss", total.real.cpu(), loss.reshape(())),
            ("gradient", (before - after) / 0.05, grad),
            ("parameter", after, reference),
        ):
            torch.testing.assert_close(actual, target, atol=1e-10, rtol=1e-8)
            errors[key] = max(errors[key], (actual - target).abs().max().item())
    reverse_bytes = total.element_size() + sum(g.element_size() for g in local)
    if (
        reverse_bytes != native["reverse_payload_bytes_per_rank_last_step"]
        or native["optimizer_payload_bytes_per_rank"]
        != step.collective_payload_bytes_per_rank
        or tuple(native["parameter_owner_ranks"]) != owners
    ):
        raise RuntimeError("mismatched ownership or reverse payload")
    return dict(
        method=method or ("cotengra_torch" if cotengra else "torch_einsum"),
        device=str(device),
        torch_version=str(torch.__version__),
        qubits=n,
        z_wires=z_wires,
        layers=layers,
        rx_readout=rx,
        dtype="complex128",
        contraction_dtype=str(payload.dtype),
        rank=rank,
        world_size=world,
        local_world_size=step.local_world_size,
        node_count=1,
        task_plan_identity=tasks.identity,
        tasks_by_rank=tasks.summary()["tasks_by_rank"],
        slice_indices=[t.task_index for t in owned],
        slice_labels=slicing.sliced_labels,
        parameter_owner_ranks=owners,
        reverse_payload_bytes_per_rank_last_step=reverse_bytes,
        optimizer_payload_bytes_per_rank=step.collective_payload_bytes_per_rank,
        collectives_per_step=1 + step.collective_count,
        distribution_semantics=(
            step.gradient_distribution_semantics if world > 1 else "single_rank"
        ),
        scalability_claim_allowed=False,
        scalability_blockers=["single_node_control"],
        local_cuda_peak_bytes=peaks,
        local_cuda_allocated_before_bytes=initial,
        local_packed_bytes=packed.numel() * packed.element_size(),
        cuda_graph_replays=replays,
        slowest_rank_ms=times,
        median_step_ms=median(times[2:]),
        max_abs_error=errors,
        warmup_updates=2,
        timed_updates=5,
    )


def measure_distributed_autograd(
    device: torch.device, native: dict[str, Any]
) -> dict[str, Any]:
    """Replay the same training trajectory with an independent contraction VJP."""

    if native["node_count"] != 1 or native["world_size"] not in (2, 4, 8):
        raise ValueError("expected two, four or eight local ranks")

    def measure(cotengra: bool) -> dict[str, Any]:
        def trajectory(group: Any) -> dict[str, Any]:
            baseline = native if group is None else native["single_rank"]
            return _trajectory(device, group, baseline, cotengra)

        return copy_context().run(_measure_pair, trajectory)

    result: dict[str, Any] = {"torch_einsum": measure(False)}
    installed: str | None
    autoray: str | None
    try:
        installed = version("cotengra")
        autoray = version("autoray")
    except PackageNotFoundError:
        installed = autoray = None
    result["cotengra_version"] = installed
    result["autoray_version"] = autoray
    # All workers must take the same branch before any further collectives.
    available = torch.tensor(
        int(installed == "0.8.3" and autoray == "0.11.0"), device=device
    )
    dist.all_reduce(available, op=dist.ReduceOp.MIN)
    if bool(available):
        result["cotengra_torch"] = measure(True)
    return result
