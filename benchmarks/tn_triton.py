"""Compare warm angle updates with separately owned full-state outputs on one GPU."""

from __future__ import annotations

import argparse
import json
import math
import random
from statistics import median
from time import perf_counter

import torch

import flagquantum as fq
from flagquantum.runtime._runtime_inputs import (
    bind_runtime_inputs,
    checked_rotation_inputs,
    plan_runtime_inputs,
)
from flagquantum.runtime.executors.tensor_network.triton_replay import _cache
from flagquantum.simulation.gate_matrix import gate_matrix
from flagquantum.simulation.tensor_network.local import build_local_tensor_network
from flagquantum.simulation.tensor_network.triton.execution import prepare
from flagquantum.simulation.tensor_network.triton.rotations import RotationBatch


def full_circuit(
    width: int, depth: int, random_pairs: bool = False, *, seed: int = 90210
) -> fq.Circuit:
    c = fq.Circuit(width)
    rng = random.Random(seed)
    for j in range(depth):
        for q in range(width):
            i = 2 * (j * width + q)
            c.ry(q, fq.Parameter(f"p{i}")).rz(q, fq.Parameter(f"p{i + 1}"))
        wires = list(range(width))
        if random_pairs:
            rng.shuffle(wires)
        for q in range(0 if random_pairs else j % 2, width - 1, 2):
            c.cx(wires[q], wires[q + 1])
    return c


def full_angles(count: int, step: int) -> dict[str, float]:
    return {
        f"p{i}": 1.17 * math.sin(i * 0.73 + step * 0.31) + 0.09 * step
        for i in range(count)
    }


def circuit(width: int, layers: int) -> fq.Circuit:
    c = fq.Circuit(width)
    for layer in range(layers):
        for q in range(width):
            angle = (
                fq.Parameter("theta")
                if layer == q == 0
                else (q + 1) * 0.17 + layer * 0.23
            )
            c.ry(q, angle).rz(q, (layer + 1) * 0.31 - q * 0.13)
        for q in range(layer % 2, width - 1, 2):
            c.cx(q, q + 1)
    return c


def _chunks(a, b):
    if a.numel() <= 2**22 or (a.is_contiguous() and b.is_contiguous()):
        yield from zip(a.flatten().split(2**22), b.flatten().split(2**22), strict=True)
    else:
        # Split the same leading axes before flattening strided graph storage.
        count = max(1, (2**22) // a[0].numel())
        for x, y in zip(a.split(count), b.split(count), strict=True):
            if count == 1:
                yield from _chunks(x[0], y[0])
            else:
                yield x.flatten(), y.flatten()


def _compare(a, b, atol, rtol):
    # Avoid allocating multiple state-sized temporaries in assert_close.
    diff = torch.zeros((), dtype=torch.float64, device=a.device)
    norm = torch.zeros_like(diff)
    ok = torch.ones((), dtype=torch.bool, device=a.device)
    if a.shape != b.shape:
        raise RuntimeError("output shape mismatch")
    for x, y in _chunks(a, b):
        delta = (x - y).abs()
        mag = y.abs()
        ok.logical_and_((delta <= atol + rtol * mag).all())
        diff.add_(delta.square().sum(dtype=torch.float64))
        norm.add_(mag.square().sum(dtype=torch.float64))
    value = float((diff / norm).sqrt())
    if not bool(ok) or not math.isfinite(value) or value > rtol:
        raise RuntimeError(f"state mismatch {value}")
    return value


def _first_result(network, options, atol, rtol):
    """Start with identical GPU operands. Include path selection and first contraction."""
    from cuquantum.tensornet import Network

    operands = tuple(node.tensor for node in network.nodes)
    args = []
    for node in network.nodes:
        args.extend((node.tensor, list(node.labels)))
    args.append(list(network.output_labels))

    def stamp():
        torch.cuda.synchronize()
        return perf_counter()

    start = stamp()
    schedule = prepare(network)
    planned = stamp()
    a = schedule.contract(operands).contiguous()
    done = stamp()
    first = {
        "flagquantum": dict(
            plan_ms=1000 * (planned - start), first_ms=1000 * (done - start)
        )
    }
    start = stamp()
    with Network(*args, options=options) as net:
        raw, info = net.contract_path()
        if info.num_slices != 1 or schedule.cuts:
            raise RuntimeError("independent comparison requires unsliced paths")
        planned = stamp()
        b = net.contract().contiguous()
        done = stamp()
        first["cutensornet"] = dict(
            plan_ms=1000 * (planned - start), first_ms=1000 * (done - start)
        )
        first["relative_l2"] = _compare(a, b, atol, rtol)
        return first, schedule.path, tuple((int(i), int(j)) for i, j in raw)


def run(
    w: int,
    d: int,
    repeats: int,
    *,
    all_angles: bool = False,
    random_pairs: bool = False,
    seed: int = 90210,
    precision: str = "complex64",
    same_only: bool = False,
    independent: bool = False,
) -> dict:
    import cuquantum as cq
    from cuquantum.tensornet import Network

    double = precision == "complex128"
    dtype = torch.complex128 if double else torch.complex64
    atol, rtol = (2e-12, 2e-11) if double else (2e-5, 2e-4)
    device = torch.cuda.current_device()
    options = fq.ExecutionOptions(
        backend="triton",
        device=f"cuda:{device}",
        method="tensor_network",
        precision=precision,
        require_gradients=False,
        allow_backend_fallback=False,
    )
    _cache.entries.clear()
    angles = (0.17, -0.63, 1.04, -1.27)
    values = {
        angle: full_angles(w * d * 2, i) if all_angles else {"theta": angle}
        for i, angle in enumerate(angles)
    }
    source_program = (
        full_circuit(w, d, random_pairs, seed=seed) if all_angles else circuit(w, d)
    )
    cu_options = dict(
        device_id=device,
        compute_type=(
            cq.ComputeType.COMPUTE_64F if double else cq.ComputeType.COMPUTE_32F
        ),
        blocking="auto",
    )
    startup = None
    if independent:
        initial_plan = plan_runtime_inputs(
            source_program, values[angles[0]], options=options, measurements=None
        )
        ir = bind_runtime_inputs(initial_plan, values[angles[0]])
        initial_network = build_local_tensor_network(
            ir, device=f"cuda:{device}", dtype=dtype
        )
        startup, initial_path, vendor_path = _first_result(
            initial_network, cu_options, atol, rtol
        )
        del initial_network
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    first = fq.run(source_program, options=options, inputs=values[angles[0]])
    plan = first.plan
    schedule = next(iter(_cache.entries.values())).schedule
    program = bind_runtime_inputs(plan, values[angles[0]])
    network = build_local_tensor_network(program, device=f"cuda:{device}", dtype=dtype)
    if independent and initial_path != schedule.path:
        raise RuntimeError(
            f"public path changed after first contraction {len(initial_path)} {len(schedule.path)} {initial_path[:4]} {schedule.path[:4]}"
        )
    if schedule.cuts:
        raise RuntimeError("warm comparison requires an unsliced Triton path")
    if prepare(network) != schedule:
        raise RuntimeError("runtime and comparison networks differ")
    args = []
    batch = None
    tensors = tuple(node.tensor for node in network.nodes)
    if all_angles:
        template = plan._local_statevector_execution.binding
        batch = RotationBatch.compile(
            program, template.dynamic, schedule.shapes, tensors[0].device
        )
        if batch is None:
            raise RuntimeError("missing rotation batch")
        buffer = torch.cat([x.flatten() for x in tensors])
        constants = buffer.clone()
        tensors = tuple(
            x.reshape(shape)
            for x, shape in zip(buffer.split(batch.sizes), schedule.shapes, strict=True)
        )
    for node, tensor in zip(network.nodes, tensors, strict=True):
        args.extend((tensor, list(node.labels)))
    args.append(list(network.output_labels))
    if network.nodes[w].name != "0:ry":
        raise RuntimeError("unexpected location for the changing gate")
    destination = network.nodes[w].tensor

    # Match the public plan's input binding and use the same gate constructor.
    def update(angle: float) -> None:
        prepared = plan._local_statevector_execution
        if batch is not None:
            checked = checked_rotation_inputs(plan, prepared, values[angle])
            buffer.copy_(
                batch.update(
                    prepared.program,
                    constants,
                    angles_by_index=checked.by_instruction(),
                )
            )
            return
        bound = bind_runtime_inputs(plan, values[angle], prepared=prepared)
        matrix = gate_matrix(
            bound.instructions[0],
            bsz=1,
            device=destination.device,
            dtype=dtype,
        )
        destination.copy_(matrix.reshape_as(destination))

    def public(angle: float) -> torch.Tensor:
        result = fq.run(plan, inputs=values[angle])
        if (
            result.runtime["tn_native_pairs"]
            or result.runtime["tn_graph_phase"] != "replay"
        ):
            raise RuntimeError("Triton graph not active")
        return result.statevector()

    # Retain a bounded sample to detect stale parameters on large states.
    sample = first.statevector().flatten()[:: max(1, (1 << w) // 65536)].clone()
    initial = None if all_angles else first.statevector()
    del first
    torch.cuda.empty_cache()
    second = fq.run(plan, inputs=values[angles[1]])
    if second.runtime["tn_graph_phase"] != "capture":
        raise RuntimeError("Triton capture failed")
    torch.cuda.synchronize()
    capture_peak = torch.cuda.max_memory_allocated()
    del second
    torch.cuda.empty_cache()
    rows = {}
    sources = (
        ("independent",)
        if independent
        else (("same",) if same_only else ("same", "nvidia"))
    )
    for source in sources:
        with Network(*args, options=cu_options) as net:
            requested = (
                vendor_path
                if independent
                else (schedule.path if source == "same" else None)
            )
            raw, info = net.contract_path(
                optimize={"path": list(requested)} if requested is not None else None
            )
            path = tuple((int(i), int(j)) for i, j in raw)
            if info.num_slices != 1 or (requested is not None and path != requested):
                raise RuntimeError("cuTensorNet sliced or changed the specified path")
            net.autotune(iterations=3)
            for _ in range(3):
                net.contract()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = net.contract()

            def vendor(angle: float, graph=graph, captured=captured) -> torch.Tensor:
                update(angle)
                graph.replay()
                return captured.clone(memory_format=torch.contiguous_format).reshape(
                    1, -1
                )

            calls = {"flagquantum": public, "cutensornet": vendor}
            large = (1 << w) * dtype.itemsize >= 16 * 1024**3
            errors = []
            for angle in angles:
                a = public(angle)
                if large:
                    # Check the full Triton clone against the cuTN graph output
                    # before the next replay. Timed calls still clone both.
                    update(angle)
                    graph.replay()
                    b = captured
                else:
                    b = vendor(angle)
                if (
                    all_angles
                    and angle != angles[0]
                    and torch.equal(a.flatten()[:: max(1, (1 << w) // 65536)], sample)
                ):
                    raise RuntimeError("angle refresh did not change state")
                expected_delta = 2 * abs(math.sin((angle - angles[0]) / 4))
                if not all_angles and (
                    abs(float(torch.linalg.vector_norm(a - initial)) - expected_delta)
                    > rtol
                ):
                    raise RuntimeError(
                        "angle update failed the analytical distance check"
                    )
                if a.device != b.device or a.dtype != b.dtype or a.dtype != dtype:
                    raise RuntimeError("precision or device mismatch")
                errors.append(_compare(a.view_as(b), b, atol, rtol))
                del a, b
            if max(errors) > rtol:
                raise RuntimeError("relative error too large")
            samples = {k: [] for k in calls}
            # At 16 GiB per state, retaining two old clones plus a third
            # result would exceed 80 GiB including both capture pools.
            last = {}
            for i in range(repeats):
                angle = angles[i % len(angles)]
                for key in list(calls) if i % 2 == 0 else list(reversed(calls)):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    out = calls[key](angle)
                    torch.cuda.synchronize()
                    samples[key].append((perf_counter() - start) * 1000)
                    if large:
                        del out
                        continue
                    if key in last and out.data_ptr() == last[key].data_ptr():
                        raise RuntimeError("reused public output")
                    last[key] = out
            if large:
                # Both graphs retain their final states. Verify the vendor
                # clone against the final Triton graph without a second clone.
                graph_output = next(iter(_cache.entries.values())).graph.output
                final = vendor(angle)
                _compare(graph_output, final.view_as(graph_output), atol, rtol)
                del final
            else:
                _compare(last["flagquantum"], last["cutensornet"], atol, rtol)
                del last, out
            # Refresh cuQuantum's workspace completion event outside capture.
            net.contract()
            torch.cuda.synchronize()
            med = {k: median(v) for k, v in samples.items()}
            rows[source] = dict(
                cu_path=path,
                samples_ms=samples,
                median_ms=med,
                ratio=med["flagquantum"] / med["cutensornet"],
                relative_l2=errors,
            )
    return dict(
        width=w,
        layers=d,
        triton_path=schedule.path,
        startup=startup,
        strategy=schedule.strategy,
        fq_setup_peak_allocated=capture_peak,
        cost=schedule.estimated_cost,
        peak=schedule.peak_elements,
        comparisons=rows,
    )


def main() -> None:
    import cuquantum as cq
    import triton

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases", nargs="+", default=["6x2", "12x4", "18x6", "22x6", "24x4"]
    )
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--all-angles", action="store_true")
    parser.add_argument(
        "--precision", choices=("complex64", "complex128"), default="complex64"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--same-only", action="store_true")
    mode.add_argument(
        "--independent",
        action="store_true",
        help="Plan independently, time first results and replay the selected paths",
    )
    parser.add_argument("--seed", type=int, default=90210)
    parser.add_argument("--random-pairs", action="store_true")
    parser.add_argument("--output", default="updates.json")
    args = parser.parse_args()
    if args.independent and (not args.all_angles or len(args.cases) != 1):
        parser.error("--independent requires --all-angles and one case per process")
    if args.random_pairs and not args.all_angles:
        parser.error("--random-pairs requires --all-angles")
    if args.repeats < 4:
        parser.error("need at least four iterations")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    report = dict(
        gpu=props.name,
        all_angles=args.all_angles,
        random_pairs=args.random_pairs,
        seed=args.seed,
        uuid=str(props.uuid),
        cuda=torch.version.cuda,
        torch=torch.__version__,
        triton=triton.__version__,
        cuquantum=cq.__version__,
        precision=(
            "complex128/FP64" if args.precision == "complex128" else "complex64/FP32"
        ),
        timing="synchronized updated inference, independent outputs, no setup or capture",
        world_size=1,
        local_world_size=1,
        node_count=1,
        rank_ownership="rank 0 owns the full state",
        memory="fq_setup_peak_allocated reports PyTorch allocator bytes during setup",
        communication="none between ranks",
        blockers=["single GPU only"],
        distribution_semantics="single_device_fast_path",
        scalability_claim_allowed=False,
        results=[],
    )
    for case in args.cases:
        w, d = map(int, case.split("x"))
        row = run(
            w,
            d,
            args.repeats,
            all_angles=args.all_angles,
            random_pairs=args.random_pairs,
            seed=args.seed,
            precision=args.precision,
            same_only=args.same_only,
            independent=args.independent,
        )
        report["results"].append(row)
        print(
            case, {k: r["median_ms"] for k, r in row["comparisons"].items()}, flush=True
        )
        with open(args.output, "w", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
