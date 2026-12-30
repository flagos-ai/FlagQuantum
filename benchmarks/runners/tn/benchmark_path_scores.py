"""Time synthetic path reductions separately from packing and transfers."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from typing import Any

import torch

from benchmarks.runners.tn.device_search_budget import grid, measure
from flagquantum.compute.local.pytorch import cuda_timing_event
from flagquantum.simulation.tensor_network.device_search import (
    _bond_masks,
    _generate,
    _incidence,
    _sparse_edges,
)
from flagquantum.simulation.tensor_network.models import (
    PairContractionStep,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.path_search import (
    _contract_nodes_greedy,
    _pack_path_metrics,
    _path_score,
    _triton_path_scores,
)


def _median_ms(run: Callable[[], object], repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        run()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def _torch_scores(metrics: torch.Tensor) -> torch.Tensor:
    sizes, costs = metrics.unbind(1)
    return torch.stack((sizes.amax(1), costs.sum(1), sizes.sum(1)), dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=512)
    parser.add_argument("--steps", type=int, default=257)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--cost-bits", type=int, choices=(30, 40))
    parser.add_argument("--cuda", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--budget-only", action="store_true")
    modes.add_argument("--circuits-only", action="store_true")
    modes.add_argument("--training-only", action="store_true")
    modes.add_argument("--slices-only", action="store_true")
    args = parser.parse_args()
    if min(args.paths, args.steps, args.repeats) < 1:
        parser.error("paths, steps and repeats must be positive")
    if args.cuda:
        from benchmarks.runners.tn.circuit_path_execution import measure_circuits
        from benchmarks.runners.tn.slice_comparison import measure_slices
        from benchmarks.runners.tn.training_pullback import measure_pullback
        from benchmarks.runners.tn.vqe_graph_training import measure_training
    if args.slices_only:
        if not args.cuda:
            parser.error("--slices-only requires --cuda")
        print(json.dumps(measure_slices(torch.device("cuda")), indent=2))
        return
    if args.training_only:
        if not args.cuda:
            parser.error("--training-only requires --cuda")
        print(json.dumps(measure_training(), indent=2))
        return
    if args.circuits_only:
        if not args.cuda:
            parser.error("--circuits-only requires --cuda")
        print(json.dumps(measure_circuits(), indent=2))
        return
    if args.budget_only:
        print(json.dumps(measure(cuda=args.cuda), indent=2))
        return
    widths = (args.cost_bits,) if args.cost_bits else (30, 40)
    reports = [_benchmark(args, bits) for bits in widths]
    if args.cuda:
        reports.append(_search_benchmark(min(7, args.repeats), 3, 4, 128))
        reports.append(_search_benchmark(min(3, args.repeats), 8, 8, 32))
        reports.append(measure(cuda=True))
        reports.extend(measure_circuits())
        reports.append(measure_training())
        reports.extend(measure_slices(torch.device("cuda")))
        reports.append(measure_pullback(torch.device("cuda")))
    print(json.dumps(reports, indent=2))


def _search_benchmark(
    samples: int, height: int, width: int, repeats: int
) -> dict[str, Any]:
    """Compare uncached host-generated and device-generated trials on a binary grid."""
    plan = grid(height, width)
    nodes = plan.nodes
    count = len(nodes)
    label = sum(len(node.labels) for node in nodes) // 2
    device = torch.device("cuda")

    def host() -> tuple[PairContractionStep, ...]:
        return plan.quality_multistart_path(repeats=repeats, triton_device=device)

    def generated() -> tuple[PairContractionStep, ...]:
        return plan.device_multistart_path(repeats=repeats, device=device)

    host_score = _path_score(host())
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    device_score = _path_score(generated())
    peak_bytes = torch.cuda.max_memory_allocated() - initial
    _, baseline = _contract_nodes_greedy(
        nodes, (), dry_run=True, objective="treewidth" if count >= 64 else "quality"
    )
    if device_score > _path_score(baseline):
        raise RuntimeError("device search lost the greedy baseline")
    times: dict[str, list[float]] = {"host_generated": [], "device_generated": []}
    for i in range(samples):
        order = (host, generated) if i % 2 == 0 else (generated, host)
        for run in order:
            start = time.perf_counter_ns()
            run()
            times["host_generated" if run is host else "device_generated"].append(
                (time.perf_counter_ns() - start) / 1e6
            )
    return dict(
        network=f"{height}x{width} binary grid",
        generation_comparison=(
            _compare_generation(nodes, repeats, samples, device) if count > 32 else None
        ),
        device_search_peak_allocated_bytes=peak_bytes,
        initial_connected_pairs=label,
        initial_all_pairs=count * (count - 1) // 2,
        trials=repeats + 1,
        samples=samples,
        host_score=host_score,
        device_score=device_score,
        search_median_ms={
            name: statistics.median(values) for name, values in times.items()
        },
    )


def _compare_generation(
    nodes: tuple[TensorNetworkNode, ...],
    repeats: int,
    samples: int,
    device: torch.device,
) -> dict[str, Any]:
    """Use identical draws for dense and sparse generation, excluding setup."""
    network = _incidence(nodes, (), device)
    edges = _sparse_edges(nodes, device)
    draws = torch.rand(
        (repeats + 1, len(nodes) - 1),
        generator=torch.Generator(device=device).manual_seed(0),
        device=device,
        dtype=torch.float64,
    )
    draws[0].zero_()

    masks = _bond_masks(nodes, (), edges)
    if masks is None:
        raise RuntimeError("binary grid did not qualify for fused generation")

    def generate(name: str) -> tuple[torch.Tensor, torch.Tensor]:
        return _generate(
            network,
            draws,
            graph=None if name == "dense" else edges,
            bond_masks=masks if name == "fused" else None,
            treewidth_first=len(nodes) >= 64,
        )

    reference = generate("dense")
    for name in ("sparse", "fused"):
        if not all(
            torch.equal(x, y) for x, y in zip(reference, generate(name), strict=True)
        ):
            raise RuntimeError(f"{name} candidates differ from dense reference")
    del reference
    names = ("dense", "sparse", "fused")
    times: dict[str, list[float]] = {name: [] for name in names}
    peaks: dict[str, int] = {}
    for i in range(samples):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            initial = torch.cuda.memory_allocated()
            start = time.perf_counter_ns()
            generate(name)
            torch.cuda.synchronize()
            times[name].append((time.perf_counter_ns() - start) / 1e6)
            peaks[name] = max(
                peaks.get(name, 0), torch.cuda.max_memory_allocated() - initial
            )
    return dict(
        median_ms={name: statistics.median(values) for name, values in times.items()},
        peak_allocated_bytes=peaks,
    )


def _benchmark(args: argparse.Namespace, bits: int) -> dict[str, Any]:
    paths = [
        tuple(
            PairContractionStep(
                j,
                "a",
                "b",
                (),
                (),
                (),
                (),
                1 << ((i + j) % bits),
                1 << ((i * 3 + j) % 26),
            )
            for j in range(args.steps)
        )
        for i in range(args.paths)
    ]

    def reference() -> list[list[int]]:
        return [list(_path_score(path)) for path in paths]

    expected = reference()
    packed = _pack_path_metrics(paths)
    if _torch_scores(packed).tolist() != expected:
        raise RuntimeError("packed scores differ from Python")
    times = {
        "python": _median_ms(reference, args.repeats),
        "pack_only": _median_ms(lambda: _pack_path_metrics(paths), args.repeats),
    }
    report = dict(vars(args), torch_version=torch.__version__, median_ms=times)
    report.update(
        cost_bits=bits, packed_bytes=packed.nbytes, packed_dtype=str(packed.dtype)
    )
    if args.cuda:
        import triton

        from flagquantum.simulation.kernels.triton.numerics.path_scores import (
            reduce_paths,
        )

        device = torch.device("cuda")
        resident = packed.to(device)
        report.update(
            device=torch.cuda.get_device_name(), triton_version=triton.__version__
        )

        def complete() -> list[list[int]]:
            return _triton_path_scores(paths, device)

        if complete() != expected:
            raise RuntimeError("Triton scores differ from Python")
        times["triton_with_transfers"] = _median_ms(complete, args.repeats)
        for name, fn in (
            ("torch_resident", _torch_scores),
            ("triton_resident", reduce_paths),
        ):
            if fn(resident).tolist() != expected:
                raise RuntimeError(f"{name} scores differ from Python")
            samples = []
            for _ in range(args.repeats):
                start = cuda_timing_event()
                end = cuda_timing_event()
                start.record()
                fn(resident)
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
            times[name] = statistics.median(samples)
    return report


if __name__ == "__main__":
    main()
