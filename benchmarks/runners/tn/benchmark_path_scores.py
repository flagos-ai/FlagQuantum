"""Time synthetic path reductions separately from packing and transfers."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from typing import Any

import torch

from flagquantum.simulation.tensor_network.models import (
    PairContractionStep,
    TensorNetworkContractionPlan,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.path_search import (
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
    args = parser.parse_args()
    if min(args.paths, args.steps, args.repeats) < 1:
        parser.error("paths, steps and repeats must be positive")
    widths = (args.cost_bits,) if args.cost_bits else (30, 40)
    reports = [_benchmark(args, bits) for bits in widths]
    if args.cuda:
        reports.append(_search_benchmark(min(7, args.repeats)))
    print(json.dumps(reports, indent=2))


def _search_benchmark(samples: int) -> dict[str, Any]:
    """Compare uncached host-generated and device-generated trials on a 3x4 grid."""
    terms: list[list[int]] = [[] for _ in range(12)]
    label = 0
    for i in range(12):
        for j in (i + 1, i + 4):
            if j >= 12 or (j == i + 1 and j % 4 == 0):
                continue
            terms[i].append(label)
            terms[j].append(label)
            label += 1
    nodes = tuple(
        TensorNetworkNode(
            torch.empty((2,) * len(term), device="meta"), tuple(term), str(i)
        )
        for i, term in enumerate(terms)
    )
    plan = TensorNetworkContractionPlan(12, 1, nodes, (), ())
    device = torch.device("cuda")

    def host() -> tuple[PairContractionStep, ...]:
        return plan.quality_multistart_path(repeats=128, triton_device=device)

    def generated() -> tuple[PairContractionStep, ...]:
        return plan.device_multistart_path(repeats=128, device=device)

    host_score, device_score = _path_score(host()), _path_score(generated())
    if device_score > _path_score(plan.quality_greedy_path()):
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
        network="3x4 binary grid",
        trials=129,
        samples=samples,
        host_score=host_score,
        device_score=device_score,
        search_median_ms={
            name: statistics.median(values) for name, values in times.items()
        },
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
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                fn(resident)
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
            times[name] = statistics.median(samples)
    return report


if __name__ == "__main__":
    main()
