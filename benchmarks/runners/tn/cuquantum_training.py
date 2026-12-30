"""Compare cuTensorNet with the native rank-local contraction and pullback.

With cuQuantum Python 26.12, launch each backend as a fresh process group.
Run the following with METHOD=native first, then matched and auto, respectively.

    torchrun --standalone --nproc-per-node=2 -m benchmarks.runners.tn.cuquantum_training \
        "$METHOD" "run-$METHOD" --baseline run-native

Pass --wide to all three commands for four-layer RY rings on 32 to 64 qubits.
Use the same visible devices and --cuts value for all three runs. The
default requests two cuts. To test four local slices per worker on two or
four GPUs, request three or four cuts respectively. Each control keeps the
FlagQuantum partition and optimizer. Only matched fixes the local pair order.
"""

import argparse
import gc
import json
import os
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from contextvars import copy_context
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from benchmarks.runners.tn.default_distributed_training import _trajectory as _native
from benchmarks.runners.tn.distributed_autograd import _trajectory
from flagquantum.simulation.tensor_network.contraction import (
    _dynamic_path_from_pair_steps,
)
from flagquantum.simulation.tensor_network.models import (
    PairContractionStep,
    TensorNetworkNode,
)


def measure_cuquantum(
    device: torch.device, native: dict[str, Any], mode: str
) -> dict[str, Any]:
    """Time the same seven updates with an explicitly selected NVIDIA path."""
    if mode not in ("matched", "auto") or device.type != "cuda":
        raise ValueError("cuTensorNet requires CUDA and matched or auto path selection")
    import cuquantum
    from cuquantum.tensornet import Network

    stats: dict[str, Any] = {}
    with ExitStack() as resources:

        def prepare(
            payload: torch.Tensor,
            sample: Sequence[TensorNetworkNode],
            steps: Sequence[PairContractionStep],
            outputs: tuple[int, ...],
            cotengra: bool,
        ) -> Callable[[torch.Tensor], torch.Tensor]:
            if cotengra:
                raise ValueError("unexpected cotengra control")
            width = len(payload)
            buffer = payload.clone()
            batch = 1 + max(k for node in sample for k in node.labels)
            args: list[Any] = []
            sizes = [node.tensor.numel() for node in sample]
            for node, part in zip(
                sample, buffer.split_with_sizes(sizes, dim=1), strict=True
            ):
                tensor = part.view(width, *node.tensor.shape).requires_grad_()
                args.extend([tensor, [batch, *node.labels]])
            args.append([batch, *outputs])
            # cuTensorNet records workspace events on its construction stream.
            # Use that stream for tuning, capture and all subsequent replays.
            make_stream: Callable[..., torch.cuda.Stream] = torch.cuda.Stream
            stream = make_stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                network = resources.enter_context(
                    Network(
                        *args, options={"blocking": "auto", "memory_limit": "2 GiB"}
                    )
                )
                opt = (
                    {"path": _dynamic_path_from_pair_steps(sample, steps)}
                    if mode == "matched"
                    else None
                )
                path, info = network.contract_path(optimize=opt)
                stats.update(
                    cuquantum_version=cuquantum.__version__,
                    path_mode=mode,
                    path=[(int(i), int(j)) for i, j in path],
                    largest_intermediate=int(info.largest_intermediate),
                    opt_cost=float(info.opt_cost),
                    internal_slices=int(info.num_slices),
                    autotune_iterations=3,
                    workspace_limit_bytes=2 * 1024**3,
                    gradient_method="Network.gradients",
                    interface="torch",
                    external_partition="FlagQuantum",
                    local_batch_width=width,
                )
                network.autotune(iterations=3)

                def execute() -> torch.Tensor:
                    value = network.contract()
                    grads = network.gradients(torch.ones_like(value))
                    seed = torch.cat([g.reshape(width, -1) for g in grads], dim=1)
                    return torch.cat((value.sum().reshape(1), seed.flatten()))

                execute()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = execute()
                # Leave a non-captured completion event for Network.free().
                execute()

            def run(rows: torch.Tensor) -> torch.Tensor:
                caller = torch.cuda.current_stream(device)
                stream.wait_stream(caller)
                with torch.cuda.stream(stream):
                    rows.record_stream(stream)
                    buffer.copy_(rows)
                    graph.replay()
                    output = result.clone()
                caller.wait_stream(stream)
                output.record_stream(caller)
                return output

            return run

        row = copy_context().run(
            _trajectory,
            device,
            None,
            native,
            False,
            prepare=prepare,
            method="cuquantum_tensornet",
        )
    return dict(row, **stats)


def _check_baseline(
    row: dict[str, Any],
    rank: int,
    world: int,
    uuid: str,
    n: int,
    rx: bool,
    cuts: int = 2,
    *,
    layers: int = 6,
) -> None:
    expected = dict(
        method="native",
        qubits=n,
        layers=layers,
        rx_readout=rx,
        dtype="complex128",
        rank=rank,
        world_size=world,
        local_world_size=world,
        node_count=1,
        torch_version=str(torch.__version__),
        gpu_uuid=uuid,
        cut_selection="automatic",
        requested_slice_count=cuts,
        warmup_updates=2,
        timed_updates=5,
    )
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"mismatched cuTensorNet baseline field {key}")
    real = row.get("local_real_batches", ())
    if not rx and (len(real) != 7 or not all(real)):
        raise ValueError("RY baseline must contract in FP64")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["native", "matched", "auto"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--cuts", type=int, default=2, choices=range(1, 6))
    parser.add_argument(
        "--wide",
        action="store_true",
        help="four-layer RY rings on 32, 40, 48, 56 and 64 qubits",
    )
    args = parser.parse_args()
    if args.method != "native" and not args.baseline:
        parser.error("controls require --baseline pointing to native rank files")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    uuid = str(torch.cuda.get_device_properties(device).uuid)
    dist.init_process_group("nccl", timeout=timedelta(seconds=360))
    try:
        world = dist.get_world_size()
        if rank != dist.get_rank() or world not in (1, 2, 4, 8):
            raise ValueError("expected 1, 2, 4 or 8 ranks on one node")
        args.directory.mkdir(exist_ok=True)
        dist.barrier()
        layers = 4 if args.wide else 6
        cases = (
            [(f"ry{n}", n, False) for n in (32, 40, 48, 56, 64)]
            if args.wide
            else [("ry14", 14, False), ("ry16", 16, False), ("rx14", 14, True)]
        )
        for name, n, rx in cases:
            gc.collect()
            torch.cuda.empty_cache()
            file = f"{name}-{rank}.json"
            if args.method == "native":
                row = copy_context().run(
                    _native, device, None, n, layers, None, rx, args.cuts
                )
                row.update(method="native")
            else:
                prior = json.loads((args.baseline / file).read_text())
                _check_baseline(
                    prior, rank, world, uuid, n, rx, args.cuts, layers=layers
                )
                row = measure_cuquantum(device, prior, args.method)
            row.update(gpu_name=torch.cuda.get_device_name(device), gpu_uuid=uuid)
            with (args.directory / file).open("x") as f:
                json.dump(row, f, allow_nan=False)
            if rank == 0:
                print(name, row["median_step_ms"], row["max_abs_error"], flush=True)
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
