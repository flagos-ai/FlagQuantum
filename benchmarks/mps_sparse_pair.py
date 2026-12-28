"""Compare exact distributed Pauli value and backward on the same ranks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist

import benchmarks.mps_release_evidence as producer
from flagquantum import Circuit
from flagquantum.runtime.executors.mps import reverse, reverse_observables


def load_source(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(
        reverse.__package__ + "." + path.stem, path
    )
    if not spec or not spec.loader:
        raise RuntimeError("missing control")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(output: Path, device: torch.device) -> None:
    hashes = {}
    for path, expected in (
        (
            output.parent / "return_base.py",
            "734c4ae31915506d21638369dfa7757ffcaa8f1998fcbbe96fc045fd1e757d47",
        ),
        (
            output.parent / "return_observable.py",
            "56e7e5689b25d0d469015d3fd8decdef990e88c4007b21d96939b34dbdb9d7f3",
        ),
        (
            Path(reverse.__file__),
            "5da596f6777a7ce9d2ea51cea8a9034a1f713fd8614f1c8e33c3888286d0d782",
        ),
        (
            Path(reverse_observables.__file__),
            "cc52a3b92aeddad37f8f009a23d8eba4097e0bb4e0b90565fa7995424c0f7937",
        ),
    ):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[path.name] != expected:
            raise ValueError(f"unmatched source {path}")
    base = load_source(output.parent / "return_base.py")
    old = load_source(output.parent / "return_observable.py")
    base.mps_expectation_and_adjoints = old.mps_expectation_and_adjoints
    modules = {"base": (base, old), "patch": (reverse, reverse_observables)}
    world, rank = dist.get_world_size(), dist.get_rank()
    torch.set_num_threads(1)
    gpu = device.type == "cuda"
    uuid = str(torch.cuda.get_device_properties(device).uuid) if gpu else f"cpu-{rank}"
    uuids: list[Any] = [None] * world
    dist.all_gather_object(uuids, uuid)
    if len(set(uuids)) != world:
        raise ValueError("duplicate GPU")
    bond = 64 if gpu else 16
    manifest = Path("benchmarks/manifests/mps_release_v1.json")
    contract = producer._load_frozen_manifest(manifest)["capacity_workload"]
    switches = [k for k in os.environ if k.startswith(("FQ_MPS_", "FQ_TRITON_MPS_"))]
    assert not switches
    order = (
        ["base", "patch", "patch", "base"]
        + ["base", "patch", "patch", "base", "patch", "base", "base", "patch"] * 2
        + ["base", "patch", "patch", "base"]
    )
    rows = []
    for n in ((512, 2048, 8192) if gpu else (512,)):
        work = producer._frozen_workload_at(contract, n, bond)
        supplied = work.rank_owned_initial_mps(n, bond, device)
        for case, sites in [
            ("center", [n // 2 - 1, n // 2]),
            ("left", [n // 8]),
            ("right", [7 * n // 8]),
            ("edges", [0, n - 1]),
            ("zero", [n // 2 - 1, n // 2]),
        ]:
            initial = None if case == "zero" else supplied
            samples = {k: [] for k in modules}
            checks = {}
            peaks = dict.fromkeys(modules, 0)
            for i, arm in enumerate(order + list(modules)):
                audit = i >= len(order)
                executor, scan = modules[arm]
                theta = torch.tensor(0.41, device=device, requires_grad=True)
                circuit = Circuit(n, device=device)
                for site in sites:
                    circuit.ry(site, theta)

                def run(
                    executor: Any = executor,
                    circuit: Circuit = circuit,
                    sites: list[int] = sites,
                    initial: Any = initial,
                ) -> Any:
                    r = executor.execute_torch_distributed_mps_reverse(
                        circuit,
                        device=device,
                        observable={sites[-1]: "z"},
                        initial_mps_tensors=initial,
                        initial_mps_left_canonical=initial is not None,
                    )
                    r.backward()
                    return r

                dist.barrier()
                if gpu:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                if audit:
                    with patch.object(
                        scan,
                        "send_static_reverse_tensor",
                        wraps=scan.send_static_reverse_tensor,
                    ) as send:
                        result = run()
                    count = sum(
                        call.kwargs["sequence"] >= 2100000
                        for call in send.call_args_list
                    )
                    data = [None] * world
                    dist.all_gather_object(
                        data,
                        (
                            result.value.item(),
                            theta.grad.item(),
                            result.tape.identity,
                            count,
                        ),
                    )
                    assert len(set(v[:3] for v in data)) == 1
                    loss, grad, tape, _ = data[0]
                    assert math.isfinite(loss) and math.isfinite(grad)
                    checks[arm] = dict(
                        loss=loss,
                        gradient=grad,
                        tape=tape,
                        sends=sum(v[3] for v in data),
                    )
                else:
                    start = time.perf_counter()
                    result = run()
                    if gpu:
                        torch.cuda.synchronize(device)
                    elapsed = (time.perf_counter() - start) * 1000
                    peak = torch.cuda.max_memory_allocated(device) if gpu else 0
                    timer = torch.tensor(
                        [elapsed, peak], dtype=torch.float64, device=device
                    )
                    dist.all_reduce(timer, op=dist.ReduceOp.MAX)
                    samples[arm].append(timer[0].item())
                    peaks[arm] = max(peaks[arm], int(timer[1].item()))
                del result
            a, b = checks.values()
            assert all(a[k] == b[k] for k in ("loss", "gradient", "tape"))
            center = max(0, world // 2 - 1)
            assert a["sends"] == world - 1
            assert b["sends"] == max(0, center - min(sites) * world // n) + max(
                0, max(sites) * world // n - center
            )
            if initial is None:
                assert (
                    abs(b["loss"] - math.cos(0.41)) < 1e-6
                    and abs(b["gradient"] + math.sin(0.41)) < 1e-6
                )
            x, y = (v[2:] for v in samples.values())
            t, u = statistics.median(x), statistics.median(y)
            rows.append(
                dict(
                    n=n,
                    case=case,
                    sites=sites,
                    checks=checks,
                    samples=samples,
                    peak_bytes=peaks,
                    parent_ms=t,
                    candidate_ms=u,
                    reduction=100 * (1 - u / t),
                    wins=sum(left > right for left, right in zip(x, y, strict=True)),
                )
            )
            if not rank:
                print(
                    world,
                    n,
                    case,
                    round(t, 2),
                    round(u, 2),
                    a["sends"],
                    b["sends"],
                    flush=True,
                )
    if not rank:
        output.write_text(
            json.dumps(
                dict(
                    source=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], text=True
                    ).strip(),
                    hashes=hashes,
                    uuids=uuids,
                    backend=dist.get_backend(),
                    flags=switches,
                    manifest=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    base="e6626b50b834da00023300efc63c59fc4e430fac",
                    patch="a1023084e5fa8b0be5b930ee761e310220b9b6d6",
                    bond=bond,
                    torch=torch.__version__,
                    world=world,
                    order=order,
                    rows=rows,
                ),
                allow_nan=False,
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cpu" if args.cpu else f"cuda:{os.environ['LOCAL_RANK']}")
    if not args.cpu:
        torch.cuda.set_device(device)
    dist.init_process_group("gloo" if args.cpu else "nccl")
    try:
        main(args.output, device)
    finally:
        dist.destroy_process_group()
