"""Experimental batched Pauli scans and sample-parallel exact references."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import socket
import statistics
import subprocess
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from flagquantum import Circuit
from flagquantum.runtime.executors.mps import identity_replay as replay
from flagquantum.runtime.executors.mps import reverse
from flagquantum.runtime.executors.mps import reverse_observables as obs

DT = torch.complex64
BLOCK_REPLAY = replay._replay_identity_block
PAULI = obs.mps_expectation_and_adjoints


def compact_eligible(sites: list[torch.Tensor]) -> bool:
    """Test the actual two-entry input buffer for repeated full blocks only."""
    if len(sites) != replay.BLOCK:
        return False
    x = sites[0]
    size = x.numel() * x.element_size()
    return (
        2 * size <= 2 << 20 < size * replay.BLOCK
        and x.shape[1] == x.shape[3]
        and x.shape[2] == 2
        and x.dtype in (torch.complex64, torch.complex128)
        and not x.requires_grad
        and all(t is x for t in sites)
    )


def compact(
    env: torch.Tensor, sites: list[torch.Tensor], *, from_right: bool
) -> torch.Tensor | None:
    if env.is_cuda and not env.requires_grad and compact_eligible(sites):
        x = sites[0]
        if (
            x.device == env.device
            and x.dtype == env.dtype
            and env.shape == (x.shape[0], x.shape[1], x.shape[3])
        ):
            found = replay._capture_repeated(
                x.device, x.dtype, x.shape, from_right, True
            )
            if found is None:
                return None
            buffer, graph = found
            return graph.replay(upload=(buffer, replay._pack_inputs(env, [x])))
    return BLOCK_REPLAY(env, sites, from_right=from_right)


def gather(x: Any) -> list[Any]:
    entries: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(entries, x)
    return entries


def shared(x: Any) -> Any:
    entries = gather(x)
    if any(entry != x for entry in entries):
        raise RuntimeError("rank mismatch")
    return x


def make_data(
    n: int, b: int, d: int, device: torch.device, folder: Path
) -> tuple[dict[int, torch.Tensor], list[torch.Tensor], list[int], str]:
    rank, world = dist.get_rank(), dist.get_world_size()
    rng = torch.Generator().manual_seed(902)
    slots: dict[tuple[int, int], int] = {}
    local: dict[int, torch.Tensor] = {}
    refs = []
    arrays = {}
    ids = []
    digest = hashlib.sha256()
    for q in range(n):
        left = min(d, 1 << min(q, 10, n - q))
        right = min(d, 1 << min(q + 1, 10, n - q - 1))
        if (left, right) not in slots:
            slots[left, right] = len(slots)
            t = (
                torch.linalg.qr(
                    torch.randn(b, 2 * left, right, generator=rng, dtype=DT)
                )
                .Q.contiguous()
                .view(b, left, 2, right)
            )
            arrays[str(len(slots) - 1)] = t.numpy()
            digest.update(t.numpy().tobytes())
            refs.append(t.chunk(world)[rank].to(device))
        k = slots[left, right]
        ids.append(k)
        if rank * n // world <= q < (rank + 1) * n // world:
            if q - 1 in local and ids[-2] == k:
                local[q] = local[q - 1]
            else:
                local[q] = torch.from_numpy(arrays[str(k)]).to(device)
    sha = shared(digest.hexdigest())
    if rank == 0:
        np.savez(folder / f"inputs-{sha}.npz", **arrays)
    return local, refs, ids, sha


def reference(
    name: str,
    theta: torch.Tensor,
    refs: list[torch.Tensor],
    ids: list[int],
    points: list[int],
    z: torch.Tensor,
) -> torch.Tensor:
    gates = {}
    for q, x in zip(points, theta.unbind(), strict=True):
        c, s = (x / 2).cos(), (x / 2).sin()
        gates[q] = torch.stack((c, -s, s, c)).reshape(2, 2).to(DT)
    if name == "quimb":
        import quimb.tensor as qtn

        def one(*tensors: torch.Tensor) -> torch.Tensor:
            arrays = [tensors[i] for i in ids]
            arrays[0] = arrays[0].squeeze(0)
            arrays[-1] = arrays[-1].squeeze(-1)
            state = qtn.MatrixProductState(arrays, shape="lpr")
            for q, u in gates.items():
                state.gate_(u, q, contract=True)
            ket = state.copy()
            for q in points:
                ket.gate_(z, q, contract=True)
            result = qtn.expec_TN_1D(state.H, ket, compress=False)
            if not isinstance(result, torch.Tensor):
                raise TypeError("expected PyTorch output")
            return result.real

        value = torch.vmap(one)(*refs).mean()
    else:
        env = refs[0].new_ones((refs[0].shape[0], 1, 1))
        for i, k in enumerate(ids):
            t = refs[k]
            if i in gates:
                t = gates[i] @ t
            a, left, _, right = t.shape
            carry = torch.bmm(env, t.flatten(2)).reshape(a, left, 2, right)
            if i in gates:
                carry = z @ carry
            env = torch.bmm(t.flatten(1, 2).mH, carry.flatten(1, 2))
        value = env.real.mean()
    (grad,) = torch.autograd.grad(value, (theta,))
    data = torch.cat([value.detach().reshape(1), grad])
    dist.all_reduce(data)
    return data / dist.get_world_size()


@contextmanager
def variants(
    method: str, parts: int, counters: list[int], audit: bool
) -> Iterator[None]:
    forced = parts if method in ("pipeline", "both") else 1
    if method == "fine":
        forced = 8

    def selected(*args: Any, **kwargs: Any) -> Any:
        kwargs["_batch_parts"] = forced
        return PAULI(*args, **kwargs)

    impl = compact if method in ("compact", "both") else BLOCK_REPLAY

    def replay_audit(
        env: torch.Tensor, block: list[torch.Tensor], *, from_right: bool
    ) -> torch.Tensor | None:
        result = impl(env, block, from_right=from_right)
        if compact_eligible(block):
            counters[0] += 1
            counters[1] += int(result is not None)
        return result

    from flagquantum.runtime.executors.mps.reverse_transport import (
        send_static_reverse_tensor as send,
    )

    def send_audit(tensor: torch.Tensor, **kwargs: Any) -> None:
        counters[2] += 1
        counters[3] += tensor.numel() * tensor.element_size()
        send(tensor, **kwargs)

    with ExitStack() as stack:
        if method in ("pipeline", "both", "unsplit", "fine"):
            stack.enter_context(
                patch.object(reverse, "mps_expectation_and_adjoints", selected)
            )
        if audit or impl is compact:
            stack.enter_context(
                patch.object(
                    replay,
                    "_replay_identity_block",
                    replay_audit if audit else impl,
                )
            )
        if audit:
            stack.enter_context(
                patch.object(obs, "send_static_reverse_tensor", send_audit)
            )
        yield


def measure(out: Path, device: torch.device) -> None:
    rank, world = dist.get_rank(), dist.get_world_size()
    gpu = device.type == "cuda"
    torch.set_num_threads(1)
    if gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
    switches = [k for k in os.environ if k.startswith(("FQ_MPS_", "FQ_TRITON_MPS_"))]
    if switches or world not in (1, 2, 4, 8, 16):
        raise ValueError("unexpected environment or process count")
    uid = str(torch.cuda.get_device_properties(device).uuid) if gpu else f"cpu-{rank}"
    devices = gather(
        (
            socket.gethostname(),
            uid,
            torch.cuda.get_device_name(device) if gpu else "cpu",
        )
    )
    if len({item[1] for item in devices}) != world:
        raise RuntimeError("workers share a device")
    quimb_version = None
    if importlib.util.find_spec("quimb") is not None:
        import quimb

        quimb_version = str(quimb.__version__)
    versions = gather(quimb_version)
    methods = ["default", "torch"]
    if len(set(versions)) == 1 and quimb_version is not None:
        methods.append("quimb")
    parts = min(world // 2, 4) if world >= 4 else 1
    if gpu:
        methods.append("compact")
        if parts > 1:
            methods.extend(["pipeline", "both"])
    elif parts > 1:
        methods.extend(["unsplit", "fine"])
    data: dict[str, Any] = dict(
        source=shared(
            subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        ),
        files=shared(
            {
                Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                for f in (__file__, reverse.__file__, obs.__file__, replay.__file__)
            }
        ),
        torch=shared(str(torch.__version__)),
        world=world,
        devices=devices,
        quimb=versions,
        backend=dist.get_backend(),
        points=[],
    )
    cases = (
        [(1024, 16, 32), (2048, 16, 64)] if gpu else [(1024, 16, 16), (1024, 16, 32)]
    )
    for n, b, d in cases:
        sites, refs, ids, sha = make_data(n, b, d, device, out.parent)
        positions = [n // 16, n // 2, n * 15 // 16]
        z = torch.diag(torch.tensor([1.0, -1.0], device=device, dtype=DT))
        circuit = Circuit(n, bsz=b, device=device, dtype=DT)
        params = [
            torch.tensor(0.0, device=device, requires_grad=True) for _ in positions
        ]
        for q, p in zip(positions, params, strict=True):
            circuit.ry(q, p)
        records: list[dict[str, Any]] = []
        for rnd in range(3):
            order = methods[rnd:] + methods[:rnd]
            if rnd == 1:
                order = order[::-1]
            for method in order:
                counters = [0, 0, 0, 0]
                samples = []
                for j in range(-2, 6):
                    audit = j == 5
                    angles = [
                        a + 0.003 * (j + 2) + 0.001 * rnd for a in (0.18, -0.33, 0.24)
                    ]
                    theta = torch.tensor(angles, device=device, requires_grad=True)
                    with torch.no_grad():
                        for x, p in zip(angles, params, strict=True):
                            p.fill_(x)
                            p.grad = None
                    with variants(method, parts, counters, audit):
                        dist.barrier()
                        if gpu:
                            torch.cuda.synchronize(device)
                            torch.cuda.reset_peak_memory_stats(device)
                        start = time.perf_counter()
                        if method in ("torch", "quimb"):
                            result = reference(method, theta, refs, ids, positions, z)
                        else:
                            call = reverse.execute_torch_distributed_mps_reverse(
                                circuit,
                                observable=dict.fromkeys(positions, "z"),
                                device=device,
                                dtype=DT,
                                initial_mps_tensors=sites,
                                initial_mps_left_canonical=True,
                            )
                            call.backward()
                            if (
                                call.gradient_policy != "exact"
                                or call.discarded_weight != 0
                            ):
                                raise RuntimeError("non-exact execution")
                            result = torch.stack(
                                [
                                    call.value.detach().reshape(()),
                                    *[
                                        p.grad.reshape(())
                                        for p in params
                                        if p.grad is not None
                                    ],
                                ]
                            )
                            del call
                        if gpu:
                            torch.cuda.synchronize(device)
                        elapsed = 1000 * (time.perf_counter() - start)
                        peak = torch.cuda.max_memory_allocated(device) if gpu else 0
                    if (
                        result.shape != (4,)
                        or result.dtype != torch.float32
                        or not torch.isfinite(result).all()
                    ):
                        raise RuntimeError("invalid value or gradients")
                    values = shared(result.tolist())
                    timing = torch.tensor(
                        [elapsed, peak], dtype=torch.float64, device=device
                    )
                    dist.all_reduce(timing, op=dist.ReduceOp.MAX)
                    samples.append(
                        dict(
                            index=j,
                            angles=angles,
                            values=values,
                            ms=timing[0].item(),
                            peak=int(timing[1].item()),
                        )
                    )
                calls = gather(counters)
                records.append(
                    dict(method=method, round=rnd, samples=samples, calls=calls)
                )
                if rank == 0:
                    print(
                        n,
                        d,
                        rnd,
                        method,
                        statistics.median(s["ms"] for s in samples[2:-1]),
                        flush=True,
                    )
        for rnd in range(3):
            group = {
                row["method"]: row["samples"] for row in records if row["round"] == rnd
            }
            for method, samples in group.items():
                for sample, control in zip(samples, group["default"], strict=True):
                    actual = torch.tensor(sample["values"], dtype=torch.float64)
                    expected = torch.tensor(control["values"], dtype=torch.float64)
                    torch.testing.assert_close(actual, expected, atol=2e-8, rtol=1e-3)
                    if float((actual - expected).abs().max()) > 0.01 * float(
                        expected.abs().max()
                    ):
                        raise RuntimeError(f"{method} exceeds vector error tolerance")
        data["points"].append(dict(n=n, b=b, d=d, sha=sha, records=records))
        if rank == 0:
            out.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cpu" if args.cpu else f"cuda:{os.environ['LOCAL_RANK']}")
    if not args.cpu:
        torch.cuda.set_device(device)
    dist.init_process_group("gloo" if args.cpu else "nccl")
    try:
        measure(args.output, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
