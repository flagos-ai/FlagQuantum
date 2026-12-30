"""Fixed-input dense RZZ boundary benchmark with a column-sharded Gram solve."""

import json
import statistics
import time

import torch
import torch.distributed as dist

from flagquantum.simulation.mps.factorization import _checked_gram_statistics
from flagquantum.simulation.mps.rank_local import _contract_pair_matrix


@torch.no_grad()
def compare(device):
    if dist.get_world_size() != 2:
        return
    rank = dist.get_rank()
    gpu = device.type == "cuda"

    def sync():
        if gpu:
            torch.cuda.synchronize(device)

    for k in ((512, 1024, 2048) if gpu else (64, 128)):
        g = torch.Generator(device=device).manual_seed(407 + k)

        def sample():
            return (
                torch.randn(
                    1, k, 2, k, dtype=torch.complex64, device=device, generator=g
                )
                / (2 * k) ** 0.5
            )

        left, right = sample(), sample()
        phase = torch.exp(
            torch.tensor([-0.7j, 0.7j, 0.7j, -0.7j], device=device)
        ).reshape(1, 4, 1)
        # rank 0 owns the contracted pair, as in the boundary executor
        pair = (
            _contract_pair_matrix(left, right, phase, reverse=False)
            if not rank
            else None
        )
        modes = ("local", "split")
        times = {m: [] for m in modes}
        stats = {}
        outputs = {}
        for i in range(8):
            for mode in modes if i % 2 == 0 else modes[::-1]:
                split = mode == "split"
                profile = i == 7
                dist.barrier()
                sync()
                if gpu:
                    torch.cuda.reset_peak_memory_stats(device)
                stamps = []

                def mark():
                    if profile:
                        sync()
                        stamps.append(time.perf_counter())

                t = time.perf_counter()
                mark()
                if split:
                    if rank:
                        tile = left.new_empty((1, 2 * k, k))
                        dist.recv(tile, src=0)
                    else:
                        dist.send(pair[:, :, k:].contiguous(), dst=1)
                        tile = pair[:, :, :k]
                else:
                    tile = pair
                mark()
                if tile is not None:
                    x = tile.to(torch.complex128)
                    gram = x @ x.mH
                    if split:
                        dist.reduce(torch.view_as_real(gram), 0)
                mark()
                if not rank:
                    vals, u = torch.linalg.eigh(gram)
                    basis = u[:, :, -k:].flip(-1).contiguous()
                    singular = vals.flip(-1).clamp_min(0).sqrt().float()
                    del u, vals
                if tile is not None:
                    del gram
                mark()
                if split:
                    if rank:
                        basis = x.new_empty((1, 2 * k, k))
                    dist.broadcast(torch.view_as_real(basis), 0)
                if tile is not None:
                    projected = (basis.mH @ x).to(torch.complex64)
                    del x
                if split:
                    if rank:
                        dist.send(projected.contiguous(), dst=0)
                    else:
                        other = torch.empty_like(
                            projected, memory_format=torch.contiguous_format
                        )
                        dist.recv(other, src=1)
                        projected = torch.cat((projected, other), -1)
                        del other
                mark()
                if not rank:
                    result = (basis.to(torch.complex64), singular, projected)
                    checks = []
                    assert _checked_gram_statistics(result, k, checks)
                if tile is not None:
                    del basis, projected
                del tile
                sync()
                ms = (time.perf_counter() - t) * 1e3
                mark()
                row = torch.tensor(
                    [ms, torch.cuda.max_memory_allocated(device) / 2**20 if gpu else 0],
                    device=device,
                    dtype=torch.float64,
                )
                dist.all_reduce(row, op=dist.ReduceOp.MAX)
                if 1 <= i <= 6:
                    times[mode].append(row[0].item())
                if not rank:
                    if profile:
                        outputs[mode] = tuple(a.cpu() for a in result)
                        stats[mode] = dict(
                            ms=statistics.median(times[mode]),
                            samples=times[mode],
                            peak_mib=row[1].item(),
                            gap=checks[0][1],
                            discarded=checks[0][2],
                            phases_ms=[
                                1000 * (b - a) for a, b in zip(stamps, stamps[1:])
                            ],
                        )
                    del result, singular
        if not rank:
            # Compare reconstructed states in bounded tiles outside timing.
            u, s, v = outputs["local"]
            q, z, w = outputs["split"]
            err = energy = 0.0
            for start in range(0, 2 * k, 256):
                a = u.to(device, torch.complex128) @ v[:, :, start : start + 256].to(
                    device, torch.complex128
                )
                b = q.to(device, torch.complex128) @ w[:, :, start : start + 256].to(
                    device, torch.complex128
                )
                err += (a - b).abs().square().sum().item()
                energy += a.abs().square().sum().item()
                del a, b
            print(
                "MPS_GRAM_AB "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "CPU",
                        cap=k,
                        stats=stats,
                        gain=stats["local"]["ms"] / stats["split"]["ms"],
                        relative_error=(err / energy) ** 0.5,
                        spectrum_max_error=(s - z).abs().max().item(),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()


if __name__ == "__main__":
    dist.init_process_group("gloo")
    try:
        compare(torch.device("cpu"))
    finally:
        dist.destroy_process_group()
