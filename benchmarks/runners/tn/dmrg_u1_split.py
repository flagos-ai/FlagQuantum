"""Check one distributed half-filled central split against a known spectrum."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from benchmarks.src.flagquantum_benchmarks.contract import write_json_atomic
from flagquantum.simulation.mps.u1 import Window
from flagquantum.simulation.mps.u1_sharded import Mesh, Shard


@torch.no_grad()
def measure(mesh: Mesh, cap: int) -> dict[str, object]:
    """Time a single split. Construction and analytical checks are untimed."""
    rank = mesh.rank
    like = mesh.like
    dev = like.device
    depth = cap.bit_length() - 1
    half = {q: math.comb(depth, q) for q in range(depth + 1)}
    w = Window(half, {q + 1: v for q, v in half.items()})
    s = Shard(mesh, w)

    dims = {m: math.comb(depth + 1, m) for m in s.charges}
    spectra = {
        m: (torch.arange(n, dtype=torch.float64) + 1 + m / (depth + 2)) / n
        for m, n in dims.items()
    }
    total = torch.cat(list(spectra.values()))
    totalnorm = float(total.norm())
    sorted_values = total.sort(descending=True).values
    threshold = float(sorted_values[cap - 1])
    keep = {m: int((v >= threshold).sum()) for m, v in spectra.items()}
    if sum(keep.values()) != cap:
        raise ValueError("The analytic spectrum has a tie at this cutoff.")
    ref_loss = float(sorted_values[cap:].square().sum() / totalnorm**2)
    scale = float(sorted_values[:cap].norm())

    # A dense orthogonal sine transform, prescribed singular values,
    # and a non-trivial left rotation coupling opposite half rows.
    def chunk(
        m: int, lo: int, hi: int, start: int, stop: int, truncated: bool
    ) -> torch.Tensor:
        n = dims[m]
        h = n // 2
        vals = spectra[m].to(dev)
        if truncated:
            vals = vals.masked_fill(vals < threshold, 0)
        vals = vals / (scale if truncated else totalnorm)
        col = torch.arange(start + 1, stop + 1, dtype=like.dtype, device=dev)
        i = torch.arange(lo, hi, device=dev)
        other = torch.where(i < 2 * h, (i + h) % max(1, 2 * h), i)

        def rows(idx: torch.Tensor) -> torch.Tensor:
            return (
                ((idx[:, None] + 1) * col[None, :] * (math.pi / (n + 1)))
                .sin_()
                .mul_(math.sqrt(2 / (n + 1)))
                .mul_(vals[idx, None])
            )

        return rows(i) * ((i[:, None] >= 2 * h).to(like) * 0.2 + 0.8) + rows(other) * (
            ((i[:, None] < h).to(like) * 1.2 - 0.6) * (i[:, None] < 2 * h)
        )

    vector = like.new_empty(s.vector.size)
    for key in s.vector.parts:
        q, p, r = key
        m = q + p
        block = s.vector.view(vector, key)
        a = half.get(m, 0) * p
        b = half.get(m - 1, 0) * r
        for j in range(0, len(block), 256):
            block[j : j + 256] = chunk(
                m, a + j, a + min(j + 256, len(block)), b, b + block.size(1), False
            )
    dist.barrier(group=mesh.group)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    counts: dict[str, int] = {}
    first, second, bond, loss = s.split(
        vector, cap, 0.0, False, counts, driver="gram_eigh_fp64"
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    del vector
    if bond != {m: k for m, k in keep.items() if k} or not abs(loss - ref_loss) < 1e-10:
        raise RuntimeError("Unexpected charge ranks or discarded weight.")
    err = like.new_zeros(())
    for m in bond:
        if s.owner[m] != rank:
            continue
        n = dims[m]
        probe = torch.randn(
            n,
            4,
            device=dev,
            dtype=like.dtype,
            generator=torch.Generator(device=dev).manual_seed(57),
        )
        center = like.new_zeros((bond[m], 4))
        for r in (0, 1):
            if (m, r) in second:
                offset = half.get(m - 1, 0) * r
                center.addmm_(second[m, r], probe[offset : offset + half[m + r - 1]])
        result = torch.cat(
            [first[m - p, p] @ center for p in (0, 1) if (m - p, p) in first]
        )
        for j in range(0, n, 256):
            diff = (
                result[j : j + 256] - chunk(m, j, min(n, j + 256), 0, n, True) @ probe
            )
            err += diff.square().sum()
    error = float(mesh.sum(err).sqrt())
    if not error < 1e-7:
        raise RuntimeError(f"Truncated projection error {error} exceeds tolerance.")
    report = mesh.report()
    report.update(
        runner="dmrg_u1_split",
        schema="flagquantum.dmrg_u1_split.v1",
        hardware=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
        stage="synthetic_center_split_only",
        n_qubits=2 * depth + 2,
        n_particles=depth + 1,
        precision="float64",
        initial_bond=cap,
        final_bond=sum(bond.values()),
        charge_ranks=bond,
        peak_window_elements=w.size,
        seconds=elapsed,
        peak_allocated_bytes=peak,
        loss=loss,
        reference_loss=ref_loss,
        probe_error=error,
        split_counts=counts,
        distribution_semantics="sharded_across_ranks",
        scalability_claim_allowed=False,
    )
    blockers = report["blockers"]
    assert isinstance(blockers, list)
    blockers.append("Synthetic central split only. No sweep, energy or variance.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bond", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bond < 2 or args.bond & (args.bond - 1):
        parser.error("Expected a power-of-two bond of at least two.")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=240))
    try:
        group = dist.group.WORLD
        assert group is not None
        mesh = Mesh(
            group,
            torch.empty((), device=device, dtype=torch.float64),
            ("split", args.bond),
        )
        report = measure(mesh, args.bond)
        write_json_atomic(str(args.output / f"rank-{rank}.json"), report)
        for i in range(mesh.size):
            if mesh.rank == i:
                print(json.dumps(report, allow_nan=False), flush=True)
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
