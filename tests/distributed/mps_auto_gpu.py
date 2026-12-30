"""Compare dense and reduced eigensolvers on the same RZZ pair."""

import json
import random
import statistics
import time

import torch
import torch.distributed as dist
from flagquantum.circuit import Circuit
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward as execute,
)
from flagquantum.runtime.executors.mps.forward import gather_mps_for_validation
from flagquantum.simulation.mps import rank_local


def polish(g, k, steps):
    n = 2 * k
    mu = g.diagonal().real.mean() / (k * k)
    ident = torch.eye(n, dtype=g.dtype, device=g.device)
    l = torch.linalg.cholesky(g + mu * ident)
    t = torch.linalg.solve_triangular(l, ident, upper=False)
    g = ident - mu * (t.mH @ t)
    del t, ident, l
    vals, u = torch.linalg.eigh(g.to(torch.complex64))
    vals = vals.double()
    q = u[:, k:].to(g.dtype)
    low = u[:, :k].to(g.dtype)
    del u
    eye = torch.eye(k, device=g.device, dtype=g.dtype)

    def normalize(v):
        return v - 0.5 * (v @ (v.mH @ v - eye))

    q = normalize(q)
    # Newton correction between discarded and retained eigenspaces.
    diff = vals[k:][None, :] - vals[:k, None]
    safe = diff.clamp_min(vals[-1].abs() * 1e-12 + 1e-30)
    for _ in range(steps):
        z = g @ q
        residual = z - q @ (q.mH @ z)
        delta = (low.mH @ residual) / safe
        q = normalize(q + low @ delta)
    z = g @ q
    h = q.mH @ z
    residual = (z - q @ h).norm()
    defect = (q.mH @ q - eye).norm()
    edge = diff[-1, 0]
    valid = (edge > vals[-1] * 1e-6) & (defect < 1e-8) & (residual < edge * 1e-5)
    edgevals = vals[k - 1 : k + 1]
    valid = valid & (edgevals[0] > 0) & (edgevals[-1] < 1)
    return mu * edgevals / (1 - edgevals), q.flip(-1), valid


def inner(x, y):
    acc = torch.ones(1, 1, dtype=torch.complex128)
    for a, b in zip(x, y, strict=True):
        z = (acc @ b.flatten(1)).reshape(acc.shape[0] * 2, -1)
        acc = a.flatten(0, 1).mH @ z
    return acc.item()


@torch.no_grad()
def compare(device):
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        return
    original = rank_local._split_pair_matrix
    try:
        for n, depth, k in ((24, 13, 512), (24, 14, 1024), (32, 13, 512)):
            circuit = Circuit(n, device=device, dtype=torch.complex64)
            rng = random.Random(407)
            for layer in range(depth):
                for q in range(n):
                    circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
                    circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
                for q in range(n - 1):
                    circuit.rzz(
                        q, q + 1, torch.tensor(rng.uniform(1.1, 2), device=device)
                    )
            ir = circuit.to_ir()

            def reduced(mat, **kw):
                if mat.shape != (1, 2 * k, 2 * k):
                    return original(mat, **kw)
                x = mat[0].to(torch.complex128)
                g = x @ x.mH
                try:
                    v, q, ok = polish(g, k, 1)
                except RuntimeError:
                    return original(mat, **kw)
                attempts.append(1)
                if not bool(ok):
                    del x, g, v, q
                    return original(mat, **kw)
                z = q.mH @ x
                gap = v[1].clamp_min(0).sqrt() - v[0].clamp_min(0).sqrt()
                loss = (
                    torch.view_as_real(x).square().sum()
                    - torch.view_as_real(z).square().sum()
                ).clamp_min(0)
                left = q.to(mat.dtype).contiguous().reshape(1, k, 2, k)
                right = z.to(mat.dtype).contiguous().reshape(1, k, 2, k)
                ok = (
                    torch.isfinite(torch.view_as_real(left)).all()
                    & torch.isfinite(torch.view_as_real(right)).all()
                    & torch.isfinite(v).all()
                )
                gap, loss, ok = torch.stack([gap, loss, ok]).tolist()
                assert ok
                hits.append(1)
                return (
                    left,
                    right,
                    dict(
                        method="svd",
                        rank=k,
                        original_rank=2 * k,
                        discarded_weight=loss,
                        singular_value_gap=gap,
                        gradient_method="none",
                        svd_driver="gram_eigh_fp64",
                    ),
                )

            samples = {"full": [], "guarded": []}
            states = {}
            diag = {}
            for i in range(6):
                for mode in (list(samples) if i % 2 == 0 else list(samples)[::-1]):
                    hits = []
                    attempts = []
                    rank_local._split_pair_matrix = (
                        original if mode == "full" else reduced
                    )
                    dist.barrier()
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    t = time.perf_counter()
                    result = execute(
                        ir,
                        device=device,
                        dtype=torch.complex64,
                        max_bond=k,
                        canonical_truncation=True,
                    )
                    torch.cuda.synchronize(device)
                    row = torch.tensor(
                        [
                            (time.perf_counter() - t) * 1000,
                            torch.cuda.max_memory_allocated(device) / 2**20,
                            len(hits),
                            len(attempts),
                        ],
                        device=device,
                        dtype=torch.float64,
                    )
                    dist.all_reduce(row, op=dist.ReduceOp.MAX)
                    if 1 <= i <= 4:
                        samples[mode].append(row[0].item())
                    if i == 5:
                        counts = torch.tensor([len(hits), len(attempts)], device=device)
                        dist.all_reduce(counts)
                        state = gather_mps_for_validation(result)
                        if not rank:
                            states[mode] = [
                                a[0].cpu().to(torch.complex128) for a in state.tensors
                            ]
                            diag[mode] = dict(
                                ms=statistics.median(samples[mode]),
                                peak=row[1].item(),
                                hits=counts[0].item(),
                                attempts=counts[1].item(),
                                loss=sum(
                                    r["discarded_weight"]
                                    for r in result.truncation_records
                                ),
                                residual=result.canonicalization.residual,
                            )
                        del state
                    del result
            if not rank:
                a, b = states.values()
                inf = 1 - abs(inner(a, b)) ** 2 / (inner(a, a).real * inner(b, b).real)
                print(
                    "MPS_SCALE_CIRCUIT "
                    + json.dumps(
                        dict(
                            n=n,
                            k=k,
                            depth=depth,
                            diag=diag,
                            samples=samples,
                            infidelity=inf,
                            gain=diag["full"]["ms"] / diag["guarded"]["ms"],
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
            dist.barrier()
    finally:
        rank_local._split_pair_matrix = original
