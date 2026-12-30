"""Compare a singleton subgroup and the full sharded process group."""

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
from flagquantum.simulation.mps.factorization import (
    mps_gram_eigh_stats,
    reset_mps_gram_eigh_stats,
)


from flagquantum.runtime.executors.mps.canonicalization import _TruncationSweep
from flagquantum.runtime.executors.mps.transport import (
    reset_mps_p2p_stats,
    mps_p2p_stats,
)
from flagquantum.simulation.mps import rank_local
from flagquantum.runtime.executors.mps import canonicalization as sweep


def inner(x, y):
    acc = torch.ones(1, 1, dtype=torch.complex128)
    for a, b in zip(x, y, strict=True):
        z = (acc @ b.flatten(1)).reshape(acc.shape[0] * 2, -1)
        acc = a.flatten(0, 1).mH @ z
    return acc.item()


import ctypes as ct


def partial_solver(device):
    lib = ct.CDLL("libcusolver.so.11")
    P, I, D = ct.c_void_p, ct.c_int, ct.c_double
    base = [P, I, I, I, I, P, I, D, D, I, I, P, P]
    lib.cusolverDnZheevdx_bufferSize.argtypes = base + [P]
    lib.cusolverDnZheevdx.argtypes = base + [P, I, P]
    h = P()

    def check(rc):
        if rc:
            raise RuntimeError(f"cuSOLVER status {rc}")

    check(lib.cusolverDnCreate(ct.byref(h)))
    check(lib.cusolverDnSetStream(h, P(torch.cuda.current_stream(device).cuda_stream)))

    def solve(g, k):
        n = g.shape[0]
        a = g.mT.contiguous()
        w = g.real.new_empty(n)
        info = torch.empty(1, dtype=torch.int32, device=device)
        size, found = I(), I()
        args = (
            h,
            1,
            1002,  # CUSOLVER_EIG_RANGE_I
            0,
            n,
            a.data_ptr(),
            n,
            0.0,
            0.0,
            n - k,
            n,
            ct.byref(found),
            w.data_ptr(),
        )
        check(lib.cusolverDnZheevdx_bufferSize(*args, ct.byref(size)))
        work = g.new_empty(size.value)
        check(
            lib.cusolverDnZheevdx(*args, work.data_ptr(), size.value, info.data_ptr())
        )
        code = info.item()
        if code or found.value != k + 1:
            raise RuntimeError(f"{code=} {found.value=}")
        return w[: k + 1], a[: k + 1].mT

    return solve, lambda: lib.cusolverDnDestroy(h)


@torch.no_grad()
def compare(device):
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        return
    solve, close = partial_solver(device)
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
                del x
                v, u = solve(g, k)
                del g
                q = u[:, 1:].flip(-1)
                del u
                x = mat[0].to(q.dtype)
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

            samples = {"full": [], "partial": []}
            states = {}
            diag = {}
            for i in range(6):
                for mode in (list(samples) if i % 2 == 0 else list(samples)[::-1]):
                    hits = []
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
                        ],
                        device=device,
                        dtype=torch.float64,
                    )
                    dist.all_reduce(row, op=dist.ReduceOp.MAX)
                    if 1 <= i <= 4:
                        samples[mode].append(row[0].item())
                    if i == 5:
                        state = gather_mps_for_validation(result)
                        if not rank:
                            states[mode] = [
                                a[0].cpu().to(torch.complex128) for a in state.tensors
                            ]
                            diag[mode] = dict(
                                ms=statistics.median(samples[mode]),
                                peak=row[1].item(),
                                max_hits=row[2].item(),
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
                    "MPS_INDEX "
                    + json.dumps(
                        dict(
                            n=n,
                            k=k,
                            depth=depth,
                            diag=diag,
                            samples=samples,
                            infidelity=inf,
                            gain=diag["full"]["ms"] / diag["partial"]["ms"],
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
            dist.barrier()
    finally:
        rank_local._split_pair_matrix = original
        close()
