"""Compare dense and reduced eigensolvers on the same RZZ pair."""

import ctypes as ct
import json
import statistics
import time
import torch
import torch.distributed as dist
from flagquantum.simulation.mps.rank_local import _contract_pair_matrix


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
    gpu = device.type == "cuda"
    if dist.get_rank():
        dist.barrier()
        return
    modes = ["full", "random", "power2"]
    try:
        if gpu:
            partial, close = partial_solver(device)
            modes.insert(1, "partial")
    except Exception as e:
        print("SOLVER_SKIP", repr(e), flush=True)
    complete = True
    for k in ((512, 1024, 2048) if gpu else (64, 128)):
        gen = torch.Generator(device=device).manual_seed(407 + k)

        def sample():
            return (
                torch.randn(
                    1, k, 2, k, device=device, dtype=torch.complex64, generator=gen
                )
                / (2 * k) ** 0.5
            )

        phase = torch.exp(
            torch.tensor([-0.7j, 0.7j, 0.7j, -0.7j], device=device)
        ).reshape(1, 4, 1)
        pair = _contract_pair_matrix(sample(), sample(), phase, reverse=False)[0]
        gen.manual_seed(70)

        def split(mode):
            x = pair.to(torch.complex128)
            if mode in ("full", "partial"):
                g = x @ x.mH
                vals, u = partial(g, k) if mode == "partial" else torch.linalg.eigh(g)
                q = u[:, -k:].flip(-1)
            else:
                omega = torch.randn(
                    2 * k, k + 32, device=device, dtype=x.dtype, generator=gen
                )
                y = x @ omega
                for _ in range(2 if mode == "power2" else 0):
                    y = x @ (x.mH @ torch.linalg.qr(y, mode="reduced").Q)
                basis = torch.linalg.qr(y, mode="reduced").Q
                b = basis.mH @ x
                vals, u = torch.linalg.eigh(b @ b.mH)
                q = basis @ u[:, -k:].flip(-1)
            y = q.mH @ x
            gap = (
                vals[-k:].amin().clamp_min(0).sqrt() - vals[-k - 1].clamp_min(0).sqrt()
            )
            discarded = (
                torch.view_as_real(x).square().sum()
                - torch.view_as_real(y).square().sum()
            )
            return (
                q.to(pair.dtype),
                y.to(pair.dtype),
                torch.stack([gap, discarded]).tolist(),
            )

        def sync():
            if gpu:
                torch.cuda.synchronize(device)

        times = {m: [] for m in modes}
        valid = modes.copy()
        for i in range(5):
            for m in (valid.copy() if i % 2 == 0 else valid[::-1]):
                sync()
                if gpu:
                    torch.cuda.reset_peak_memory_stats(device)
                t = time.perf_counter()
                try:
                    result = split(m)
                except Exception as e:
                    if m == "full":
                        raise
                    print("SOLVER_SKIP", k, m, repr(e), flush=True)
                    valid.remove(m)
                    continue
                sync()
                if i:
                    times[m].append(1000 * (time.perf_counter() - t))
                del result
        complete &= not gpu or len(valid) == 4
        ref = None
        for m in valid:
            if gpu:
                torch.cuda.reset_peak_memory_stats(device)
            a, b, diag = split(m)
            peak = torch.cuda.max_memory_allocated(device) / 2**20 if gpu else 0
            if ref is None:
                ref = (a.cpu(), b.cpu(), diag)
            e = norm = 0.0
            for j in range(0, 2 * k, 256):

                def block(u, v):
                    return u.to(device, torch.complex128) @ v[:, j : j + 256].to(
                        device, torch.complex128
                    )

                r = block(*ref[:2])
                c = block(a, b)
                e += (r - c).abs().square().sum().item()
                norm += r.abs().square().sum().item()
                del r, c
            print(
                "MPS_SOLVER "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        k=k,
                        mode=m,
                        ms=statistics.median(times[m]),
                        samples=times[m],
                        peak=peak,
                        gap=diag[0],
                        discarded=diag[1],
                        excess=diag[1] / ref[2][1] - 1,
                        error=(e / norm) ** 0.5,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
            del a, b
    if "partial" in modes:
        close()
    dist.barrier()
    assert complete, "Missing solver data"


if __name__ == "__main__":
    dist.init_process_group("gloo")
    compare(torch.device("cpu"))
    dist.destroy_process_group()
