"""Two-shard experimental corrected TEBD. Not a runtime backend."""

import json, random, time, statistics
import torch
import torch.distributed as dist
from flagquantum.circuit import Circuit
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward as execute,
    gather_mps_for_validation,
)
from flagquantum.simulation.mps.rank_local import instruction_matrix_for_mps


def inner(x, y):
    m = torch.ones(1, 1, dtype=torch.complex128)
    for a, b in zip(x, y, strict=True):
        m = a.flatten(0, 1).mH @ (m @ b.flatten(1)).reshape(-1, b.shape[-1])
    return m.item()


def loss(x, y):
    return 1 - abs(inner(x, y)) ** 2 / (inner(x, x).real * inner(y, y).real)


def metric(m, x):
    a = x.flatten(0, 1)
    return a.mH @ (m @ x.flatten(1)).reshape_as(a)


def pack(sites, start, end):
    return torch.cat([sites[q].flatten() for q in range(start, end)])


def unpack(sites, buf, start, end, d):
    pos = 0
    for q in range(start, end):
        size = d[q] * 2 * d[q + 1]
        sites[q] = buf[pos : pos + size].view(d[q], 2, d[q + 1])
        pos += size
    return pos


def sizes(d, start, end):
    return sum(d[q] * 2 * d[q + 1] for q in range(start, end))


def build(ir, n, depth, device):
    it = iter(ir.instructions)

    def matrix():
        return (
            instruction_matrix_for_mps(
                next(it), bsz=1, device=device, dtype=torch.complex64
            )
            .squeeze(0)
            .to(torch.complex128)
        )

    layers = []
    for j in range(depth):
        u = []
        for q in range(n):
            a, b = matrix(), matrix()
            u.append(b @ a)
        layers.append((u, {q: matrix().diagonal() for q in range(j % 2, n - 1, 2)}))
    return layers


def projected(x, m, l, r, k):
    # Right-canonical exterior. Incorporate the left density *before*
    # projecting the bond. No inverse of small Schmidt values is needed.
    if k == 2 * l:
        a = torch.eye(k, device=x.device, dtype=x.dtype).view(l, 2, k)
        b = x.view(k, 2, r)
    elif k == 2 * r:
        a = x.view(l, 2, k)
        b = torch.eye(k, device=x.device, dtype=x.dtype).view(k, 2, r)
    else:
        gram = x.mH @ (m @ x.reshape(l, -1)).reshape_as(x)
        gram = (gram + gram.mH) * 0.5
        if gram.is_cuda and gram.size(-1) in (64, 128):
            vals, v = torch.linalg.eigh(gram.expand(2, -1, -1))
            vals, v = vals[0], v[0]
        else:
            vals, v = torch.linalg.eigh(gram)
        v = v[:, -k:]
        a = (x @ v).reshape(l, 2, k)
        b = v.mH.reshape(k, 2, r)
        z = (vals[-k:].clamp_min(0)[:, None] * v.mH).reshape(k, 2, r)
        return a, b, b.flatten(0, 1).mH @ z.flatten(0, 1)
    return a, b, metric(metric(m, a), b) if m is not None else None


def evolve(ir, n, depth, cap, device, ranks, halo):
    assert n % 4 == 0 and ranks in (1, 2) and halo >= 0
    rank = dist.get_rank()
    cut = n // ranks
    start, stop = rank * cut, (rank + 1) * cut
    zero = torch.tensor([1.0, 0.0], device=device, dtype=torch.complex128).reshape(
        1, 2, 1
    )
    one = zero.new_ones(1, 1)
    sites = {q: zero for q in range(start, stop)}
    d = [1] * (n + 1)
    layers = build(ir, n, depth, device)
    for layer, (u, zz) in enumerate(layers):
        odd = layer % 2
        for q in range(start, stop):
            sites[q] = u[q] @ sites[q]
        split = cut - odd if ranks == 2 else n
        active = [q for q in zz if 2 * min(d[q], d[q + 2]) > cap]
        trunc = bool(active)
        first = max(min(split, active[0]), split - 2 * halo) if trunc else split

        # Construct the untruncated prefix metric for the overlap's start.
        # Both ranks use identical right-canonical bases at the join.
        def right_sweep(hi, lo, t):
            for q in range(hi - 1, lo - 1, -1):
                a = sites[q] if t is None else sites[q] @ t
                basis, tri = torch.linalg.qr(a.flatten(1).mT)
                sites[q] = basis.mT.reshape_as(a)
                t = tri.mT
            return t

        # Compute the right QR and left metric concurrently.
        t = right_sweep(n, cut, None) if rank and trunc else None
        prefix = one
        if ranks == 2 and not rank:
            if trunc:
                for q in range(first):
                    prefix = metric(prefix, sites[q])
            if first < cut or trunc:
                payload = [sites[q].flatten() for q in range(first, cut)]
                if trunc:
                    payload.append(prefix.flatten())
                dist.send(torch.cat(payload), dst=1)
        elif rank and (first < cut or trunc):
            buf = zero.new_empty(sizes(d, first, cut) + (d[first] ** 2 if trunc else 0))
            dist.recv(buf, src=0)
            pos = unpack(sites, buf, first, cut, d)
            if trunc:
                prefix = buf[pos:].view(d[first], d[first])
        m = None
        if trunc:
            if rank:
                t = right_sweep(cut, split, t)
                dist.send(t.contiguous(), dst=0)
                t = right_sweep(split, first, t)
                m = t.mH @ prefix @ t
            else:
                if ranks == 2:
                    t = zero.new_empty(d[split], d[split])
                    dist.recv(t, src=1)
                t = right_sweep(split, 1, t)
                sites[0] = sites[0] @ t
                m = metric(one, sites[0]) if odd else one
        for q in zz:
            l, r = d[q], d[q + 2]
            k = min(2 * l, 2 * r, cap)
            d[q + 1] = k
            if (rank and q < first) or (not rank and q >= split):
                continue
            x = sites[q].flatten(0, 1) @ sites[q + 1].flatten(1)
            x = (x.view(l, 2, 2, r) * zz[q].reshape(1, 2, 2, 1)).view(2 * l, 2 * r)
            sites[q], sites[q + 1], m = projected(x, m, l, r, k)
        if ranks == 2 and odd:
            if rank:
                dist.send(sites[split].contiguous(), dst=0)
            else:
                a = zero.new_empty(d[split], 2, d[cut])
                dist.recv(a, src=1)
                sites[split] = a
        if rank:
            for q in range(first, cut):
                sites.pop(q)
    # Left-canonical final sweep, center at the last physical site.
    t = None
    if rank:
        t = zero.new_empty(d[cut], d[cut])
        dist.recv(t, src=0)
    for q in range(start, stop):
        a = sites[q]
        if t is not None:
            a = (t @ a.flatten(1)).reshape_as(a)
        if q == n - 1:
            sites[q] = a
        else:
            basis, t = torch.linalg.qr(a.flatten(0, 1))
            sites[q] = basis.reshape_as(a)
    if not rank and ranks == 2:
        dist.send(t.contiguous(), dst=1)
    return {q: a.to(torch.complex64) for q, a in sites.items()}, d


def gather(sites, d, n, ranks, device):
    if ranks == 2:
        if dist.get_rank():
            dist.send(pack(sites, n // 2, n), dst=0)
            return
        buf = torch.empty(sizes(d, n // 2, n), device=device, dtype=torch.complex64)
        dist.recv(buf, src=1)
        unpack(sites, buf, n // 2, n, d)
    return [sites[q].cpu().to(torch.complex128) for q in range(n)]


def make(n, depth, device, seed=407):
    rng = random.Random(seed)
    circuit = Circuit(n, device=device, dtype=torch.complex64)
    for j in range(depth):
        for q in range(n):
            circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
            circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
        for q in range(j % 2, n - 1, 2):
            circuit.rzz(q, q + 1, torch.tensor(rng.uniform(1.1, 2), device=device))
    return circuit.to_ir()


@torch.no_grad()
def compare(device):
    if dist.get_world_size() != 2:
        return
    rank = dist.get_rank()
    gpu = device.type == "cuda"
    for n, depth, cap in [(16, 5, 32), (32, 16, 32), (64, 16, 64), (32, 18, 128)]:
        ir = make(n, depth, device)
        modes = ["ordered", "single", "block", "corrected"]
        times = {k: [] for k in modes}
        states = {}
        rounds = 5 if gpu else 2
        for j in range(rounds):
            for mode in (modes if j % 2 == 0 else modes[::-1]):
                dist.barrier()
                ranks = 1 if mode == "single" else 2
                if rank >= ranks:
                    continue
                if gpu:
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                if mode == "ordered":
                    result = execute(
                        ir,
                        device=device,
                        dtype=torch.complex64,
                        max_bond=cap,
                        canonical_truncation=True,
                    )
                else:
                    sites, d = evolve(
                        ir,
                        n,
                        depth,
                        cap,
                        device,
                        ranks,
                        6 if mode == "corrected" else 0,
                    )
                if gpu:
                    torch.cuda.synchronize(device)
                ms = torch.tensor(1000 * (time.perf_counter() - start), device=device)
                if ranks == 2:
                    dist.all_reduce(ms, op=dist.ReduceOp.MAX)
                if j:
                    times[mode].append(ms.item())
                if j == rounds - 1:
                    if mode == "ordered":
                        ref = gather_mps_for_validation(result)
                        if not rank:
                            states[mode] = [
                                a[0].cpu().to(torch.complex128) for a in ref.tensors
                            ]
                    else:
                        states[mode] = gather(sites, d, n, ranks, device)
        if not rank:

            def residual(state):
                return max(
                    (a.flatten(0, 1).mH @ a.flatten(0, 1) - torch.eye(a.shape[-1]))
                    .abs()
                    .max()
                    .item()
                    for a in state[:-1]
                )

            print(
                "MPS_HALO "
                + json.dumps(
                    dict(
                        n=n,
                        depth=depth,
                        cap=cap,
                        ms={k: statistics.median(v) for k, v in times.items()},
                        error={
                            k: loss(states["ordered"], v) for k, v in states.items()
                        },
                        residual={k: residual(v) for k, v in states.items()},
                        norm2={k: inner(v, v).real for k, v in states.items()},
                        vs_single=loss(states["single"], states["corrected"]),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()


if __name__ == "__main__":
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        compare(torch.device("cpu"))
    finally:
        dist.destroy_process_group()
