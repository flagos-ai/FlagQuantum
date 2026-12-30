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


@torch.no_grad()
def compare_aligned(device):
    rank, world = dist.get_rank(), dist.get_world_size()
    single = dist.new_group([0])
    gpu = device.type == "cuda"
    chunk = sweep._alignment_chunk
    width = sweep.alignment_width
    factor = sweep.try_alignment_segment
    prepare = _TruncationSweep.prepare
    split = rank_local._split_pair_matrix
    modes = ("one", "old", "new")
    for n, depth, cap, order in [
        (128, 8, 64, "ascending"),
        (80, 9, 64, "descending"),
        (64, 10, 96, "descending"),
        (54, 10, 128, "ascending"),
        (64, 9, 32, "ascending"),
    ]:
        circuit = Circuit(n, device=device, dtype=torch.complex64)
        rng = random.Random(407)
        for layer in range(depth):
            for q in range(n):
                circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
                circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
            for q in (
                reversed(range(n - 1))
                if order == "descending" or (order == "alternate" and layer % 2)
                else range(n - 1)
            ):
                circuit.rzz(
                    q, q + 1, torch.tensor(rng.uniform(1.1, 2.0), device=device)
                )
        ir = circuit.to_ir()
        samples = {m: [] for m in modes}
        states = {}
        stats = {}
        for i in range(6):
            for m in (modes if i % 2 == 0 else modes[::-1]):
                w = 1 if m == "one" else world
                phase = [0.0, 0.0]

                def route(self, *args, **kw):

                    if m != "old" and self.segment is None and self.bidirectional:
                        self.segment = (
                            width(sweep._reference(args[0]), self.cap) if gpu else cap
                        )
                    if i != 5:
                        return prepare(self, *args, **kw)
                    started = time.perf_counter()
                    result = prepare(self, *args, **kw)
                    phase[0] += 1000 * (time.perf_counter() - started)
                    return result

                def profile(matrix, **kw):
                    started = time.perf_counter()
                    result = split(matrix, **kw)
                    if min(matrix.shape[-2:]) > cap:
                        phase[1] += 1000 * (time.perf_counter() - started)
                    return result

                totals = [0, 0]

                def checked(sites, **kw):
                    result = factor(sites, **kw)
                    totals[0] += len(sites)
                    if result is not None:
                        totals[1] += len(sites)
                    return result

                sweep._alignment_chunk = min if m == "old" else chunk
                sweep.alignment_width = (
                    (lambda site, cap: 0)
                    if m == "old" and cap not in (64, 128)
                    else width if gpu else (lambda site, cap: cap)
                )
                sweep.try_alignment_segment = checked if i == 5 else factor
                _TruncationSweep.prepare = route
                rank_local._split_pair_matrix = profile if i == 5 else split
                reset_mps_p2p_stats()
                dist.barrier()
                if rank >= w:
                    continue
                group = single if w == 1 else None
                reset_mps_gram_eigh_stats()
                if gpu:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                t = time.perf_counter()
                r = execute(
                    ir,
                    device=device,
                    dtype=torch.complex64,
                    max_bond=cap,
                    canonical_truncation=True,
                    process_group=group,
                )
                if gpu:
                    torch.cuda.synchronize(device)
                ms = (time.perf_counter() - t) * 1000
                peak = torch.cuda.max_memory_allocated(device) if gpu else 0
                latency = torch.tensor(ms, device=device, dtype=torch.float64)
                dist.all_reduce(latency, op=dist.ReduceOp.MAX, group=group)
                if 1 <= i <= 4:
                    samples[m].append(latency.item())
                if i == 5:
                    s = r.summary()
                    counts = mps_gram_eigh_stats()
                    row = torch.tensor(
                        [
                            *phase,
                            mps_p2p_stats()["host_wait_seconds"] * 1000,
                            r.alignment_messages,
                            peak,
                            s["communication_messages"],
                            s["communication_bytes"],
                            counts["selected_fp64"],
                            counts["fallbacks"],
                            *totals,
                        ],
                        device=device,
                    )
                    traffic = [torch.empty_like(row) for _ in range(w)]
                    dist.all_gather(traffic, row, group=group)
                    state = gather_mps_for_validation(r)
                    if not rank:
                        states[m] = [
                            a[0].cpu().to(torch.complex128) for a in state.tensors
                        ]
                        stats[m] = dict(
                            world_size=w,
                            local_world_size=w,
                            node_count=1,
                            distribution_semantics=s["distribution_semantics"],
                            rank_ownership=r.shard_state.ownership,
                            rank_tensor_bytes=r.rank_tensor_bytes,
                            prepare_split_wait_ms_alignmsgs_peak_msgs_bytes_selected_fallback=[
                                a.tolist() for a in traffic
                            ],
                            median_ms=statistics.median(samples[m]),
                            samples_ms=samples[m],
                            alignment_steps=r.alignment_steps,
                            discarded=sum(
                                v["discarded_weight"] for v in r.truncation_records
                            ),
                            residual=r.canonicalization.residual,
                            scalability_claim_allowed=False,
                            blockers=["single-host development comparison"],
                        )
                    del state
                del r
        if not rank:
            a, b = states["one"], states["new"]
            c = states["old"]
            loss = 1 - abs(inner(a, b)) ** 2 / (inner(a, a).real * inner(b, b).real)
            print(
                "MPS_SEG "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        torch=str(torch.__version__),
                        n=n,
                        order=order,
                        depth=depth,
                        cap=cap,
                        stats=stats,
                        infidelity=loss,
                        speedup=stats["one"]["median_ms"] / stats["new"]["median_ms"],
                        gain=stats["old"]["median_ms"] / stats["new"]["median_ms"],
                        old_loss=1
                        - abs(inner(c, b)) ** 2 / (inner(c, c).real * inner(b, b).real),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()
    sweep._alignment_chunk = chunk
    sweep.alignment_width = width
    sweep.try_alignment_segment = factor
    _TruncationSweep.prepare = prepare
    rank_local._split_pair_matrix = split
    if not rank:
        dist.destroy_process_group(single)


"""Experimental two-shard simultaneous TEBD. Never selected by the executor."""

import json
import random
import statistics
import time
import torch
import torch.distributed as dist
from flagquantum.circuit import Circuit
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward as execute,
    gather_mps_for_validation,
)
from flagquantum.simulation.mps.rank_local import instruction_matrix_for_mps


def exp_inner(x, y):
    env = torch.ones(1, 1, dtype=torch.complex128)
    for a, b in zip(x, y, strict=True):
        env = a.flatten(0, 1).mH @ (env @ b.flatten(1)).reshape(-1, b.shape[-1])
    return env.item()


def materialize(tensors):
    return [t.cpu().to(torch.complex128) for t in tensors]


def evolve(layers, n, cap, device, ranks):
    # A_j includes its left Schmidt weights. Update A_{j+1} by
    # contraction with U^H, avoiding inverse weights at deficient bonds.
    rank = dist.get_rank()
    cut = n // ranks
    start, stop = rank * cut, (rank + 1) * cut
    zero = torch.tensor([1.0, 0.0], device=device, dtype=torch.complex64).reshape(
        1, 2, 1
    )
    sites = {q: zero for q in range(start, stop)}
    spectra = {q: zero.real.new_ones(1) for q in sites}
    dims = [1] * (n + 1)
    for layer, (u, zz) in enumerate(layers):
        for q in range(start, stop):
            sites[q] = u[q] @ sites[q]
        parity = layer % 2
        cross = ranks == 2 and (cut - 1) % 2 == parity
        # Both owners use spectra from the previous layer. Send one right
        # site and its exterior spectrum before doing any factorizations.
        if cross:
            if rank:
                packet = torch.cat((sites[cut].flatten(), spectra[cut]))
                dist.send(packet, dst=0)
            else:
                r = dims[cut + 1]
                packet = zero.new_empty(dims[cut] * 2 * r + r)
                dist.recv(packet, src=1)
                sites[cut] = packet[:-r].reshape(dims[cut], 2, r)
                spectra[cut] = packet[-r:].real
        groups = {}
        for q in range(parity, n - 1, 2):
            shape = tuple(dims[q : q + 3])
            if start <= q < stop:
                groups.setdefault(shape, []).append(q)
            dims[q + 1] = min(cap, 2 * min(shape[0], shape[2]))
        for (l, m, r), wires in groups.items():
            x = torch.stack([sites[q] for q in wires]).reshape(-1, 2 * l, m)
            y = torch.stack([sites[q + 1] for q in wires]).reshape(-1, m, 2 * r)
            weights = torch.stack([spectra[q + 1] for q in wires])
            phase = torch.stack([zz[q] for q in wires]).reshape(-1, 1, 2, 2, 1)
            theta = (x @ y).reshape(-1, l, 2, 2, r) * phase
            scaled = (
                (theta * weights[:, None, None, None, :])
                .reshape(-1, 2 * l, 2 * r)
                .to(torch.complex128)
            )
            k = dims[wires[0] + 1]
            values, basis = torch.linalg.eigh(scaled @ scaled.mH)
            basis = basis[:, :, -k:].flip(-1).to(zero.dtype)
            singular = values[:, -k:].flip(-1).clamp_min(0).sqrt().float()
            weighted = basis.mH @ theta.reshape(-1, 2 * l, 2 * r)
            for i, q in enumerate(wires):
                sites[q] = basis[i].reshape(l, 2, k)
                sites[q + 1] = weighted[i].reshape(k, 2, r)
                spectra[q] = singular[i]
        if cross:
            if rank:
                sites[cut] = zero.new_empty(dims[cut], 2, dims[cut + 1])
                dist.recv(sites[cut], src=0)
            else:
                dist.send(sites.pop(cut).contiguous(), dst=1)
                spectra.pop(cut)
    return sites, dims


@torch.no_grad()
def compare_parallel(device):
    if dist.get_world_size() != 2:
        return
    rank = dist.get_rank()
    gpu = device.type == "cuda"
    for n, depth, cap in [(16, 5, 32), (32, 16, 32), (64, 16, 64), (32, 18, 128)]:
        rng = random.Random(407)
        circuit = Circuit(n, device=device, dtype=torch.complex64)
        for j in range(depth):
            for q in range(n):
                circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
                circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
            for q in range(j % 2, n - 1, 2):
                circuit.rzz(q, q + 1, torch.tensor(rng.uniform(1.1, 2), device=device))
        ir = circuit.to_ir()
        it = iter(ir.instructions)

        def matrix():
            return instruction_matrix_for_mps(
                next(it), bsz=1, device=device, dtype=torch.complex64
            ).squeeze(0)

        layers = []
        for j in range(depth):
            u = []
            for q in range(n):
                a, b = matrix(), matrix()
                u.append(b @ a)
            layers.append((u, {q: matrix().diagonal() for q in range(j % 2, n - 1, 2)}))
        # Ordered comparison for correctness only. Timed arms both use
        # prepared layers and return raw sites, with no final center sweep.
        result = execute(
            ir,
            device=device,
            dtype=torch.complex64,
            max_bond=cap,
            canonical_truncation=True,
        )
        ref = gather_mps_for_validation(result)
        if not rank:
            truth = materialize(t[0] for t in ref.tensors)
            states = {}
        samples = {1: [], 2: []}
        rounds = 5 if gpu else 2
        for j in range(rounds):
            for ranks in ((1, 2) if j % 2 == 0 else (2, 1)):
                dist.barrier()
                if rank >= ranks:
                    continue
                if gpu:
                    torch.cuda.synchronize(device)
                t = time.perf_counter()
                sites, dims = evolve(layers, n, cap, device, ranks)
                if gpu:
                    torch.cuda.synchronize(device)
                elapsed = torch.tensor(1000 * (time.perf_counter() - t), device=device)
                if ranks == 2:
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                if j:
                    samples[ranks].append(elapsed.item())
                if j == rounds - 1:
                    if ranks == 2:
                        if rank:
                            dist.send(
                                torch.cat(
                                    [sites[q].flatten() for q in range(n // 2, n)]
                                ),
                                dst=0,
                            )
                        else:
                            shapes = [
                                (dims[q], 2, dims[q + 1]) for q in range(n // 2, n)
                            ]
                            flat = torch.empty(
                                sum(a * b * c for a, b, c in shapes),
                                dtype=torch.complex64,
                                device=device,
                            )
                            dist.recv(flat, src=1)
                            pos = 0
                            for q, (a, b, c) in enumerate(shapes, n // 2):
                                sites[q] = flat[pos : pos + a * b * c].reshape(a, b, c)
                                pos += a * b * c
                    if not rank:
                        states[ranks] = materialize(sites[q] for q in range(n))
        if not rank:
            a, b = states[1], states[2]

            def loss(x):
                return 1 - abs(inner(x, b)) ** 2 / (inner(b, b).real * inner(x, x).real)

            print(
                "MPS_TEBD_EXP "
                + json.dumps(
                    dict(
                        n=n,
                        depth=depth,
                        cap=cap,
                        ordered_norm2=inner(truth, truth).real,
                        parallel_norm2=inner(b, b).real,
                        ordered_loss=loss(truth),
                        one_loss=loss(a),
                        ms={k: statistics.median(v) for k, v in samples.items()},
                    )
                ),
                flush=True,
            )
        dist.barrier()


def compare(device):
    compare_aligned(device)
    compare_parallel(device)
