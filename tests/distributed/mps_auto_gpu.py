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


def inner(x, y):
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
            # A dense direct solve per pair avoids any dependence on
            # batched eigenvectors in a rank-deficient subspace.
            factors = [
                torch.linalg.svd(
                    item, full_matrices=False, driver="gesvd" if item.is_cuda else None
                )
                for item in scaled.unbind()
            ]
            basis = torch.stack([u[:, :k] for u, _, _ in factors]).to(zero.dtype)
            singular = torch.stack([v[:k] for _, v, _ in factors]).float()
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
def compare(device):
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

            assert abs(loss(a)) < 1e-6
            if depth == 5:
                assert abs(loss(truth)) < 1e-7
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


if __name__ == "__main__":
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        compare(torch.device("cpu"))
    finally:
        dist.destroy_process_group()
