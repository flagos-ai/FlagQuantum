"""Diagnostic only. Node-local TLE + FlagCX with NCCL or FlagCX across nodes."""

import json
import os
import socket
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.experimental.tle.language import communication as comm

from benchmarks.mps_bridge_modes import BRIDGE, bridge_order, select_exchange
from benchmarks.mps_flagcx_bridge import PROBE_LENGTHS, open_bridge
from benchmarks.mps_sharded_forward import Case, measure
from flagquantum.runtime.executors.mps import transport as p2p
from flagquantum.runtime.executors.mps.metadata_transport import (
    _forward_report_stats,
    _reuse_forward_reports,
)
from flagquantum.runtime.executors.mps.schedule import _reuse_forward_schedule


@triton.jit
def meet(local, remote, epoch, fail):
    tl.debug_barrier()
    tl.atomic_xchg(remote, epoch, sem="release", scope="sys")
    seen = tl.atomic_add(local, 0, sem="acquire", scope="sys")
    count = 0
    while (seen != epoch) & (count < 1000000):
        seen = tl.atomic_add(local, 0, sem="acquire", scope="sys")
        count += 1
    if seen != epoch:
        tl.store(fail, 1)
    tl.debug_barrier()


@triton.jit
def check(ctx: tl.constexpr, dst, peer: tl.constexpr):
    remote = tle.remote(ctx, peer, space="device", dtype=tl.float32, offset=0)
    tl.store(dst, (remote.to(tl.uint64) != 0).to(tl.float32))


@triton.jit(do_not_specialize=["epoch", "count"])
def transfer(
    ctx: tl.constexpr,
    src,
    dst,
    fail,
    epoch,
    count,
    peer: tl.constexpr,
    slot: tl.constexpr,
    recv: tl.constexpr,
):
    remote = tle.remote(ctx, peer, space="device", dtype=tl.float32, offset=0)
    a = (src + 16384 + slot * 2).to(tl.pointer_type(tl.int32))
    b = (remote + 16384 + slot * 2).to(tl.pointer_type(tl.int32))
    meet(a, b, epoch, fail)
    if recv:
        i = tl.arange(0, 1024)
        for block in range(tl.cdiv(count, 1024)):
            j = i + block * 1024
            tl.store(
                dst + j, tl.load(remote + j, mask=j < count, other=0.0), mask=j < count
            )
    meet(a + 1, b + 1, epoch, fail)


@triton.jit
def wait_epoch(ptr, epoch, fail):
    seen = tl.atomic_add(ptr, 0, sem="acquire", scope="sys")
    spins = 0
    while (seen != epoch) & (spins < 1000000):
        seen = tl.atomic_add(ptr, 0, sem="acquire", scope="sys")
        spins += 1
    if seen != epoch:
        tl.store(fail, 1)
    tl.debug_barrier()
    return seen == epoch


@triton.jit(do_not_specialize=["epoch", "count"])
def fused(
    ctx: tl.constexpr,
    window,
    data,
    fail,
    epoch,
    count,
    peer: tl.constexpr,
    slot: tl.constexpr,
    recv: tl.constexpr,
):
    remote = tle.remote(ctx, peer, space="device", dtype=tl.float32, offset=0)
    local_flag = (window + 16384 + slot * 2).to(tl.pointer_type(tl.int32))
    peer_flag = (remote + 16384 + slot * 2).to(tl.pointer_type(tl.int32))
    # The sender owns the payload window until it has observed the read acknowledgement.
    if recv:
        wait_epoch(local_flag, epoch, fail)
        source = remote
        target = data
    else:
        source = data
        target = window
    i = tl.arange(0, 1024)
    for block in range(tl.cdiv(count, 1024)):
        j = i + block * 1024
        tl.store(
            target + j, tl.load(source + j, mask=j < count, other=0.0), mask=j < count
        )
    tl.debug_barrier()
    if recv:
        tl.atomic_xchg(peer_flag + 1, epoch, sem="release", scope="sys")
    else:
        tl.atomic_xchg(peer_flag, epoch, sem="release", scope="sys")
        wait_epoch(local_flag + 1, epoch, fail)


@triton.jit(do_not_specialize=["epoch", "count", "previous"])
def push(
    ctx: tl.constexpr,
    window,
    data,
    fail,
    epoch,
    count,
    peer: tl.constexpr,
    slot: tl.constexpr,
    recv: tl.constexpr,
    previous,
    deferred: tl.constexpr,
):
    # Separate inboxes for the two neighbors. At the center both may
    # publish before either receive starts. Flags stay at the same offsets
    # as in the pull protocol, between the two payloads.
    remote = tle.remote(ctx, peer, space="device", dtype=tl.float32, offset=0)
    local_flag = (window + 16384 + slot * 2).to(tl.pointer_type(tl.int32))
    peer_flag = (remote + 16384 + slot * 2).to(tl.pointer_type(tl.int32))
    if recv:
        if not wait_epoch(local_flag, epoch, fail):
            return
        source = window + 16448 * slot
        target = data
    else:
        if deferred:
            # A direction change advances the shared link epoch but does
            # not acknowledge this sender. Use its last publication.
            if not wait_epoch(local_flag + 1, previous, fail):
                return
        source = data
        target = remote + 16448 * slot
    i = tl.arange(0, 1024)
    for block in range(tl.cdiv(count, 1024)):
        j = i + block * 1024
        tl.store(
            target + j, tl.load(source + j, mask=j < count, other=0.0), mask=j < count
        )
    tl.debug_barrier()
    if recv:
        tl.atomic_xchg(peer_flag + 1, epoch, sem="release", scope="sys")
    else:
        tl.atomic_xchg(peer_flag, epoch, sem="release", scope="sys")
        if not deferred:
            wait_epoch(local_flag + 1, epoch, fail)


@torch.no_grad()
def main() -> None:
    """Run a guarded experiment in fresh torchrun workers with FlagTree 0.7."""
    polar = os.environ.get("POLAR_EXCHANGE") == "1"
    output = Path(os.environ["RESULT_FILE"])
    if any(
        os.getenv(k) != v
        for k, v in (
            ("FLAGCX_USE_HETERO_COMM", "1"),
            ("FLAGCX_MEM_ENABLE", "1"),
            ("FLAGCX_VMM_ENABLE", "0"),
        )
    ):
        raise RuntimeError(
            "This diagnostic requires the verified FlagCX peer mapping settings"
        )
    if output.exists():
        raise FileExistsError(output)
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    local = int(os.environ["LOCAL_RANK"])
    width = int(os.environ["LOCAL_WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    pipeline = os.environ.get("POLAR_EXCHANGE_PIPELINE") == "1"
    early = os.environ.get("POLAR_EXCHANGE_EARLY") == "1"
    delayed = os.environ.get("POLAR_EXCHANGE_ASYNC") == "1"
    forecast = os.environ.get("POLAR_EXCHANGE_FORECAST") == "1"
    frozen = os.environ.get("POLAR_EXCHANGE_FROZEN") == "1"
    if frozen and not polar:
        raise ValueError("Frozen exchange requires polar mode")
    if os.environ.get("RECEIVE_STREAM_FROZEN") == "1":
        if polar or os.environ.get("RECEIVE_STREAM") != "1":
            raise ValueError(
                "Frozen receive stream requires the non-polar receive trial"
            )
        frozen = True
    if forecast and not delayed:
        raise ValueError("Forecast comparison requires async exchange")
    if delayed and not early:
        raise ValueError("Async comparison requires early transfer")
    if early and not pipeline:
        raise ValueError("Early transfer requires the polar pipeline")
    if pipeline and not (polar and width == 8 and world in (8, 16)):
        raise ValueError(
            "Pipeline comparison requires POLAR_EXCHANGE and one or two 8-GPU nodes"
        )
    base = rank - local
    if (
        width not in (2, 4, 8)
        or world not in (width, 2 * width)
        or local != rank % width
    ):
        raise ValueError("Requires contiguous uniform rank layout")
    cross = os.environ.get("MPS_FLAGCX_BRIDGE") == "1"
    writes = os.environ.get("MPS_FLAGCX_WRITES") == "1"
    exact = os.environ.get("MPS_FLAGCX_EXACT") == "1"
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=120))
    from flagquantum.runtime.executors.mps.metadata_transport import all_gather_json

    hosts = all_gather_json(
        dict(
            host=socket.gethostname(),
            device=local,
            cross=cross,
            writes=writes,
            exact=exact,
            frozen=frozen,
            polar=polar,
        )
    )
    if len({v["host"] for v in hosts}) != world // width or any(
        v["device"] != i % width or v["host"] != hosts[(i // width) * width]["host"]
        for i, v in enumerate(hosts)
    ):
        raise RuntimeError("Unexpected node mapping")
    if any(
        v["writes"] != writes
        or v["exact"] != exact
        or v["cross"] != cross
        or v["polar"] != polar
        or v["frozen"] != frozen
        for v in hosts
    ):
        raise RuntimeError("Inconsistent exchange settings")
    if exact and not writes:
        raise ValueError("Exact bridge comparison requires MPS_FLAGCX_WRITES")
    if writes and not cross:
        raise ValueError("Write comparison requires MPS_FLAGCX_BRIDGE")
    if cross and (world != 2 * width or polar or not frozen):
        raise ValueError("FlagCX bridge requires two hosts and frozen receive trials")
    # FlagTree 0.7.0 normally initializes a world-wide communicator itself.
    # Use one independent ID per host, retaining the global NCCL group.
    if comm._init_communicator_:
        raise RuntimeError("FlagCX already active")
    fx = comm.flagcx
    raw = bytes(fx.flagcxGetUniqueId().internal) if not local else bytes(256)
    ids = torch.tensor(list(raw), dtype=torch.uint8, device=device)
    allids = torch.empty(world * 256, dtype=torch.uint8, device=device)
    dist.all_gather_into_tensor(allids, ids)
    uid = fx.unique_id_from_bytes(
        bytes(allids[base * 256 : (base + 1) * 256].cpu().tolist())
    )
    comm.comm = fx.flagcxCommInitRank(width, uid, local)
    comm.rank = local
    comm._init_communicator_ = True
    pool = tle.get_mem_pool()
    assert pool is not None
    with torch.cuda.use_mem_pool(pool):
        x = torch.zeros((32768 if polar or writes else 16384) + 64, device=device)
    ctx = tle.create_dist_tensor(x)
    peers = frozenset(i for i in (rank - 1, rank + 1) if base <= i < base + width)
    probe = torch.ones(2, device=device)
    for p in sorted(peers):
        check[(1,)](ctx, probe[min(rank, p) % 2 :], p - base)
    dist.all_reduce(probe, op=dist.ReduceOp.MIN)
    if probe.min().item() != 1:
        tle.cleanup_communicator()
        raise RuntimeError("Invalid peer mapping")
    fail = torch.zeros(1, dtype=torch.int32, device=device)
    epochs = dict.fromkeys(peers, 0)
    published = dict.fromkeys(peers, 0)
    protocols = (
        ((fused, False), (push, False), (push, True))
        if delayed or writes
        else (
            ((fused, False), (push, False))
            if polar
            else ((transfer, False), (fused, False))
        )
    )
    for p in sorted(peers):
        for recv in (False, True):
            for kernel, deferred in protocols:
                kernel.warmup(
                    ctx,
                    x,
                    x,
                    fail,
                    1,
                    8,
                    p - base,
                    min(p, rank) % 2,
                    recv,
                    *((0, deferred) if kernel is push else ()),
                    num_warps=4,
                    grid=(1,),
                )
    dist.barrier()

    def submit(t: torch.Tensor, p: int, recv: bool) -> None:
        assert (
            p in peers
            and t.device == device
            and t.dtype == torch.complex64
            and t.is_contiguous()
        )
        data = t.view(torch.float32)
        count = data.numel()
        assert 0 < count <= 16384
        if not recv and kernel is transfer:
            x[:count].copy_(data)
        epochs[p] += 1
        kernel[(1,)](
            ctx,
            x,
            data,
            fail,
            epochs[p],
            count,
            p - base,
            min(p, rank) % 2,
            recv,
            *((published[p], deferred) if kernel is push else ()),
            num_warps=4,
        )
        if not recv:
            published[p] = epochs[p]

    def drain() -> None:
        # Outside timing. Every receiver has completed before inspecting
        # the last acknowledgement, even when no subsequent send occurs.
        dist.barrier()
        flags = x[16384:16388].view(torch.int32).tolist()
        missing = any(flags[2 * (min(p, rank) % 2) + 1] != published[p] for p in peers)
        if missing:
            fail.fill_(1)
        dist.all_reduce(fail)
        finish()

    def finish() -> None:
        if fail.item():
            raise RuntimeError("Node-local peer timeout or payload mismatch")

    # Exercise both link directions including consecutive sends and a full window.
    for kernel, deferred in protocols if polar or writes else ((fused, False),):
        for parity in (0, 1):
            partner = rank + 1 if rank % 2 == parity else rank - 1
            if partner in peers:
                for step, length in enumerate((1, 7, 512, 513, 8192, 4095, 32, 2) * 4):
                    left = min(rank, partner)
                    sender = left + ((step // 2) % 2)
                    expected = (
                        torch.arange(length, device=device, dtype=torch.float32).to(
                            torch.complex64
                        )
                        * (1 + 2j)
                        + (step + 1) * 10000
                        + sender
                    )
                    buf = (
                        expected.clone()
                        if rank == sender
                        else torch.zeros_like(expected)
                    )
                    submit(buf, partner, rank != sender)
                    fail.add_((buf != expected).any().int())
            dist.barrier()
    if delayed or writes:
        drain()
    else:
        dist.all_reduce(fail)
        finish()
    if rank == 0:
        print("Link checks passed", world, flush=True)
    trial = polar or os.environ.get("RECEIVE_STREAM") == "1"
    route = p2p._LocalExchange(
        peers, submit, finish, torch.cuda.Stream(device=device) if trial else None
    )
    for k in list(os.environ):
        if k.startswith(("FQ_MPS_", "FQ_TRITON_MPS_")):
            del os.environ[k]
    for (
        key
    ) in "PLANNED_EXCHANGE STRUCTURAL_RANK SHARD_BUCKETS SHARD_STREAMS BOUNDARY_BUCKETS SHARD_SVD_STATS FUSED_REPORT CHAIN_GRAPHS FAST_SWEEP NARROW_SWEEP LONG_SWEEP DEFERRED_SWEEP".split():
        os.environ["FQ_MPS_" + key] = "1"
    os.environ["FQ_TRITON_MPS_SHARDED"] = "1"
    out = []
    modes = ("nccl", "hybrid", "fused", "fused", "hybrid", "nccl")
    if os.environ.get("REVERSE") == "1":
        modes = ("fused", "nccl", "hybrid", "hybrid", "nccl", "fused")
    cases = ((64, 10, 16, 302), (128, 12, 32, 777), (512, 10, 16, 302))
    if os.environ.get("ROTATE") == "1":
        modes = ("hybrid", "fused", "nccl", "nccl", "fused", "hybrid")
    if os.environ.get("SMOKE") == "1":
        cases = cases[:1]
    if os.environ.get("LONG") == "1":
        cases = ((1024, 10, 16, 302),)
    order = ("prime", *modes)
    if trial:
        order = ("overlap", "scheduled", "hybrid", "hybrid", "scheduled", "overlap")
        cases = ((1024, 10, 16, 302),)
        os.environ["FQ_MPS_BALANCED_SVD"] = "auto"
        os.environ["FQ_TRITON_MPS_CONTROLLED"] = "1"
        flags = (
            "EXTENDED_PREFIX WIDE_PREFIX HALF_PROJECTION SHARD_PARTIAL_PROJECTION "
            "REFINE_PROJECTION NARROW_JACOBI CONTROLLED_PROJECTION COMPACT_GATES "
            "PACKED_SITES BUCKET_GRAPHS EDGE_GRAPHS GRAM_GRAPHS FULL_BALANCE "
            "BATCH_SINGLE_EIGH PROJECTION_GRAPHS GROUPED_RESIDUAL"
        )
        for key in flags.split():
            os.environ["FQ_MPS_" + key] = "1"
    if exact:
        cases = ((1024, 10, 32, 302),)
        os.environ["FQ_MPS_EXPANSION_BUCKETS"] = "1"
    if polar:
        cases = ((512, 10, 32, 302),)
        order = ("nccl", "pull", "push", "push", "pull", "nccl")
        for key in ("POLAR_SWEEP", "LONG_POLAR", "EXPANSION_BUCKETS"):
            os.environ["FQ_MPS_" + key] = "1"
    if delayed:
        order = ("nccl", "push", "async", "async", "push", "nccl")
        os.environ["FQ_MPS_EXPANSION_GRAPHS"] = "1"
        os.environ["FQ_MPS_BOUNDARY_TRIAL"] = str(int(forecast))
    if early:
        os.environ["FQ_MPS_EARLY_TRANSFER"] = "1"
    if pipeline:
        os.environ["FQ_MPS_POLAR_PIPELINE"] = "1"
    bridge = None
    try:
        if cross:
            order = bridge_order(writes)
            bridge = open_bridge(fx, width, device)
        for spec in cases:
            for index, mode in enumerate(order):
                seed = spec[-1] ^ int(trial and index >= len(order) // 2)
                case = Case("brickwork", *spec[:3], seed)
                local_mode = BRIDGE[mode].local if cross else mode
                kernel = fused if trial or local_mode == "fused" else transfer
                deferred = local_mode == "async"
                if local_mode in ("push", "async"):
                    kernel = push
                before = epochs.copy()
                start = sum(epochs.values())
                if cross:
                    exchange = select_exchange(mode, route, bridge)
                else:
                    exchange = (
                        route
                        if mode in ("hybrid", "fused", "pull", "push", "async")
                        else None
                    )
                if writes:
                    protocol = "nccl"
                    if local_mode != "nccl":
                        protocol = (
                            "pull"
                            if kernel is fused
                            else ("async" if deferred else "push")
                        )
                with (
                    _reuse_forward_reports() if delayed else nullcontext(),
                    _forward_report_stats(packed=True) if trial else nullcontext(),
                    _reuse_forward_schedule() if trial else nullcontext(),
                ):
                    row = measure(
                        case,
                        device,
                        27 if trial else (1 if mode == "prime" else 9),
                        weighted=True,
                        waves=True,
                        inward=True,
                        stream_ordered=True,
                        local_exchange=exchange,
                        exact_controls=trial,
                        overlap=trial and mode != "scheduled",
                        check_cuquantum=trial,
                        verify_replays=writes,
                        cuq_double=exact,
                        balanced_reference=True,
                        frozen_inputs=frozen,
                        stagger_cuts=True,
                        cost_floor=0.35,
                        edge_sites=16 if pipeline else 0,
                    )
                if delayed or writes:
                    drain()
                calls = torch.tensor(sum(epochs.values()) - start, device=device)
                dist.all_reduce(calls)
                if writes:
                    local_calls = all_gather_json(
                        dict(
                            protocol=protocol,
                            calls={str(p): epochs[p] - before[p] for p in peers},
                        )
                    )
                if cross:
                    counters = all_gather_json(
                        bridge.counters if bridge else [0, 0, 0, 0]
                    )
                    if row is not None:
                        row.update(
                            flagcx_probe_steps=len(PROBE_LENGTHS),
                            flagcx_rank_traffic=counters,
                        )
                if rank == 0:
                    print(
                        "MPS",
                        case.name,
                        mode,
                        row["passed"],
                        row["median_ms"],
                        calls.item(),
                        flush=True,
                    )
                    row.update(
                        planned_transport=mode,
                        early_transfer=early,
                        link_checks_per_edge=(
                            96 if delayed or writes else 64 if polar else 32
                        ),
                        acknowledgements_checked=delayed or writes,
                        all_rank_tle_calls=calls.item(),
                        diagnostic_only=True,
                        window_bytes_per_rank=x.numel() * x.element_size(),
                    )
                    if writes:
                        row.update(
                            local_rank_transfers=local_calls,
                            bridge_writes=True,
                        )
                    out.append(row)
                    output.write_text(json.dumps(out))
                ok = torch.tensor(1 if rank or row["passed"] else 0, device=device)
                dist.broadcast(ok, src=0)
                if not ok.item():
                    raise ValueError("MPS accuracy or ownership failed")
    finally:
        try:
            if bridge is not None:
                bridge.close()
        finally:
            tle.cleanup_communicator()


if __name__ == "__main__":
    main()
