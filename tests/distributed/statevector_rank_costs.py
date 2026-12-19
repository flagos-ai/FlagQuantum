"""Calibrate simultaneous XOR pairs, emitting [microseconds, decimal GB/s]."""

import json
import os
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist


def main() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    size = dist.get_world_size()
    assert size in (4, 8)
    profile = []
    src = torch.full((128 << 20,), rank, device="cuda", dtype=torch.uint8)
    dst = torch.empty_like(src)
    for bit in range(size.bit_length() - 1):
        peer = rank ^ (1 << bit)
        times = []
        for length in (1 << 20, 128 << 20):
            samples = []
            for j in range(12):
                dist.barrier(device_ids=[rank])
                torch.cuda.synchronize()
                start = perf_counter()
                for work in dist.batch_isend_irecv(
                    [
                        dist.P2POp(dist.isend, src[:length], peer),
                        dist.P2POp(dist.irecv, dst[:length], peer),
                    ]
                ):
                    work.wait()
                torch.cuda.synchronize()
                samples.append((perf_counter() - start) * 1e6)
            assert dst[length - 1].item() == peer
            slow = torch.tensor(samples[3:], device="cuda")
            dist.all_reduce(slow, op=dist.ReduceOp.MAX)
            times.append(median(slow.tolist()))
        bandwidth = (127 << 20) / (times[1] - times[0])
        assert bandwidth > 0
        profile.append(
            [
                round(max(0, times[0] - (1 << 20) / bandwidth), 3),
                round(bandwidth / 1000, 3),
            ]
        )
    if not rank:
        print(json.dumps(profile))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
