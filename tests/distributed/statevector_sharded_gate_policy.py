"""Two-rank CUDA check for the distributed forward gate policy.

Launch with torchrun --standalone --nproc-per-node=2. Pass --max-qubits 31
to exercise the largest eligible shard (8 GiB per rank).
"""

import argparse
import math
import os

import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.statevector import (
    execute_torch_distributed_statevector,
)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-qubits", type=int, default=27, choices=range(22, 32))
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        assert dist.get_world_size() == 2
        for n in range(22, args.max_qubits + 1):
            # Flip the highest local bit, then use it as a control on the lowest.
            program = fq.Circuit(n).x(0).ry(n - 2, 0.5).cx(0, n - 2)
            result = execute_torch_distributed_statevector(
                program, device=device, persistent_qubit_layout=True
            )
            state = result.shard_state.amplitudes.flatten()
            assert state.numel() == 1 << (n - 1)
            assert result.communication_bytes == 0
            selected = {
                d["feature"]: d["selected"]
                for d in result.kernel_dispatch_evidence.summary()["decisions"]
            }
            assert selected["local_1q"] == "triton" and selected["local_cx"] == "triton"
            if dist.get_rank() == 0:
                assert torch.count_nonzero(state).item() == 2
                offset = 1 << (n - 2)
                expected = torch.tensor(
                    [math.sin(0.25), math.cos(0.25)], dtype=state.dtype, device=device
                )
                torch.testing.assert_close(state[offset : offset + 2], expected)
                print(f"{n} qubits passed", flush=True)
            else:
                assert torch.count_nonzero(state).item() == 0
            del state, result
        dist.barrier(device_ids=[device.index])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
