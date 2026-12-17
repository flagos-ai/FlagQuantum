"""Two NCCL workers with verified shard artifacts. Run with torchrun."""

import os
from unittest.mock import patch

import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.statevector import (
    execute_torch_distributed_statevector as execute,
)
from flagquantum.runtime.executors.statevector.forward_cache import recent
from flagquantum.runtime.executors.statevector.shard_graph import (
    distributed_graph_replay,
)


@torch.no_grad()
def check(device: torch.device) -> None:
    c = fq.Circuit(22)
    for j in range(4):
        for i in range(22):
            c.ry(i, (1 + i + j) * 0.037)
        for i in range(21):
            c.cx(i, 21)
    ir = c.to_ir()

    def run():
        return execute(ir, device=device, local_world_size=2)

    ref = run()
    assert ref.communication_bytes > 0
    with distributed_graph_replay():
        captured = run()
        plan = recent.entry[1].layers.replay
        assert plan.graph is not None and plan.graph_replays == 1
        saved = captured.shard_state.amplitudes.clone()
        with distributed_graph_replay():
            replayed = run()
        assert plan.graph_replays == 2
        assert (
            captured.shard_state.amplitudes.data_ptr()
            != replayed.shard_state.amplitudes.data_ptr()
        )
        for result in (captured, replayed):
            torch.testing.assert_close(
                result.shard_state.amplitudes, ref.shard_state.amplitudes
            )
            assert result.logical_to_physical_qubits == ref.logical_to_physical_qubits
            assert result.communication_bytes == ref.communication_bytes
            assert result.local_gate_count == ref.local_gate_count
            assert (
                result.kernel_dispatch_evidence.summary()
                == ref.kernel_dispatch_evidence.summary()
            )
        # Only one rank loses the plan. Both must decline graph replay.
        if dist.get_rank() == 0:
            recent.entry = None
        eager = run()
        assert plan.graph is None
        torch.testing.assert_close(eager.shard_state.amplitudes, saved)
        run()
        assert recent.entry[1].layers.replay.graph is not None
        ir.instructions[0].params["theta"] = 1.3
        changed = run()
        assert recent.entry[1].layers.replay.graph is None
        new = run()
        torch.testing.assert_close(
            new.shard_state.amplitudes, changed.shard_state.amplitudes
        )
        assert torch.equal(saved, captured.shard_state.amplitudes)
    assert recent.entry[1].layers.replay.graph is None
    with (
        patch.dict(os.environ, {"FQ_STATEVECTOR_PLAN_CACHE": "0"}),
        distributed_graph_replay(),
    ):
        torch.testing.assert_close(
            run().shard_state.amplitudes, changed.shard_state.amplitudes
        )


if __name__ == "__main__":
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        check(device)
    finally:
        dist.destroy_process_group()
    print("Graph checks and process group teardown passed", flush=True)
