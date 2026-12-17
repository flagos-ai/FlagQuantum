"""Run with torchrun on four or eight local CUDA devices."""

import json
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.statevector import (
    execute_torch_distributed_statevector as execute,
)
from flagquantum.runtime.executors.statevector.sharding.execution.cache import recent


def check_joint(device, bits):
    from flagquantum.runtime.executors.statevector.layout import StatevectorLayoutSwap
    from flagquantum.runtime.executors.statevector.sharding.communication.joint import (
        bind_joint,
    )

    rank = dist.get_rank()
    for width in range(2, bits + 1):
        for wires in (tuple(range(width)), (1, 4, 7)[:width]):
            swaps = tuple(
                StatevectorLayoutSwap(0, w, 8 + i, w, 8 + i)
                for i, w in enumerate(wires)
            )
            ids = torch.arange(256, device=device) + rank * 256
            state = ids.to(torch.complex64).view(1, -1)
            sweep = SimpleNamespace(
                rank=rank,
                ir=SimpleNamespace(n_wires=8 + bits),
                plan=SimpleNamespace(rank_address_bits=bits),
                persistent_mapping=list(range(8 + bits)),
                shard_state=SimpleNamespace(amplitudes=state),
                process_group=dist.group.WORLD,
                communication_count=0,
                communication_bytes=0,
                peak_scratch=0,
                layout_send_buffer=torch.empty_like(state[:, :128]),
                layout_receive_buffer=torch.empty_like(state[:, :128]),
            )
            exchange = bind_joint(sweep, swaps)
            assert exchange is not None
            exchange.submit(sweep)
            for i, w in enumerate(wires):
                a, b = 7 - w, 7 + bits - i
                flip = ((ids >> a) ^ (ids >> b)) & 1
                ids ^= (flip << a) | (flip << b)
            torch.testing.assert_close(
                state.flatten(), ids.to(torch.complex64), rtol=0, atol=0
            )
            assert sweep.communication_bytes == 8 * (256 - (256 >> width))


@torch.no_grad()
def check(device):
    n = 24
    size = dist.get_world_size()
    assert size in (4, 8)
    bits = size.bit_length() - 1
    check_joint(device, bits)

    def logical(ir, **kwargs):
        result = execute(ir, device=device, local_world_size=size, **kwargs)
        shard = result.shard_state.amplitudes
        assert shard.numel() == 1 << (n - bits)
        full = torch.empty(1 << n, device=device, dtype=shard.dtype)
        dist.all_gather_single(
            torch.view_as_real(full), torch.view_as_real(shard.flatten())
        )
        axes = [(w + bits) % n for w in result.logical_to_physical_qubits]
        return (
            full.view([2] * n).permute(axes).contiguous().flatten(),
            result.communication_bytes,
        )

    for fan in (True, False):
        circuit = fq.Circuit(n)
        for j in range(4):
            for i in range(n):
                circuit.rx(i, 0.013 * (i + j + 1))
            if fan:
                for i in range(n - 1):
                    circuit.cx(i, n - 1)
            else:
                for i in range(j % 2, n - 1, 2):
                    circuit.cx(i, i + 1)
        ir = circuit.to_ir()
        reference, _ = logical(ir, persistent_qubit_layout=False)
        first, sent = logical(ir)
        if dist.get_rank() == 0:
            recent.entry = None
        replay, again = logical(ir)
        assert sent == again
        assert torch.linalg.vector_norm(first - reference).item() < 1e-4
        torch.testing.assert_close(replay, first)
        prior = recent.entry
        raw = os.environ.get("FQ_STATEVECTOR_RANK_COSTS")
        try:
            os.environ["FQ_STATEVECTOR_RANK_COSTS"] = json.dumps(
                [[5, 150 / (1 + i)] for i in range(bits)]
            )
            placed, _ = logical(ir)
            assert recent.entry is not prior
            assert torch.linalg.vector_norm(placed - reference).item() < 1e-4
        finally:
            if raw is None:
                del os.environ["FQ_STATEVECTOR_RANK_COSTS"]
            else:
                os.environ["FQ_STATEVECTOR_RANK_COSTS"] = raw
        ir.instructions[0].params["theta"] = 0.93
        changed, _ = logical(ir)
        expected, _ = logical(ir, persistent_qubit_layout=False)
        assert torch.linalg.vector_norm(changed - expected).item() < 1e-4


@torch.no_grad()
def check_graph(device):
    from unittest.mock import patch

    from flagquantum.runtime.executors.statevector.sharding.communication.joint import (
        JointExchange,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.graph import (
        distributed_graph_replay,
    )

    size = dist.get_world_size()
    n = 25 + size.bit_length() - 1
    c = fq.Circuit(n)
    for j in range(3):
        for i in range(n):
            c.ry(i, 0.037 * (i + j + 1))
        for i in range(n - 1):
            c.cx(i, n - 1)
    ir = c.to_ir()

    def run():
        return execute(ir, device=device, local_world_size=size)

    with patch.dict(os.environ, {"FQ_STATEVECTOR_JOINT_EXCHANGE": "auto"}):
        os.environ.pop("FQ_STATEVECTOR_RANK_COSTS", None)
        ref = run()
        plan = recent.entry[1].layers.replay
        assert plan.complete and any(
            isinstance(x, JointExchange) for x in plan.exchanges.values()
        )
        with distributed_graph_replay():
            captured = run()
            assert plan.graph is not None and plan.graph.transport is not None
            saved = captured.shard_state.amplitudes.clone()
            with (
                patch(
                    "flagquantum.runtime.executors.statevector.sharding.execution.replay.exchange_buffers",
                    side_effect=AssertionError("unexpected transport allocation"),
                ),
                patch.object(
                    JointExchange,
                    "submit",
                    side_effect=AssertionError("host submission on replay"),
                ),
            ):
                replay = run()
            assert plan.graph_replays == 2
            for result in (captured, replay):
                assert result.communication_bytes == ref.communication_bytes
                assert (
                    result.logical_to_physical_qubits == ref.logical_to_physical_qubits
                )
                torch.testing.assert_close(
                    result.shard_state.amplitudes, ref.shard_state.amplitudes
                )
            assert (
                captured.shard_state.amplitudes.data_ptr()
                != replay.shard_state.amplitudes.data_ptr()
            )
            torch.testing.assert_close(captured.shard_state.amplitudes, saved)
            if dist.get_rank() == 0:
                recent.entry = None
            fallback = run()
            assert plan.graph is None
            torch.testing.assert_close(fallback.shard_state.amplitudes, saved)
            run()
            assert recent.entry[1].layers.replay.graph is not None
        assert recent.entry[1].layers.replay.graph is None
        with distributed_graph_replay(reuse_output=True):
            first = run().shard_state.amplitudes
            again = run().shard_state.amplitudes
            assert again.data_ptr() == first.data_ptr()
            torch.testing.assert_close(again, saved)
            torch.testing.assert_close(captured.shard_state.amplitudes, saved)
        assert recent.entry[1].layers.replay.graph is None
        with patch.dict(os.environ, {"FQ_STATEVECTOR_JOINT_EXCHANGE": "0"}):
            serial = run()
            assert serial.communication_bytes > ref.communication_bytes


if __name__ == "__main__":
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        check(device)
        if os.getenv("FQ_CHECK_MULTIRANK_GRAPH") == "1":
            check_graph(device)
    finally:
        dist.destroy_process_group()
    print("Multi-rank checks passed", flush=True)
