"""Two-rank CUDA check for the distributed forward gate policy.

Launch with torchrun --standalone --nproc-per-node=2. Pass --max-qubits 31
to exercise the largest eligible shard (8 GiB per rank).
"""

import argparse
import math
import os
from unittest.mock import patch

import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.statevector import (
    execute_torch_distributed_statevector,
)


def _check_replay(device: torch.device) -> None:
    from flagquantum.runtime.executors.statevector.forward_sweep import (
        _ShardedForwardSweep,
    )

    ir = (
        fq.Circuit(22)
        .ry(0, 0.25)
        .rx(7, -0.25)
        .ry(1, 0.45)
        .rx(9, 0.12)
        .cx(0, 1)
        .cx(1, 2)
        .cx(2, 3)
        .cx(3, 4)
        .to_ir()
    )

    def run():
        return execute_torch_distributed_statevector(ir, device=device)

    first = run()
    original = first.shard_state.amplitudes.clone()
    features = {
        d["feature"] for d in first.kernel_dispatch_evidence.summary()["decisions"]
    }
    assert {"local_1q_block_4", "local_cx_segment"} <= features
    with patch.object(
        _ShardedForwardSweep, "_prepare", side_effect=AssertionError("cache miss")
    ):
        second = run()
    assert (
        first.shard_state.amplitudes.data_ptr()
        != second.shard_state.amplitudes.data_ptr()
    )
    torch.testing.assert_close(original, second.shard_state.amplitudes)
    ir.instructions[0].params["theta"] = 1.25
    changed = run()
    with patch.dict(
        os.environ,
        {"FQ_STATEVECTOR_SHARD_FUSION": "0", "FQ_STATEVECTOR_PLAN_CACHE": "0"},
    ):
        reference = run()
    torch.testing.assert_close(
        changed.shard_state.amplitudes,
        reference.shard_state.amplitudes,
        atol=2e-6,
        rtol=2e-5,
    )
    torch.testing.assert_close(first.shard_state.amplitudes, original)
    if dist.get_rank() == 0:
        assert not torch.equal(original, changed.shard_state.amplitudes)


def _check_placement(device: torch.device) -> None:
    ir = fq.Circuit(22).ry(21, 0.37).cx(0, 21).to_ir()
    auto = execute_torch_distributed_statevector(ir, device=device)
    assert auto.qubit_layout == "communication_aware" and auto.communication_bytes == 0
    assert auto.logical_to_physical_qubits[21] != 21
    manual = execute_torch_distributed_statevector(
        ir, device=device, persistent_qubit_layout=False
    )
    assert manual.qubit_layout == "canonical" and manual.communication_bytes > 0
    with patch.dict(os.environ, {"FQ_STATEVECTOR_AUTO_LAYOUT": "0"}):
        disabled = execute_torch_distributed_statevector(ir, device=device)
    assert disabled.qubit_layout == "canonical"
    torch.testing.assert_close(
        manual.shard_state.amplitudes, disabled.shard_state.amplitudes
    )


def _check_pipeline(device: torch.device) -> None:
    circuit = fq.Circuit(27)
    for wire in range(27):
        circuit.ry(wire, 0.1 + wire * 0.03)
    ir = circuit.to_ir()
    serial = execute_torch_distributed_statevector(
        ir, device=device, pipeline_pair_exchange=False
    )
    with patch.dict(os.environ, {"FQ_STATEVECTOR_OVERLAP_TRANSPOSE": "1"}):
        parallel = execute_torch_distributed_statevector(ir, device=device)
    assert serial.exchange_pipeline_prefetch_count == 0
    assert parallel.exchange_pipeline_prefetch_count > 0
    assert parallel.communication_count > serial.communication_count
    assert parallel.communication_bytes == serial.communication_bytes == 256 << 20
    assert serial.logical_to_physical_qubits == parallel.logical_to_physical_qubits
    torch.testing.assert_close(
        serial.shard_state.amplitudes, parallel.shard_state.amplitudes
    )


def _check_layers(device: torch.device) -> None:
    for ir, feature in (
        (
            fq.Circuit(22).ry(0, 0.3).rx(9, 0.5).cx(9, 0).ry(20, 0.4).cx(0, 20).to_ir(),
            "local_rotation_cx",
        ),
        (
            fq.Circuit(22).ry(0, 0.4).rx(20, 0.3).rz(0, 0.1).ry(20, 0.6).to_ir(),
            "local_multilayer",
        ),
        (
            fq.Circuit(22)
            .ry(20, 0.7)
            .rx(0, 0.2)
            .cx(20, 0)
            .rz(0, 0.3)
            .cx(0, 20)
            .to_ir(),
            "local_rotation_cx",
        ),
        (
            fq.Circuit(22)
            .ry(0, 0.4)
            .rx(20, 0.3)
            .cx(20, 0)
            .cx(0, 2)
            .cx(2, 3)
            .cx(3, 20)
            .rx(0, 0.4)
            .ry(2, 0.2)
            .to_ir(),
            "local_cx_rotation",
        ),
    ):
        for angle in [0.4, 0.4, -0.72]:
            ir.instructions[0].params["theta"] = angle
            actual = execute_torch_distributed_statevector(ir, device=device)
            assert actual.local_gate_count == len(ir.instructions)
            assert feature in {
                d["feature"]
                for d in actual.kernel_dispatch_evidence.summary()["decisions"]
            }
            with patch.dict(
                os.environ,
                {
                    "FQ_STATEVECTOR_SHARD_LAYERS": "0",
                    "FQ_STATEVECTOR_SHARD_ROTATION_CX": "0",
                },
            ):
                reference = execute_torch_distributed_statevector(ir, device=device)
            torch.testing.assert_close(
                actual.shard_state.amplitudes,
                reference.shard_state.amplitudes,
                atol=2e-6,
                rtol=2e-5,
            )


def _check_tiles(device: torch.device) -> None:
    for width in (6, 7, 8):
        wires = (20, 3, 18, 7, 6, 12, 13, 0)[:width]
        program = fq.Circuit(22)
        for i, w in enumerate(wires):
            program.ry(w, 0.31 + i / 8).rx(w, 0.13 - i / 9)
        for a, b in zip(wires[::2], wires[1::2], strict=False):
            program.cx(b, a)
        ir = program.to_ir()
        for angle in (0.31, 0.31, -0.53):
            ir.instructions[0].params["theta"] = angle
            actual = execute_torch_distributed_statevector(ir, device=device)
            assert actual.local_gate_count == len(ir.instructions)
            assert f"local_factor_tile_{width}" in {
                d["feature"]
                for d in actual.kernel_dispatch_evidence.summary()["decisions"]
            }
            with patch.dict(os.environ, {"FQ_STATEVECTOR_SHARD_FUSION": "0"}):
                reference = execute_torch_distributed_statevector(ir, device=device)
            torch.testing.assert_close(
                actual.shard_state.amplitudes,
                reference.shard_state.amplitudes,
                atol=2e-6,
                rtol=2e-5,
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
        _check_replay(device)
        _check_layers(device)
        _check_tiles(device)
        _check_placement(device)
        if args.max_qubits >= 27:
            _check_pipeline(device)
        for n in range(22, args.max_qubits + 1):
            # Flip the highest local bit, then use it as a control on the lowest.
            program = fq.Circuit(n).x(0).ry(n - 2, 0.5).cx(0, n - 2)
            # Exercise the independent P3 kernels even when P7 could merge them.
            with patch.dict(os.environ, {"FQ_STATEVECTOR_SHARD_ROTATION_CX": "0"}):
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
            assert (
                selected["local_1q_block_2"] == "triton"
                and selected["local_cx"] == "triton"
            )
            if dist.get_rank() == 0:
                assert torch.count_nonzero(state).item() == 2
                offset = 1 << (n - 2)
                expected = torch.tensor(
                    [math.sin(0.25), math.cos(0.25)], dtype=state.dtype, device=device
                )
                torch.testing.assert_close(state[offset : offset + 2], expected)
            else:
                assert torch.count_nonzero(state).item() == 0
            del state, result
            fused = execute_torch_distributed_statevector(
                program, device=device, persistent_qubit_layout=True
            )
            assert "local_rotation_cx" in {
                d["feature"]
                for d in fused.kernel_dispatch_evidence.summary()["decisions"]
            }
            state = fused.shard_state.amplitudes.flatten()
            if dist.get_rank() == 0:
                assert torch.count_nonzero(state).item() == 2
                torch.testing.assert_close(state[offset : offset + 2], expected)
            else:
                assert torch.count_nonzero(state).item() == 0
            del state, fused
            if dist.get_rank() == 0:
                print(f"{n} qubits passed", flush=True)
        dist.barrier(device_ids=[device.index])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
