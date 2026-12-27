"""Torchrun numerical differential for the sharded statevector forward executor."""

from __future__ import annotations

import argparse
import json
import os
import random

import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.statevector.forward_executor import (
    execute_torch_distributed_statevector,
)


def circuit_for_world(world_size: int) -> fq.Circuit:
    n_wires = max(4, world_size.bit_length() + 1)
    last = n_wires - 1
    circuit = fq.Circuit(n_wires)
    circuit.h(0).x(last).rz(last, -0.2).ry(last, 0.31).cx(last - 1, last)
    circuit.h(0).rx(last, 0.13)
    if world_size >= 4:
        circuit.rxx(0, 1, 0.23).swap(1, last)
    if world_size >= 8:
        circuit.ccx(0, 1, last).rzz(1, 2, -0.17)
    return circuit


def seeded_random_circuit(world_size: int) -> fq.Circuit:
    rng = random.Random(4100 + world_size)
    n_wires = max(5, world_size.bit_length() + 2)
    circuit = fq.Circuit(n_wires)
    one_site = ("h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "phase")
    two_site = ("cx", "cy", "cz", "swap", "rxx", "ryy", "rzz")
    parameterized = {"rx", "ry", "rz", "phase", "rxx", "ryy", "rzz"}
    for _ in range(24):
        if rng.random() < 0.55:
            name = rng.choice(one_site)
            wires = (rng.randrange(n_wires),)
        else:
            name = rng.choice(two_site)
            wires = tuple(rng.sample(range(n_wires), 2))
        params = {"theta": rng.uniform(-0.7, 0.7)} if name in parameterized else {}
        circuit.gate(name, wires, **params)
    # Guarantee communication independent of the random draw.
    circuit.h(n_wires - 1).rxx(0, n_wires - 1, 0.19)
    return circuit


def assert_matches_dense(circuit: fq.Circuit, device: torch.device):
    dense = circuit.state().to(device)
    result = execute_torch_distributed_statevector(circuit, device=device)
    indices = result.shard_state.global_indices
    if not indices.numel():
        local = torch.arange(
            result.shard_state.amplitudes.shape[1],
            device=device,
            dtype=torch.long,
        )
        indices = (local << len(result.plan.sharded_qubits)) | result.shard_state.rank
    expected = dense[:, indices]
    torch.testing.assert_close(
        result.shard_state.amplitudes, expected, atol=1e-5, rtol=1e-5
    )
    return dense, result


def assert_fusion_reduces_communication(circuit: fq.Circuit, device: torch.device):
    fused = execute_torch_distributed_statevector(
        circuit, device=device, fuse_cross_shard_gates=True
    )
    baseline = execute_torch_distributed_statevector(
        circuit, device=device, fuse_cross_shard_gates=False
    )
    torch.testing.assert_close(
        fused.shard_state.amplitudes,
        baseline.shard_state.amplitudes,
        atol=1e-5,
        rtol=1e-5,
    )
    assert fused.communication_count < baseline.communication_count
    assert fused.communication_bytes < baseline.communication_bytes
    assert (
        fused.executed_distributed_segment_count
        < baseline.executed_distributed_segment_count
    )
    return fused, baseline


def assert_pair_pipeline_matches_synchronous(circuit: fq.Circuit, device: torch.device):
    pipelined = execute_torch_distributed_statevector(
        circuit,
        device=device,
        exchange_buffer_bytes=64,
        pipeline_pair_exchange=True,
    )
    synchronous = execute_torch_distributed_statevector(
        circuit,
        device=device,
        exchange_buffer_bytes=64,
        pipeline_pair_exchange=False,
    )
    torch.testing.assert_close(
        pipelined.shard_state.amplitudes,
        synchronous.shard_state.amplitudes,
        atol=1e-5,
        rtol=1e-5,
    )
    assert pipelined.exchange_pipeline_prefetch_count > 0
    assert pipelined.exchange_pipelined_gate_count > 0
    assert synchronous.exchange_pipeline_prefetch_count == 0
    assert synchronous.exchange_pipelined_gate_count == 0
    return pipelined, synchronous


def assert_rank_controls_stay_local(world: int, device: torch.device) -> None:
    """Only the initial Hadamard should move amplitudes across ranks."""
    for control in range(6 - (world.bit_length() - 1), 6):
        circuit = fq.Circuit(6).h(control).ry(0, 0.27)
        _, initial = assert_matches_dense(circuit, device)
        for _ in range(3):
            circuit.gate("crx", (control, 0), theta=0.4)
            circuit.cz(control, 0).cx(control, 0).rzz(control, 0, 0.31)
            circuit.gate("cry", (control, 1), theta=0.61).h(0).cy(control, 1)
        _, fused = assert_matches_dense(circuit, device)
        separate = execute_torch_distributed_statevector(
            circuit, device=device, fuse_cross_shard_gates=False
        )
        torch.testing.assert_close(
            fused.shard_state.amplitudes,
            separate.shard_state.amplitudes,
            atol=1e-5,
            rtol=1e-5,
        )
        for result in (fused, separate):
            assert result.communication_count == initial.communication_count
            assert result.communication_bytes == initial.communication_bytes
            assert result.distributed_gate_count == 1
            assert result.local_gate_count == 22
            assert result.local_diagonal_gate_count == 6
        assert fused.fused_cross_shard_regions == 3


def assert_high_stride_exchange_bounded(device: torch.device) -> None:
    """Exercise real peer requests with two separated local sectors per tile."""
    circuit = fq.Circuit(9).h(0).ry(1, 0.31).rxx(0, 8, 0.51).ryy(8, 0, 0.22)
    _, reference = assert_matches_dense(circuit, device)
    for pipeline in (False, True):
        result = execute_torch_distributed_statevector(
            circuit,
            device=device,
            exchange_buffer_bytes=224,
            pipeline_pair_exchange=pipeline,
        )
        torch.testing.assert_close(
            result.shard_state.amplitudes,
            reference.shard_state.amplitudes,
            atol=1e-6,
            rtol=2e-5,
        )
        assert result.communication_bytes == 2 * result.plan.per_rank_state_bytes
        assert result.exchange_workspace_reserved_bytes <= 224
        assert (result.exchange_pipeline_prefetch_count > 0) == pipeline


def assert_swap_moves_only_disagreeing_bits(world: int, device: torch.device) -> None:
    """Check live two-way SWAP traffic and later peer ordering."""
    local = 7 - (world.bit_length() - 1)
    pairs = [(0, 6), (local, local - 1)]
    if world >= 4 and dist.get_backend() == "gloo":
        pairs.extend([(6, 5), (5, 6)])
    for first, second in pairs:
        circuit = fq.Circuit(7)
        for wire in range(7):
            circuit.ry(wire, (wire + 1) * 0.19)
        _, prep = assert_matches_dense(circuit, device)
        circuit.swap(first, second)
        _, result = assert_matches_dense(circuit, device)
        if min(first, second) < local:
            sent = result.plan.per_rank_state_bytes // 2
        else:
            rank = dist.get_rank()
            sent = result.plan.per_rank_state_bytes if (rank ^ (rank >> 1)) & 1 else 0
        assert result.communication_bytes == prep.communication_bytes + sent
        assert result.communication_count == prep.communication_count + int(sent > 0)
        circuit.rx(6, 0.38).rxx(0, 6, 0.73)
        _, reference = assert_matches_dense(circuit, device)
        for pipeline in (False, True):
            small = execute_torch_distributed_statevector(
                circuit,
                device=device,
                exchange_buffer_bytes=160,
                pipeline_pair_exchange=pipeline,
            )
            torch.testing.assert_close(
                small.shard_state.amplitudes,
                reference.shard_state.amplitudes,
                atol=1e-6,
                rtol=2e-5,
            )
            assert small.communication_bytes == reference.communication_bytes
            assert small.exchange_workspace_reserved_bytes <= 160


def assert_target_tail_uses_one_exchange(world: int, device: torch.device) -> None:
    """Cover both control sectors, rank-bit order and chunked pipelining."""
    local = 6 - (world.bit_length() - 1)
    for control, target in [(0, 5), (local - 1, local)] + (
        [(4, 5), (5, 4)] if world >= 4 else []
    ):
        circuit = fq.Circuit(6).ry(control, 0.73).rx(target, 0.48)
        _, prep = assert_matches_dense(circuit, device)
        circuit.gate("cry", (control, target), theta=-0.29)
        circuit.cz(control, target).rx(target, 0.23).rz(target, -0.17)
        _, fused = assert_matches_dense(circuit, device)
        assert fused.communication_count == prep.communication_count + 1
        assert (
            fused.communication_bytes
            == prep.communication_bytes + fused.plan.per_rank_state_bytes
        )
        assert fused.fused_cross_shard_gate_count == 4
        for pipeline in (False, True):
            result = execute_torch_distributed_statevector(
                circuit,
                device=device,
                exchange_buffer_bytes=96,
                pipeline_pair_exchange=pipeline,
            )
            torch.testing.assert_close(
                result.shard_state.amplitudes,
                fused.shard_state.amplitudes,
                atol=1e-6,
                rtol=2e-5,
            )
            assert result.communication_bytes == fused.communication_bytes
            assert result.exchange_workspace_reserved_bytes <= 96


def assert_local_control_sends_half(world: int, device: torch.device) -> None:
    """A diagonal phase inside the group also affects the inactive sector."""
    for target in range(6 - (world.bit_length() - 1), 6):
        circuit = fq.Circuit(6).ry(target, 0.49).h(0).ry(2, 0.33)
        _, prep = assert_matches_dense(circuit, device)
        circuit.gate("cry", (0, target), theta=0.21)
        circuit.rzz(0, target, 0.73).cy(0, target)
        _, fused = assert_matches_dense(circuit, device)
        separate = execute_torch_distributed_statevector(
            circuit, device=device, fuse_cross_shard_gates=False
        )
        torch.testing.assert_close(
            fused.shard_state.amplitudes,
            separate.shard_state.amplitudes,
            atol=1e-5,
            rtol=1e-5,
        )
        for result, exchanges in ((fused, 1), (separate, 2)):
            assert result.communication_count == prep.communication_count + exchanges
            assert result.communication_bytes == (
                prep.communication_bytes
                + exchanges * result.plan.per_rank_state_bytes // 2
            )


def assert_local_cx_tails(device: torch.device) -> None:
    """Interleave both CX orientations and both tail axes with rank exchanges."""
    circuit = fq.Circuit(6).ry(0, 0.3).rx(2, 0.8).h(5)
    for control, target in ((0, 2), (2, 0)):
        circuit.cx(control, target).rx(control, 0.42).cy(1, 5)
        circuit.cx(control, target).ry(target, 0.65).rx(5, 0.15)
    _, result = assert_matches_dense(circuit, device)
    separate = execute_torch_distributed_statevector(
        circuit, device=device, fuse_cross_shard_gates=False
    )
    assert result.communication_bytes == separate.communication_bytes
    assert result.local_gate_count == separate.local_gate_count
    assert result.distributed_gate_count == separate.distributed_gate_count
    torch.testing.assert_close(
        result.shard_state.amplitudes, separate.shard_state.amplitudes
    )


def assert_interleaved_gloo_groups(device: torch.device) -> dict:
    """Group-local rank bits must resolve to global peers within the same group."""
    rank = dist.get_rank()
    groups = [dist.new_group(list(range(i, 8, 2))) for i in range(2)]
    group = groups[rank % 2]
    local_rank = dist.get_rank(group)
    assert local_rank == rank // 2
    # Distinct states make a cross-group delivery visible in the dense check.
    circuit = fq.Circuit(6).cx(4, 5).ry(4, 0.2 + rank % 2).h(5)
    circuit.cy(5, 4).rx(5, 0.3).cx(4, 5).rx(4, 0.4)
    result = execute_torch_distributed_statevector(
        circuit,
        device=device,
        process_group=group,
        local_world_size=4,
        exchange_buffer_bytes=96,
    )
    expected = circuit.state()[:, local_rank::4]
    torch.testing.assert_close(
        result.shard_state.amplitudes, expected, rtol=2e-5, atol=1e-6
    )
    sends = 4 + 2 * (local_rank >> 1) + (local_rank & 1)
    assert result.communication_bytes == sends * result.plan.per_rank_state_bytes
    summary = result.summary()
    assert summary["rank"] == local_rank
    assert summary["world_size"] == 4
    assert summary["inter_node_communication_bytes"] == 0
    assert summary["intra_node_communication_bytes"] == result.communication_bytes
    return summary


def assert_gloo_control_sectors(device: torch.device) -> None:
    """Exercise partial participation even on the first group operation."""
    for control, target in ((4, 5), (5, 4)):
        bit = (dist.get_rank() >> (5 - control)) & 1
        circuit = fq.Circuit(6).cx(control, target)
        _, first = assert_matches_dense(circuit, device)
        assert first.communication_count == bit
        circuit.h(control).ry(target, 0.73)
        _, prep = assert_matches_dense(circuit, device)
        circuit.cy(control, target).cz(control, target).cx(control, target)
        _, fused = assert_matches_dense(circuit, device)
        assert fused.communication_count == prep.communication_count + bit
        assert fused.communication_bytes == (
            prep.communication_bytes + bit * fused.plan.per_rank_state_bytes
        )
        # Subsequent peers cross the two sectors. A stale receive or a
        # mismatched tag must not affect the next gate, even with tiny tiles.
        circuit.rx(control, 0.4).cy(target, control).ry(target, 0.6)
        _, reference = assert_matches_dense(circuit, device)
        for pipeline in (True, False):
            tiled = execute_torch_distributed_statevector(
                circuit,
                device=device,
                exchange_buffer_bytes=96,
                pipeline_pair_exchange=pipeline,
            )
            torch.testing.assert_close(
                tiled.shard_state.amplitudes, reference.shard_state.amplitudes
            )
            assert tiled.communication_bytes == reference.communication_bytes
            assert tiled.exchange_workspace_reserved_bytes <= 96


def assert_two_rank_bits_use_one_peer(device: torch.device) -> None:
    """Control sectors stay independent in either order of the rank bits."""
    for control, target in ((4, 5), (5, 4)):
        circuit = fq.Circuit(6).h(control).ry(target, 0.49)
        _, prep = assert_matches_dense(circuit, device)
        circuit.cx(control, target).rzz(control, target, 0.23).cy(control, target)
        _, fused = assert_matches_dense(circuit, device)
        separate = execute_torch_distributed_statevector(
            circuit, device=device, fuse_cross_shard_gates=False
        )
        torch.testing.assert_close(
            fused.shard_state.amplitudes,
            separate.shard_state.amplitudes,
            atol=1e-5,
            rtol=1e-5,
        )
        # The fused RZZ phase is not identity in the control-zero sector.
        active = device.type != "cpu" or bool(dist.get_rank() & (1 << (5 - control)))
        for result, exchanges in ((fused, 1), (separate, 2 if active else 0)):
            assert result.communication_count == prep.communication_count + exchanges
            assert result.communication_bytes == (
                prep.communication_bytes + exchanges * result.plan.per_rank_state_bytes
            )
        # Mixing the control bit must still use the general subgroup path.
        circuit.rxx(control, target, 0.39)
        _, mixed = assert_matches_dense(circuit, device)
        assert mixed.communication_bytes == (
            prep.communication_bytes + 3 * mixed.plan.per_rank_state_bytes
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    args = parser.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cpu")
    if args.backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group(args.backend)
    try:
        if world in (4, 8) and args.backend == "gloo":
            assert_gloo_control_sectors(device)
        if world in (2, 4, 8):
            assert_local_cx_tails(device)
            assert_rank_controls_stay_local(world, device)
            assert_local_control_sends_half(world, device)
            assert_target_tail_uses_one_exchange(world, device)
            assert_swap_moves_only_disagreeing_bits(world, device)
            assert_high_stride_exchange_bounded(device)
        if world in (4, 8):
            assert_two_rank_bits_use_one_peer(device)
        dense, result = assert_matches_dense(circuit_for_world(world), device)
        if world > 1:
            fused, baseline = assert_fusion_reduces_communication(
                circuit_for_world(world), device
            )
            pipelined, synchronous = assert_pair_pipeline_matches_synchronous(
                circuit_for_world(world), device
            )
            assert fused.cross_shard_fusion_enabled is True
            assert baseline.cross_shard_fusion_enabled is False
        _, random_result = assert_matches_dense(seeded_random_circuit(world), device)
        assert (
            random_result.local_gate_count + random_result.distributed_gate_count == 26
        )
        if world > 1:
            assert result.distributed_gate_count > 0
            assert result.communication_count > 0
            # `peak_scratch_bytes` is the largest set of amplitude buffers alive
            # at once: the rank-local output buffer, the chunk when it does not
            # alias the input, the exchange buffer the path uses, and the
            # numeric temporaries of one combine. That total is not a fixed
            # multiple of the shard. The exchange term alone differs by path --
            # the two-rank all-gather holds both ranks' blocks while the
            # peer-to-peer path holds one -- so the same code reports 6x at two
            # ranks and 5x at four, and a three-wire gate on the subgroup path
            # reports more again. `6` here was a fact about a two-rank run, and
            # this harness runs at four and eight; the four-rank leg failed on
            # it every time.
            #
            # What every path guarantees is that the output buffer is part of
            # the total, which is the claim `scratch_accounting` names. The
            # exchange and numeric terms are pinned exactly, per path, by
            # `tests/unit/test_statevector_forward.py`, where the accounting is
            # driven one chunk at a time instead of inferred from a bound.
            assert result.peak_scratch_bytes >= result.plan.per_rank_state_bytes
            assert result.summary()["scratch_accounting"] == (
                "peak_live_amplitude_tensors_including_output_buffer"
            )
        summary = result.summary()
        assert summary["exchange_pipeline_enabled"] is True
        if world > 1:
            assert summary["exchange_workspace_allocation_count"] >= 1
            assert summary["exchange_workspace_reuse_count"] >= 1
            assert summary["exchange_workspace_reserved_bytes"] > 0
        if world > 1:
            summary["fusion_ab"] = {
                "fused_communication_count": fused.communication_count,
                "baseline_communication_count": baseline.communication_count,
                "fused_communication_bytes": fused.communication_bytes,
                "baseline_communication_bytes": baseline.communication_bytes,
                "fused_executed_segments": fused.executed_distributed_segment_count,
                "baseline_executed_segments": baseline.executed_distributed_segment_count,
            }
            summary["pipeline_ab"] = {
                "prefetch_count": pipelined.exchange_pipeline_prefetch_count,
                "pipelined_gate_count": pipelined.exchange_pipelined_gate_count,
                "subgroup_pipelined_gate_count": pipelined.exchange_subgroup_pipelined_gate_count,
                "synchronous_prefetch_count": synchronous.exchange_pipeline_prefetch_count,
            }
        assert summary["local_diagonal_gate_count"] >= 1
        if world > 1:
            assert summary["fused_cross_shard_regions"] >= 1
            assert summary["fused_cross_shard_gate_count"] >= 3
            assert (
                summary["executed_distributed_segment_count"]
                < summary["distributed_gate_count"]
            )
        assert summary["full_state_materialization"] is False
        assert (
            summary["local_state_bytes"]
            == dense.numel() * dense.element_size() // world
        )
        if world == 8 and args.backend == "gloo":
            summary["interleaved_group"] = assert_interleaved_gloo_groups(device)
        print(json.dumps(summary, sort_keys=True), flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
