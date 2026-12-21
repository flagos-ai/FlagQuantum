"""Run with torchrun on 4/8 single-node GPUs or 2x8 GPUs."""

import json
import os
import socket
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.statevector import (
    execute_torch_distributed_statevector as execute,
)
from flagquantum.runtime.executors.statevector.reverse import (
    StatevectorCheckpointPolicy,
    execute_torch_distributed_statevector_reverse,
)
from flagquantum.runtime.executors.statevector.sharding.execution.cache import recent


def _trace(message):
    if os.getenv("FQ_MULTIRANK_TRACE") == "1" and dist.get_rank() == 0:
        print(f"[multirank] {message}", flush=True)


def _local_world_size(size):
    raw = os.environ.get("LOCAL_WORLD_SIZE")
    local = int(raw) if raw is not None else (8 if size == 16 else size)
    expected = 8 if size == 16 else size
    if local != expected:
        raise RuntimeError(
            f"expected local_world_size={expected} for world_size={size}, got {local}"
        )
    return local


def _check_placement(size, local_world_size):
    if size != 16:
        return
    rank = dist.get_rank()
    node_rank = int(os.environ.get("GROUP_RANK", rank // local_world_size))
    if node_rank != rank // local_world_size:
        raise RuntimeError(
            f"rank {rank} reported node {node_rank}, "
            f"expected node {rank // local_world_size}"
        )
    hostnames = [None] * size
    dist.all_gather_object(hostnames, socket.gethostname())
    if len(set(hostnames[:local_world_size])) != 1:
        raise RuntimeError(f"ranks 0..7 are not colocated: {hostnames}")
    if len(set(hostnames[local_world_size:])) != 1:
        raise RuntimeError(f"ranks 8..15 are not colocated: {hostnames}")
    if hostnames[0] == hostnames[local_world_size]:
        raise RuntimeError("both rank groups reported the same hostname")


def _hea_circuit(n, *, layers, seed, device):
    circuit = fq.Circuit(n, device=device, dtype=torch.complex64)
    for layer in range(layers):
        for wire in range(n):
            angle = 0.11 + 0.013 * ((seed + layer * n + wire) % 37)
            circuit.ry(wire, angle)
        edges = (
            [(wire, wire + 1) for wire in range(n - 1)]
            if layer % 2 == 0
            else [(wire + 1, wire) for wire in range(n - 2, -1, -1)]
        )
        for control, target in edges:
            circuit.cx(control, target)
    return circuit


def _parameterized_hea_circuit(n, theta, phi, *, layers, device):
    circuit = fq.Circuit(n, device=device, dtype=torch.complex64)
    for layer in range(layers):
        for wire in range(n):
            circuit.ry(wire, theta if (wire + layer) % 2 == 0 else phi)
        edges = (
            [(wire, wire + 1) for wire in range(n - 1)]
            if layer % 2 == 0
            else [(wire + 1, wire) for wire in range(n - 2, -1, -1)]
        )
        for control, target in edges:
            circuit.cx(control, target)
    return circuit


def _clear_plan_cache():
    recent.entry = None
    dist.barrier()


def _gather_logical_state(result, n_wires, device):
    shard = result.shard_state.amplitudes
    world = dist.get_world_size()
    bits = world.bit_length() - 1
    full = torch.empty(1 << n_wires, dtype=shard.dtype, device=device)
    all_gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
    all_gather(
        torch.view_as_real(full),
        torch.view_as_real(shard.flatten().contiguous()),
    )
    axes = [(wire + bits) % n_wires for wire in result.logical_to_physical_qubits]
    return full.view([2] * n_wires).permute(axes).contiguous().flatten()


def _state_metrics(actual, reference):
    if reference.dtype != actual.dtype:
        reference = reference.to(actual.dtype)
    difference = actual - reference
    max_abs = float(difference.abs().max().item())
    l2 = float(torch.linalg.vector_norm(difference).item())
    reference_norm = float(torch.linalg.vector_norm(reference).item())
    actual_norm = float(torch.linalg.vector_norm(actual).item())
    overlap = torch.vdot(reference, actual)
    fidelity = float(overlap.abs().square().item()) / max(
        reference_norm * reference_norm * actual_norm * actual_norm, 1e-30
    )
    return {
        "max_abs_error": max_abs,
        "relative_l2_error": l2 / max(reference_norm, 1e-30),
        "fidelity": fidelity,
        "passed": max_abs < 2e-3 and abs(actual_norm - 1.0) < 2e-4,
    }


@contextmanager
def _instrument_exchange():
    from flagquantum.runtime.executors.statevector import (
        forward_sweep as forward_sweep_module,
    )
    from flagquantum.runtime.executors.statevector import (
        reverse_adjoint_sweep as reverse_adjoint_sweep_module,
    )
    from flagquantum.runtime.executors.statevector.sharding.communication import (
        hierarchical as hierarchical_module,
    )
    from flagquantum.runtime.executors.statevector.sharding.communication.hierarchical import (
        HierarchicalExchange,
    )

    phase = ["forward"]
    counts = {
        "bind_hierarchical_calls": {"forward": 0, "backward": 0},
        "hierarchical_exchanges": {"forward": 0, "backward": 0},
        "forward_direct_swap_calls": {"forward": 0, "backward": 0},
        "reverse_direct_swap_calls": {"forward": 0, "backward": 0},
        "hierarchical_cross_swap_calls": {"forward": 0, "backward": 0},
        "direct_swap_messages": {"forward": 0, "backward": 0},
    }
    original_bind = hierarchical_module.bind_hierarchical
    original_forward_swap = forward_sweep_module.distributed_swap_rank_local_bits
    original_reverse_swap = (
        reverse_adjoint_sweep_module.distributed_swap_rank_local_bits
    )
    original_hierarchical_swap = hierarchical_module.distributed_swap_rank_local_bits

    def bind_wrapper(sweep, swaps):
        active = phase[0]
        counts["bind_hierarchical_calls"][active] += 1
        exchange = original_bind(sweep, swaps)
        if isinstance(exchange, HierarchicalExchange):
            counts["hierarchical_exchanges"][active] += 1
        return exchange

    def forward_swap_wrapper(*args, **kwargs):
        active = phase[0]
        counts["forward_direct_swap_calls"][active] += 1
        result = original_forward_swap(*args, **kwargs)
        counts["direct_swap_messages"][active] += int(result[1])
        return result

    def reverse_swap_wrapper(*args, **kwargs):
        active = phase[0]
        counts["reverse_direct_swap_calls"][active] += 1
        result = original_reverse_swap(*args, **kwargs)
        counts["direct_swap_messages"][active] += int(result[1])
        return result

    def hierarchical_swap_wrapper(*args, **kwargs):
        active = phase[0]
        counts["hierarchical_cross_swap_calls"][active] += 1
        return original_hierarchical_swap(*args, **kwargs)

    with (
        patch.object(hierarchical_module, "bind_hierarchical", bind_wrapper),
        patch.object(
            forward_sweep_module,
            "distributed_swap_rank_local_bits",
            forward_swap_wrapper,
        ),
        patch.object(
            reverse_adjoint_sweep_module,
            "distributed_swap_rank_local_bits",
            reverse_swap_wrapper,
        ),
        patch.object(
            hierarchical_module,
            "distributed_swap_rank_local_bits",
            hierarchical_swap_wrapper,
        ),
    ):
        yield counts, phase


def _forward_summary(result):
    summary = result.summary()
    return {
        "wire_layout": summary["wire_layout"],
        "communication_count": summary["communication_count"],
        "communication_bytes": summary["communication_bytes"],
        "intra_node_communication_count": summary["intra_node_communication_count"],
        "intra_node_communication_bytes": summary["intra_node_communication_bytes"],
        "inter_node_communication_count": summary["inter_node_communication_count"],
        "inter_node_communication_bytes": summary["inter_node_communication_bytes"],
        "peak_scratch_bytes": summary["peak_scratch_bytes"],
    }


def _reverse_summary(result):
    summary = result.summary()
    keys = (
        "backward_status",
        "backward_communication_count",
        "backward_communication_bytes",
        "backward_intra_node_communication_count",
        "backward_intra_node_communication_bytes",
        "backward_inter_node_communication_count",
        "backward_inter_node_communication_bytes",
        "persistent_layout_swap_count",
        "persistent_layout_swap_bytes",
        "saved_forward_state_reused",
        "backward_uses_full_state_replay",
    )
    return {key: summary[key] for key in keys}


@torch.no_grad()
def check_hierarchical_forward(device):
    from flagquantum.runtime.executors.statevector.sharding.communication.hierarchical import (
        HierarchicalExchange,
    )

    size = dist.get_world_size()
    if size != 16:
        return
    local_world_size = _local_world_size(size)
    n_wires = 24
    circuit = _hea_circuit(
        n_wires,
        layers=4,
        seed=41,
        device=device,
    )

    def run(enabled):
        _clear_plan_cache()
        with (
            patch.dict(
                os.environ,
                {"FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE": "1" if enabled else "0"},
            ),
            _instrument_exchange() as (counts, phase),
        ):
            phase[0] = "forward"
            result = execute(
                circuit,
                device=device,
                local_world_size=local_world_size,
            )
            phase[0] = "idle"
        logical = _gather_logical_state(result, n_wires, device)
        replay = recent.entry[1].layers.replay if recent.entry is not None else None
        replay_info = {
            "available": replay is not None,
            "graph_eligible": (None if replay is None else bool(replay.graph_eligible)),
            "hierarchical_exchange_count": (
                0
                if replay is None
                else sum(
                    isinstance(exchange, HierarchicalExchange)
                    for exchange in replay.exchanges.values()
                )
            ),
        }
        return logical, _forward_summary(result), counts, replay_info

    on_logical, on_summary, on_counts, on_replay = run(True)
    off_logical, off_summary, off_counts, off_replay = run(False)

    on_vs_off = _state_metrics(on_logical, off_logical)
    reference_metrics = [None]
    if dist.get_rank() == 0:
        with torch.no_grad():
            reference = circuit.state(refresh=True).reshape(-1)
        reference_metrics[0] = _state_metrics(on_logical, reference)
        del reference
    dist.broadcast_object_list(reference_metrics, src=0)
    reference_metrics = reference_metrics[0]

    assert on_counts["bind_hierarchical_calls"]["forward"] > 0
    assert on_counts["hierarchical_exchanges"]["forward"] > 0
    assert off_counts["hierarchical_exchanges"]["forward"] == 0
    assert on_vs_off["passed"]
    assert reference_metrics["passed"]
    if on_replay["available"]:
        assert on_replay["hierarchical_exchange_count"] > 0
        assert on_replay["graph_eligible"] is True
    if off_replay["available"]:
        assert off_replay["hierarchical_exchange_count"] == 0

    payload = {
        "n_wires": n_wires,
        "layers": 4,
        "seed": 41,
        "on": {
            "summary": on_summary,
            "counts": on_counts,
            "replay": on_replay,
        },
        "off": {
            "summary": off_summary,
            "counts": off_counts,
            "replay": off_replay,
        },
        "on_vs_off": on_vs_off,
        "single_gpu_reference_vs_on": reference_metrics,
    }
    if dist.get_rank() == 0:
        print(
            "[hierarchical-forward] " + json.dumps(payload, sort_keys=True),
            flush=True,
        )
    del on_logical, off_logical
    dist.barrier()


@torch.no_grad()
def check_hierarchical_graph(device):
    from flagquantum.runtime.executors.statevector.sharding.communication.hierarchical import (
        HierarchicalExchange,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        graph as graph_module,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        replay as replay_module,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.graph import (
        distributed_graph_replay,
    )
    from flagquantum.simulation.statevector.triton.sharding import replay_identity

    size = dist.get_world_size()
    if size != 16:
        return
    if replay_identity(device) is None:
        if dist.get_rank() == 0:
            print(
                "[hierarchical-graph] skip: "
                "replay artifacts are unavailable on this device/toolchain",
                flush=True,
            )
        return

    local_world_size = _local_world_size(size)
    n_wires = 24
    circuit = _hea_circuit(n_wires, layers=4, seed=41, device=device)

    _clear_plan_cache()
    with patch.dict(os.environ, {"FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE": "1"}):
        reference = execute(
            circuit,
            device=device,
            local_world_size=local_world_size,
        )
        plan = recent.entry[1].layers.replay if recent.entry is not None else None
        assert plan is not None
        assert plan.complete and plan.graph_eligible
        assert any(
            isinstance(exchange, HierarchicalExchange)
            for exchange in plan.exchanges.values()
        )
        assert plan.graph is None
        reference_state = reference.shard_state.amplitudes.clone()
        reference_bytes = reference.communication_bytes
        reference_mapping = reference.logical_to_physical_qubits

        with distributed_graph_replay():
            captured = execute(
                circuit,
                device=device,
                local_world_size=local_world_size,
            )
            graph = plan.graph
            assert graph is not None
            assert graph.hierarchical_transport is not None
            assert plan.graph_replays == 1
            captured_state = captured.shard_state.amplitudes.clone()

            with (
                patch.object(
                    HierarchicalExchange,
                    "submit",
                    side_effect=AssertionError(
                        "host submission on hierarchical replay"
                    ),
                ),
                patch.object(
                    graph_module,
                    "_needs_hierarchical_storage",
                    side_effect=AssertionError("unexpected hierarchical allocation"),
                ),
                patch.object(
                    replay_module,
                    "exchange_buffers",
                    side_effect=AssertionError("unexpected transport allocation"),
                ),
            ):
                replayed = execute(
                    circuit,
                    device=device,
                    local_world_size=local_world_size,
                )

            assert plan.graph_replays == 2
            assert plan.graph is graph
            for result in (captured, replayed):
                assert result.communication_bytes == reference_bytes
                assert result.logical_to_physical_qubits == reference_mapping
                torch.testing.assert_close(
                    result.shard_state.amplitudes,
                    reference_state,
                )
            assert (
                captured.shard_state.amplitudes.data_ptr()
                != replayed.shard_state.amplitudes.data_ptr()
            )
            torch.testing.assert_close(
                captured.shard_state.amplitudes,
                captured_state,
            )
            payload = {
                "n_wires": n_wires,
                "layers": 4,
                "seed": 41,
                "graph_eligible": bool(plan.graph_eligible),
                "hierarchical_exchange_count": sum(
                    isinstance(exchange, HierarchicalExchange)
                    for exchange in plan.exchanges.values()
                ),
                "graph_replays": int(plan.graph_replays),
                "hierarchical_transport": graph.hierarchical_transport is not None,
                "communication_bytes": reference_bytes,
            }
        assert plan.graph is None

        fallback = execute(
            circuit,
            device=device,
            local_world_size=local_world_size,
        )
        assert plan.graph is None
        torch.testing.assert_close(
            fallback.shard_state.amplitudes,
            reference_state,
        )

    if dist.get_rank() == 0:
        print(
            "[hierarchical-graph] " + json.dumps(payload, sort_keys=True),
            flush=True,
        )
    del reference, captured, replayed, fallback
    dist.barrier()


def _run_reverse_case(device, enabled, *, n_wires, dense_reference):
    theta = torch.tensor(0.23, device=device, requires_grad=True)
    phi = torch.tensor(-0.37, device=device, requires_grad=True)
    circuit = _parameterized_hea_circuit(
        n_wires,
        theta,
        phi,
        layers=4 if n_wires > 16 else 2,
        device=device,
    )
    dense = None
    if dense_reference:
        dense_value = circuit.expectation_z(n_wires - 1).sum()
        dense_gradients = torch.autograd.grad(
            dense_value,
            (theta, phi),
            retain_graph=True,
        )
        dense = {
            "value": float(dense_value.detach().cpu()),
            "gradients": [float(item.detach().cpu()) for item in dense_gradients],
        }
        del dense_value, dense_gradients

    _clear_plan_cache()
    with (
        patch.dict(
            os.environ,
            {"FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE": "1" if enabled else "0"},
        ),
        _instrument_exchange() as (counts, phase),
    ):
        phase[0] = "forward"
        result = execute_torch_distributed_statevector_reverse(
            circuit,
            observable_qubit=n_wires - 1,
            checkpoint_policy=StatevectorCheckpointPolicy(
                strategy="reversible_adjoint",
                interval=0,
            ),
            device=device,
        )
        phase[0] = "backward"
        result.backward()
        phase[0] = "idle"
    summary = _reverse_summary(result)
    captured = {
        "value": float(result.value.detach().cpu()),
        "gradients": [float(theta.grad.detach().cpu()), float(phi.grad.detach().cpu())],
        "summary": summary,
        "counts": counts,
        "dense": dense,
    }
    dist.barrier()
    return captured


def check_hierarchical_reverse(device):
    size = dist.get_world_size()
    if size != 16:
        return

    small_on = _run_reverse_case(
        device,
        True,
        n_wires=9,
        dense_reference=True,
    )
    dense = small_on["dense"]
    value_error = abs(small_on["value"] - dense["value"])
    gradient_errors = [
        abs(actual - expected)
        for actual, expected in zip(
            small_on["gradients"], dense["gradients"], strict=True
        )
    ]
    assert value_error < 2e-5, (small_on["value"], dense["value"])
    assert max(gradient_errors) < 3e-5, (small_on["gradients"], dense["gradients"])
    assert small_on["counts"]["hierarchical_exchanges"]["forward"] == 0
    assert small_on["counts"]["hierarchical_exchanges"]["backward"] == 0
    assert small_on["counts"]["reverse_direct_swap_calls"]["backward"] > 0

    large_on = _run_reverse_case(
        device,
        True,
        n_wires=24,
        dense_reference=False,
    )
    large_off = _run_reverse_case(
        device,
        False,
        n_wires=24,
        dense_reference=False,
    )
    value_error_24 = abs(large_on["value"] - large_off["value"])
    gradient_errors_24 = [
        abs(actual - expected)
        for actual, expected in zip(
            large_on["gradients"], large_off["gradients"], strict=True
        )
    ]
    assert value_error_24 < 2e-5, (large_on["value"], large_off["value"])
    assert max(gradient_errors_24) < 3e-5, (
        large_on["gradients"],
        large_off["gradients"],
    )
    assert large_on["counts"]["hierarchical_exchanges"]["forward"] == 0
    assert large_on["counts"]["hierarchical_exchanges"]["backward"] == 0
    assert large_on["counts"]["bind_hierarchical_calls"]["forward"] == 0
    assert large_on["counts"]["bind_hierarchical_calls"]["backward"] == 0
    assert large_on["counts"]["reverse_direct_swap_calls"]["backward"] > 0
    assert large_off["counts"]["reverse_direct_swap_calls"]["backward"] > 0

    payload = {
        "small_9q_dense_differential": {
            "value": small_on["value"],
            "gradients": small_on["gradients"],
            "dense": dense,
            "value_abs_error": value_error,
            "gradient_abs_errors": gradient_errors,
            "summary": small_on["summary"],
            "counts": small_on["counts"],
        },
        "large_24q_on_off": {
            "on": {
                "value": large_on["value"],
                "gradients": large_on["gradients"],
                "summary": large_on["summary"],
                "counts": large_on["counts"],
            },
            "off": {
                "value": large_off["value"],
                "gradients": large_off["gradients"],
                "summary": large_off["summary"],
                "counts": large_off["counts"],
            },
            "value_abs_error": value_error_24,
            "gradient_abs_errors": gradient_errors_24,
        },
    }
    if dist.get_rank() == 0:
        print(
            "[hierarchical-reverse] " + json.dumps(payload, sort_keys=True),
            flush=True,
        )
    dist.barrier()


def check_joint(device, bits):
    from flagquantum.runtime.executors.statevector.layout import StatevectorLayoutSwap
    from flagquantum.runtime.executors.statevector.sharding.communication.joint import (
        bind_joint,
    )

    rank = dist.get_rank()
    for width in range(2, bits + 1):
        for wires in (tuple(range(width)), tuple(range(1, 2 * width, 2))):
            _trace(f"joint width={width} wires={wires} before submit")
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
            _trace(f"joint width={width} wires={wires} after submit")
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
    assert size in (4, 8, 16)
    bits = size.bit_length() - 1
    local_world_size = _local_world_size(size)
    _check_placement(size, local_world_size)
    _trace("placement checked")
    check_joint(device, bits)
    _trace("joint checked")

    def logical(ir, **kwargs):
        result = execute(
            ir,
            device=device,
            local_world_size=local_world_size,
            **kwargs,
        )
        shard = result.shard_state.amplitudes
        assert shard.numel() == 1 << (n - bits)
        full = torch.empty(1 << n, device=device, dtype=shard.dtype)
        all_gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        all_gather(torch.view_as_real(full), torch.view_as_real(shard.flatten()))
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
        _trace(f"fan={fan} reference")
        reference, _ = logical(ir, persistent_qubit_layout=False)
        _trace(f"fan={fan} first")
        first, sent = logical(ir)
        if dist.get_rank() == 0:
            recent.entry = None
        _trace(f"fan={fan} replay")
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
            _trace(f"fan={fan} placed")
            placed, _ = logical(ir)
            assert recent.entry is not prior
            assert torch.linalg.vector_norm(placed - reference).item() < 1e-4
        finally:
            if raw is None:
                del os.environ["FQ_STATEVECTOR_RANK_COSTS"]
            else:
                os.environ["FQ_STATEVECTOR_RANK_COSTS"] = raw
        ir.instructions[0].params["theta"] = 0.93
        _trace(f"fan={fan} changed")
        changed, _ = logical(ir)
        _trace(f"fan={fan} expected")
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
    from flagquantum.simulation.statevector.triton.sharding import replay_identity

    if replay_identity(device) is None:
        if dist.get_rank() == 0:
            print(
                "[multirank] skip CUDA Graph/AOT checks: "
                "replay artifacts are unavailable on this device/toolchain",
                flush=True,
            )
        return

    size = dist.get_world_size()
    local_world_size = _local_world_size(size)
    n = 25 + size.bit_length() - 1
    c = fq.Circuit(n)
    for j in range(3):
        for i in range(n):
            c.ry(i, 0.037 * (i + j + 1))
        for i in range(n - 1):
            c.cx(i, n - 1)
    ir = c.to_ir()

    def run():
        return execute(ir, device=device, local_world_size=local_world_size)

    with patch.dict(os.environ, {"FQ_STATEVECTOR_JOINT_EXCHANGE": "auto"}):
        os.environ.pop("FQ_STATEVECTOR_RANK_COSTS", None)
        _trace("graph reference")
        ref = run()
        plan = recent.entry[1].layers.replay
        assert plan.complete and any(
            isinstance(x, JointExchange) for x in plan.exchanges.values()
        )
        with distributed_graph_replay():
            _trace("graph capture")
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
                _trace("graph replay")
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
            _trace("graph fallback")
            fallback = run()
            assert plan.graph is None
            torch.testing.assert_close(fallback.shard_state.amplitudes, saved)
            _trace("graph warm replay")
            run()
            assert recent.entry[1].layers.replay.graph is not None
        assert recent.entry[1].layers.replay.graph is None
        with distributed_graph_replay(reuse_output=True):
            _trace("graph reuse capture")
            first = run().shard_state.amplitudes
            _trace("graph reuse replay")
            again = run().shard_state.amplitudes
            assert again.data_ptr() == first.data_ptr()
            torch.testing.assert_close(again, saved)
            torch.testing.assert_close(captured.shard_state.amplitudes, saved)
        assert recent.entry[1].layers.replay.graph is None
        with patch.dict(os.environ, {"FQ_STATEVECTOR_JOINT_EXCHANGE": "0"}):
            _trace("graph serial")
            serial = run()
            assert serial.communication_bytes > ref.communication_bytes


if __name__ == "__main__":
    import faulthandler
    import traceback

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    if os.getenv("FQ_MULTIRANK_TRACE") == "1" and dist.get_rank() == 0:
        faulthandler.dump_traceback_later(20, repeat=True)
    failed = False
    try:
        check(device)
        if dist.get_world_size() == 16:
            check_hierarchical_forward(device)
            check_hierarchical_reverse(device)
        if os.getenv("FQ_CHECK_MULTIRANK_GRAPH") == "1":
            from unittest.mock import patch

            if dist.get_world_size() == 16:
                check_hierarchical_graph(device)
            with patch.dict(os.environ, {"FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE": "0"}):
                check_graph(device)
    except BaseException:
        failed = True
        print(f"[multirank] rank {dist.get_rank()} failed", flush=True)
        traceback.print_exc()
        torch.cuda.synchronize()
    finally:
        if failed:
            os._exit(1)
        dist.destroy_process_group()
    print("Multi-rank checks passed", flush=True)
