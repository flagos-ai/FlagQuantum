from __future__ import annotations

import argparse
import json
import os
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

from flagquantum.circuit import Circuit
from flagquantum.runtime.distributed.placement import resolve_local_world_size
from flagquantum.runtime.executors.mps import reverse_replay, reverse_tape, transport
from flagquantum.runtime.executors.mps.reverse import (
    execute_torch_distributed_mps_reverse,
)
from flagquantum.runtime.executors.mps.state import initial_mps_ownership
from flagquantum.simulation.mps.entrypoints import run_mps


def workload(world: int, theta: torch.Tensor) -> Circuit:
    n_wires = max(6, 2 * world)
    circuit = Circuit(n_wires, device=theta.device)
    for wire in range(n_wires):
        circuit.ry(wire, theta)
    for wire in range(n_wires - 1):
        circuit.rxx(wire, wire + 1, theta)
    circuit.ry(n_wires // 2, theta)
    for wire in range(n_wires - 2, -1, -1):
        circuit.rzz(wire, wire + 1, theta)
    return circuit


def dense_z(circuit: Circuit, wires: tuple[int, ...]) -> torch.Tensor:
    state = circuit.state(refresh=True)
    indices = torch.arange(state.shape[-1], device=state.device)
    sign = torch.ones(state.shape[-1], device=state.device)
    for wire in wires:
        bit = (indices >> (circuit.n_wires - wire - 1)) & 1
        sign *= 1 - 2 * bit
    return torch.sum(state.abs().square() * sign, dim=-1).mean()


def check_mixed_split_layer(device: torch.device, driver: str) -> None:
    """Check disjoint SVD and QR records against gate-at-a-time exchange."""

    def evaluate(theta: torch.Tensor):
        circuit = Circuit(12, device=device)
        for wire in range(12):
            circuit.ry(wire, theta)
        for left in (0, 2, 4, 6):
            circuit.rxx(left, left + 1, theta)
        # Three truncated pairs, then two static pairs. The middle split
        # crosses a rank boundary for both two and four processes.
        for left in (1, 3, 5, 7, 9):
            circuit.rzz(left, left + 1, theta)
        circuit.ry(6, theta)
        result = execute_torch_distributed_mps_reverse(
            circuit,
            device=device,
            max_bond=2,
            svd_driver=driver,
            observable={5: "z", 6: "z"},
            gradient_policy="approximate",
            gradient_tolerance=10.0,
        )
        result.backward()
        return result

    parameter = torch.tensor(0.39, device=device, requires_grad=True)
    with patch.object(
        reverse_tape,
        "packed_rotation_matrices",
        wraps=reverse_tape.packed_rotation_matrices,
    ) as pack:
        actual = evaluate(parameter)
    # Rank zero owns at least two RXX left sites in this 12-site workload.
    if dist.get_rank() == 0 and dist.get_world_size() <= 4:
        assert any(
            len(call.args[0]) >= 2 and call.args[0][0].name == "rxx"
            for call in pack.call_args_list
        )
    collect = reverse_tape.collect_compiled_mps_layer
    reference_parameter = parameter.detach().clone().requires_grad_()
    with patch.object(
        reverse_tape,
        "collect_compiled_mps_layer",
        side_effect=lambda instructions, start: collect(instructions, start)[:1],
    ):
        expected = evaluate(reference_parameter)
    assert actual.dynamic_metadata_broadcasts == 1
    assert expected.dynamic_metadata_broadcasts == 3
    assert actual.discarded_weight > 0
    assert actual.tape == expected.tape
    assert parameter.grad is not None and torch.isfinite(parameter.grad)
    torch.testing.assert_close(actual.value, expected.value)
    torch.testing.assert_close(parameter.grad, reference_parameter.grad)


def check_adjacent_cuts(device: torch.device, *, capped: bool = False) -> None:
    """A disjoint layer can involve both endpoints of an interior shard."""
    world = dist.get_world_size()
    rank = dist.get_rank()
    n = 2 * world

    def evaluate(prefetch: bool):
        angle = torch.tensor(
            0.34, device=device, dtype=torch.float64, requires_grad=True
        )
        circuit = Circuit(n, device=device, dtype=torch.complex128)
        for q in range(n):
            circuit.ry(q, angle)
        for order in (range(1, n - 1, 2), range(n - 3, 0, -2)):
            for left in order:
                circuit.rxx(left, left + 1, angle)
            for q in range(0, n, 2):
                circuit.ryy(q, q + 1, angle)
        result = execute_torch_distributed_mps_reverse(
            circuit,
            observable={1: "z", 2: "z"},
            device=device,
            dtype=torch.complex128,
            prefetch_layer_halos=prefetch,
            max_bond=2 if capped else None,
            gradient_policy="approximate" if capped else "exact",
            gradient_tolerance=10.0 if capped else 0.0,
        )
        # Incoming adjoints have even tags, returns have odd tags.
        tags = []
        send = reverse_replay.send_static_reverse_tensor
        receive = reverse_replay.receive_static_reverse_tensor

        def trace(fn):
            def wrapped(*args, **kwargs):
                tags.append(kwargs["sequence"])
                return fn(*args, **kwargs)

            return wrapped

        with (
            patch.object(reverse_replay, "send_static_reverse_tensor", trace(send)),
            patch.object(
                reverse_replay, "receive_static_reverse_tensor", trace(receive)
            ),
        ):
            result.backward()
        if 0 < rank < world - 1:
            gates = {
                3_000_000 + 2 * r.reverse_sequence
                for r in result.tape.records
                if r.kind == "two_site" and r.communication_peer is not None
            }
            order = [tag % 2 for tag in tags if tag - tag % 2 in gates]
            assert order == ([0, 0, 1, 1] if prefetch else [0, 1, 0, 1]) * 2
        return result, angle.grad

    with patch.object(
        reverse_replay,
        "replay_projected_pair",
        wraps=reverse_replay.replay_projected_pair,
    ) as replay:
        cold, cold_gradient = evaluate(True)
    if capped:
        calls = torch.tensor(replay.call_count, device=device)
        dist.all_reduce(calls)
        assert calls.item() > 0
    else:
        replay.assert_not_called()
    with patch.object(
        transport, "_run_batched_p2p", wraps=transport._run_batched_p2p
    ) as trace_batch:
        actual, gradient = evaluate(True)
    batches = [
        tuple(op.op for op in call.args[0])
        for call in trace_batch.call_args_list
        if len(call.args[0]) == 2 and "direction=static_" in call.kwargs["diagnostic"]
    ]
    # Each interior rank has two layers with one forward and two reverse
    # exchanges per layer. Edges retain single-message exchanges.
    single_host_cuda = (
        device.type == "cuda" and resolve_local_world_size(world) == world
    )
    assert len(batches) == (6 if 0 < rank < world - 1 and not single_host_cuda else 0)
    assert all(set(ops) == {dist.isend, dist.irecv} for ops in batches)
    if capped:
        assert actual.discarded_weight > 0
    assert actual.tape == cold.tape
    torch.testing.assert_close(gradient, cold_gradient, atol=1e-11, rtol=1e-10)
    if world >= 3:
        # Invalidate both ends of odd cuts. The first cached operation must
        # finish before the second cut starts its descriptor handshake.
        cache = transport._MPS_STATIC_DESCRIPTOR_CACHE
        for key in tuple(cache):
            if min(rank, key[0]) % 2:
                del cache[key]
        mixed, mixed_gradient = evaluate(True)
        assert mixed.tape == cold.tape
        torch.testing.assert_close(
            mixed_gradient, cold_gradient, atol=1e-11, rtol=1e-10
        )
    # The control also rematerializes every split, including overwritten sites.
    with patch.object(reverse_replay, "_projected_bases", return_value={}):
        serial, reference = evaluate(False)
    cuts = int(rank > 0) + int(rank + 1 < world)
    assert actual.layer_halo_message_count == (2 * cuts if world >= 3 else 0)
    assert serial.layer_halo_message_count == 0
    assert actual.tape == serial.tape
    torch.testing.assert_close(actual.value, serial.value, atol=1e-11, rtol=1e-10)
    torch.testing.assert_close(gradient, reference, atol=1e-11, rtol=1e-10)


def check_edge_exchange_order(device: torch.device) -> None:
    """Bracket disjoint local work with boundary transfers, including fused sites."""
    n = 8 * dist.get_world_size()
    rank = dist.get_rank()
    for descending in (False, True):
        theta = torch.tensor(
            0.23, dtype=torch.float64, device=device, requires_grad=True
        )
        circuit = Circuit(n, device=device, dtype=torch.complex128)
        pairs = range(1, n - 1, 2)
        for left in (reversed(pairs) if descending else pairs):
            circuit.rxx(left, left + 1, theta)
        gradients: list[torch.Tensor] = []
        for prefetch in (False, True):
            theta.grad = None
            result = execute_torch_distributed_mps_reverse(
                circuit,
                observable={7: "z"},
                dtype=torch.complex128,
                device=device,
                prefetch_layer_halos=prefetch,
            )
            trace = Mock()
            with (
                patch.object(
                    reverse_replay,
                    "send_static_reverse_tensor",
                    wraps=reverse_replay.send_static_reverse_tensor,
                ) as send,
                patch.object(
                    reverse_replay,
                    "receive_static_reverse_tensor",
                    wraps=reverse_replay.receive_static_reverse_tensor,
                ) as receive,
                patch.object(
                    reverse_replay,
                    "mps_rotation_saved_vjp",
                    wraps=reverse_replay.mps_rotation_saved_vjp,
                ) as compute,
            ):
                trace.attach_mock(send, "send")
                trace.attach_mock(receive, "receive")
                trace.attach_mock(compute, "compute")
                result.backward()
            assert theta.grad is not None and theta.grad.abs() > 0
            gradients.append(theta.grad)
            if prefetch and dist.get_world_size() >= 3:
                events = [
                    call[0]
                    for call in trace.mock_calls
                    if call[0] in {"send", "receive", "compute"}
                ]
                cuts = int(rank > 0) + int(rank + 1 < dist.get_world_size())
                assert len(events) > 2 * cuts
                assert events[cuts:-cuts] == ["compute"] * (len(events) - 2 * cuts)
                assert all(name != "compute" for name in events[:cuts] + events[-cuts:])
        torch.testing.assert_close(gradients[0], gradients[1], rtol=1e-11, atol=1e-11)


def check_local_pairs(device: torch.device) -> None:
    """Check packed VJPs with shared parameters and independent angles."""
    world = dist.get_world_size()
    n = 6 * world

    def run(fuse: bool):
        theta = torch.tensor(0.22, device=device, requires_grad=True)
        phi = torch.tensor(-0.31, device=device, requires_grad=True)
        circuit = Circuit(n, device=device)
        for wire in range(0, n, 2):
            circuit.rxx(wire, wire + 1, theta if wire % 6 else phi)
        result = execute_torch_distributed_mps_reverse(
            circuit,
            observable={0: "z", 2: "z"},
            device=device,
            fuse_local_reverse=fuse,
        )
        result.backward()
        return result, theta.grad, phi.grad

    fused, tx, px = run(True)
    serial, ty, py = run(False)
    assert (
        fused.reverse_autograd_grad_invocations
        < serial.reverse_autograd_grad_invocations
    )
    torch.testing.assert_close(fused.value, serial.value)
    torch.testing.assert_close(tx, ty)
    torch.testing.assert_close(px, py)
    assert fused.planned_canonicalization_bonds == ()
    assert tx.abs() > 0 and px.abs() > 0


def check_mirrored_sites(device: torch.device) -> None:
    """Exercise reversed bond dimensions with shared angles and mixed gates."""
    n = 4 * dist.get_world_size()
    for mixed in (False, True):
        gradients: list[torch.Tensor] = []
        for fuse in (False, True):
            theta = torch.tensor(
                0.31, dtype=torch.float64, device=device, requires_grad=True
            )
            circuit = Circuit(n, device=device)
            for i in range(0, n, 2):
                circuit.rxx(i, i + 1, theta)
            for i in range(1, n - 1, 2):
                circuit.rzz(i, i + 1, theta)
            for i in range(n):
                if mixed and i % 2:
                    circuit.rx(i, theta)
                else:
                    circuit.ry(i, theta)
            result = execute_torch_distributed_mps_reverse(
                circuit,
                observable={1: "z", 2: "z"},
                device=device,
                dtype=torch.complex128,
                fuse_local_reverse=fuse,
            )
            result.backward()
            assert theta.grad is not None and theta.grad.abs() > 0
            gradients.append(theta.grad)
        torch.testing.assert_close(*gradients, atol=1e-11, rtol=1e-11)


def check_rotation_sweep(device: torch.device) -> None:
    """Compare the reduced tail sweep with a full QR on the same state."""
    dims = (1, 2, 3, 4, 4, 4, 3, 2, 1)
    n = len(dims) - 1
    owner = initial_mps_ownership(n, dist.get_world_size())[dist.get_rank()]
    sites = {}
    for wire in owner:
        x = torch.randn(
            2 * dims[wire],
            dims[wire + 1],
            generator=torch.Generator().manual_seed(751 + wire),
            dtype=torch.complex128,
        )
        sites[wire] = (
            torch.linalg.qr(x)
            .Q.reshape(1, dims[wire], 2, dims[wire + 1])
            .contiguous()
            .to(device)
        )

    def run(policy, certified):
        t = torch.tensor(0.31, device=device, dtype=torch.float64, requires_grad=True)
        circuit = Circuit(n, device=device)
        for wire in range(n):
            circuit.ry(wire, t)
        circuit.rxx(1, 2, t).ryy(3, 4, t).rzz(5, 6, t)
        result = execute_torch_distributed_mps_reverse(
            circuit,
            observable={1: "x", 3: "y", 6: "z"},
            device=device,
            dtype=torch.complex128,
            initial_mps_tensors={k: v.clone() for k, v in sites.items()},
            initial_mps_left_canonical=certified,
            canonicalization_policy=policy,
        )
        result.backward()
        return result, t.grad

    shortened, grad = run("dirty", True)
    full, expected = run("full", True)
    uncertified, _ = run("dirty", False)
    assert shortened.planned_canonicalization_bonds == (5, 6)
    assert (
        full.planned_canonicalization_bonds
        == uncertified.planned_canonicalization_bonds
        == tuple(range(7))
    )
    torch.testing.assert_close(shortened.value, full.value, atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(grad, expected, atol=1e-10, rtol=1e-9)


def check_compiled_product_scan(device: torch.device) -> None:
    """Compare sparse local and boundary rotations with a dense gradient."""
    from flagquantum.simulation.mps import site_kernels

    world = dist.get_world_size()
    if world not in (2, 3, 4):
        return
    n = 3 * world
    theta = torch.tensor(0.37, device=device, requires_grad=True)
    circuit = Circuit(n, device=device)
    circuit.ry(0, theta).rxx(0, 1, theta).rxx(2, 3, theta)
    expected = dense_z(circuit, (0, 2))
    (grad,) = torch.autograd.grad(expected, theta)
    # The CPU program checks the bucketed planner without requiring Inductor.
    from contextlib import nullcontext

    with (
        patch.object(site_kernels, "_compile", lambda eager: eager)
        if device.type == "cpu"
        else nullcontext()
    ):
        result = execute_torch_distributed_mps_reverse(
            circuit,
            observable={0: "z", 2: "z"},
            device=device,
            compile_site_kernels=True,
        )
        result.backward()
    assert result.planned_canonicalization_bonds == ()
    torch.testing.assert_close(result.value, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(theta.grad, grad, atol=2e-6, rtol=2e-6)


def check_initial_checkpoint_reads(device: torch.device) -> None:
    """Check the distributed checkpoint contract and number of staged blocks."""
    from flagquantum.runtime.executors.mps import training_engine, training_records

    rank, world = dist.get_rank(), dist.get_world_size()
    n = 256 * world
    owners = tuple(tuple(range(i * 256, (i + 1) * 256)) for i in range(world))
    ir = Circuit(n, bsz=2, device=device).to_ir()
    for dtype in (torch.complex64, torch.complex128):
        source = torch.arange(256 * 4, device=device, dtype=torch.float32)
        rows = (source + rank * 1024).to(dtype).view(256, 2, 1, 2, 1)
        rows.imag.copy_(rows.real.neg())
        sites = dict(zip(owners[rank], rows.unbind(), strict=True))
        with patch.object(training_engine, "_prefill_site_digests", return_value=None):
            expected = training_engine._initial_state_contract(ir, sites, 1, owners)
        with patch.object(
            training_records,
            "_cpu_chunk_bytes",
            wraps=training_records._cpu_chunk_bytes,
        ) as reads:
            actual = training_engine._initial_state_contract(ir, sites, 1, owners)
        assert actual == expected
        assert reads.call_count == (2 if device.type == "cuda" else 256)
        if rank == 0:
            rows[0].add_(1)
        changed, _ = training_engine._initial_state_contract(ir, sites, 1, owners)
        assert changed != expected[0]


def check_initial_shape_exchange(device: torch.device) -> None:
    """One overflowing shard must switch every peer to the same reduction."""
    from flagquantum.runtime.executors.mps import state

    rank, world = dist.get_rank(), dist.get_world_size()
    n = 96 * world
    ownership = initial_mps_ownership(n, world)
    for varying in (False, True):
        bonds = [1] + [3] * (n - 1) + [1]
        if varying:
            for q in ownership[-1][1:]:
                bonds[q] = 2 + q % 2
        expected = {q: (2, bonds[q], 2, bonds[q + 1]) for q in range(n)}
        local = {q: expected[q] for q in ownership[rank]}
        with (
            patch.object(
                state, "_gather_byte_rows", wraps=state._gather_byte_rows
            ) as gather,
            patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
        ):
            shapes = state._reconcile_initial_mps_shapes(
                local, n_qubits=n, device=device, world=world
            )
        assert shapes == expected
        assert gather.call_count == int(world > 1)
        assert reduce.call_count == int(world > 1 and varying)


def check_untouched_sites(device: torch.device) -> None:
    """Only the inward scan must visit ranks beyond the last requested site."""
    from flagquantum.runtime.executors.mps import reverse_observables as scan

    rank, world = dist.get_rank(), dist.get_world_size()
    n = 4 * world
    for supplied, axis in ((False, "i"), (False, "x"), (True, "i")):
        angle = torch.tensor(0.37, device=device, requires_grad=True)
        circuit = Circuit(n, device=device)
        circuit.ry(0, angle)
        initial = None
        if supplied:
            initial = {}
            for q in initial_mps_ownership(n, world)[rank]:
                site = torch.zeros((1, 1, 2, 1), device=device, dtype=torch.complex64)
                site[0, 0, 0, 0] = 2 if q == n - 2 else 1
                initial[q] = site
        with patch.object(
            scan,
            "transfer_identity_environment",
            wraps=scan.transfer_identity_environment,
        ) as transfer:
            result = execute_torch_distributed_mps_reverse(
                circuit,
                device=device,
                observable={0: "z", n - 1: axis},
                initial_mps_tensors=initial,
                canonicalization_policy="none",
            )
        center = world // 2 - 1
        visits = 1 + int(rank <= center)
        assert transfer.call_count == (visits * (4 - int(rank == 0)) if supplied else 0)
        result.backward()
        factor = 4 if supplied else int(axis == "i")
        torch.testing.assert_close(result.value, factor * angle.cos())
        assert angle.grad is not None
        torch.testing.assert_close(angle.grad, -factor * angle.sin())


def check_sparse_relays(device: torch.device) -> None:
    """Compare the same product circuit with and without empty shards."""
    from flagquantum.runtime.executors.mps import reverse_observables as scan

    world, rank = dist.get_world_size(), dist.get_rank()
    if world < 4:
        return
    n = 4 * world
    center = world // 2 - 1
    left, right = 4 * center, 4 * (center + 1)
    for sites, measured in (
        ((left, right), {right: "z"}),
        ((0, n - 1), {0: "z", n - 1: "z"}),
        ((left,), {left: "z", n - 1: "x"}),
        ((left, right), {right: "z"}),
    ):
        angle = torch.tensor(0.37, device=device, requires_grad=True)
        circuit = Circuit(n, device=device)
        for site in sites:
            circuit.ry(site, angle)
        with patch.object(
            scan, "send_static_reverse_tensor", wraps=scan.send_static_reverse_tensor
        ) as sends:
            result = execute_torch_distributed_mps_reverse(
                circuit, device=device, observable=measured
            )
        result.backward()
        assert angle.grad is not None
        gradient = angle.grad.clone()
        angle.grad = None
        # A supplied product state retains every relay.
        seed = torch.tensor([1, 0], device=device, dtype=torch.complex64).reshape(
            1, 1, 2, 1
        )
        full = execute_torch_distributed_mps_reverse(
            circuit,
            device=device,
            observable=measured,
            initial_mps_tensors=dict.fromkeys(
                initial_mps_ownership(n, world)[rank], seed
            ),
            initial_mps_left_canonical=True,
        )
        full.backward()
        torch.testing.assert_close(result.value, full.value, rtol=0, atol=0)
        torch.testing.assert_close(gradient, angle.grad, rtol=0, atol=0)
        active = {center, center + 1} | {q // 4 for q in (*sites, *measured)}
        if rank not in active:
            sends.assert_not_called()
        for call in sends.call_args_list:
            assert call.kwargs["destination"] in active
        if sites == (left, right):
            assert sends.call_count == int(rank in active)


def check_return_span(device: torch.device, parts: int = 1) -> None:
    """Match a full exchange with uneven shards and different local requests."""
    from flagquantum.runtime.executors.mps import reverse_observables as scan
    from flagquantum.runtime.executors.mps.state import RankOwnedMPSState
    from flagquantum.runtime.executors.mps.transport import mps_p2p_stats
    from flagquantum.simulation.mps.models import MPSConfig

    rank, world = dist.get_rank(), dist.get_world_size()
    batch = 5 if parts > 1 else 2
    n = 3 * world + 1
    shards = tuple(
        tuple(range(3 * r, 3 * r + 3 + int(r == world - 1))) for r in range(world)
    )
    generator = torch.Generator(device=device).manual_seed(411 + rank)
    local = {
        q: torch.randn(
            batch,
            1 if q == 0 else 2,
            2,
            1 if q == n - 1 else 2,
            dtype=torch.complex128,
            device=device,
            generator=generator,
        )
        / 2
        for q in shards[rank]
    }
    state = RankOwnedMPSState(n, batch, rank, world, MPSConfig(), local, shards)
    center = scan._center_rank(state)
    target = torch.linspace(0.2, -0.1, batch, device=device, dtype=torch.float64)
    observable = {0: "x", n // 2: "y", n - 1: "z"}
    for requested in ((), (1,), (n - 2,), (n // 2,), (1, n - 2)):
        expected = scan.mps_expectation_and_adjoints(
            state,
            observable,
            target,
            adjoint_qubits=tuple(q for q in requested if q in local),
        )
        with patch.object(
            scan, "send_static_reverse_tensor", wraps=scan.send_static_reverse_tensor
        ) as sends:
            actual = scan.mps_expectation_and_adjoints(
                state,
                observable,
                target,
                adjoint_qubits=requested,
                _shared_requests=True,
                _batch_parts=parts,
            )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if parts > 1:
            # Both slice widths should be warm after one scan, including
            # when the preceding unsliced reference changed the shape.
            before = mps_p2p_stats()
            warm = scan.mps_expectation_and_adjoints(
                state,
                observable,
                target,
                adjoint_qubits=requested,
                _shared_requests=True,
                _batch_parts=parts,
            )
            after = mps_p2p_stats()
            torch.testing.assert_close(warm, expected, rtol=0, atol=0)
            assert after["descriptor_cache_hits"] > before["descriptor_cache_hits"]
            for key in (
                "descriptor_message_count",
                "descriptor_cache_invalidations",
                "descriptor_cache_misses",
            ):
                assert after[key] == before[key]
        destinations = sorted(
            call.kwargs["destination"]
            for call in sends.call_args_list
            if call.kwargs["sequence"] >= 2_100_000
        )
        wanted = []
        if rank <= center and any(q < shards[rank][0] for q in requested):
            wanted.extend([rank - 1] * parts)
        if rank >= center and any(q > shards[rank][-1] for q in requested):
            wanted.extend([rank + 1] * (1 if rank == center else parts))
        assert destinations == wanted, (rank, requested, destinations, wanted)
        for call in sends.call_args_list:
            peer = call.kwargs["destination"]
            width = call.kwargs["shape"][0]
            if parts > 1 and min(rank, peer) != center:
                assert width in (2, 3)
            else:
                assert width == batch


def check_batch_pipeline(device: torch.device) -> None:
    """Validate automatic slicing and a shared-angle gradient across the chain."""
    from flagquantum.runtime.executors.mps import reverse_observables as scan

    world, rank = dist.get_world_size(), dist.get_rank()
    standard = min(4, world // 2)
    cases = [
        (128, 3, 4, 1, False),
        (128, 5, 4, 2, False),
        (128, 16, 4, standard, False),
        (128, 16, 5, 8, False),
        (128, 17, 5, standard, False),
    ]
    if world == 4:
        # A single shard with distinct objects must veto finer slicing
        # everywhere, even if the numerical values are identical.
        cases.extend(
            [
                (256, 16, 4, 4, False),
                (256, 16, 4, standard, True),
                (256, 8, 4, standard, False),
                (256, 24, 4, 4, False),
                (256, 24, 4, standard, True),
            ]
        )
    for length, batch, power, parts, mixed in cases:
        n = length * world
        # Rectangular isometries select the all-zero path from the open end.
        cache: dict[tuple[int, int], torch.Tensor] = {}
        sites: dict[int, torch.Tensor] = {}
        for q in initial_mps_ownership(n, world)[rank]:
            left = 1 << min(q, n - q, power)
            right = 1 << min(q + 1, n - q - 1, power)
            if (left, right) not in cache:
                matrix = torch.eye(
                    2 * left, right, dtype=torch.complex128, device=device
                )
                cache[left, right] = matrix.reshape(1, left, 2, right).repeat(
                    batch, 1, 1, 1
                )
            tile = cache[left, right]
            sites[q] = tile.clone() if mixed and rank == 2 else tile
        angle = torch.tensor(
            0.41, device=device, dtype=torch.float64, requires_grad=True
        )
        circuit = Circuit(n, bsz=batch, device=device, dtype=torch.complex128)
        circuit.ry(32, angle)
        circuit.ry(n - 32, angle)
        with patch.object(
            scan, "_scan_pauli_sites", wraps=scan._scan_pauli_sites
        ) as scans:
            result = execute_torch_distributed_mps_reverse(
                circuit,
                device=device,
                dtype=torch.complex128,
                observable={32: "z", n - 32: "z"},
                initial_mps_tensors=sites,
                initial_mps_left_canonical=True,
            )
        result.backward()
        assert scans.call_count == 2 * parts
        torch.testing.assert_close(result.value, angle.cos().square())
        torch.testing.assert_close(angle.grad, -(2 * angle).sin())


def check_causal_adam(device: torch.device) -> None:
    """An unrelated rotation must not acquire an Adam step from roundoff."""
    from flagquantum.runtime.executors.mps.training_engine import train_distributed_mps

    for pairs in (False, True):
        circuit = Circuit(16, bsz=2, device=device)
        angles = [
            torch.tensor(v, device=device, requires_grad=True)
            for v in (0.13, 0.16, 0.19)
        ]
        original = [v.detach().clone() for v in angles]
        for q, theta in zip((1, 8, 14), angles, strict=True):
            circuit.ry(q, theta)
        if pairs:
            for q, theta in zip((3, 7, 11), angles, strict=True):
                circuit.rxx(q, q + 1, theta)
        trained = train_distributed_mps(
            circuit,
            steps=3,
            device=device,
            optimizer="adam",
            lr=0.01,
            observable={8: "z"},
            record_parameter_gradients=True,
        )
        # Only the middle angle contributes. Its RY and optional RXX
        # must both execute on optimizer rank one to avoid the reduction.
        sites = trained.site_ownership[1]
        local = 8 in sites and (not pairs or 7 in sites)
        for step in trained.steps:
            assert step.gradient_collective_count == int(not local)
            assert step.gradient_collective_bytes == (
                0 if local else angles[1].element_size()
            )
            if dist.get_world_size() > 3:
                assert step.gradient_bucket_count == 3
                assert step.gradient_collective_bytes == angles[1].element_size()
            for index, grad in step.parameter_gradients:
                if index != 1:
                    assert grad == 0.0
        for index in (0, 2):
            torch.testing.assert_close(angles[index], original[index], rtol=0, atol=0)
        assert angles[1].item() > original[1].item()

    # One scalar per rank would normally trigger fused reduce-scatter.
    world = dist.get_world_size()
    circuit = Circuit(2 * world, device=device)
    angles = [
        torch.tensor(0.21, device=device, requires_grad=True) for _ in range(world)
    ]
    for rank, theta in enumerate(angles):
        circuit.ry(2 * rank, theta)
    result = train_distributed_mps(
        circuit,
        steps=2,
        device=device,
        optimizer="adam",
        lr=0.01,
        observable={1: "z"},
        record_parameter_gradients=True,
    )
    for step in result.steps:
        assert step.gradient_bucket_count == world
        assert step.gradient_collective_count == step.gradient_collective_bytes == 0
        assert step.parameter_gradients == ((dist.get_rank(), 0.0),)
    for theta in angles:
        torch.testing.assert_close(
            theta, torch.tensor(0.21, device=device), rtol=0, atol=0
        )


def check_owner_only_gradients(device: torch.device) -> None:
    from flagquantum.runtime.executors.mps.training_engine import train_distributed_mps

    rank, world = dist.get_rank(), dist.get_world_size()
    for shared in (False, True):
        circuit = Circuit(2 * world, device=device, dtype=torch.complex128)
        angles = [
            torch.tensor(0.2, dtype=torch.float64, device=device, requires_grad=True)
            for _ in range(world)
        ]
        for i, angle in enumerate(angles):
            circuit.ry(2 * i, angle)
        if shared:
            circuit.ry(2, angles[0])
        result = train_distributed_mps(
            circuit,
            steps=1,
            device=device,
            optimizer="adam",
            observable=dict.fromkeys(range(0, 2 * world, 2), "z"),
            record_parameter_gradients=True,
        )
        step = result.steps[0]
        assert step.gradient_collective_count == int(shared)
        assert step.gradient_collective_bytes == int(shared) * angles[0].element_size()
        assert len(step.parameter_gradients) == 1
        index, gradient = step.parameter_gradients[0]
        assert index == rank
        theta = torch.tensor(0.2, dtype=torch.float64)
        loss = theta.cos() ** world
        derivative = theta.tan()
        if shared:
            loss = theta.cos() ** (world - 1) * (2 * theta).cos()
            if rank == 0:
                derivative += (2 * theta).tan()
            elif rank == 1:
                derivative = (2 * theta).tan()
        assert abs(step.loss - loss.item()) < 1e-12
        assert abs(gradient + (loss * derivative).item()) < 1e-12


def check_remote_scalar_rows(device: torch.device) -> None:
    """Route unequal owner rows from remote producers and check each column."""
    from flagquantum.runtime.executors.mps.training_engine import train_distributed_mps

    rank, world = dist.get_rank(), dist.get_world_size()
    circuit = Circuit(2 * world, device=device, dtype=torch.complex128)
    values = torch.arange(1, 2 * world, device=device, dtype=torch.float64) / 20
    for i, value in enumerate(values):
        # The final owner has one scalar. All other owners have two.
        site = (2 * ((i + 1) % world)) + i // world
        circuit.ry(site, value.clone().requires_grad_())
    result = train_distributed_mps(
        circuit,
        steps=1,
        device=device,
        observable=dict.fromkeys(range(2 * world), "z"),
        record_parameter_gradients=True,
    )
    step = result.steps[0]
    assert step.gradient_collective_count == 1
    assert step.gradient_collective_bytes == 2 * world * values.element_size()
    assert tuple(i for i, _ in step.parameter_gradients) == tuple(
        range(rank, len(values), world)
    )
    expected = -values.cos().prod() * values.tan()
    for i, gradient in step.parameter_gradients:
        assert abs(gradient - expected[i].item()) < 1e-12


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    args = parser.parse_args()
    if args.backend == "nccl":
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(args.backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        check_causal_adam(device)
        check_owner_only_gradients(device)
        check_remote_scalar_rows(device)
        check_compiled_product_scan(device)
        check_initial_shape_exchange(device)
        check_initial_checkpoint_reads(device)
        check_untouched_sites(device)
        check_return_span(device)
        if device.type == "cpu" and world >= 4:
            check_return_span(device, parts=2)
            check_batch_pipeline(device)
        check_sparse_relays(device)
        for driver in ("gesvd", "gesvda"):
            check_mixed_split_layer(device, driver)
        check_adjacent_cuts(device)
        if world >= 3:
            check_adjacent_cuts(device, capped=True)
        check_edge_exchange_order(device)
        check_local_pairs(device)
        check_mirrored_sites(device)
        check_rotation_sweep(device)
        theta = torch.tensor(0.23, device=device, requires_grad=True)
        circuit = workload(world, theta)
        wires = (1, circuit.n_wires - 2)
        result = execute_torch_distributed_mps_reverse(
            circuit,
            observable=dict.fromkeys(wires, "z"),
            max_bond=32,
            device=device,
            reverse_delay_seconds=0.01,
        )
        result.backward()
        summary = result.summary()
        assert summary["mps_backward_execution"] == "completed"
        assert summary["gradient_accuracy"] == "exact"
        assert summary["replicated_autograd"] is False
        assert summary["full_mps_reconstruction"] is False
        assert summary["watchdog_diagnostics"]["tape_cursor"] == len(
            result.tape.records
        )
        identities: list[object] = [None] * world
        dist.all_gather_object(identities, result.tape.identity)
        assert len(set(identities)) == 1
        assert theta.grad is not None and torch.isfinite(theta.grad)
        before_update = theta.detach().clone()
        if rank == 0:
            dense_theta = torch.tensor(0.23, device=device, requires_grad=True)
            dense_loss = dense_z(workload(world, dense_theta), wires)
            dense_loss.backward()
            local_theta = torch.tensor(0.23, device=device, requires_grad=True)
            local = run_mps(workload(world, local_theta), max_bond=32)
            local_loss = local.expectation_ps(z=wires).mean()
            local_loss.backward()
            torch.testing.assert_close(result.value, dense_loss, atol=5e-5, rtol=5e-5)
            torch.testing.assert_close(
                theta.grad, dense_theta.grad, atol=2e-4, rtol=2e-4
            )
            torch.testing.assert_close(
                theta.grad, local_theta.grad, atol=2e-4, rtol=2e-4
            )
        torch.optim.SGD([theta], lr=0.01).step()
        assert not torch.equal(theta.detach(), before_update)
        updated: list[object] = [None] * world
        dist.all_gather_object(updated, float(theta.detach()))
        assert len(set(updated)) == 1
        dist.barrier()

        approximate_theta = torch.tensor(0.41, device=device, requires_grad=True)
        approximate_circuit = workload(world, approximate_theta)
        approximate = execute_torch_distributed_mps_reverse(
            approximate_circuit,
            observable=dict.fromkeys(wires, "z"),
            max_bond=1,
            device=device,
            gradient_policy="approximate",
            gradient_tolerance=10.0,
        )
        approximate.backward()
        approximate_summary = approximate.summary()
        assert approximate_summary["gradient_accuracy"] == "approximate"
        assert approximate_summary["discarded_weight"] > 0
        if rank == 0:
            local_theta = torch.tensor(0.41, device=device, requires_grad=True)
            # The reference below is the truncated rule this leg compares the
            # distributed approximate policy against, so it asks for that rule
            # explicitly rather than relying on a silent default.
            local = run_mps(
                workload(world, local_theta),
                max_bond=1,
                truncated_gradient="projected_stop_subspace",
            )
            local_loss = local.expectation_ps(z=wires).mean()
            local_loss.backward()
            torch.testing.assert_close(
                approximate.value, local_loss, atol=8e-5, rtol=8e-5
            )
            torch.testing.assert_close(
                approximate_theta.grad, local_theta.grad, atol=5e-4, rtol=5e-4
            )
            print(
                json.dumps(
                    {
                        "world_size": world,
                        "status": "passed",
                        "exact": summary,
                        "approximate": approximate_summary,
                    },
                    default=str,
                )
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
