from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import replace
from unittest.mock import patch

import torch
import torch.distributed as dist

import flagquantum.runtime.executors.mps.forward as mps_forward
from flagquantum.circuit import Circuit
from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.runtime.distributed.context import TorchDistributedContext
from flagquantum.runtime.executors.mps.distributed_state import (
    DistributedShardPlan,
    ShardedMPSState,
)
from flagquantum.runtime.executors.mps.forward import (
    MPSFullMaterializationError,
    NonlocalMPSCompilationError,
    execute_torch_distributed_mps_forward,
    gather_mps_for_validation,
)
from flagquantum.simulation.mps.entrypoints import run_mps
from flagquantum.simulation.mps.site_kernels import (
    configure_site_kernel_cache,
    reset_site_kernel_stats,
    site_kernel_cache_policy,
)


def circuit_for_world(world: int, *, device: torch.device) -> Circuit:
    n_wires = max(6, world * 2)
    circuit = Circuit(n_wires, device=device)
    for wire in range(n_wires):
        circuit.ry(wire, 0.07 * (wire + 1))
    for left in range(n_wires - 1):
        circuit.rxx(left, left + 1, 0.11 + 0.01 * left)
    for left in range(n_wires - 2, -1, -1):
        circuit.ry(left, 0.03).rxx(left, left + 1, -0.08 - 0.01 * left)
    circuit.rxx(0, 1, 0.19).rxx(0, 1, -0.13)
    return circuit


def schedulable_circuit_for_world(world: int, *, device: torch.device) -> Circuit:
    n_wires = max(6, world * 2)
    circuit = Circuit(n_wires, device=device)
    for wire in range(n_wires):
        circuit.rx(wire, 0.07 * (wire + 1))
    for left in range(n_wires - 1):
        circuit.rzz(left, left + 1, 0.13 + 0.01 * left)
    for wire in range(n_wires):
        circuit.rz(wire, -0.05 * (wire + 1))
    return circuit


def check_pauli_product_boundaries(device: torch.device) -> None:
    """Exercise gates crossing all rank cuts, including reversed operands."""
    world = dist.get_world_size()
    n = 2 * world
    circuit = Circuit(n, device=device)
    for q in range(n):
        circuit.ry(q, 0.16 + q * 0.12)
    for q in range(0, n, 2):
        circuit.rxx(q, q + 1, 0.37)
    for q in range(1, n - 1, 2):
        circuit.ryy(q + 1, q, -0.21)
    for q in range(0, n, 2):
        circuit.rzz(q, q + 1, 0.71)
    result = execute_torch_distributed_mps_forward(
        circuit, device=device, dtype=torch.complex64
    )
    assert result.boundary_gate_count == world - 1
    assert result.boundary_messages == result.boundary_bytes == 0
    assert (
        sum(r["method"] == "pauli_product" for r in result.truncation_records) >= n - 1
    )
    assert all(r["discarded_weight"] == 0 for r in result.truncation_records)
    # The cap fits the entire thin sweep, so the exact route is available.
    capped = execute_torch_distributed_mps_forward(
        circuit, device=device, dtype=torch.complex64, max_bond=8
    )
    assert capped.shard_state.config.max_bond == 8
    assert max(capped.bond_dimensions) <= 8
    assert capped.truncation_records == result.truncation_records
    assert capped.boundary_messages == capped.boundary_bytes == 0
    for site, value in result.shard_state.local_tensors.items():
        torch.testing.assert_close(capped.shard_state.local_tensors[site], value)
    # A late truncation must keep even the first split on the original path.
    limited = execute_torch_distributed_mps_forward(
        circuit, device=device, dtype=torch.complex64, max_bond=2 if world == 2 else 4
    )
    assert max(limited.bond_dimensions) <= (2 if world == 2 else 4)
    assert all(r["method"] != "pauli_product" for r in limited.truncation_records)
    gathered = gather_mps_for_validation(result)
    if dist.get_rank() == 0:
        torch.testing.assert_close(
            gathered.to_statevector(), circuit.state(), atol=3e-5, rtol=3e-5
        )


def check_forward_report_fallback(device: torch.device) -> None:
    """One unsupported rank must force all peers to exchange full records."""

    from flagquantum.runtime.executors.mps.distribution import _ForwardReport

    circuit = Circuit(2 * dist.get_world_size(), device=device)
    circuit.rxx(0, 1, 0.31).rxx(0, 1, -0.27)
    original = _ForwardReport.pack

    def extended(self, state):
        if state.rank == 0:
            self.records[0]["extra_field"] = "preserved"
        return original(self, state)

    with patch.object(_ForwardReport, "pack", extended):
        result = execute_torch_distributed_mps_forward(circuit, device=device)
    assert result.truncation_records[1]["extra_field"] == "preserved"

    from flagquantum.runtime.executors.mps import forward

    circuit.rxx(2, 1, 0.43)
    with torch.no_grad():
        with (
            patch.object(forward, "all_gather_json", side_effect=AssertionError),
            patch.object(forward, "_global_mps_layout", side_effect=AssertionError),
        ):
            packed = execute_torch_distributed_mps_forward(
                circuit, device=device, max_bond=1
            )
        with patch.object(_ForwardReport, "pack", extended):
            fallback = execute_torch_distributed_mps_forward(
                circuit, device=device, max_bond=1
            )
    assert fallback.truncation_records[0].pop("extra_field") == "preserved"
    assert packed.truncation_records == fallback.truncation_records


def check_scalar_report(device: torch.device) -> None:
    """Exercise the collective on small test groups with non-unit shard norms."""
    from flagquantum.runtime.executors.mps.canonicalization import (
        canonicalize_rank_owned_mps,
    )
    from flagquantum.runtime.executors.mps.state import RankOwnedMPSState
    from flagquantum.simulation.mps.models import MPSConfig

    rank, world = dist.get_rank(), dist.get_world_size()
    ownership = tuple((i,) for i in range(world))
    for dtype in (torch.complex64, torch.complex128):
        # Each site contributes a different scale for each of three samples.
        values = torch.tensor([0.75, 1.0, 1.25], dtype=dtype, device=device)
        local = values * (1 + rank / 8)
        site = torch.stack((1j * local, local), dim=1).reshape(3, 1, 2, 1)
        site.requires_grad_()
        state = RankOwnedMPSState(
            world, 3, rank, world, MPSConfig(), {rank: site}, ownership
        )
        metrics = canonicalize_rank_owned_mps(state, scale_row_elements=6)
        assert metrics.messages_by_rank == (1,) * world
        assert metrics.bytes_by_rank == (32 + 6 * dtype.itemsize,) * world
        expected = torch.ones_like(values.real)
        for i in range(world):
            expected = expected * (2 * (values.real * (1 + i / 8)).square())
        actual = torch.tensor(metrics.state_norms, dtype=expected.dtype, device=device)
        torch.testing.assert_close(actual, expected)
        if rank == world - 1:
            center = state.local_tensors[rank]
            torch.testing.assert_close(
                actual, center.detach().abs().square().sum((1, 2, 3)), rtol=0, atol=0
            )
            grad = torch.autograd.grad(center.real.sum(), site)[0]
            scale = (expected / (2 * local.real.square())).sqrt()
            torch.testing.assert_close(
                grad, scale.to(dtype).view(3, 1, 1, 1).expand_as(site)
            )


def check_ordered_prefetch(device: torch.device) -> None:
    """The local split may overlap the next receive without extra traffic."""
    from contextlib import nullcontext

    from flagquantum.runtime.executors.mps.transport import (
        mps_p2p_stats,
        reset_mps_p2p_stats,
    )

    world = dist.get_world_size()
    rank = dist.get_rank()
    circuit = Circuit(3 * world, device=device)
    for right in range(3, 3 * world, 3):
        circuit.cx(right - 2, right - 1)
        circuit.ryy(right - 1, right, -0.39)
        # Disjoint local pair, then a reversed boundary instruction.
        circuit.rxx(right - 3, right - 2, 0.18)
        circuit.rzz(right, right - 1, 0.27)
    for dtype in (torch.complex64, torch.complex128):
        reset_mps_p2p_stats()
        with patch.object(
            mps_forward._CappedGateTransport, "prefetch", return_value=nullcontext()
        ) as skipped:
            reference = execute_torch_distributed_mps_forward(
                circuit,
                device=device,
                dtype=dtype,
                max_bond=4,
                rebalance_threshold=100.0,
            )
        expected = 2 * int(rank < world - 1)
        assert skipped.call_count == expected
        control = mps_p2p_stats()
        reset_mps_p2p_stats()
        with patch.object(
            mps_forward,
            "instruction_matrix_for_mps",
            wraps=mps_forward.instruction_matrix_for_mps,
        ) as build:
            candidate = execute_torch_distributed_mps_forward(
                circuit,
                device=device,
                dtype=dtype,
                max_bond=4,
                rebalance_threshold=100.0,
            )
        assert build.call_count == expected
        measured = mps_p2p_stats()
        assert (measured["overlap_work_seconds"] > 0) == bool(expected)
        for field in (
            "physical_message_count",
            "static_payload_message_count",
            "logical_payload_bytes",
        ):
            assert control[field] == measured[field]
        assert candidate.partition_history == reference.partition_history
        assert candidate.truncation_records == reference.truncation_records
        for site, value in reference.shard_state.local_tensors.items():
            torch.testing.assert_close(candidate.shard_state.local_tensors[site], value)


def check_tiled_boundary_statistics(device: torch.device) -> None:
    """Exercise the opted-in large factor check on an actual NCCL split."""
    from importlib.util import find_spec

    if (
        device.type != "cuda"
        or dist.get_world_size() != 2
        or find_spec("triton") is None
    ):
        return
    from flagquantum.simulation.mps import svd_dispatch

    circuit = Circuit(16, device=device, dtype=torch.complex64)
    for layer in range(7):
        for q in range(16):
            circuit.ry(q, 0.11 * (q + 1))
        for q in range(15):
            circuit.rxx(q, q + 1, 0.29 + layer * 0.071)
    launch = svd_dispatch._stats_launcher()
    widths: list[int] = []

    def checked(
        u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor, limit: int, cutoff: float
    ) -> list[list[float]]:
        values = launch(u, s, vh, limit, cutoff)
        if s.shape[-1] > 64:
            widths.append(s.shape[-1])
            assert len(values) == 1
            rank, gap, weight = values[0]
            assert rank == limit
            torch.testing.assert_close(
                s.new_tensor(gap), (s[0, limit - 1] - s[0, limit]).abs()
            )
            torch.testing.assert_close(
                s.new_tensor(weight), s[0, limit:].square().sum(), rtol=3e-6, atol=1e-12
            )
        return values

    with (
        torch.no_grad(),
        patch.dict(os.environ, {"FQ_MPS_SVD_STATS": "1", "FQ_MPS_SVD_DRIVER": "gesvd"}),
        patch.object(svd_dispatch, "_stats_launcher", return_value=checked),
    ):
        result = execute_torch_distributed_mps_forward(
            circuit,
            device=device,
            dtype=torch.complex64,
            max_bond=48,
            rebalance_threshold=100.0,
        )
    assert max(result.bond_dimensions) == 48
    if dist.get_rank() == 0:
        assert widths and any(
            record["bond"] == 7
            and record["original_rank"] > 64
            and record["rank"] == 48
            for record in result.truncation_records
        )
        print(
            f"Tiled boundary SVD statistics checked at widths {sorted(set(widths))}",
            flush=True,
        )


def check_canonical_truncation(device: torch.device) -> None:
    """Compare irregular sweeps with direct dense Schmidt truncation."""
    import math

    rng = random.Random(92)
    n = 8
    cap = 3
    circuit = Circuit(n, device=device, dtype=torch.complex128)
    reference = torch.zeros((2,) * n, dtype=torch.complex128)
    reference.flatten()[0] = 1
    for layer in range(5):
        for wire in range(n):
            theta = rng.uniform(-2, 2)
            circuit.rx(wire, torch.tensor(theta, dtype=torch.float64, device=device))
            reference = math.cos(theta / 2) * reference - 1j * math.sin(
                theta / 2
            ) * reference.flip((wire,))
        cuts = list(range(n - 1))
        if layer:
            rng.shuffle(cuts)
        for left in cuts:
            theta = rng.uniform(-2, 2)
            pair = (left, left + 1)
            circuit.rzz(
                *(pair[::-1] if layer % 2 else pair),
                torch.tensor(theta, dtype=torch.float64, device=device),
            )
            zz = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float64)
            phase = torch.exp(-0.5j * theta * zz)
            reference = reference * phase.reshape(
                (1,) * left + (2, 2) + (1,) * (n - left - 2)
            )
            matrix = reference.reshape(2 ** (left + 1), -1)
            u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
            reference = ((u[:, :cap] * s[:cap]) @ vh[:cap]).reshape((2,) * n)

    with torch.enable_grad():
        try:
            execute_torch_distributed_mps_forward(
                circuit, device=device, max_bond=cap, canonical_truncation=True
            )
        except ValueError as error:
            assert "no-grad" in str(error)
        else:
            raise AssertionError("canonical inference accepted gradient recording")
    with torch.no_grad():
        for center in (None, 2):
            result = execute_torch_distributed_mps_forward(
                circuit,
                device=device,
                dtype=torch.complex128,
                max_bond=cap,
                canonical_center=center,
                canonical_truncation=True,
            )
            # All seven first-layer cuts double a unit bond. None of
            # the later cuts can expand exactly at this odd cap.
            products = [
                r for r in result.truncation_records if r["method"] == "pauli_product"
            ]
            assert sorted(r["bond"] for r in products) == list(range(n - 1))
            assert len(result.truncation_records) == 5 * (n - 1)
            # Migration may change cuts during the first layer. Count actual
            # crossings and check that only ordinary splits exchanged sites.
            avoided = sum(r["source"] == "rank_boundary_gate" for r in products)
            assert avoided > 0
            messages = torch.tensor(result.boundary_messages, device=device)
            dist.all_reduce(messages)
            assert messages.item() == 4 * (result.boundary_gate_count - avoided)
            assert result.alignment_steps > 0
            assert sum(r["discarded_weight"] for r in result.truncation_records) > 1e-6
            assert result.canonicalization.residual < 1e-9
            summary = result.summary()
            assert summary["communication_messages"] == (
                result.boundary_messages
                + result.rebalance_messages
                + result.alignment_messages
                + result.canonicalization.messages_by_rank[dist.get_rank()]
            )
            gathered = gather_mps_for_validation(result)
            if dist.get_rank() == 0:
                assert gathered is not None
                torch.testing.assert_close(
                    gathered.to_statevector().flatten().cpu(),
                    reference.flatten(),
                    atol=1e-9,
                    rtol=1e-9,
                )


@torch.no_grad()
def check_initial_sweep_placement(device: torch.device) -> None:
    """Compare direct placement with an explicit migration on the same circuit."""

    if dist.get_world_size() not in (3, 4):
        return
    rng = random.Random(407)
    circuit = Circuit(16, device=device, dtype=torch.complex128)
    for _ in range(8):
        for q in range(16):
            circuit.rx(q, rng.uniform(-1.5, 1.5))
        for q in range(15):
            circuit.rzz(q, q + 1, rng.uniform(-1.5, 1.5))
    opts = dict(
        device=device, dtype=torch.complex128, max_bond=64, canonical_truncation=True
    )
    placed = execute_torch_distributed_mps_forward(circuit, **opts)
    migrated = execute_torch_distributed_mps_forward(
        circuit, rebalance_threshold=1.500001, **opts
    )
    assert migrated.rebalance_count == 1
    assert placed.instruction_schedule_policy == "stationary_canonical_sweeps"
    # The explicit threshold keeps the migration plan. Default placement
    # also balances the saturated interior before allocating local sites.
    if dist.get_world_size() == 3:
        old_sizes, new_sizes = (6, 1, 9), (6, 3, 7)
    else:
        old_sizes, new_sizes = (5, 2, 1, 8), (5, 3, 1, 7)
    assert tuple(map(len, migrated.partition_history[-1])) == old_sizes
    assert len(placed.partition_history) == 1
    assert tuple(map(len, placed.partition_history[0])) == new_sizes
    assert max(placed.rank_tensor_bytes) < max(migrated.rank_tensor_bytes)
    assert sum(placed.rank_tensor_bytes) == sum(migrated.rank_tensor_bytes)
    assert placed.rebalance_count == placed.rebalance_bytes == 0
    assert placed.canonicalization.residual < 1e-9
    actual = gather_mps_for_validation(placed)
    reference = gather_mps_for_validation(migrated)
    if dist.get_rank() == 0:
        assert actual is not None and reference is not None
        torch.testing.assert_close(
            actual.to_statevector(), reference.to_statevector(), atol=1e-9, rtol=1e-9
        )

    if dist.get_world_size() == 4:
        opts["max_bond"] = 4
        balanced = execute_torch_distributed_mps_forward(circuit, **opts)
        uniform = execute_torch_distributed_mps_forward(
            circuit, rebalance_threshold=1e9, **opts
        )
        assert balanced.rebalance_count == uniform.rebalance_count == 0
        assert max(balanced.rank_tensor_bytes) < max(uniform.rank_tensor_bytes)
        assert sum(balanced.rank_tensor_bytes) == sum(uniform.rank_tensor_bytes)
        assert balanced.boundary_bytes == uniform.boundary_bytes
        actual = gather_mps_for_validation(balanced)
        reference = gather_mps_for_validation(uniform)
        if dist.get_rank() == 0:
            assert actual is not None and reference is not None
            torch.testing.assert_close(
                actual.to_statevector(),
                reference.to_statevector(),
                atol=1e-9,
                rtol=1e-9,
            )


@torch.no_grad()
def check_exact_tail_gauges(device: torch.device) -> None:
    """Compare both sweep directions with QR under identical ownership."""

    if dist.get_world_size() != 2:
        return
    rng = random.Random(53)
    circuit = Circuit(16, device=device, dtype=torch.complex128)
    for layer in range(9):
        for q in range(16):
            circuit.rx(q, rng.uniform(-2, 2))
        for i in range(15):
            left = 14 - i if layer == 7 else i
            gate = circuit.ryy if layer % 2 else circuit.rzz
            gate(left + 1, left, rng.uniform(-2, 2))
    for center in (None, 3):
        opts = dict(
            device=device,
            dtype=torch.complex128,
            max_bond=64,
            canonical_center=center,
            canonical_truncation=True,
        )
        actual = execute_torch_distributed_mps_forward(circuit, **opts)
        baseline = execute_torch_distributed_mps_forward(
            circuit, rebalance_threshold=1e9, **opts
        )
        assert actual.partition_history == baseline.partition_history
        assert actual.canonicalization.residual < 1e-9
        assert actual.alignment_steps < baseline.alignment_steps
        methods = {r["method"] for r in actual.truncation_records}
        assert {"identity_left_gauge", "identity_right_gauge", "svd"} <= methods
        assert not any(
            r["method"].startswith("identity") for r in baseline.truncation_records
        )
        a = gather_mps_for_validation(actual)
        b = gather_mps_for_validation(baseline)
        if dist.get_rank() == 0:
            assert a is not None and b is not None
            torch.testing.assert_close(
                a.to_statevector(), b.to_statevector(), atol=1e-9, rtol=1e-9
            )


def _check_sweep_equivalence(
    actual: mps_forward.TorchDistributedMPSForwardResult,
    baseline: mps_forward.TorchDistributedMPSForwardResult,
) -> None:
    for a, b in zip(
        actual.truncation_records, baseline.truncation_records, strict=True
    ):
        assert a["method"] == b["method"]
        for key in ("discarded_weight", "singular_value_gap"):
            if key in b:
                assert abs(a[key] - b[key]) < 1e-9
    state = gather_mps_for_validation(actual)
    reference = gather_mps_for_validation(baseline)
    if dist.get_rank() == 0:
        assert state is not None and reference is not None
        torch.testing.assert_close(
            state.to_statevector(), reference.to_statevector(), atol=1e-9, rtol=1e-9
        )


@torch.no_grad()
def check_disjoint_layers(
    device: torch.device, *, canonical: bool = False, compact: bool = True
) -> None:
    """Reversed wires, both layer directions and a repeated overlapping cut."""

    from flagquantum.runtime.executors.mps import forward, lookahead

    if dist.get_world_size() not in (2, 4):
        return
    rng = random.Random(407)
    circuit = Circuit(32, device=device, dtype=torch.complex128)
    for layer in range(16 if canonical else 10):
        for site in range(32):
            if canonical:
                circuit.rx(site, rng.uniform(-1.5, 1.5))
            circuit.ry(site, rng.uniform(-2, 2))
        cuts = range(layer % 2, 31, 2)
        for left in (cuts if layer % 4 < 2 else reversed(cuts)):
            circuit.rzz(left + 1, left, rng.uniform(1.1, 2))
            if not canonical and left in (5, 9):
                circuit.rxx(left, left + 1, 0.71)

    advance = forward._advance_disjoint_layer
    hits = torch.zeros(4, device=device)

    def observe(state, instructions, index, completed, *args, projected=0):
        count = len(completed)
        advance(state, instructions, index, completed, *args, projected=projected)
        if projected:
            direction = 2 + int(projected < 0)
            side = "right" if projected > 0 else "left"
            for info in list(completed.values())[count:]:
                assert info["method"] == f"identity_{side}_gauge"
        else:
            direction = int(min(instructions[index].wires) in state.local_tensors)
        hits[direction] += len(completed) - count

    opts = dict(
        device=device,
        dtype=torch.complex128,
        max_bond=64 if canonical else 4,
        canonical_truncation=canonical,
    )
    with (
        patch.object(forward, "_advance_disjoint_layer", observe),
        patch.object(lookahead, "_advance_disjoint_layer", observe),
    ):
        actual = execute_torch_distributed_mps_forward(circuit, **opts)
    dist.all_reduce(hits)
    if canonical and compact:
        assert (
            sum(r["method"] == "pauli_product" for r in actual.truncation_records) > 32
        )
    else:
        assert hits[:2].min().item() > 0
    if canonical and dist.get_backend() == "nccl":
        assert hits[2:].min().item() > 0
    else:
        assert hits[2:].sum().item() == 0
    with (
        patch.object(forward, "_advance_disjoint_layer", lambda *args: None),
        patch.object(forward, "_projected_layer_work", lambda *args, **kwargs: None),
    ):
        baseline = execute_torch_distributed_mps_forward(circuit, **opts)
    assert actual.truncation_records == baseline.truncation_records
    assert any(r["discarded_weight"] > 1e-6 for r in actual.truncation_records)
    for key in ("communication_messages", "communication_bytes"):
        assert actual.summary()[key] == baseline.summary()[key]
    for site, value in baseline.shard_state.local_tensors.items():
        assert torch.equal(actual.shard_state.local_tensors[site], value)


@torch.no_grad()
def check_canonical_layers(
    device: torch.device, *, sites: int = 13, cap: int = 8
) -> None:
    """Check the whole plan against ordered QR with an explicit error budget."""

    if dist.get_world_size() not in (2, 4):
        return
    rng = random.Random(407)
    circuit = Circuit(sites, device=device, dtype=torch.complex128)
    for layer in range(16 if cap >= 64 else 10):
        for site in range(sites):
            circuit.rx(site, rng.uniform(-2, 2))
            circuit.ry(site, rng.uniform(-2, 2))
        cuts = range((layer + 1) % 2, sites - 1, 2)
        for left in (cuts if layer % 3 == 0 else reversed(cuts)):
            circuit.rzz(left + 1, left, rng.uniform(1.1, 2))
    opts = dict(
        device=device,
        dtype=torch.complex128,
        max_bond=cap,
        canonical_truncation=True,
        canonical_center=3 if cap >= 64 else None,
    )
    actual = execute_torch_distributed_mps_forward(circuit, **opts)
    baseline = execute_torch_distributed_mps_forward(
        circuit, global_error_budget=100.0, **opts
    )
    assert actual.instruction_schedule_policy == "stationary_canonical_sweeps"
    assert actual.rebalance_count == 0
    assert actual.alignment_steps < baseline.alignment_steps
    assert actual.canonicalization.residual < 1e-9
    # Stationary placement can change the rank-major reporting order.
    for result in (actual, baseline):
        assert any(r["discarded_weight"] > 1e-6 for r in result.truncation_records)

    def losses(result):
        return sorted(
            (r["bond"], r["discarded_weight"]) for r in result.truncation_records
        )

    for a, b in zip(losses(actual), losses(baseline), strict=True):
        assert a[0] == b[0] and abs(a[1] - b[1]) < 1e-9
    state = gather_mps_for_validation(actual)
    reference = gather_mps_for_validation(baseline)
    if dist.get_rank() == 0:
        assert state is not None and reference is not None
        torch.testing.assert_close(
            state.to_statevector(), reference.to_statevector(), atol=1e-9, rtol=1e-9
        )


@torch.no_grad()
def check_canonical_norm_accounting(device: torch.device) -> None:
    """Exercise a complex64 bond that produced a finite but invalid CPU SVD."""

    if device.type != "cpu" or dist.get_world_size() != 4:
        return
    rng = random.Random(407)
    circuit = Circuit(32, device=device, dtype=torch.complex64)
    for layer in range(18):
        for site in range(32):
            circuit.rx(site, torch.tensor(rng.uniform(-1.5, 1.5)))
            circuit.ry(site, torch.tensor(rng.uniform(-3, 3)))
        for left in range(layer % 2, 31, 2):
            circuit.rzz(left, left + 1, torch.tensor(rng.uniform(1.1, 2.0)))
    result = execute_torch_distributed_mps_forward(
        circuit.to_ir(),
        device=device,
        dtype=torch.complex64,
        max_bond=128,
        canonical_truncation=True,
    )
    lost = sum(r["discarded_weight"] for r in result.truncation_records)
    assert lost > 1e-4
    assert abs(result.canonicalization.state_norms[0] + lost - 1) < 1e-4


@torch.no_grad()
def check_descending_centers(device: torch.device) -> None:
    """Check a change of direction and consecutive descending layers."""

    if dist.get_world_size() not in (2, 4):
        return
    rng = random.Random(407)
    circuit = Circuit(12, device=device, dtype=torch.complex128)
    for layer in range(7):
        for site in range(12):
            circuit.rx(site, rng.uniform(-2, 2))
            circuit.ry(site, rng.uniform(-2, 2))
        for left in (range(11) if layer in (0, 4) else reversed(range(11))):
            circuit.rzz(left + 1, left, rng.uniform(1.1, 2))
    opts = dict(
        device=device, dtype=torch.complex128, max_bond=8, canonical_truncation=True
    )
    actual = execute_torch_distributed_mps_forward(circuit, **opts)
    baseline = execute_torch_distributed_mps_forward(
        circuit, global_error_budget=100.0, **opts
    )
    assert actual.alignment_steps < baseline.alignment_steps
    assert actual.canonicalization.residual < 1e-9
    assert any(r["discarded_weight"] > 1e-6 for r in actual.truncation_records)
    _check_sweep_equivalence(actual, baseline)


@torch.no_grad()
def check_independent_sweeps(
    device: torch.device, *, join: bool = False, blocks: int = 2
) -> None:
    """Interleave projections on disjoint shards and check global diagnostics."""

    if dist.get_world_size() not in (2, 4):
        return
    rng = random.Random(407)
    width = 6 if blocks == 2 else 4
    sites = blocks * width
    circuit = Circuit(sites, device=device, dtype=torch.complex128)
    for _ in range(5):
        for site in range(sites):
            circuit.rx(site, rng.uniform(-2, 2))
            circuit.ry(site, rng.uniform(-2, 2))
        for cut in range(width - 1):
            for left in range(cut, sites, width):
                circuit.rzz(left, left + 1, rng.uniform(1.1, 2))
    if join:
        # The first crossing can itself truncate. Follow with a full
        # reverse sweep to exercise both sides of the restored center.
        circuit.rxx(width, width - 1, 1.1)
        for left in reversed(range(sites - 1)):
            circuit.ryy(left, left + 1, rng.uniform(1.1, 2))
    opts = dict(
        device=device,
        dtype=torch.complex128,
        max_bond=3 if blocks == 2 else 2,
        canonical_center=2,
        canonical_truncation=True,
    )
    actual = execute_torch_distributed_mps_forward(circuit, **opts)
    baseline = execute_torch_distributed_mps_forward(
        circuit, rebalance_threshold=1e9, **opts
    )
    assert actual.instruction_schedule_policy == "independent_canonical_sweeps"
    assert actual.rebalance_count == 0
    if not join and dist.get_world_size() == 2:
        assert actual.alignment_messages == 0
    assert actual.alignment_messages < baseline.alignment_messages
    assert actual.canonicalization.residual < 1e-9
    assert sum(r["discarded_weight"] for r in actual.truncation_records) > 1e-4
    _check_sweep_equivalence(actual, baseline)


@torch.no_grad()
def check_boundary_gauges(
    device: torch.device, *, sites: int = 14, reverse: bool = False
) -> None:
    """Exercise both transfer directions and overlap on a connected chain."""

    world = dist.get_world_size()
    if world not in (2, 3) or (sites != 14 and world != 2):
        return
    rng = random.Random(407)
    circuit = Circuit(sites, device=device, dtype=torch.complex128)
    depth = 10 if reverse else 9
    for layer in range(depth):
        for site in range(sites):
            circuit.rx(site, rng.uniform(-2, 2))
            circuit.ry(site, rng.uniform(-2, 2))
        for cut in range(sites - 1):
            # A change of axis inside the tail must stop early execution.
            switch = layer == depth - 2 and cut >= sites - 4
            gate = circuit.ryy if switch else circuit.rzz
            cut = sites - 2 - cut if reverse else cut
            gate(cut + 1, cut, rng.uniform(1.1, 2))
    opts = dict(
        device=device,
        dtype=torch.complex128,
        max_bond=96 if reverse else 64,
        canonical_center=3,
        canonical_truncation=True,
    )
    advances = []
    advance = mps_forward._advance_sweep_tail

    def observe(*args):
        advance(*args)
        early = args[-1]
        for pos in early:
            cut = min(args[1][pos].wires)
            assert cut < 5 if reverse else cut >= sites - 6
        advances.append(len(early))

    ownership = mps_forward.initial_mps_ownership(sites, world)
    with (
        patch.object(mps_forward, "_balance_sweep_storage", return_value=ownership),
        patch.object(mps_forward, "_advance_sweep_tail", observe),
    ):
        actual = execute_torch_distributed_mps_forward(circuit, **opts)
    reference = execute_torch_distributed_mps_forward(
        circuit, rebalance_threshold=1e9, **opts
    )
    assert actual.partition_history == reference.partition_history
    assert actual.canonicalization.residual < 1e-9
    if world == 2 and dist.get_rank() == int(not reverse):
        assert 2 in advances and max(advances) == 5, advances
    if world == 3:
        methods = {
            r["method"]
            for r in actual.truncation_records
            if r["source"] == "rank_boundary_gate"
        }
        assert {"identity_left_gauge", "identity_right_gauge"} <= methods
        for key in ("communication_messages", "communication_bytes"):
            assert actual.summary()[key] < reference.summary()[key]
    for a, b in zip(
        actual.truncation_records, reference.truncation_records, strict=True
    ):
        assert (a["bond"], a["rank"]) == (b["bond"], b["rank"])
        assert abs(a["discarded_weight"] - b["discarded_weight"]) < 1e-9
    state = gather_mps_for_validation(actual)
    expected = gather_mps_for_validation(reference)
    if dist.get_rank() == 0:
        assert state is not None and expected is not None
        torch.testing.assert_close(
            state.to_statevector(), expected.to_statevector(), atol=1e-9, rtol=1e-9
        )


@torch.no_grad()
def check_shared_projection(device: torch.device) -> None:
    """Check distinct angles, sample order, communication and batch extrema."""

    if dist.get_world_size() != 2:
        return
    for batch in (2, 4):
        rng = random.Random(407)
        circuit = Circuit(16, bsz=batch, device=device, dtype=torch.complex128)
        for layer in range(9):
            for q in range(16):
                circuit.rx(
                    q,
                    torch.tensor(
                        [rng.uniform(-2, 2) for _ in range(batch)], device=device
                    ),
                )
                circuit.ry(q, rng.uniform(-2, 2))
            for cut in range(15):
                gate = circuit.ryy if layer == 7 else circuit.rzz
                if layer == 8:
                    gate(cut, cut + 1, 1.3)
                else:
                    angles = torch.tensor(
                        [rng.uniform(1.1, 2) for _ in range(batch)], device=device
                    )
                    gate(cut + 1, cut, angles)
        opts = dict(
            device=device,
            dtype=torch.complex128,
            max_bond=128,
            canonical_center=6,
            canonical_truncation=True,
        )
        actual = execute_torch_distributed_mps_forward(circuit, **opts)
        reference = execute_torch_distributed_mps_forward(
            circuit,
            factorization_workspace_policy=mps_forward.FactorizationWorkspacePolicy(),
            **opts,
        )
        assert reference.shared_boundary_splits == 0
        assert actual.summary()["shared_boundary_splits"] == 2
        assert actual.boundary_messages == reference.boundary_messages + 6
        assert actual.boundary_bytes == reference.boundary_bytes + 48
        assert actual.partition_history == reference.partition_history
        assert actual.canonicalization.residual < 1e-9
        for a, b in zip(
            actual.truncation_records, reference.truncation_records, strict=True
        ):
            for key in ("method", "source", "rank", "bond"):
                assert a[key] == b[key]
            for key in ("discarded_weight", "singular_value_gap"):
                if key in b:
                    assert abs(a[key] - b[key]) < 1e-9
        state = gather_mps_for_validation(actual)
        expected = gather_mps_for_validation(reference)
        if dist.get_rank() == 0:
            assert state is not None and expected is not None
            torch.testing.assert_close(
                state.to_statevector(), expected.to_statevector(), atol=1e-9, rtol=1e-9
            )


@torch.no_grad()
def check_parity_projection(device: torch.device, order: str = "ascending") -> None:
    """Compare global truncation, an exact two-sector split and a declined split."""

    from flagquantum.runtime.executors.mps import distribution

    rng = random.Random(407)
    circuit = Circuit(18, device=device, dtype=torch.complex128)
    for layer in range(17):
        for site in range(18):
            circuit.rz(site, rng.uniform(-3, 3))
        descending = order == "descending" or (order == "alternate" and layer % 2)
        for cut in (reversed(range(17)) if descending else range(17)):
            gate = circuit.rxx if layer % 2 == 0 else circuit.ryy
            if layer > 1 and (layer + cut) % 5 == 0:
                gate = circuit.rzz
            gate(cut + 1, cut, rng.uniform(1.1, 2))
    opts = dict(
        device=device,
        dtype=torch.complex128,
        max_bond=256,
        canonical_center=5,
        canonical_truncation=True,
    )
    run = execute_torch_distributed_mps_forward
    actual = run(circuit, **opts)
    assert actual.summary()["parity_boundary_splits"] == 9
    assert actual.canonicalization.residual < 1e-9
    assert sum(r["discarded_weight"] for r in actual.truncation_records) > 1e-9
    if order == "ascending":
        policy = mps_forward.FactorizationWorkspacePolicy()
        reference = run(circuit, factorization_workspace_policy=policy, **opts)
    else:
        with patch.object(mps_forward, "parity_order", return_value=None):
            reference = run(circuit, **opts)
    with patch.object(distribution, "parity_blocks", return_value=None):
        fallback = run(circuit, **opts)
    assert reference.parity_boundary_splits == fallback.parity_boundary_splits == 0
    assert actual.boundary_messages == reference.boundary_messages + 36
    assert fallback.boundary_messages == reference.boundary_messages + 9
    expected = gather_mps_for_validation(reference)
    for result in (actual, fallback):
        assert result.partition_history == reference.partition_history
        state = gather_mps_for_validation(result)
        for a, b in zip(
            result.truncation_records, reference.truncation_records, strict=True
        ):
            assert (a["bond"], a["rank"]) == (b["bond"], b["rank"])
            for key in ("discarded_weight", "singular_value_gap"):
                if key in b:
                    assert abs(a[key] - b[key]) < 1e-9
        if dist.get_rank() == 0:
            assert state is not None and expected is not None
            torch.testing.assert_close(
                state.to_statevector(), expected.to_statevector(), atol=1e-9, rtol=1e-9
            )


@torch.no_grad()
def check_cuda_multisample_gram(device: torch.device, batch: int) -> None:
    """Check every projected basis on the device assigned to this rank."""
    from flagquantum.simulation.mps.factorization import _gram_eigh_projected_svd

    generator = torch.Generator(device=device).manual_seed(407)
    matrix = torch.randn(
        batch, 256, 256, device=device, generator=generator, dtype=torch.complex64
    )
    matrix /= matrix.norm(dim=(-1, -2), keepdim=True)
    basis, spectrum, projected = _gram_eigh_projected_svd(
        matrix, use_fp64=True, rank_limit=128
    )
    eye = torch.eye(128, device=device, dtype=matrix.dtype)
    torch.testing.assert_close(
        basis.mH @ basis, eye.expand(batch, -1, -1), atol=3e-6, rtol=3e-6
    )
    error = (matrix - basis @ projected).abs().square().sum((-1, -2))
    torch.testing.assert_close(
        error, spectrum[:, 128:].square().sum(-1), atol=1e-6, rtol=1e-5
    )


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
    rank = dist.get_rank()
    world = dist.get_world_size()
    original_all_gather_object = dist.all_gather_object
    original_gather_object = dist.gather_object

    def forbidden_object_collective(*_args, **_kwargs):
        raise AssertionError("distributed MPS runtime used an object collective")

    dist.all_gather_object = forbidden_object_collective
    dist.gather_object = forbidden_object_collective
    try:
        if device.type == "cuda":
            from mps_auto_gpu import compare

            compare(device)
        check_canonical_truncation(device)
        check_initial_sweep_placement(device)
        check_exact_tail_gauges(device)
        check_boundary_gauges(device)
        check_boundary_gauges(device, sites=16)
        check_boundary_gauges(device, sites=16, reverse=True)
        if device.type == "cuda":
            for batch in (2, 4):
                check_cuda_multisample_gram(device, batch)
        check_shared_projection(device)
        if dist.get_world_size() == 2:
            for order in ("ascending", "descending", "alternate"):
                check_parity_projection(device, order)
        check_descending_centers(device)
        check_disjoint_layers(device)
        check_disjoint_layers(device, canonical=True)
        sweep = mps_forward._TruncationSweep
        prefix = sweep.product_prefix
        with patch.object(
            sweep, "product_prefix", lambda self, cuts, **kw: prefix(self, cuts)
        ):
            check_disjoint_layers(device, canonical=True, compact=False)
        check_canonical_layers(device)
        check_canonical_layers(device, sites=16, cap=64)
        check_canonical_norm_accounting(device)
        check_independent_sweeps(device)
        check_independent_sweeps(device, join=True)
        check_independent_sweeps(device, join=True, blocks=4)
        check_tiled_boundary_statistics(device)
        check_ordered_prefetch(device)
        check_scalar_report(device)
        check_pauli_product_boundaries(device)
        check_forward_report_fallback(device)
        circuit = circuit_for_world(world, device=device)
        result = execute_torch_distributed_mps_forward(
            circuit,
            device=device,
            max_bond=8,
            rebalance_threshold=1.01,
        )
        ownership_counts = torch.zeros(
            circuit.n_wires, dtype=torch.int64, device=device
        )
        for wire in result.shard_state.local_tensors:
            ownership_counts[wire] = 1
        dist.all_reduce(ownership_counts)
        assert torch.equal(ownership_counts, torch.ones_like(ownership_counts))
        assert all(
            wire in result.shard_state.ownership[rank]
            for wire in result.shard_state.local_tensors
        )
        # Check the packed reduction against an independent per-rank gather.
        local_bytes = sum(
            t.numel() * t.element_size()
            for t in result.shard_state.local_tensors.values()
        )
        footprint = torch.tensor([local_bytes], device=device, dtype=torch.int64)
        footprints = [torch.empty_like(footprint) for _ in range(world)]
        dist.all_gather(footprints, footprint)
        assert result.rank_tensor_bytes == tuple(t.item() for t in footprints)
        assert len(result.bond_dimensions) == circuit.n_qubits - 1
        for wire, tensor in result.shard_state.local_tensors.items():
            if wire < circuit.n_qubits - 1:
                assert result.bond_dimensions[wire] == tensor.shape[3]
        reference_mps = run_mps(circuit, max_bond=8)
        shards = tuple(
            DistributedShardPlan(
                rank=owner,
                world_size=world,
                qubits=tuple(result.shard_state.ownership[owner]),
                left_boundary=None,
                right_boundary=None,
            )
            for owner in range(world)
        )
        sharded = ShardedMPSState(
            n_qubits=circuit.n_qubits,
            bsz=reference_mps.bsz,
            config=reference_mps.config,
            local_tensors={
                wire: reference_mps.tensors[wire].to(device=device)
                for wire in result.shard_state.ownership[rank]
            },
            shards=shards,
            context=TorchDistributedContext(
                rank=rank,
                world_size=world,
                local_rank=int(os.environ["LOCAL_RANK"]),
                backend=args.backend,
                device=device,
                initialized=True,
            ),
        )
        reconstructed = sharded.gather_tensors()
        assert tuple(reconstructed) == tuple(range(circuit.n_wires))
        for wire, tensor in reconstructed.items():
            torch.testing.assert_close(
                tensor.to(device=device), reference_mps.tensors[wire]
            )
        try:
            result.full_state()
        except MPSFullMaterializationError:
            pass
        else:
            raise AssertionError("production result unexpectedly materialized full MPS")

        gathered = gather_mps_for_validation(result)
        if rank == 0:
            assert gathered is not None
            expected = run_mps(circuit, max_bond=8)
            torch.testing.assert_close(
                gathered.to_statevector(),
                expected.to_statevector(),
                atol=3e-5,
                rtol=3e-5,
            )
            torch.testing.assert_close(
                gathered.to_statevector(),
                circuit.state(),
                atol=3e-5,
                rtol=3e-5,
            )
        dist.barrier()

        invalid = Circuit(circuit.n_wires).h(0).cx(0, circuit.n_wires - 1)
        original_apply = mps_forward._apply_rank_local_instruction

        def forbidden_apply(*args, **kwargs):
            raise AssertionError("prevalidation must precede partial execution")

        mps_forward._apply_rank_local_instruction = forbidden_apply
        try:
            try:
                execute_torch_distributed_mps_forward(invalid)
            except NonlocalMPSCompilationError as error:
                assert "route it before MPS execution" in str(error)
            else:
                raise AssertionError("nonlocal gate did not fail compilation")
        finally:
            mps_forward._apply_rank_local_instruction = original_apply
        assert not any(name == "jax" or name.startswith("jax.") for name in sys.modules)
        assert result.summary()["jax_required"] is False
        assert result.summary()["jax_imported"] is False
        assert result.summary()["backend"] == args.backend
        assert result.summary()["claim_evidence_type"] == (
            "accelerator_semantics"
            if args.backend == "nccl"
            else "development_semantics"
        )
        assert result.summary()["communication_messages"] >= result.boundary_messages
        assert result.summary()["communication_bytes"] >= result.boundary_bytes

        scheduled_circuit = schedulable_circuit_for_world(world, device=device)
        scheduled = execute_torch_distributed_mps_forward(
            scheduled_circuit,
            device=device,
            max_bond=16,
            rebalance_threshold=float("inf"),
        )
        schedule = scheduled.summary()["instruction_schedule"]
        instruction_count = len(ensure_circuit_ir(scheduled_circuit).instructions)
        assert schedule["policy"] == ("dependency_preserving_commuting_waves_v1")
        assert schedule["wave_count"] == 2
        assert schedule["reordered_instruction_count"] > 0
        assert tuple(schedule["execution_order"]) == (
            scheduled.instruction_execution_order
        )
        assert sorted(schedule["execution_order"]) == list(range(instruction_count))
        scheduled_gathered = gather_mps_for_validation(scheduled)
        if rank == 0:
            assert scheduled_gathered is not None
            torch.testing.assert_close(
                scheduled_gathered.to_statevector(),
                scheduled_circuit.state(),
                atol=3e-5,
                rtol=3e-5,
            )

        original_policy = site_kernel_cache_policy()
        lifecycle_records = []
        try:
            configure_site_kernel_cache(
                replace(
                    original_policy,
                    backend="eager",
                    mode=None,
                    policy_id="issue107_distributed_lifetime",
                )
            )
            reset_site_kernel_stats(clear_cache=True)
            lifecycle = execute_torch_distributed_mps_forward(
                circuit,
                device=device,
                max_bond=8,
                rebalance_threshold=float("inf"),
                compile_site_kernels=True,
                layer_lifecycle_callback=lifecycle_records.append,
            )
        finally:
            configure_site_kernel_cache(original_policy)
            reset_site_kernel_stats(clear_cache=True)
        lifetime = lifecycle.summary()["forward_tensor_lifetime"]
        assert lifetime["policy"] == "layer_local_destructive_consumption_v1"
        assert lifetime["gate_matrix_materialization"] == "per_instruction_last_use"
        assert lifetime["layer_cache_empty_at_return"] is True
        assert lifetime["layer_drain_count"] == len(lifecycle_records) > 0
        assert all(
            record["remaining_precomputed_entries"] == 0 for record in lifecycle_records
        )

        def contains_tensor(value):
            if isinstance(value, torch.Tensor):
                return True
            if isinstance(value, dict):
                return any(contains_tensor(item) for item in value.values())
            if isinstance(value, (tuple, list)):
                return any(contains_tensor(item) for item in value)
            return False

        assert not contains_tensor(lifecycle.summary())
        sentinel = object()
        sys.modules["jax"] = sentinel  # prove the summary is measured, not hard-coded
        try:
            assert result.summary()["jax_imported"] is True
        finally:
            del sys.modules["jax"]
        if rank == 0:
            print(
                json.dumps(
                    {
                        "world_size": world,
                        "backend": args.backend,
                        "n_wires": circuit.n_wires,
                        "status": "passed",
                        "rebalance_count": result.rebalance_count,
                        "partition_history": result.partition_history,
                        "bond_dimensions": result.bond_dimensions,
                        "hostname": os.uname().nodename,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        # Every rank has completed the assertions above, but their Python and
        # native cleanup can otherwise reach ``destroy_process_group`` at
        # different times. On GitHub's Gloo runner that race has produced a
        # successful payload followed by rank-local SIGABRT during teardown.
        # Synchronize the successful path before any rank releases transport.
        dist.barrier()
    finally:
        dist.all_gather_object = original_all_gather_object
        dist.gather_object = original_gather_object
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
