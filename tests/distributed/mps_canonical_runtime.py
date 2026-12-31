from __future__ import annotations

import json
from unittest.mock import patch

import torch
import torch.distributed as dist

from flagquantum.circuit import Circuit
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward,
    gather_mps_for_validation,
)
from flagquantum.runtime.executors.mps.p2p_transport import (
    TorchDistributedMPSTensorTransport,
)
from flagquantum.runtime.executors.mps.transport import (
    mps_p2p_stats,
    reset_mps_p2p_stats,
)
from flagquantum.simulation.mps.entrypoints import run_mps


def workload(world: int) -> Circuit:
    n_wires = max(6, 2 * world)
    circuit = Circuit(n_wires)
    for layer in range(3):
        for wire in range(n_wires):
            circuit.ry(wire, 0.13 * (wire + layer + 1))
        for wire in range(n_wires - 1):
            circuit.rxx(wire, wire + 1, 0.21 + 0.03 * (wire + layer))
        for wire in range(n_wires - 2, -1, -1):
            circuit.rzz(wire, wire + 1, -0.17 - 0.02 * layer)
    return circuit


def check_report_rows(world: int) -> None:
    from flagquantum.runtime.executors.mps import canonicalization

    group = dist.new_group(list(range(world)))
    collect = canonicalization._gather_equal_rows
    widths: list[int] = []

    def verify(
        rows: torch.Tensor,
        value: torch.Tensor,
        process_group: dist.ProcessGroup | None,
        size: int,
    ) -> None:
        assert process_group is group and size == world
        assert value.dtype == torch.int64 and rows.ndim == 1
        reference = torch.empty_like(rows).view(world, -1)
        dist.all_gather(list(reference.unbind()), value, group=group)
        with patch.object(
            dist, "all_to_all_single", wraps=dist.all_to_all_single
        ) as exchange:
            collect(rows, value, process_group, size)
        assert exchange.call_count == int(4 <= size <= 8)
        assert torch.equal(rows, reference.flatten())
        widths.append(value.numel())

    try:
        with patch.object(canonicalization, "_gather_equal_rows", verify):
            for batch in (3, 4096 // world + 1):
                circuit = Circuit(2 * world, bsz=batch)
                for q in range(0, 2 * world, 2):
                    circuit.rxx(q, q + 1, 0.21)
                result = execute_torch_distributed_mps_forward(
                    circuit, process_group=group, dtype=torch.complex128
                )
                metrics = result.canonicalization
                assert len(metrics.state_norms) == batch
                assert all(abs(value - 1) < 1e-6 for value in metrics.state_norms)
        # Four ranks use the shared report for the endpoint (four complex128
        # numbers per sample). Smaller groups still pack three float64 norms.
        assert len(widths) == 2 and widths[0] == widths[1] + (24 if world >= 4 else 3)
    finally:
        dist.destroy_process_group(group)


def check_independent_pairs(world: int) -> None:
    from flagquantum.runtime.executors.mps import canonicalization

    # Ten sites per rank leave a scalar at every rank boundary. Check
    # amplitudes without materializing the exponentially large state.
    n = 10 * world
    circuit = Circuit(n)
    theta = torch.linspace(0.1, 1.2, n // 2, dtype=torch.float64)
    for q in range(0, n, 2):
        circuit.rxx(q, q + 1, theta[q // 2])
    for center in (n - 1, n // 2, 0):
        reset_mps_p2p_stats()
        with patch.object(
            canonicalization,
            "factor_left_canonical_site",
            wraps=canonicalization.factor_left_canonical_site,
        ) as factor:
            result = execute_torch_distributed_mps_forward(
                circuit, dtype=torch.complex128, canonical_center=center
            )
        assert [call.args[0].shape[0] for call in factor.call_args_list] == [
            5,
            4 if dist.get_rank() == world - 1 else 5,
        ]
        stats = mps_p2p_stats()
        endpoints = result.canonicalization.messages_by_rank[dist.get_rank()] - 1
        if center == n - 1 and world >= 4:
            assert result.canonicalization.messages_by_rank == (1,) * world
            assert result.canonicalization.bytes_by_rank == (96,) * world
        else:
            assert endpoints > 0
        assert stats["descriptor_message_count"] == 0
        assert stats["static_payload_message_count"] == endpoints
        assert stats["physical_message_count"] == endpoints
        assert result.canonicalization.residual < 1e-12
        assert abs(result.canonicalization.state_norms[0] - 1) < 1e-12
        local = result.shard_state
        assert local.ownership[local.rank] == tuple(
            range(10 * local.rank, 10 * (local.rank + 1))
        )
        for offset in (0, 1):
            value = torch.ones(1, 1, 1, dtype=torch.complex128)
            for wire in local.ownership[local.rank]:
                value = (
                    value @ local.local_tensors[wire][:, :, (wire // 2 + offset) % 2, :]
                )
            factors = [torch.empty_like(value) for _ in range(world)]
            dist.all_gather(factors, value)
            expected = torch.where(
                (torch.arange(n // 2) + offset) % 2 == 0,
                (theta / 2).cos(),
                -1j * (theta / 2).sin(),
            ).prod()
            torch.testing.assert_close(
                torch.stack(factors).prod(), expected, rtol=1e-11, atol=1e-22
            )


def check_capped_exchange(world: int) -> None:
    class DynamicTransport(TorchDistributedMPSTensorTransport):
        """Keep explicit subclass behavior as the reference protocol."""

    n = 3 * world + 1
    circuit = Circuit(n, bsz=2)
    for layer in range(3):
        for q in range(n - 1):
            circuit.rxx(q + 1, q, 0.1 + layer * 0.2)
        for q in reversed(range(n - 1)):
            circuit.ryy(q, q + 1, 0.07 * (q + 1))
    reset_mps_p2p_stats()
    control = execute_torch_distributed_mps_forward(
        circuit, max_bond=3, p2p_transport=DynamicTransport()
    )
    baseline = mps_p2p_stats()
    assert baseline["static_payload_message_count"] == 0
    reset_mps_p2p_stats()
    result = execute_torch_distributed_mps_forward(circuit, max_bond=3)
    stats = mps_p2p_stats()
    assert stats["physical_message_count"] < baseline["physical_message_count"]
    assert stats["logical_payload_bytes"] == baseline["logical_payload_bytes"]
    assert result.partition_history == control.partition_history
    assert result.truncation_records == control.truncation_records
    assert max(result.bond_dimensions) == 3
    for q, tensor in result.shard_state.local_tensors.items():
        assert tensor.shape[0] == 2
        assert torch.equal(tensor, control.shard_state.local_tensors[q])


def main() -> None:
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        check_report_rows(world)
        check_independent_pairs(world)
        check_capped_exchange(world)
        reset_mps_p2p_stats()
        circuit = workload(world)
        center = circuit.n_wires // 2
        result = execute_torch_distributed_mps_forward(
            circuit,
            max_bond=2,
            canonical_center=center,
            global_error_budget=1.0,
            truncation_gradient_policy="approximate",
            rebalance_threshold=1.01,
        )
        stats = mps_p2p_stats()
        sweep_endpoints = result.canonicalization.messages_by_rank[rank] - 1
        assert (
            stats["static_payload_message_count"]
            == result.boundary_messages + sweep_endpoints
        )
        assert stats["descriptor_message_count"] <= result.rebalance_messages
        summary = result.summary()
        assert summary["orthogonality_center"] == center
        assert summary["mixed_canonical_residual"] < 2e-5
        assert summary["truncation_error"] > 0
        assert summary["truncation_semantics"] == "approximate"
        assert summary["error_budget_satisfied"]
        assert summary["canonicalization_bytes_by_rank"]
        minimum_collective_bytes = 32 + 8 * circuit.bsz
        assert (
            min(summary["canonicalization_bytes_by_rank"]) >= minimum_collective_bytes
        )
        # One metrics collective plus the transfer endpoints for each sweep.
        expected_messages = [1] * world
        for owner, sites in enumerate(result.shard_state.ownership[:-1]):
            sweeps = 1 + int(sites[-1] >= center)
            expected_messages[owner] += sweeps
            expected_messages[owner + 1] += sweeps
        assert list(summary["canonicalization_messages_by_rank"]) == expected_messages
        assert max(summary["canonicalization_temporary_bytes_by_rank"]) > 0
        assert summary["truncation_gradient_metadata"]["exact"] is False

        gathered = gather_mps_for_validation(result)
        if rank == 0:
            assert gathered is not None
            reference = run_mps(circuit, max_bond=2)
            torch.testing.assert_close(
                gathered.to_statevector(),
                reference.to_statevector(),
                atol=4e-5,
                rtol=4e-5,
            )
            expected_error = sum(reference.truncation_errors)
            assert abs(summary["truncation_error"] - expected_error) < 1e-6
            assert gathered.mixed_canonical_residual(center) < 2e-5
            torch.testing.assert_close(
                gathered.state_norm(),
                torch.tensor(summary["state_norms"]),
                atol=2e-5,
                rtol=2e-5,
            )
            print(
                json.dumps(
                    {"world_size": world, "status": "passed", **summary}, default=str
                )
            )
        reset_mps_p2p_stats()
        execute_torch_distributed_mps_forward(circuit, max_bond=2, cutoff=1e-6)
        dynamic = mps_p2p_stats()
        assert dynamic["static_payload_message_count"] == 0
        assert dynamic["descriptor_message_count"] > 0
        try:
            execute_torch_distributed_mps_forward(
                circuit,
                max_bond=2,
                global_error_budget=0.0,
                error_budget_policy="enforce",
                truncation_gradient_policy="approximate",
            )
        except RuntimeError as error:
            assert "exceeded global_error_budget" in str(error)
        else:
            raise AssertionError("error budget violation did not fail closed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
