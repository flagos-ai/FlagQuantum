"""Reject changes of transport, rank ownership or timing in TLE experiments."""

from typing import Any

import pytest

from benchmarks.mps_tle_audit import compare

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


def _row(mode: str) -> dict[str, Any]:
    n = 1 if mode == "prime" else 9
    active = mode in ("fused", "hybrid")
    duration = {"prime": 8, "nccl": 5, "hybrid": 4, "fused": 3}[mode]
    ranks = []
    for i in range(4):
        peers = {str(j): [1, 64] for j in range(4) if abs(j - i) == 1}
        total = len(peers)
        ranks.append(
            dict(
                rank=i,
                node_rank=i // 2,
                local_rank=i % 2,
                host_token=str(i // 2),
                device_token=str(i),
                sites=[i],
                sends_by_peer=peers,
                samples_ms=[duration if i == 1 else 1] * n,
                p2p=dict(
                    logical_tensor_count=total,
                    logical_payload_bytes=64 * total,
                    physical_message_count=2 * total,
                    stream_ordered_count=2 * total,
                    local_exchange_count=2 if active else 0,
                    local_exchange_bytes=128 if active else 0,
                ),
            )
        )
    return dict(
        case=dict(family="brickwork", wires=4),
        world_size=4,
        local_world_size=2,
        node_count=2,
        rank_ownership=ranks,
        planned_transport=mode,
        link_checks_per_edge=32,
        window_bytes_per_rank=65792,
        passed=True,
        ownership_ok=True,
        canonical_ok=True,
        transport_ok=True,
        diagnostic_only=True,
        stream_ordered=True,
        planned_exchange=True,
        sharded_triton=True,
        scalability_claim_allowed=False,
        release_gate_allowed=False,
        defer_sends=False,
        direct_p2p=False,
        overlap_boundary_work=False,
        backend="nccl",
        distribution_semantics="sharded_across_ranks",
        blockers=["diagnostic"],
        memory={"peak_allocated_bytes": 1024},
        validation_full_gathers=1,
        balanced_reference_fidelity=1.0,
        fidelity_vs_local=1.0,
        balanced_reference_norm2=1.0,
        local_norm2=1.0,
        norm2=1.0,
        all_rank_tle_calls=80 if active else 0,
        samples_ms=[duration] * n,
        median_ms=duration,
        communication=dict(
            p2p_by_scope=dict(
                intra_node=dict(sends=4, payload_bytes=256),
                inter_node=dict(sends=2, payload_bytes=128),
            )
        ),
    )


def _experiment(start: int = 0) -> list[dict[str, Any]]:
    modes = ["nccl", "hybrid", "fused"]
    order = modes[start:] + modes[:start]
    return [_row(m) for m in ["prime", *order, *reversed(order)]]


@pytest.mark.parametrize("start", range(3))
def test_rotated_transport_counts(start: int) -> None:
    assert compare(_experiment(start)) == ([[4, 256], [2, 128]], [5, 4, 3])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("planned_transport", "nccl"),
        ("all_rank_tle_calls", 79),
        ("link_checks_per_edge", 31),
        ("balanced_reference_fidelity", 0.9),
        ("local_norm2", 1.2),
        ("samples_ms", [1] * 9),
        ("scalability_claim_allowed", True),
        ("release_gate_allowed", True),
        ("diagnostic_only", False),
    ],
)
def test_invalid_fused_evidence(key: str, value: Any) -> None:
    rows = _experiment()
    rows[3][key] = value
    with pytest.raises(ValueError):
        compare(rows)


@pytest.mark.parametrize(
    "key",
    [
        "local_exchange_count",
        "local_exchange_bytes",
        "physical_message_count",
        "stream_ordered_count",
    ],
)
def test_exchange_mismatch(key: str) -> None:
    rows = _experiment()
    rows[4]["rank_ownership"][1]["p2p"][key] += 1
    with pytest.raises(ValueError):
        compare(rows)


def test_cross_node_transfer_cannot_be_local() -> None:
    rows = _experiment()
    rows[2]["rank_ownership"][2]["host_token"] = "0"
    with pytest.raises(ValueError):
        compare(rows)
