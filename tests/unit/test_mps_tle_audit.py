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


def _receive_rows() -> list[dict[str, Any]]:

    rows = []
    for i, mode in enumerate(
        ["overlap", "scheduled", "hybrid", "hybrid", "scheduled", "overlap"]
    ):
        active = mode == "hybrid"
        b = _row("hybrid" if active else "nccl")
        b["case"] = dict(
            family="brickwork", wires=1024, depth=10, cap=16, seed=302 + i // 3
        )
        b["cuquantum_mps"] = dict(
            version="test",
            passed=True,
            metrics=dict(
                gesvd=dict(norm2=1.0, reference=0.5, strict=1.0, balanced=1.0),
                sharded=dict(norm2=1.0, reference=0.5, strict=1.0),
            ),
        )
        b["fidelity_vs_untruncated"] = 0.5
        b.update(
            planned_transport=mode,
            overlap_boundary_work=mode != "scheduled",
            wide_prefix=True,
            extended_prefix=True,
            reuse_forward_schedule=True,
            packed_forward_reports=True,
        )
        b["samples_ms"] *= 3
        b["all_rank_tle_calls"] = 224 if active else 0
        for j, rank in enumerate(b["rank_ownership"]):
            rank.update(
                sites=list(range(256 * j, 256 * (j + 1))),
                schedule_builds=1,
                schedule_hits=27,
                packed_rows=28,
                packed_decodes=112,
                report_payload_bytes=512,
                report_collective_input_bytes=1024,
            )
            rank["samples_ms"] *= 3
            rank["p2p"]["local_overlap_count"] = int(active)
        rows.append(b)
    return rows


def test_receive_stream_trial_counts_only_local_receives() -> None:
    from benchmarks.mps_tle_audit import check_receive_stream

    rows = _receive_rows()
    assert check_receive_stream(rows) == [0, 0, 4, 4, 0, 0]
    for index, count in ((0, 1), (1, 1), (2, 2), (2, True), (3, -1)):
        stats = rows[index]["rank_ownership"][1]["p2p"]
        old = stats["local_overlap_count"]
        stats["local_overlap_count"] = count
        with pytest.raises(ValueError):
            check_receive_stream(rows)
        stats["local_overlap_count"] = old
    rows[1]["stream_ordered"] = False
    with pytest.raises(ValueError):
        check_receive_stream(rows)


def _polar_rows() -> list[dict[str, Any]]:
    rows = []
    for index, mode in enumerate(("nccl", "pull", "push", "push", "pull", "nccl")):
        b = _row("nccl")
        local = mode != "nccl"
        b.update(
            case=dict(
                family="brickwork", wires=512, depth=10, cap=32, seed=302 + index // 3
            ),
            planned_transport=mode,
            link_checks_per_edge=64,
            window_bytes_per_rank=131328,
            controlled_expansions=2555,
            canonical_center=256,
            wide_prefix=True,
            extended_prefix=True,
            reuse_forward_schedule=True,
            packed_forward_reports=True,
            polar_sweep=True,
            long_polar=True,
            expansion_buckets=True,
            exact_controls=True,
            long_sweep=True,
            narrow_sweep=True,
            fast_sweep=True,
            overlap_boundary_work=True,
            fidelity_vs_untruncated=1.0,
            all_rank_tle_calls=112 if local else 0,
            cuquantum_mps=dict(
                version="test",
                passed=True,
                metrics=dict(
                    gesvd=dict(norm2=1.0, reference=1.0, strict=1.0, balanced=1.0),
                    sharded=dict(norm2=1.0, reference=1.0, strict=1.0),
                ),
            ),
        )
        b["communication"]["p2p_by_scope"] = dict(
            intra_node=dict(sends=2, payload_bytes=16384),
            inter_node=dict(sends=1, payload_bytes=8192),
        )
        b["samples_ms"] *= 3
        for i, r in enumerate(b["rank_ownership"]):
            peer = [1, 2, None, 2][i]
            r.update(
                sites=list(range(i * 128, (i + 1) * 128)),
                boundary_messages=0,
                sends_by_peer={} if peer is None else {str(peer): [1, 8192]},
                schedule_builds=1,
                schedule_hits=27,
                packed_rows=28,
                packed_decodes=112,
                report_payload_bytes=512,
                report_collective_input_bytes=1024,
            )
            r["samples_ms"] *= 3
            r["p2p"].update(
                logical_tensor_count=int(i != 2),
                logical_payload_bytes=8192 * int(i != 2),
                physical_message_count=(2 if i in (1, 2) else 1),
                stream_ordered_count=2 if i in (1, 2) else 1,
                local_exchange_bytes=8192 if local else 0,
                local_exchange_count=int(local),
                local_overlap_count=0,
            )
        rows.append(b)
    return rows


def test_polar_exchange_checks_inward_transfers() -> None:
    from benchmarks.mps_tle_audit import check_polar_exchange

    rows = _polar_rows()
    assert check_polar_exchange(rows) == [0, 4, 4, 4, 4, 0]
    for key, value in (
        ("all_rank_tle_calls", 111),
        ("window_bytes_per_rank", 65792),
        ("planned_transport", "pull"),
        ("link_checks_per_edge", 32),
        ("long_polar", False),
        ("balanced_reference_norm2", 0.9),
    ):
        rows = _polar_rows()
        rows[2][key] = value
        with pytest.raises(ValueError):
            check_polar_exchange(rows)
    for key, value in (("sends_by_peer", {"0": [1, 8192]}), ("boundary_messages", 1)):
        rows = _polar_rows()
        rows[3]["rank_ownership"][1][key] = value
        with pytest.raises(ValueError):
            check_polar_exchange(rows)
    rows = _polar_rows()
    rows[4]["cuquantum_mps"]["metrics"]["sharded"]["strict"] = 0.9
    with pytest.raises(ValueError):
        check_polar_exchange(rows)


@pytest.mark.parametrize("forecast", [True, False])
def test_async_publications(forecast: bool) -> None:
    from copy import deepcopy

    from benchmarks.mps_tle_audit import check_async_exchange, check_polar_exchange

    rows = _polar_rows()
    for b in rows:
        mode = {"nccl": "nccl", "pull": "push", "push": "async"}[b["planned_transport"]]
        local = mode != "nccl"
        b.update(
            planned_transport=mode,
            world_size=8,
            local_world_size=8,
            node_count=1,
            link_checks_per_edge=96,
            acknowledgements_checked=True,
            boundary_trial=forecast,
            early_transfer=True,
            polar_pipeline=True,
            reuse_forward_reports=True,
            expansion_graph=True,
            all_rank_tle_calls=392 if local else 0,
        )
        b["communication"]["p2p_by_scope"] = dict(
            intra_node=dict(sends=7, payload_bytes=7 * 8192),
            inter_node=dict(sends=0, payload_bytes=0),
        )
        ranks = b["rank_ownership"]
        ranks.extend(deepcopy(ranks))
        for i, r in enumerate(ranks):
            count = 1 if i in (0, 7) else 2
            r.update(
                rank=i,
                node_rank=0,
                local_rank=i,
                host_token="0",
                device_token=str(i),
                sites=list(range(64 * i, 64 * (i + 1))),
                sends_by_peer=(
                    {} if i == 4 else {str(i + 1 if i < 4 else i - 1): [1, 8192]}
                ),
                packed_decodes=224,
                report_decoder_calls=224,
                report_decoder_hits=216,
                forecast_sends=28 if forecast and i in (2, 5) else 0,
                forecast_retries=0,
            )
            r["p2p"].update(
                logical_tensor_count=int(i != 4),
                logical_payload_bytes=8192 * int(i != 4),
                physical_message_count=count,
                stream_ordered_count=count,
                local_exchange_count=count if local else 0,
                local_exchange_bytes=count * 8192 if local else 0,
            )
    assert check_async_exchange(rows, forecast=forecast) == [0, 14, 14, 14, 14, 0]
    with pytest.raises(ValueError):
        check_polar_exchange(rows)
    with pytest.raises(ValueError):
        check_async_exchange(rows, forecast=not forecast)
    for obj, key, value in (
        (rows[2], "acknowledgements_checked", False),
        (rows[3], "link_checks_per_edge", 64),
        (rows[3], "all_rank_tle_calls", 390),
        (rows[3], "planned_transport", "push"),
        (rows[2]["rank_ownership"][2], "forecast_sends", 27),
        (rows[2]["rank_ownership"][1], "forecast_retries", 1),
    ):
        saved = obj[key]
        obj[key] = value
        with pytest.raises(ValueError):
            check_async_exchange(rows, forecast=forecast)
        obj[key] = saved


def test_polar_frozen_seeds():
    from benchmarks.mps_forward_parity import Case
    from benchmarks.mps_frozen_inputs import sharded_gates
    from benchmarks.mps_tle_audit import check_polar_exchange

    rows = _polar_rows()
    for row in rows:
        _, metadata = sharded_gates(Case(**row["case"]))
        row.update(metadata)
        for rank in row["rank_ownership"]:
            rank.update(metadata)
    assert check_polar_exchange(rows) == [0, 4, 4, 4, 4, 0]
    for entry in (rows[-1], *rows[-1]["rank_ownership"]):
        entry["gate_sha256"] = rows[0]["gate_sha256"]
    with pytest.raises(ValueError, match="Invalid frozen"):
        check_polar_exchange(rows)


def test_receive_trial_authenticates_each_seed_and_gpu_comparison() -> None:
    from benchmarks.mps_forward_parity import Case
    from benchmarks.mps_frozen_inputs import sharded_gates
    from benchmarks.mps_tle_audit import check_receive_stream

    rows = _receive_rows()
    for seed in (302, 303):
        _, identity = sharded_gates(Case("brickwork", 1024, 10, 16, seed))
        for row in rows:
            if row["case"]["seed"] == seed:
                row.update(identity)
                for rank in row["rank_ownership"]:
                    rank.update(identity)
    assert rows[0]["gate_sha256"] != rows[-1]["gate_sha256"]
    assert (
        rows[-1]["gate_sha256"]
        == "25152535ff2be08646ca7eba888b3f0a58afa6250658016351ef33c728cfde77"
    )
    assert check_receive_stream(rows) == [0, 0, 4, 4, 0, 0]
    rows[1]["rank_ownership"][1]["gate_sha256"] = rows[4]["gate_sha256"]
    with pytest.raises(ValueError, match="input"):
        check_receive_stream(rows)
    invalid = _receive_rows()
    invalid[2]["cuquantum_mps"]["metrics"]["gesvd"]["balanced"] = 0.95
    with pytest.raises(ValueError, match="capped"):
        check_receive_stream(invalid)
    invalid = _receive_rows()
    invalid[1]["cuquantum_mps"]["metrics"]["sharded"]["strict"] = 0.9
    with pytest.raises(ValueError, match="cuQuantum"):
        check_receive_stream(invalid)


def _bridge_rows():
    from copy import deepcopy

    from benchmarks.mps_forward_parity import Case
    from benchmarks.mps_frozen_inputs import sharded_gates

    rows = _receive_rows()
    for start in (0, 3):
        _, meta = sharded_gates(Case("brickwork", 1024, 10, 16, 302 + start // 3))
        rows[start + 1] = deepcopy(rows[2 if start == 0 else 3])
        for row in rows[start : start + 3]:
            row.update(
                **meta,
                flagcx_probe_steps=32,
                flagcx_rank_traffic=[[0] * 4 for _ in range(4)],
            )
            for rank in row["rank_ownership"]:
                rank.update(meta)
    for i in (2, 3):
        row = rows[i]
        row["planned_transport"] = "flagcx"
        for j in (1, 2):
            row["flagcx_rank_traffic"][j] = [28, 1792, 28, 1792]
            row["rank_ownership"][j]["p2p"].update(
                remote_exchange_count=2,
                remote_exchange_bytes=128,
                remote_overlap_count=1,
            )
    return rows


def test_flagcx_bridge_matched_frozen_endpoints() -> None:
    from copy import deepcopy

    from benchmarks.mps_tle_audit import check_flagcx_bridge, check_receive_stream

    rows = _bridge_rows()
    result = check_flagcx_bridge(rows)
    assert result["combined_speedup"] == pytest.approx(1.25)
    assert result["flagcx_incremental_speedup"] == 1
    assert result["blocks"][2]["p90_ms"] == 4
    with pytest.raises(ValueError):
        check_receive_stream(rows)
    for obj, key, value in (
        (rows[2]["flagcx_rank_traffic"][2], 2, 27),
        (rows[3]["flagcx_rank_traffic"][1], 1, 1791),
        (rows[1]["flagcx_rank_traffic"][0], 0, 1),
        (rows[2], "flagcx_probe_steps", 0),
        (rows[2]["rank_ownership"][1]["p2p"], "remote_exchange_bytes", 64),
        (rows[2]["rank_ownership"][2]["p2p"], "remote_overlap_count", 2),
        (rows[2], "gate_sha256", "invalid"),
    ):
        old = obj[key]
        obj[key] = value
        with pytest.raises(ValueError):
            check_flagcx_bridge(rows)
        obj[key] = old

    assert "interaction_ratio" not in result
    controls = []
    for base, combined in ((rows[0], rows[2]), (rows[5], rows[3])):
        control = deepcopy(base)
        control["planned_transport"] = "remote_only"
        control["flagcx_rank_traffic"] = deepcopy(combined["flagcx_rank_traffic"])
        for rank, src in zip(
            control["rank_ownership"], combined["rank_ownership"], strict=True
        ):
            rank["p2p"].update(
                {k: v for k, v in src["p2p"].items() if k.startswith("remote_")}
            )
            rank["samples_ms"] = [4.0] * 24 + [6.0] * 3
        control["samples_ms"] = [4.0] * 24 + [6.0] * 3
        control["median_ms"] = 4.0
        controls.append(control)
    full = rows[:3] + controls + rows[3:]
    report = check_flagcx_bridge(full)
    assert report["flagcx_only_speedup"] == pytest.approx(1.25)
    assert report["tle_with_flagcx_speedup"] == pytest.approx(1)
    assert report["interaction_ratio"] == pytest.approx(0.8)
    assert report["p90"]["flagcx_only_speedup"] == pytest.approx(5 / 6)
    assert report["blocks"][4]["max_ms"] == 6
    for invalid in (full[:7], full[:3] + controls[::-1] + full[5:]):
        with pytest.raises(ValueError):
            check_flagcx_bridge(invalid)
    controls[0]["all_rank_tle_calls"] = 1
    with pytest.raises(ValueError):
        check_flagcx_bridge(full)


def _write_rows():
    from copy import deepcopy

    base = _bridge_rows()
    rows = []
    for seed in (0, 1):
        block = []
        for name, protocol, remote, duration in (
            ("overlap", "nccl", False, 8),
            ("hybrid", "pull", False, 6),
            ("flagcx", "pull", True, 5),
            ("remote_only", "nccl", True, 7),
            ("write", "push", False, 5),
            ("write_flagcx", "push", True, 4),
            ("deferred_flagcx", "async", True, 2 + seed),
            ("deferred", "async", False, 4),
        ):
            origin, hybrid, combined = base[:3] if not seed else base[3:][::-1]
            row = deepcopy(origin if protocol == "nccl" else hybrid)
            row.update(
                planned_transport=name,
                bridge_writes=True,
                acknowledgements_checked=True,
                window_bytes_per_rank=131328,
                link_checks_per_edge=96,
                median_ms=duration,
                samples_ms=[duration] * 24 + [9] * 3,
                local_rank_transfers=[
                    dict(
                        protocol=protocol,
                        calls={str(i ^ 1): 0 if protocol == "nccl" else 56},
                    )
                    for i in range(4)
                ],
            )
            if remote:
                row["flagcx_rank_traffic"] = deepcopy(combined["flagcx_rank_traffic"])
            for rank, src in zip(
                row["rank_ownership"], combined["rank_ownership"], strict=True
            ):
                rank["samples_ms"] = row["samples_ms"].copy()
                rank["shard_sha256"] = [f"{rank['rank']:064x}"] * 28
                rank["validated_shard_sha256"] = rank["shard_sha256"][-1]
                if remote:
                    rank["p2p"].update(
                        {k: v for k, v in src["p2p"].items() if k.startswith("remote_")}
                    )
            block.append(row)
        rows.extend(block[::-1] if seed else block)
    return rows


def test_write_bridge_effects():
    from benchmarks.mps_tle_audit import check_flagcx_bridge

    result = check_flagcx_bridge(_write_rows())
    assert result["push_combined_speedup"] == pytest.approx(2)
    assert result["deferred_combined_speedup"] == pytest.approx(8 / 6**0.5)
    assert result["deferred_vs_push_with_flagcx"] == pytest.approx(4 / 6**0.5)
    assert result["deferred_interaction_ratio"] == pytest.approx(3.5 / 6**0.5)
    assert result["p90"]["deferred_combined_speedup"] == pytest.approx(1)


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "window",
        "probe",
        "ack",
        "kernel",
        "traffic",
        "remote",
        "partial",
        "mixed",
    ],
)
def test_write_bridge_rejects_incomplete_evidence(change):
    from benchmarks.mps_tle_audit import check_flagcx_bridge

    rows = _write_rows()
    row = rows[6]
    if change == "order":
        rows[6], rows[7] = rows[7], rows[6]
    elif change == "window":
        row["window_bytes_per_rank"] = 65792
    elif change == "probe":
        row["link_checks_per_edge"] = 32
    elif change == "ack":
        row["acknowledgements_checked"] = False
    elif change == "kernel":
        row["local_rank_transfers"][3]["protocol"] = "push"
    elif change == "traffic":
        row["local_rank_transfers"][1]["calls"]["0"] = 55
    elif change == "remote":
        row["flagcx_rank_traffic"][2][0] = 0
    elif change == "partial":
        rows = rows[:4] + rows[-4:]
    else:
        rows[-1]["bridge_writes"] = False
    with pytest.raises(ValueError):
        check_flagcx_bridge(rows)


def test_bridge_slow_rank_spike_changes_total_without_changing_p90():
    from benchmarks.mps_tle_audit import check_flagcx_bridge

    rows = _write_rows()
    # Only one worker stalls in the first seed's deferred FlagCX block.
    rows[6]["samples_ms"][-1] = 909
    rows[6]["rank_ownership"][1]["samples_ms"][-1] = 909
    report = check_flagcx_bridge(rows)
    key = "deferred_combined_speedup"
    assert report[key] > 3
    assert report["p90"][key] == pytest.approx(1)
    assert report["blocks"][6]["total_ms"] == 975
    assert report["total"][key] == pytest.approx(219 / (975 * 99) ** 0.5)
    assert report["worst"][key] == pytest.approx((9 / 909) ** 0.5)
    assert report["pooled_total"][key] == pytest.approx(438 / (975 + 99))
    rows = [r for r in report["paired"] if r["mode"] == "deferred_flagcx"]
    assert len(rows) == 4
    for row in rows:
        assert row["baseline"] in ("deferred", "overlap")
        if row["seed"] == 302:
            assert row["slower_over_5pct"] == ["total_ms", "max_ms"]
        else:
            assert row["slower_over_5pct"] == []
            base_ms = 4 if row["baseline"] == "deferred" else 8
            assert row["speedup"]["median_ms"] == pytest.approx(base_ms / 3)


def test_polar_speedups_keep_slowest_rank_and_match_reversed_order():
    from benchmarks.mps_tle_audit import polar_speedups

    rows = _polar_rows()
    before = polar_speedups(rows)["speedup_vs_nccl"]
    rows[3]["samples_ms"][-1] = 999
    with pytest.raises(ValueError):
        polar_speedups(rows)
    rows[3]["rank_ownership"][1]["samples_ms"][-1] = 999
    after = polar_speedups(rows)["speedup_vs_nccl"]
    assert after["pull"] == before["pull"]
    assert after["push"]["by_seed"][302] == before["push"]["by_seed"][302]
    a = after["push"]["by_seed"][303]
    b = before["push"]["by_seed"][303]
    assert a["median_ms"] == b["median_ms"]
    assert a["p90_ms"] == b["p90_ms"]
    assert a["max_ms"] == pytest.approx(max(rows[5]["samples_ms"]) / 999)
    assert a["total_ms"] < b["total_ms"]
    assert after["push"]["geomean"]["total_ms"] < before["push"]["geomean"]["total_ms"]


@pytest.mark.parametrize(
    "change", ["warmup", "middle", "final", "short", "bad", "absent", "gathered"]
)
def test_write_bridge_requires_all_shard_outputs(change):
    from benchmarks.mps_tle_audit import check_flagcx_bridge

    rows = _write_rows()
    worker = rows[9]["rank_ownership"][2]
    hashes = worker["shard_sha256"]
    if change == "gathered":
        worker["validated_shard_sha256"] = "b" * 64
    elif change == "absent":
        del worker["shard_sha256"]
    elif change == "short":
        hashes.pop()
    elif change == "bad":
        worker["shard_sha256"] = ["x" * 64] * 28
    else:
        hashes[{"warmup": 0, "middle": 13, "final": -1}[change]] = "a" * 64
    with pytest.raises(ValueError, match="rank 2"):
        check_flagcx_bridge(rows)


def test_shard_digest_binds_logical_values_and_site_metadata():
    import torch

    from benchmarks.mps_sharded_forward import _shard_digest

    x = torch.tensor([[1j, 2], [3, 4]], dtype=torch.complex64).T
    y = x.conj()
    base = _shard_digest({1: x, 3: y})
    assert base == _shard_digest({3: y.resolve_conj(), 1: x.contiguous()})
    for other in (x, y.flatten(), y.cdouble(), y + 1):
        assert base != _shard_digest({1: x, 3: other})
    assert base != _shard_digest({1: x, 2: y})


def _exact_bridge_rows():
    from benchmarks.mps_bridge_modes import BRIDGE

    rows = _write_rows()
    for row in rows:
        choice = BRIDGE[row["planned_transport"]]
        local = choice.local != "nccl"
        row["case"]["cap"] = 32
        row["cuquantum_mps"]["double"] = True
        row.update(
            controlled_expansions=5115,
            exact_controls=True,
            expansion_buckets=True,
            inward_canonicalization=True,
            canonical_center=512,
            reference_norm2=1.0,
            fidelity_vs_untruncated=1.0,
            all_rank_tle_calls=112 if local else 0,
        )
        for metric in row["cuquantum_mps"]["metrics"].values():
            metric["reference"] = 1.0
        row["communication"]["p2p_by_scope"] = dict(
            intra_node=dict(sends=2, payload_bytes=16384),
            inter_node=dict(sends=1, payload_bytes=8192),
        )
        if choice.flagcx:
            row["flagcx_rank_traffic"][1:3] = [[28, 229376, 0, 0], [0, 0, 28, 229376]]
        for i, rank in enumerate(row["rank_ownership"]):
            row["local_rank_transfers"][i]["calls"] = {str(i ^ 1): 28 if local else 0}
            dst = (1, 2, None, 2)[i]
            rank.update(
                boundary_bytes=0,
                boundary_messages=0,
                sends_by_peer={} if dst is None else {str(dst): [1, 8192]},
            )
            remote = choice.flagcx and i in (1, 2)
            rank["p2p"].update(
                logical_tensor_count=int(i != 2),
                logical_payload_bytes=8192 * int(i != 2),
                physical_message_count=2 if i in (1, 2) else 1,
                stream_ordered_count=2 if i in (1, 2) else 1,
                local_exchange_bytes=8192 if local else 0,
                local_exchange_count=int(local),
                local_overlap_count=0,
                remote_exchange_count=int(remote),
                remote_exchange_bytes=8192 if remote else 0,
                remote_overlap_count=0,
            )
    return rows


def test_exact_bridge_accepts_inward_only_and_matches_frozen_inputs():
    from benchmarks.mps_tle_audit import check_flagcx_bridge

    rows = _exact_bridge_rows()
    report = check_flagcx_bridge(rows, exact=True)
    assert report["cap"] == 32
    assert report["reference_dtype"] == "complex128"
    assert report["deferred_combined_speedup"] == pytest.approx(8 / 6**0.5)
    with pytest.raises(ValueError):
        check_flagcx_bridge(rows)
    with pytest.raises(ValueError):
        check_flagcx_bridge(_write_rows(), exact=True)


def test_exact_bridge_rejects_extra_sends_and_incomplete_expansion():
    from copy import deepcopy

    from benchmarks.mps_tle_audit import check_flagcx_bridge

    source = _exact_bridge_rows()
    changes = ("expansion", "local", "remote", "extra", "payload", "ideal", "precision")
    for key in changes:
        rows = deepcopy(source)
        row = rows[6]
        if key == "expansion":
            row["controlled_expansions"] -= 1
        elif key == "local":
            row["local_rank_transfers"][2]["calls"].clear()
        elif key == "remote":
            row["flagcx_rank_traffic"][2][0] = 28
        elif key == "extra":
            row["rank_ownership"][2]["sends_by_peer"]["1"] = [1, 8192]
        elif key == "precision":
            del row["cuquantum_mps"]["double"]
        elif key == "payload":
            row["rank_ownership"][1]["sends_by_peer"]["2"] = [1, 4096]
        else:
            row["reference_norm2"] = 0.99
        with pytest.raises(ValueError):
            check_flagcx_bridge(rows, exact=True)
