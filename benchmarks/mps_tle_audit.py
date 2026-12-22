"""Audit MPS peer exchange experiments without importing FlagTree."""

from math import fsum, isfinite
from statistics import median
from typing import Any

from benchmarks.mps_bridge_modes import BRIDGE, bridge_order


def _require(ok: object) -> None:
    if not ok:
        raise ValueError("Invalid diagnostic evidence")


def _traffic(
    b: dict[str, Any],
    *,
    stream_trial: bool = False,
    polar: bool = False,
    delayed: bool = False,
    bridge: bool = False,
) -> list[list[int]]:
    ranks = b["rank_ownership"]
    w = b["world_size"]
    width = b["local_world_size"]
    modes = {"hybrid": 9, "fused": 9, "nccl": 9, "prime": 1}
    if stream_trial:
        modes = {"overlap": 27, "scheduled": 27, "hybrid": 27}
    if polar:
        modes = {"nccl": 27, "pull": 27, "push": 27}
    if delayed:
        modes = {"nccl": 27, "push": 27, "async": 27}
    writes = bridge and b.get("bridge_writes") is True
    if bridge:
        modes = dict.fromkeys(bridge_order(writes), 27)
    mode = b["planned_transport"]
    _require(
        mode in modes
        and b["link_checks_per_edge"]
        == (96 if delayed or writes else 64 if polar else 32)
        and b["window_bytes_per_rank"] == (131328 if polar or writes else 65792)
    )
    if writes:
        _require(
            b["acknowledgements_checked"] is True
            and len(b["local_rank_transfers"]) == w
        )
    n = modes[mode]
    if writes:
        from benchmarks.mps_sharded_forward import _check_shard_replays

        _check_shard_replays(ranks, n, gathered=True)
    hybrid = (
        BRIDGE[mode].local != "nccl"
        if bridge
        else mode in ("hybrid", "fused", "pull", "push", "async")
    )
    _require(
        all(
            b[k] is True
            for k in (
                "passed",
                "ownership_ok",
                "canonical_ok",
                "transport_ok",
                "diagnostic_only",
                "stream_ordered",
                "planned_exchange",
                "sharded_triton",
            )
        )
    )
    _require(
        all(
            b[k] is False
            for k in (
                "scalability_claim_allowed",
                "release_gate_allowed",
                "defer_sends",
                "direct_p2p",
            )
        )
    )
    overlap = stream_trial and mode != "scheduled"
    _require(b["overlap_boundary_work"] is overlap)
    _require(
        b["backend"] == "nccl" and b["distribution_semantics"] == "sharded_across_ranks"
    )
    _require(b["blockers"] and b["memory"] and b["validation_full_gathers"] == 1)
    _require(len(ranks) == w and width in (2, 4, 8) and w in (width, 2 * width))
    _require(len(set(r["host_token"] for r in ranks)) == b["node_count"] == w // width)
    _require(len(set((r["host_token"], r["device_token"]) for r in ranks)) == w)
    _require([s for r in ranks for s in r["sites"]] == list(range(b["case"]["wires"])))
    for key in ("balanced_reference_fidelity", "fidelity_vs_local"):
        _require(abs(1 - b[key]) <= 1e-5)
    for key in ("balanced_reference_norm2", "local_norm2"):
        _require(abs(b[key] - b["norm2"]) <= 1e-4)
    local = [0] * w
    size = [0] * w
    count = [0] * w
    local_receives = [0] * w
    traffic = [[0, 0], [0, 0]]
    # At cap 32 every cut in the frozen depth-ten circuit can expand
    # exactly. Only the final inward sweep crosses ownership boundaries.
    inward = polar or (writes and b["case"]["cap"] == 32)
    if inward:
        site = b["case"]["wires"] // 2
        _require(b["canonical_center"] == site)
        center = next(i for i, r in enumerate(ranks) if site in r["sites"])
    for i, r in enumerate(ranks):
        _require(
            (r["rank"], r["node_rank"], r["local_rank"]) == (i, i // width, i % width)
        )
        _require(r["host_token"] == ranks[i - i % width]["host_token"])
        _require(
            len(r["samples_ms"]) == n
            and all(isfinite(t) and t > 0 for t in r["samples_ms"])
        )
        _require(r["sites"])
        sends = r["sends_by_peer"]
        if inward:
            # A single width-32 complex64 transfer per cut, toward the center.
            dst = i + 1 if i < center else i - 1
            expected = {} if i == center else {str(dst): [1, 8192]}
            _require(sends == expected and r["boundary_messages"] == 0)
        else:
            _require(set(sends) == {str(j) for j in (i - 1, i + 1) if 0 <= j < w})
        _require(
            ([sum(z) for z in zip(*sends.values(), strict=True)] if sends else [0, 0])
            == [r["p2p"]["logical_tensor_count"], r["p2p"]["logical_payload_bytes"]]
        )
        for peer, (c, s) in sends.items():
            j = int(peer)
            _require(type(c) is type(s) is int and min(c, s) > 0)
            cross = int(r["host_token"] != ranks[j]["host_token"])
            traffic[cross][0] += c
            traffic[cross][1] += s
            if hybrid and not cross:
                local_receives[j] += c
            for k in (i, j):
                count[k] += c
                if hybrid and not cross:
                    local[k] += c
                    size[k] += s
    for i, r in enumerate(ranks):
        p = r["p2p"]
        submitted = (
            p["local_overlap_count"]
            if stream_trial
            else p.get("local_overlap_count", 0)
        )
        _require(
            type(submitted) is int
            and 0 <= submitted <= (local_receives[i] if overlap and not inward else 0)
        )
        _require(p["physical_message_count"] == p["stream_ordered_count"] == count[i])
        _require(
            (p["local_exchange_count"], p["local_exchange_bytes"])
            == (local[i], size[i])
        )
    if writes:
        for i, item in enumerate(b["local_rank_transfers"]):
            expected_calls = {}
            for j in (i - 1, i + 1):
                if i // width == j // width:
                    sent = ranks[i]["sends_by_peer"].get(str(j), (0, 0))[0]
                    received = ranks[j]["sends_by_peer"].get(str(i), (0, 0))[0]
                    calls = (sent + received) * (n + 1)
                    expected_calls[str(j)] = calls if hybrid else 0
            _require(
                item["protocol"] == BRIDGE[mode].local
                and item["calls"] == expected_calls
                and all(type(x) is int for x in item["calls"].values())
            )
    remote = [[0, 0, 0, 0] for _ in ranks]
    if bridge:
        _require(w == 2 * width and b["flagcx_probe_steps"] == 32 and traffic[1][0] > 0)
        if BRIDGE[mode].flagcx:
            for src, dst in ((width - 1, width), (width, width - 1)):
                sent, payload = ranks[src]["sends_by_peer"].get(str(dst), (0, 0))
                remote[src][:2] = [sent, payload]
                remote[dst][2:] = [sent, payload]
        expected = [[v * (1 + n) for v in item] for item in remote]
        _require(
            b["flagcx_rank_traffic"] == expected
            and all(type(x) is int for item in b["flagcx_rank_traffic"] for x in item)
        )
    else:
        _require("flagcx_rank_traffic" not in b and "flagcx_probe_steps" not in b)
    for rank, (sent, size_out, received, size_in) in zip(ranks, remote, strict=True):
        stats = rank["p2p"]
        for key, value in (
            ("remote_exchange_count", sent + received),
            ("remote_exchange_bytes", size_out + size_in),
        ):
            _require(type(stats.get(key, 0)) is int and stats.get(key, 0) == value)
        overlaps = stats.get("remote_overlap_count", 0)
        _require(type(overlaps) is int and 0 <= overlaps <= received)
    _require(sum(local) * (1 + n) == b["all_rank_tle_calls"])
    _require(
        b["samples_ms"]
        == list(map(max, zip(*(r["samples_ms"] for r in ranks), strict=True)))
    )
    _require(b["median_ms"] == median(b["samples_ms"]))
    summary = b["communication"]["p2p_by_scope"]
    for key, (messages, payload) in zip(
        ("intra_node", "inter_node"), traffic, strict=True
    ):
        _require(summary[key] == dict(sends=messages, payload_bytes=payload))
    return traffic


def compare(rows: list[dict[str, Any]]) -> tuple[list[list[int]], list[float]]:
    """Check one primed circuit and return link totals and three medians in ms.

    The first result reports local and cross-host (messages, bytes) per
    forward pass. Medians are for NCCL, staged TLE and fused TLE, in order.
    Evidence is diagnostic only. Incomplete data raises ValueError or KeyError.
    """
    _require(len(rows) == 7)
    modes = [b["planned_transport"] for b in rows]
    _require(
        modes
        in (
            ["prime", "nccl", "hybrid", "fused", "fused", "hybrid", "nccl"],
            ["prime", "fused", "nccl", "hybrid", "hybrid", "nccl", "fused"],
            ["prime", "hybrid", "fused", "nccl", "nccl", "fused", "hybrid"],
        )
    )
    traffic = _traffic(rows[0])
    # Compare all scalar knobs, including the selected shard and sweep policies.
    varying = {
        "planned_transport",
        "all_rank_tle_calls",
        "median_ms",
        "norm2",
        "norm2_delta",
        "center_norm2",
        "canonical_residual",
        "balanced_reference_norm2",
        "balanced_reference_fidelity",
        "fidelity_vs_local",
        "fidelity_vs_untruncated",
    }
    for b in rows[1:]:
        _require(b.keys() == rows[0].keys())
        for key, value in rows[0].items():
            if key not in varying and isinstance(value, (int, float, str, bool)):
                _require(b[key] == value)
        _require(_traffic(b) == traffic)
        for a, r in zip(rows[0]["rank_ownership"], b["rank_ownership"], strict=True):
            _require(
                all(
                    a[k] == r[k]
                    for k in ("sites", "sends_by_peer", "host_token", "device_token")
                )
            )
    times = [
        median(
            t for b in rows if b["planned_transport"] == mode for t in b["samples_ms"]
        )
        for mode in ("nccl", "hybrid", "fused")
    ]
    return traffic, times


def check_receive_stream(rows: list[dict[str, Any]]) -> list[int]:
    """Audit paired NCCL and TLE trials. Return local overlapped receives per final pass."""
    return _receive(rows, bridge=False)


def _latency_blocks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks = []
    for row in rows:
        samples = sorted(row["samples_ms"])
        blocks.append(
            dict(
                seed=row["case"]["seed"],
                mode=row["planned_transport"],
                median_ms=median(samples),
                p90_ms=samples[24],
                max_ms=samples[-1],
                total_ms=fsum(samples),
            )
        )

    return blocks


def polar_speedups(
    rows: list[dict[str, Any]], *, forecast: bool | None = None
) -> dict[str, Any]:
    """Compare both seeds against their own NCCL block after validating traffic.

    Pass a boolean only for deferred acknowledgements. Neither a median
    improvement nor an isolated fast seed establishes strong scaling.
    """
    from statistics import geometric_mean

    if forecast is None:
        check_polar_exchange(rows)
    else:
        check_async_exchange(rows, forecast=forecast)
    blocks = _latency_blocks(rows)
    metrics = ("median_ms", "p90_ms", "max_ms", "total_ms")
    comparisons = {}
    for i in (1, 2):
        ratios = [
            {k: blocks[a][k] / blocks[b][k] for k in metrics}
            for a, b in ((0, i), (-1, -1 - i))
        ]
        comparisons[blocks[i]["mode"]] = {
            "by_seed": dict(zip((302, 303), ratios, strict=True)),
            "geomean": {k: geometric_mean(r[k] for r in ratios) for k in metrics},
        }
    return {"blocks": blocks, "speedup_vs_nccl": comparisons}


def _bridge_pairs(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expose individual regressions even when the aggregate is favorable."""
    lookup = {(b["seed"], b["mode"]): b for b in blocks}
    pairs = []
    for (seed, mode), block in lookup.items():
        if mode == "overlap":
            continue
        baselines = ["overlap"]
        if BRIDGE[mode].flagcx:
            # Keep the local protocol fixed to isolate inter-host FlagCX.
            for name, choice in BRIDGE.items():
                if not choice.flagcx and choice.local == BRIDGE[mode].local:
                    if name != "overlap":
                        baselines.append(name)
                    break
        for name in baselines:
            base = lookup[seed, name]
            metrics = ("median_ms", "p90_ms", "total_ms", "max_ms")
            pairs.append(
                dict(
                    seed=seed,
                    mode=mode,
                    baseline=name,
                    speedup={k: base[k] / block[k] for k in metrics},
                    slower_over_5pct=[
                        k for k in metrics if block[k] > 1.05 * base[k]
                    ],
                )
            )
    return pairs


def check_flagcx_bridge(
    rows: list[dict[str, Any]], *, exact: bool = False
) -> dict[str, Any]:
    """Verify both seeds and compare latency, tails and total slowest-rank time."""
    from statistics import geometric_mean

    _require(len(rows) in (6, 8, 16))
    _require(type(exact) is bool and (not exact or len(rows) == 16))
    _receive(rows, bridge=True, exact=exact)
    blocks = _latency_blocks(rows)

    def effects(key: str, *, pooled: bool = False) -> dict[str, float]:
        def ratio(a: int, b: int) -> float:
            if pooled:
                return (blocks[a][key] + blocks[-1 - a][key]) / (
                    blocks[b][key] + blocks[-1 - b][key]
                )
            return geometric_mean(
                blocks[i][key] / blocks[j][key] for i, j in ((a, b), (-1 - a, -1 - b))
            )

        result = dict(
            tle_speedup=ratio(0, 1),
            flagcx_incremental_speedup=ratio(1, 2),
            combined_speedup=ratio(0, 2),
        )
        if len(rows) >= 8:
            result.update(
                flagcx_only_speedup=ratio(0, 3),
                tle_with_flagcx_speedup=ratio(3, 2),
                interaction_ratio=ratio(1, 2) / ratio(0, 3),
            )
        if len(rows) == 16:
            result.update(
                push_speedup=ratio(0, 4),
                push_combined_speedup=ratio(0, 5),
                push_flagcx_incremental_speedup=ratio(4, 5),
                push_vs_pull_with_flagcx=ratio(2, 5),
                deferred_speedup=ratio(0, 7),
                deferred_combined_speedup=ratio(0, 6),
                deferred_flagcx_incremental_speedup=ratio(7, 6),
                deferred_vs_push_with_flagcx=ratio(5, 6),
                deferred_vs_push_with_nccl=ratio(4, 7),
                deferred_interaction_ratio=ratio(7, 6) / ratio(0, 3),
            )
        return result

    return dict(
        blocks=blocks,
        cap=rows[0]["case"]["cap"],
        reference_dtype="complex128" if exact else "complex64",
        **effects("median_ms"),
        p90=effects("p90_ms"),
        worst=effects("max_ms"),
        total=effects("total_ms"),
        pooled_total=effects("total_ms", pooled=True),
        paired=_bridge_pairs(blocks),
        diagnostic_only=True,
    )


def _receive(
    rows: list[dict[str, Any]], *, bridge: bool, exact: bool = False
) -> list[int]:
    from dataclasses import asdict

    from benchmarks.mps_frozen_inputs import audit_sharded_inputs
    from benchmarks.mps_strong_scaling import (
        Case,
        _check_balanced_reference,
        _check_cuquantum,
        _check_packed_reports,
        _check_schedule,
    )

    _require(len(rows) == 6 or (bridge and len(rows) in (8, 16)))
    version = rows[0]["cuquantum_mps"]["version"]
    for i, row in enumerate(rows):
        seed = 302 + i // (len(rows) // 2)
        case = Case("brickwork", 1024, 10, 32 if exact else 16, seed)
        _require(row["case"] == asdict(case))
        gates = audit_sharded_inputs(case, row, rows[0], same_case=False)
        _require(not bridge or gates is not None)
        if exact:
            _require(
                row["exact_controls"] is True
                and row["expansion_buckets"] is True
                and row["inward_canonicalization"] is True
                and row["controlled_expansions"] == 5115
                and abs(row["reference_norm2"] - 1) <= 1e-4
                and all(rank["boundary_bytes"] == 0 for rank in row["rank_ownership"])
            )
        _check_cuquantum(row, case, version, double=exact)
        _check_balanced_reference(row, case)
        _check_packed_reports(row, row["world_size"], True)
        _check_schedule(row, True)
    return _paired(rows, polar=False, bridge=bridge)


def check_polar_exchange(rows: list[dict[str, Any]]) -> list[int]:
    """Audit NCCL, remote reads and remote writes on exact expansion sweeps."""
    return _check_polar(rows, forecast=None)


def check_async_exchange(rows: list[dict[str, Any]], *, forecast: bool) -> list[int]:
    """Require six matched blocks, confirmed delivery and no speculative retries."""
    _require(type(forecast) is bool)
    return _check_polar(rows, forecast=forecast)


def _check_polar(rows: list[dict[str, Any]], *, forecast: bool | None) -> list[int]:
    from dataclasses import asdict

    from benchmarks.mps_strong_scaling import (
        Case,
        _check_balanced_reference,
        _check_cuquantum,
        _check_packed_reports,
        _check_report_decoder,
        _check_schedule,
    )

    _require(len(rows) == 6)
    from benchmarks.mps_frozen_inputs import audit_sharded_inputs

    version = rows[0]["cuquantum_mps"]["version"]
    for i, row in enumerate(rows):
        case = Case("brickwork", 512, 10, 32, 302 ^ int(i >= 3))
        _require(row["case"] == asdict(case))
        audit_sharded_inputs(case, row, rows[0], same_case=False)
        _require(row["controlled_expansions"] == 2555)
        _require(
            all(
                row[key] is True
                for key in (
                    "polar_sweep",
                    "long_polar",
                    "expansion_buckets",
                    "exact_controls",
                    "long_sweep",
                    "narrow_sweep",
                    "fast_sweep",
                )
            )
        )
        if forecast is not None:
            world = row["world_size"]
            _require(world in (8, 16) and row["local_world_size"] == 8)
            _require(row.get("boundary_trial") is forecast)
            for flag in (
                "acknowledgements_checked",
                "early_transfer",
                "polar_pipeline",
                "reuse_forward_reports",
                "expansion_graph",
            ):
                _require(row.get(flag) is True)
            _check_report_decoder(row, world, True)
            for rank, record in enumerate(row["rank_ownership"]):
                predicted = forecast and rank in (world // 4, world - 1 - world // 4)
                _require(
                    type(record.get("forecast_sends")) is int
                    and record["forecast_sends"] == (28 if predicted else 0)
                )
                _require(
                    type(record.get("forecast_retries")) is int
                    and record["forecast_retries"] == 0
                )
        else:
            _require(row.get("boundary_trial", False) is False)
        _check_cuquantum(row, case, version)
        _check_balanced_reference(row, case)
        _check_packed_reports(row, row["world_size"], True)
        _check_schedule(row, True)
        _require(
            all(
                r["schedule_builds"] == 1 and r["packed_rows"] == 28
                for r in row["rank_ownership"]
            )
        )
    return _paired(rows, polar=True, delayed=forecast is not None)


def _paired(
    rows: list[dict[str, Any]],
    *,
    polar: bool,
    delayed: bool = False,
    bridge: bool = False,
) -> list[int]:
    modes = ["nccl", "pull", "push"] if polar else ["overlap", "scheduled", "hybrid"]
    if bridge:
        modes = ["overlap", "hybrid", "flagcx"]
        if len(rows) in (8, 16):
            modes = list(bridge_order(len(rows) == 16)[: len(rows) // 2])
        _require(all(r.get("bridge_writes", False) is (len(rows) == 16) for r in rows))
    if delayed:
        modes = ["nccl", "push", "async"]
    _require([r["planned_transport"] for r in rows] == modes + modes[::-1])
    reference = rows[0]
    # Paired seeds change numerical outputs but never the execution policy.
    variable = {
        "gate_sha256",
        "input_archive_sha256",
        "planned_transport",
        "all_rank_tle_calls",
        "median_ms",
        "norm2",
        "norm2_delta",
        "center_norm2",
        "canonical_residual",
        "balanced_reference_norm2",
        "balanced_reference_fidelity",
        "fidelity_vs_local",
        "fidelity_vs_untruncated",
        "overlap_boundary_work",
        "local_norm2",
        "reference_norm2",
        "local_fidelity_vs_untruncated",
    }
    counts = []
    traffic = None
    for index, row in enumerate(rows):
        _require(reference.keys() == row.keys())
        for name, value in reference.items():
            if name not in variable and isinstance(value, (int, float, str, bool)):
                _require(type(row[name]) is type(value) and row[name] == value)
        _require(
            row["case"]
            == {
                **reference["case"],
                "seed": reference["case"]["seed"] ^ int(index >= len(modes)),
            }
        )
        for key in (
            "wide_prefix",
            "extended_prefix",
            "reuse_forward_schedule",
            "packed_forward_reports",
        ):
            _require(row[key] is True)
        current = _traffic(
            row, stream_trial=True, polar=polar, delayed=delayed, bridge=bridge
        )
        if traffic is None:
            traffic = current
        _require(current == traffic)
        for a, b in zip(
            reference["rank_ownership"], row["rank_ownership"], strict=True
        ):
            _require(
                all(
                    a[k] == b[k]
                    for k in ("sites", "sends_by_peer", "host_token", "device_token")
                )
            )
        counts.append(
            sum(
                r["p2p"]["local_exchange_count" if polar else "local_overlap_count"]
                for r in row["rank_ownership"]
            )
        )
    return counts
