"""Check strong-scaling arithmetic and reject incomparable rank reports."""

from dataclasses import asdict
from typing import Any

import pytest

from benchmarks import mps_strong_scaling as scaling
from benchmarks.mps_forward_parity import gates_for

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


def _single() -> dict[str, Any]:
    case = scaling.CASES[0]
    count = len(gates_for(case))
    return dict(
        case=asdict(case),
        world_size=1,
        local_world_size=1,
        node_count=1,
        device_model="test",
        torch_version="test",
        backend="nccl",
        placement="factorization",
        cost_floor=0.25,
        boundary_waves=True,
        overlap_boundary_work=True,
        inward_canonicalization=True,
        distribution_semantics="single_device_fast_path",
        validation_full_gathers=1,
        scalability_claim_allowed=False,
        release_gate_allowed=False,
        samples_ms=[1.0, 2.0, 3.0, 4.0, 5.0],
        median_ms=3.0,
        original_gate_count=count,
        routed_gate_count=count,
        rank_ownership=[
            dict(
                rank=0,
                local_rank=0,
                node_rank=0,
                sites=list(range(case.wires)),
                bytes=1024,
                peak_allocated_bytes=2048,
                local_gates=count,
                boundary_gates=0,
                boundary_messages=0,
                boundary_bytes=0,
                sends_by_peer={},
                p2p=dict(logical_tensor_count=0, logical_payload_bytes=0),
            )
        ],
        memory=dict(
            tensor_bytes_by_rank=[1024], torch_peak_allocated_bytes_by_rank=[2048]
        ),
        communication=dict(
            p2p_by_scope={
                key: dict(sends=0, payload_bytes=0)
                for key in ("intra_node", "inter_node")
            },
            boundary_tensor_transfers=0,
            boundary_payload_bytes=0,
            p2p_sends_including_canonicalization=0,
            p2p_payload_bytes_including_canonicalization=0,
        ),
        passed=True,
        ownership_ok=True,
        canonical_ok=True,
        transport_ok=True,
        canonical_center=case.wires // 2,
        canonical_residual=0.0,
        center_norm2=1.0,
        norm2=1.0,
        norm2_delta=0.0,
        fidelity_vs_untruncated=1.0,
        fidelity_vs_local=1.0,
    )


@pytest.mark.parametrize(
    "bad",
    [
        "sample",
        "memory",
        "count",
        "replica",
        "norm",
        "input_drift",
        "center",
        "schedule",
        "triton",
        "buckets",
        "no_triton",
        "streams",
        "no_buckets",
        "boundary",
        "boundary_only",
        "phantom_bucket",
        "missing_sizes",
        "device",
    ],
)
def test_scaling_rejects_unverified_records(bad: str) -> None:
    row, base = _single(), _single()
    case = scaling.CASES[0]
    scaling._check(row, case, 1, base)
    if bad == "sample":
        row["samples_ms"][0] = float("nan")
    elif bad == "memory":
        row["memory"]["torch_peak_allocated_bytes_by_rank"] = [0]
    elif bad == "count":
        row["communication"]["boundary_tensor_transfers"] = 1
    elif bad == "replica":
        row["rank_ownership"][0]["sites"].append(0)
    elif bad == "input_drift":
        row["reference_norm2"] = 1.00023
    elif bad == "norm":
        row["norm2_delta"] = 1e-2
    elif bad == "center":
        row["canonical_center"] = 0
    elif bad == "buckets":
        row["sharded_triton"] = base["sharded_triton"] = True
        row["shard_buckets"] = True
    elif bad == "streams":
        row["sharded_triton"] = base["sharded_triton"] = True
        row["shard_buckets"] = base["shard_buckets"] = True
        row["shard_streams"] = True
    elif bad == "boundary":
        row["sharded_triton"] = base["sharded_triton"] = True
        row["shard_buckets"] = base["shard_buckets"] = True
        row["boundary_buckets"] = True
    elif bad in ("phantom_bucket", "missing_sizes"):
        for option in ("sharded_triton", "shard_buckets", "boundary_buckets"):
            row[option] = base[option] = True
        if bad == "phantom_bucket":
            row["boundary_bucket_sizes"] = [2]
    elif bad == "boundary_only":
        row["boundary_buckets"] = base["boundary_buckets"] = True
    elif bad == "no_buckets":
        row["shard_streams"] = base["shard_streams"] = True
    elif bad == "no_triton":
        row["shard_buckets"] = base["shard_buckets"] = True
    elif bad == "triton":
        row["sharded_triton"] = True
    elif bad == "schedule":
        row["overlap_boundary_work"] = False
    else:
        row["device_model"] = "another"
    with pytest.raises(ValueError):
        scaling._check(row, case, 1, base)


def test_series_requires_all_controls_and_reports_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [[dict(median_ms=t) for _ in scaling.CASES] for t in (80, 45, 25, 15, 8)]
    with pytest.raises(ValueError, match="three workloads"):
        scaling.strong_series(reports[:3])
    with pytest.raises(ValueError, match="three workloads"):
        scaling.strong_series([r[1:] for r in reports])
    monkeypatch.setattr(scaling, "_check", lambda *args: None)
    with pytest.raises(ValueError, match="placement evidence"):
        scaling.strong_series(reports)
    for report in reports:
        for row in report:
            row["rank_ownership"] = [{"host_token": "test"}]
    for key in (
        "structural_rank",
        "planned_exchange",
        "stream_ordered",
        "stagger_cuts",
    ):
        reports[0][1][key] = True
        with pytest.raises(ValueError, match="across workloads"):
            scaling.strong_series(reports)
        del reports[0][1][key]
    rows = scaling.strong_series(reports)
    assert rows[0]["target_met"] is None
    assert rows[-4]["efficiency"] == pytest.approx(2 / 3)
    assert rows[-4]["target_met"] is False
    assert rows[-1]["efficiency"] == pytest.approx(0.625)
    assert rows[-1]["target_met"] is True


def test_gate_and_qr_traffic_follow_opposite_owners() -> None:
    case = scaling.Case("ghz", 4, 1, 2)
    gates = gates_for(case)
    plan = ((0,), (1, 2), (3,))
    expected, boundary = scaling._expected_sends(case, gates, plan, center=2)
    # At each cut the initial site is two complex values and the returned
    # site has four. Each end then sends a two-by-two QR factor to rank 1.
    assert boundary == 2 * (16 + 32)
    assert expected == [{"1": [2, 64]}, {"0": [1, 16], "2": [1, 32]}, {"1": [2, 48]}]


@pytest.mark.parametrize(
    "bad", ["driver", "strict", "reference", "norm", "error", "version"]
)
def test_check_direct_comparison(bad: str) -> None:
    row = _single()
    metrics = {
        name: dict(norm2=1.0, reference=1.0, strict=1.0)
        for name in ("gesvd", "sharded")
    }
    comparison = dict(version="test", passed=True, metrics=metrics)
    row["cuquantum_mps"] = comparison
    case = scaling.CASES[0]
    scaling._check(row, case, 1, row)
    if bad == "driver":
        metrics["gesvdj"] = metrics.pop("gesvd")
    elif bad == "strict":
        metrics["sharded"]["strict"] = 0.99
    elif bad == "reference":
        metrics["gesvd"]["reference"] = float("nan")
    elif bad == "norm":
        metrics["sharded"]["norm2"] = 0.99999
    elif bad == "error":
        comparison["error"] = "solver failure"
    else:
        comparison["version"] = ""
    with pytest.raises(ValueError, match="cuQuantum"):
        scaling._check(row, case, 1, row)
    with pytest.raises(ValueError, match="complete"):
        scaling.direct_parity([row])


def test_structural_rank_reduces_return_and_qr_payloads() -> None:
    case = scaling.Case("brickwork", 4, 2, 4)
    gates = gates_for(case)
    plan = ((0, 1), (2, 3))
    peers, boundary = scaling._expected_sends(
        case, gates, plan, center=2, structural_rank=True
    )
    assert boundary == 32 + 64
    assert peers == [{"1": [2, 96]}, {"0": [1, 32]}]
    assert scaling._expected_sends(case, gates, plan, center=2)[1] == 32 + 128


@pytest.mark.parametrize("planned", [False, True])
def test_descriptor_evidence_counts_received_messages(planned):
    ranks = [
        dict(
            sends_by_peer={str(1 - i): [count, 100]},
            p2p=dict(
                logical_tensor_count=count,
                physical_message_count=3 if planned else 6,
                static_payload_message_count=count if planned else 0,
                descriptor_message_count=0 if planned else count,
            ),
        )
        for i, count in enumerate((2, 1))
    ]
    scaling._check_exchange(ranks, planned)
    for key in (
        "physical_message_count",
        "static_payload_message_count",
        "descriptor_message_count",
    ):
        ranks[0]["p2p"][key] += 1
        with pytest.raises(ValueError, match="exchange message"):
            scaling._check_exchange(ranks, planned)
        ranks[0]["p2p"][key] -= 1


def test_stream_ordered_exchange_requires_every_operation() -> None:
    ranks = [
        dict(
            sends_by_peer={str(1 - i): [1, 64]},
            p2p=dict(
                logical_tensor_count=1,
                physical_message_count=2,
                static_payload_message_count=1,
                descriptor_message_count=0,
                stream_ordered_count=2,
            ),
        )
        for i in range(2)
    ]
    scaling._check_exchange(ranks, True, stream_ordered=True)
    for key in (
        "local_exchange_count",
        "local_exchange_bytes",
        "local_overlap_count",
        "remote_exchange_count",
        "remote_exchange_bytes",
        "remote_overlap_count",
    ):
        ranks[1]["p2p"][key] = 1
        with pytest.raises(ValueError, match="Diagnostic local exchange"):
            scaling._check_exchange(ranks, True, stream_ordered=True)
        del ranks[1]["p2p"][key]
    with pytest.raises(ValueError, match="stream-ordered"):
        scaling._check_exchange(ranks, True)
    with pytest.raises(ValueError, match="direct P2P"):
        scaling._check_exchange(ranks, True, stream_ordered=True, direct_p2p=True)
    for row in ranks:
        row["p2p"]["direct_message_count"] = 2
    scaling._check_exchange(ranks, True, stream_ordered=True, direct_p2p=True)
    with pytest.raises(ValueError, match="direct P2P"):
        scaling._check_exchange(ranks, True, stream_ordered=True)
    for row in ranks:
        row["p2p"]["direct_message_count"] = 0
    for row in ranks:
        row["boundary_messages"] = 2
    with pytest.raises(ValueError, match="deferred gate"):
        scaling._check_exchange(ranks, True, stream_ordered=True, defer_sends=True)
    for row in ranks:
        row["p2p"]["deferred_send_count"] = 1
    scaling._check_exchange(ranks, True, stream_ordered=True, defer_sends=True)
    with pytest.raises(ValueError, match="deferred gate"):
        scaling._check_exchange(ranks, True, stream_ordered=True)
    for row in ranks:
        row["p2p"]["deferred_send_count"] = 0
    ranks[1]["p2p"]["stream_ordered_count"] = 1
    with pytest.raises(ValueError, match="stream-ordered"):
        scaling._check_exchange(ranks, True, stream_ordered=True)
    with pytest.raises(ValueError, match="stream_ordered"):
        scaling._check_forward_modes([dict(stream_ordered=True), {}])


@pytest.mark.parametrize("planned,cpu", [(False, False), (True, True)])
def test_stream_ordering_requires_planned_cuda(planned: bool, cpu: bool) -> None:
    row = dict(_single(), stream_ordered=True, planned_exchange=planned)
    with pytest.raises(ValueError, match="stream_ordered"):
        scaling._check(row, scaling.CASES[0], 1, row, cpu_diagnostic=cpu)


@pytest.mark.parametrize("value", [None, True, -1, 2, float("inf"), float("nan")])
def test_reject_invalid_phase_timing(value: object) -> None:
    sample = dict.fromkeys(scaling.HOST_PHASES, 1.0)
    with pytest.raises(ValueError, match="rank sample"):
        scaling._check_host_phases([dict(sample, gates=value)], [6.0])
    with pytest.raises(ValueError, match="Missing"):
        scaling._check_host_phases([], [6.0])


def test_shard_svd_counts_respect_pair_budget() -> None:
    valid = dict(fused_svd_checks=dict(spectra=3, wide_spectra=1))
    scaling._check_svd_counts([valid], True, 3)
    for rows, enabled in (
        ([valid], False),
        ([valid, valid], True),
        ([{}], True),
        ([dict(fused_svd_checks=dict(spectra=1, wide_spectra=2))], True),
    ):
        with pytest.raises(ValueError, match="fused SVD"):
            scaling._check_svd_counts(rows, enabled, 3)


@pytest.mark.parametrize("edge", [False, -1, 3, 0.0])
def test_scaling_rejects_invalid_or_changed_end_width(edge):
    row = dict(_single(), edge_sites=edge)
    with pytest.raises(ValueError, match="end shard width"):
        scaling._check(row, scaling.CASES[0], 1, _single())


@pytest.mark.parametrize("mode", [1, None, True])
def test_projection_graphs_require_matching_cuda_streams(mode):
    row = dict(_single(), projection_graphs=mode)
    with pytest.raises(ValueError, match="projection_graphs"):
        scaling._check(row, scaling.CASES[0], 1, _single())
    with pytest.raises(ValueError, match="projection_graphs"):
        scaling._check(row, scaling.CASES[0], 1, row)


def test_expansion_evidence_requires_all_pairs_and_consistent_mode() -> None:
    case = scaling.CASES[0]
    row = dict(_single(), exact_controls=True, controlled_expansions=case.wires - 1)
    scaling._check(row, case, 1, row)
    for bad in (None, 0, True, case.wires):
        with pytest.raises(ValueError, match="controlled expansion"):
            scaling._check(dict(row, controlled_expansions=bad), case, 1, row)
    with pytest.raises(ValueError, match="exact_controls"):
        scaling._check(row, case, 1, _single())


def test_expansion_keeps_only_rectangular_sweep_messages() -> None:
    case = scaling.CASES[0]
    gates = gates_for(case)
    plan = ((0,), tuple(range(1, case.wires)))
    pair = gates[1]
    # Three applications on the first cut create width eight before
    # a rectangular QR at the left endpoint compresses it to two.
    sends, boundary = scaling._expected_sends(
        type(case)(case.family, case.wires, case.depth, 8),
        [*gates, pair, pair],
        plan,
        case.wires // 2,
        expanded_cx=True,
    )
    assert boundary == 0
    assert sends == [{"1": [1, 2 * 8 * 8]}, {}]


def test_saturated_cut_policy_must_match_baseline():
    case = scaling.CASES[0]
    base = dict(_single(), stagger_cuts=True)
    row = dict(base, saturated_cuts=True)
    scaling._check(row, case, 1, row)
    with pytest.raises(ValueError, match="saturated_cuts"):
        scaling._check(row, case, 1, base)
    with pytest.raises(ValueError, match="saturated_cuts"):
        scaling._check(dict(row, saturated_cuts=1), case, 1, row)


def test_right_solve_predicts_the_other_site_in_each_direction():
    case = scaling.CASES[0]
    # The first gate grows the left outer width. A right-owner solve
    # sends the four-element left site and returns eight elements.
    gates = gates_for(case)[:3]
    plan = ((0, 1), tuple(range(2, case.wires)))
    sends, boundary = scaling._expected_sends(
        case, gates, plan, case.wires // 2, solve_last_on_right=True
    )
    assert boundary == 96
    assert sends == [{"1": [2, 64]}, {"0": [1, 64]}]
    _, left_bytes = scaling._expected_sends(case, gates, plan, case.wires // 2)
    assert left_bytes == 48


def test_right_solve_rejects_silent_switch():
    row = _single()
    with pytest.raises(ValueError, match="final boundary solver"):
        scaling._check(dict(row, solve_last_on_right=True), scaling.CASES[0], 1, row)
    with pytest.raises(ValueError, match="outward_splits"):
        scaling._check(dict(row, outward_splits=True), scaling.CASES[0], 1, row)


@pytest.mark.parametrize("mode", [1, None, True])
def test_batch_single_eigh_require_matching_cuda_streams(mode):
    row = dict(_single(), batch_single_eigh=mode)
    with pytest.raises(ValueError, match="batch_single_eigh"):
        scaling._check(row, scaling.CASES[0], 1, _single())
    with pytest.raises(ValueError, match="batch_single_eigh"):
        scaling._check(row, scaling.CASES[0], 1, row)


@pytest.mark.parametrize("mode", [1, None, True])
def test_grouped_residual_requires_shared_cuda_policy(mode):
    row = dict(_single(), grouped_residual=mode)
    with pytest.raises(ValueError, match="grouped_residual"):
        scaling._check(row, scaling.CASES[0], 1, _single())
    if mode is True:
        scaling._check(row, scaling.CASES[0], 1, row)
    else:
        with pytest.raises(ValueError, match="grouped_residual"):
            scaling._check(row, scaling.CASES[0], 1, row)


@pytest.mark.parametrize("mode", [1, None, True])
def test_fused_reports_require_shared_planned_exchange(mode):
    row = dict(_single(), fused_report=mode)
    with pytest.raises(ValueError, match="fused_report"):
        scaling._check(row, scaling.CASES[0], 1, _single())
    with pytest.raises(ValueError, match="fused_report"):
        scaling._check(row, scaling.CASES[0], 1, row)


@pytest.mark.parametrize("mode", [1, None, True])
@pytest.mark.parametrize(
    "key",
    [
        "full_balance",
        "narrow_jacobi",
        "controlled_projection",
        "fast_sweep",
        "deferred_sweep",
        "narrow_sweep",
        "long_sweep",
        "extended_prefix",
        "wide_prefix",
        "polar_sweep",
        "long_polar",
        "polar_pipeline",
        "boundary_trial",
        "expansion_buckets",
        "compact_gates",
        "edge_graphs",
        "edge_layers",
        "packed_sites",
        "bucket_graphs",
        "linked_projection",
        "defer_sends",
        "direct_p2p",
        "gram_graphs",
        "refine_projection",
    ],
)
def test_projection_modes_require_matching_cuda_streams(mode, key):
    row = {**_single(), key: mode}
    with pytest.raises(ValueError, match=key):
        scaling._check(row, scaling.CASES[0], 1, _single())
    with pytest.raises(ValueError, match=key):
        scaling._check(row, scaling.CASES[0], 1, row)


@pytest.mark.parametrize("mode", [True, None, 1])
def test_report_reuse_requires_consistent_fused_reports(mode):
    row = dict(_single(), reuse_forward_reports=mode)
    for baseline in (_single(), row):
        with pytest.raises(ValueError, match="reuse_forward_reports"):
            scaling._check(row, scaling.CASES[0], 1, baseline)


@pytest.mark.parametrize(
    ("calls", "hits"), [(9, 7), (10, 9), (10, -1), (10, True), (10.0, 8)]
)
def test_cold_report_decoder_counts(calls, hits):
    rank = dict(report_decoder_calls=10, report_decoder_hits=8)
    row = dict(samples_ms=[1] * 4, rank_ownership=[rank, rank.copy()])
    scaling._check_report_decoder(row, 2, True)
    with pytest.raises(ValueError, match="decoder"):
        scaling._check_report_decoder(row, 2, False)
    rank.update(report_decoder_calls=calls, report_decoder_hits=hits)
    with pytest.raises(ValueError, match="decoder"):
        scaling._check_report_decoder(row, 2, True)


@pytest.mark.parametrize("mode", [True, None, 1])
def test_packed_requires_consistent_fused_reports(mode):
    row = dict(_single(), packed_forward_reports=mode)
    for baseline in (_single(), row):
        with pytest.raises(ValueError, match="packed_forward_reports"):
            scaling._check(row, scaling.CASES[0], 1, baseline)


@pytest.mark.parametrize(
    "field",
    [
        "packed_rows",
        "packed_decodes",
        "json_fallback_rows",
        "report_payload_bytes",
        "report_collective_input_bytes",
    ],
)
def test_packed_accounting(field):
    rank = dict(
        packed_rows=4,
        json_fallback_rows=1,
        packed_decodes=9,
        report_payload_bytes=100,
        report_collective_input_bytes=4096,
    )
    peer = dict(rank, packed_rows=5, json_fallback_rows=0)
    row = dict(samples_ms=[1] * 4, rank_ownership=[rank, peer])
    scaling._check_packed_reports(row, 2, True)
    with pytest.raises(ValueError, match="packed report"):
        scaling._check_packed_reports(row, 2, False)
    rank[field] = 0
    with pytest.raises(ValueError, match="packed report"):
        scaling._check_packed_reports(row, 2, True)


def test_precision_profile_distinguishes_truncation_and_exact_controls() -> None:
    from benchmarks.mps_sharded_forward import CASES, exact_cx_widths

    for low, high in zip(
        scaling.PRECISION_CASES[::2], scaling.PRECISION_CASES[1::2], strict=True
    ):
        assert CASES[low.name] == low and CASES[high.name] == high
        assert asdict(low) == {**asdict(high), "cap": high.cap // 2}
        assert not scaling.requires_unit_fidelity(low)
        assert scaling.requires_unit_fidelity(high)
        gates = gates_for(high)
        assert not exact_cx_widths(gates, low.cap)
        assert max(exact_cx_widths(gates, high.cap).values()) == high.cap


def test_precision_profile_requires_complete_independent_evidence() -> None:
    with pytest.raises(ValueError, match="all four"):
        scaling.precision_series([[_single()] for _ in range(3)])
    with pytest.raises(ValueError, match="Incomplete precision"):
        scaling.precision_series([[_single() for _ in range(4)] for _ in range(3)])


@pytest.mark.parametrize("bad", ["rank", "baseline", "archive", "digest"])
def test_frozen_rank_inputs(bad: str) -> None:
    from copy import deepcopy

    from benchmarks.mps_frozen_inputs import sharded_gates

    row = _single()
    case = scaling.CASES[0]
    _, metadata = sharded_gates(case)
    row.update(metadata)
    row["rank_ownership"][0].update(metadata)
    base = deepcopy(row)
    scaling._check(row, case, 1, base)
    if bad == "rank":
        del row["rank_ownership"][0]["gate_sha256"]
    elif bad == "baseline":
        base = _single()
    else:
        for entry in (row, row["rank_ownership"][0]):
            entry["gate_sha256" if bad == "digest" else "input_archive_sha256"] = (
                "0" * 64
            )
        base = deepcopy(row)
    with pytest.raises(ValueError, match="MPS input"):
        scaling._check(row, case, 1, base)


def test_multihost_cpu_parity_only() -> None:
    shared = dict(device_model="cpu", torch_version="test", samples_ms=[1.0])
    ranks = [dict(shared, node_rank=i, host_token=str(i)) for i in range(2)]
    row = dict(
        shared, rank_ownership=ranks, node_count=2, benchmark_evidence_class="local"
    )
    scaling._rank_checks(row, True, parity_only=True)
    with pytest.raises(ValueError, match="multi-host"):
        scaling._rank_checks(row, True)
    ranks[1]["host_token"] = "0"
    with pytest.raises(ValueError, match="distinct hosts"):
        scaling._rank_checks(row, True, parity_only=True)


def test_frozen_mixed_cases_and_reference_checks() -> None:
    case = scaling.SUITE[1]
    row = dict(norm2=1.0, balanced_reference_norm2=1.0, balanced_reference_fidelity=1.0)
    scaling._check_balanced_reference(row, case)
    row["balanced_reference_fidelity"] = 0.99
    with pytest.raises(ValueError, match="capped state"):
        scaling._check_balanced_reference(row, case)
    del row["balanced_reference_fidelity"]
    with pytest.raises(ValueError, match="balanced reference"):
        scaling._check_balanced_reference(row, case)
    with pytest.raises(ValueError, match="Mixed frozen"):
        scaling._check_forward_modes([dict(gate_sha256="a"), {}])
    with pytest.raises(ValueError, match="complete distributed"):
        scaling.cpu_parity([_single()])


def test_routed_cycle_expected_traffic() -> None:
    case = scaling.STRESS[-2]
    gates = scaling.routed(gates_for(case), centered=True)
    plan = (tuple(range(6)), tuple(range(6, 12)))
    counts = [0, 0]
    sends, payload = scaling._expected_sends(case, gates, plan, 6, cycle_counts=counts)
    assert counts == [4, 3]
    assert payload == 15536 and sends == [{"1": [11, 8480]}, {"0": [10, 7568]}]
    assert scaling._expected_sends(case, gates, plan, 6)[1] == 17072


def test_wire_lookahead_audit() -> None:
    import torch

    gates = [
        (w, torch.empty(0)) for w in [(1, 2), (2, 3), (3, 4), (5,), (5, 6), (7, 8)]
    ]
    plan = ((0, 1), tuple(range(2, 9)))
    ranks = [
        dict(lookahead_indices=indices, p2p=dict(overlap_work_seconds=wait))
        for indices, wait in [([], 0.0), ([5], 0.1)]
    ]
    row = dict(
        wire_lookahead=True,
        rank_ownership=ranks,
        planned_exchange=True,
        overlap_boundary_work=True,
        boundary_waves=False,
    )

    def audit():
        scaling._check_lookahead(row, gates, plan, expanded=False, solve_right=False)

    audit()
    for bad in ([3], [4], [True], [], [5, 5]):
        ranks[1]["lookahead_indices"] = bad
        with pytest.raises(ValueError, match="indices"):
            audit()
    ranks[1]["lookahead_indices"] = [5]
    ranks[1]["p2p"]["overlap_work_seconds"] = 0
    with pytest.raises(ValueError, match="timing"):
        audit()


def test_verified_series_requires_matching_shards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from benchmarks.mps_frozen_inputs import sharded_gates

    monkeypatch.setattr(scaling, "strong_series", lambda reports: sum(reports, []))
    reports = []
    for world in (1, 2, 4, 8):
        report = []
        for case in scaling.CASES:
            _, metadata = sharded_gates(case)
            ranks = [
                dict(
                    metadata,
                    host_token="host",
                    device_token=str(i),
                    shard_sha256=["a" * 64] * 6,
                    validated_shard_sha256="a" * 64,
                )
                for i in range(world)
            ]
            report.append(
                dict(
                    metadata,
                    world_size=world,
                    node_count=1,
                    rank_ownership=ranks,
                    samples_ms=[1.0] * 5,
                    balanced_reference_fidelity=1.0,
                    balanced_reference_norm2=1.0,
                )
            )
        reports.append(report)
    assert len(scaling.verified_strong_series(reports)) == 12
    rank = reports[1][0]["rank_ownership"][0]
    for key, value in (
        ("device_token", "swapped"),
        ("input_archive_sha256", None),
        ("gate_sha256", None),
        ("validated_shard_sha256", "b" * 64),
        ("shard_sha256", ["b" * 64] + ["a" * 64] * 5),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(rank, key, value)
            with pytest.raises(ValueError):
                scaling.verified_strong_series(reports)


@pytest.mark.parametrize("worlds", [(1, 2), (1, 2, 4), (1, 2, 4, 8), (1, 2, 4, 8, 16)])
def test_reuse_diagnostic_preserves_placement_and_outputs(monkeypatch, worlds):
    checked = []
    verified = []
    monkeypatch.setattr(
        scaling, "_check", lambda row, case, world, base: checked.append(world)
    )
    monkeypatch.setattr(scaling, "_verify_frozen_shards", verified.append)
    reports = []
    for reuse in (False, True):
        for world in worlds:
            group = []
            for case in scaling.CASES:
                ms = (10 if reuse else 12) / world
                group.append(
                    dict(
                        _single(),
                        case=asdict(case),
                        world_size=world,
                        placement="factorization",
                        torch_version="test",
                        backend="nccl",
                        boundary_waves=True,
                        cost_floor=0.35,
                        inward_canonicalization=True,
                        overlap_boundary_work=True,
                        shard_streams=True,
                        shard_buckets=True,
                        sharded_triton=True,
                        boundary_buckets=True,
                        solve_last_on_right=False,
                        edge_sites=0,
                        partial_projection=False,
                        wide_projection_allowed=True,
                        packed_forward_reports=reuse,
                        reuse_forward_schedule=reuse,
                        reuse_forward_reports=reuse,
                        median_ms=ms,
                        samples_ms=[ms] * 5,
                        rank_ownership=[
                            dict(
                                host_token="h",
                                device_token=str(rank),
                                sites=[rank],
                                validated_shard_sha256="a" * 64,
                                schedule_hits=5,
                                report_decoder_hits=0,
                            )
                            for rank in range(world)
                        ],
                    )
                )
            reports.append(group)
    audit = scaling.reuse_diagnostic
    result = audit(reports)
    assert checked == [n for n in worlds for _ in scaling.CASES] * 2
    assert verified == [reports[: len(worlds)], reports[len(worlds) :]]
    assert len(result) == len(worlds) * len(scaling.CASES)
    for row in result:
        assert row["reuse_efficiency"] == 1 and row["speedup"] == 1.2
        assert not row["release_gate_allowed"] and not row["scalability_claim_allowed"]
    changed = reports[-1][-1]
    rank = changed["rank_ownership"][0]
    for obj, key, value in (
        (changed, "cost_floor", 0.2),
        (changed, "reuse_forward_schedule", False),
        (changed, "samples_ms", [12 / worlds[-1]] * 5),
        (rank, "sites", [9]),
        (rank, "device_token", "another"),
        (rank, "validated_shard_sha256", "b" * 64),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(obj, key, value)
            with pytest.raises(ValueError):
                audit(reports)
    with pytest.raises(ValueError):
        audit(reports[:-1])
    with pytest.raises(ValueError):
        scaling.verified_strong_series(reports[:2])
