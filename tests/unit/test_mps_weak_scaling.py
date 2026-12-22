"""Fixed weak-scaling workloads, placement checks and timing gates."""

import pytest

from benchmarks import mps_weak_scaling as weak
from benchmarks.mps_sharded_forward import plan_sites
from benchmarks.mps_strong_scaling import _expected_sends, _rank_checks

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


@pytest.mark.parametrize("structural", [False, True])
def test_all_sizes_keep_work_and_cross_every_cut(structural):
    base = {}
    with pytest.raises(ValueError):
        weak.weak_cases(3)
    for world in weak.WORLDS:
        for case in weak.weak_cases(world):
            assert case.wires == 64 * world
            gates = [
                ((q, q + 1), None)
                for d in range(case.depth)
                for q in range(d % 2, case.wires - 1, 2)
            ]
            plan = plan_sites(case, gates, world, cost_floor=0.35)
            peers, _ = _expected_sends(
                case, gates, plan, case.wires // 2, structural_rank=structural
            )
            sends = [0, 0]
            for i, targets in enumerate(peers):
                for j, (count, _) in targets.items():
                    sends[int(i // 8 != int(j) // 8)] += count
            row = dict(
                structural_rank_active=structural,
                boundary_waves=True,
                inward_canonicalization=True,
                overlap_boundary_work=True,
                cost_floor=0.35,
                rank_ownership=[dict(sites=s) for s in plan],
                node_count=max(1, world // 8),
                communication=dict(
                    p2p_by_scope=dict(
                        intra_node=dict(sends=sends[0]), inter_node=dict(sends=sends[1])
                    )
                ),
                local_norm2=0.5,
                center_norm2=0.5,
                norm2=0.5,
                norm2_delta=0.0,
                local_fidelity_vs_untruncated=0.4,
                fidelity_vs_untruncated=0.4,
            )
            costs = weak._workload(row, case, world)
            if structural:
                assert sum(costs) < sum(weak.split_work(case, plan))
            assert sum(costs) >= world * base.setdefault(case.cap, costs[0])
            if world == 64:
                with pytest.raises(ValueError, match="reference"):
                    weak._workload(
                        dict(row, local_fidelity_vs_untruncated=0.5), case, world
                    )
                row["communication"]["p2p_by_scope"]["inter_node"]["sends"] -= 1
                with pytest.raises(ValueError, match="traffic"):
                    weak._workload(row, case, world)


def test_rank_evidence():
    ranks = [
        dict(
            host_token=str(i),
            device_token=str(i),
            node_rank=i,
            device_model="test",
            torch_version="test",
            samples_ms=[1 + i, 2 - i],
        )
        for i in range(2)
    ]
    row = dict(
        rank_ownership=ranks,
        device_model="test",
        torch_version="test",
        node_count=2,
        samples_ms=[2, 2],
        benchmark_evidence_class="accelerator_semantics",
    )
    _rank_checks(row, False)
    for key, value in (
        ("host_token", "0"),
        ("device_token", "0"),
        ("device_token", None),
        ("torch_version", "other"),
        ("samples_ms", [1, 1]),
        ("samples_ms", [float("nan"), 1]),
    ):
        with pytest.raises(ValueError):
            _rank_checks(
                dict(row, rank_ownership=[ranks[0], dict(ranks[1], **{key: value})]),
                False,
            )


def test_timing_gate_requires_complete_series(monkeypatch):
    # Isolate timing arithmetic from the independently tested physical checks.
    monkeypatch.setattr(weak, "_check", lambda *args, **kwargs: None)
    monkeypatch.setattr(weak, "_workload", lambda row, case, w: [10] * w)
    reports = [
        [
            dict(
                rank_ownership=[dict(host_token="a", device_token="b")],
                node_count=max(1, w // 8),
                local_world_size=min(w, 8),
                device_model="test",
                torch_version="test",
                backend="nccl",
                original_gate_count=1,
                communication=dict(p2p_by_scope={}),
                fidelity_vs_local=1.0,
                fidelity_vs_untruncated=0.4,
                median_ms=7 if w == 1 else 10 + i,
                samples_ms=[1] * 5,
                sharded_triton=False,
                shard_buckets=False,
                shard_streams=False,
                boundary_buckets=False,
            )
            for i in range(2)
        ]
        for w in weak.WORLDS
    ]
    with pytest.raises(ValueError):
        weak.weak_series(reports[:-1])
    assert all(r["target_met"] is None for r in weak.weak_series(reports, partial=True))
    assert all(
        r["efficiency"] is None for r in weak.weak_series(reports, cpu_diagnostic=True)
    )
    with pytest.raises(ValueError, match="frozen-inputs"):
        weak.weak_series(reports)
    for pair in reports:
        for data in pair:
            data.update(gate_sha256="a" * 64, input_archive_sha256="b" * 64)
    with pytest.raises(ValueError, match="balanced-reference"):
        weak.weak_series(reports)
    for pair in reports:
        for data in pair:
            data.update(balanced_reference_norm2=1.0, balanced_reference_fidelity=1.0)
    with pytest.raises(ValueError, match="MPS outputs"):
        weak.weak_series(reports)
    for pair in reports:
        for data in pair:
            for rank in data["rank_ownership"]:
                rank.update(
                    shard_sha256=["c" * 64] * 6, validated_shard_sha256="c" * 64
                )
    for key in ("structural_rank", "planned_exchange"):
        reports[0][1][key] = True
        with pytest.raises(ValueError, match="across workloads"):
            weak.weak_series(reports)
        del reports[0][1][key]
    rows = weak.weak_series(reports)
    assert [r["target_met"] for r in rows] == [None] * 12 + [True, False]
    reports[4][0]["local_world_size"] = 4
    with pytest.raises(ValueError, match="per-node"):
        weak.weak_series(reports)
    reports[4][0]["local_world_size"] = 8
    reports[-1][0]["samples_ms"].pop()
    with pytest.raises(ValueError, match="five"):
        weak.weak_series(reports)


def test_mixed_projection_evidence() -> None:
    from benchmarks.mps_strong_scaling import _check_projection_policy

    row = dict(
        device="cuda:0",
        shard_streams=True,
        partial_projection=True,
        wide_projection_allowed=True,
        balanced_reference_norm2=0.7,
    )
    case = weak.weak_cases(8)[1]
    _check_projection_policy(row, case)
    for other in (weak.weak_cases(8)[0], weak.weak_cases(4)[1], weak.weak_cases(32)[1]):
        with pytest.raises(ValueError, match="partial_projection"):
            _check_projection_policy(row, other)
    for key in ("shard_streams", "wide_projection_allowed", "partial_projection"):
        with pytest.raises(ValueError, match="partial_projection"):
            _check_projection_policy(dict(row, **{key: False}), case)
    for bad in (float("nan"), 0, True, "1"):
        with pytest.raises(ValueError, match="balanced reference"):
            _check_projection_policy(dict(row, balanced_reference_norm2=bad), case)


def test_chain_replay_evidence() -> None:
    from benchmarks.mps_strong_scaling import _check_chain_graphs

    row = dict(
        chain_graphs=True,
        shard_streams=True,
        inward_canonicalization=True,
        planned_exchange=True,
        rank_ownership=[dict(chain_replays=1, sites=[0, 1, 2])],
    )
    _check_chain_graphs(row, row, False)
    _check_chain_graphs(dict(rank_ownership=[{}]), {}, False)
    with pytest.raises(ValueError, match="chain_graphs"):
        _check_chain_graphs(row, row, True)
    for key in (
        "shard_streams",
        "inward_canonicalization",
        "planned_exchange",
        "chain_graphs",
    ):
        with pytest.raises(ValueError, match="chain_graphs"):
            _check_chain_graphs(dict(row, **{key: False}), row, False)
    for value in (-1, 2, None, True):
        with pytest.raises(ValueError, match="count"):
            _check_chain_graphs(
                dict(row, rank_ownership=[dict(chain_replays=value, sites=[0, 1, 2])]),
                row,
                False,
            )


def test_half_projection_evidence_preserves_long_chain_limit() -> None:
    from benchmarks.mps_strong_scaling import _check_projection_policy

    row = dict(
        device="cuda:0",
        sharded_triton=True,
        shard_streams=True,
        shard_buckets=True,
        partial_projection=True,
        wide_projection_allowed=True,
        half_projection=True,
        half_projection_active=True,
    )
    case = weak.weak_cases(8)[1]
    _check_projection_policy(row, case)
    longer = weak.weak_cases(16)[1]
    _check_projection_policy(dict(row, half_projection_active=False), longer)
    with pytest.raises(ValueError, match="half_projection"):
        _check_projection_policy(row, longer)
    for key in (
        "shard_buckets",
        "sharded_triton",
        "shard_streams",
        "half_projection",
        "half_projection_active",
        "partial_projection",
    ):
        for value in (False, 1):
            with pytest.raises(ValueError, match="half_projection"):
                _check_projection_policy({**row, key: value}, case)
