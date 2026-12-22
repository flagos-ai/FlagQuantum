"""Rank-owned forward parity, accounting and explicit adjacent routing."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from benchmarks.mps_forward_parity import Case, dense, gates_for
from benchmarks.mps_sharded_forward import (
    _peak_allocated_bytes,
    ownership_check,
    routed,
)
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.rank_local import apply_two_mps_tensors_with_info
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("centered", [False, True])
def test_routing_preserves_full_state(centered: bool) -> None:
    gates = gates_for(Case("random", 7, 5, 4, 777))
    adjacent = routed(gates, centered=centered)
    assert len(adjacent) > len(gates)
    assert all(len(pair) == 1 or abs(pair[0] - pair[1]) == 1 for pair, _ in adjacent)
    torch.testing.assert_close(
        dense(7, adjacent), dense(7, gates), atol=1e-12, rtol=1e-12
    )


@pytest.mark.parametrize("reverse", [False, True])
@torch.no_grad()
def test_rank_split_matches_balanced_local(
    reverse: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    rng = torch.Generator().manual_seed(302)

    def tensor(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, dtype=torch.complex128, generator=rng)

    cfg = MPSConfig(max_bond=2)
    sites = [
        tensor(1, 1, 2, 2),
        tensor(1, 2, 2, 2),
        tensor(1, 2, 2, 2),
        tensor(1, 2, 2, 1),
    ]
    gate = torch.eye(4, dtype=torch.complex128)[[0, 1, 3, 2]]
    ref = MPSState(sites, config=cfg)
    ref.apply_two(gate, 1, reverse=reverse)
    left, right, info = apply_two_mps_tensors_with_info(
        sites[1], sites[2], gate, cfg, balanced=True, reverse=reverse
    )
    assert info["rank"] == 2 and info["discarded_weight"] > 0
    torch.testing.assert_close(left, ref.tensors[1])
    torch.testing.assert_close(right, ref.tensors[2])


def test_ownership_rejects_replication_and_missing_boundary() -> None:
    rows = [
        dict(
            rank=i,
            sites=[i],
            bytes=16,
            local_gates=int(i == 0),
            boundary_gates=1,
            boundary_messages=2,
            boundary_bytes=48,
        )
        for i in range(2)
    ]
    gates = gates_for(Case("ghz", 2, 1, 2))
    assert ownership_check(rows, 2, gates)
    for change in (
        dict(sites=[0, 1]),
        dict(sites=[]),
        dict(boundary_messages=0),
        dict(boundary_bytes=0),
        dict(local_gates=1),
    ):
        assert not ownership_check([rows[0], dict(rows[1], **change)], 2, gates)


def test_wave_order_respects_dependencies() -> None:
    from benchmarks.mps_sharded_forward import boundary_waves, plan_sites

    case = Case("brickwork", 10, 6, 4, 777)
    gates = gates_for(case)
    ownership = plan_sites(case, gates, 4)
    scheduled = boundary_waves(gates, ownership)
    assert [w for w, _ in gates] != [w for w, _ in scheduled]
    for wire in range(case.wires):
        assert [id(g) for g in gates if wire in g[0]] == [
            id(g) for g in scheduled if wire in g[0]
        ]
    torch.testing.assert_close(
        dense(case.wires, gates), dense(case.wires, scheduled), atol=1e-12, rtol=1e-12
    )
    with pytest.raises(ValueError, match="adjacent"):
        boundary_waves([((0, 3), torch.eye(4))], ownership)
    with pytest.raises(ValueError, match="adjacent"):
        plan_sites(case, [((0, 3), torch.eye(4))], 4)


def test_cost_floor_preserves_coverage_and_limits_edge_load() -> None:
    from benchmarks.mps_sharded_forward import plan_sites

    case = Case("brickwork", 64, 16, 64)
    gates = gates_for(case)
    default = plan_sites(case, gates, 8)
    assert default == plan_sites(case, gates, 8, cost_floor=0.0)
    adjusted = plan_sites(case, gates, 8, cost_floor=0.25)
    assert len(adjusted) == 8 and all(adjusted)
    assert [q for part in adjusted for q in part] == list(range(case.wires))
    assert max(map(len, adjusted)) < max(map(len, default))
    assert all(len(part) == 8 for part in plan_sites(case, gates, 8, cost_floor=1.0))
    for bad in (float("nan"), -0.1, 1.1):
        with pytest.raises(ValueError, match="cost_floor"):
            plan_sites(case, gates, 8, cost_floor=bad)


def test_topology_uses_send_direction_and_checks_payloads() -> None:
    from benchmarks.mps_sharded_forward import peer_totals

    rows = [
        dict(
            rank=rank,
            node_rank=rank // 2,
            sends_by_peer={str((rank + 1) % 4): [1, 24]},
            p2p=dict(logical_tensor_count=1, logical_payload_bytes=24),
        )
        for rank in range(4)
    ]
    totals = peer_totals(rows)
    assert (
        totals["inter_node"] == totals["intra_node"] == dict(sends=2, payload_bytes=48)
    )
    rows[0]["sends_by_peer"] = {"1": [1, 20]}
    with pytest.raises(ValueError, match="transport counters"):
        peer_totals(rows)
    rows[0]["sends_by_peer"] = {"0": [1, 24]}
    with pytest.raises(ValueError, match="Invalid MPS peer"):
        peer_totals(rows)


@torch.no_grad()
def test_boundary_bucket_only_caches_eligible_pairs() -> None:
    from benchmarks.mps_sharded_forward import make_circuit
    from flagquantum.runtime.executors.mps.compiled_layers import _PreparedMPSOutput
    from flagquantum.runtime.executors.mps.forward_pairs import boundary_bucket
    from flagquantum.runtime.executors.mps.state import RankOwnedMPSState

    rng = torch.Generator().manual_seed(220)
    gates = [
        (w, torch.randn(4, 4, dtype=torch.complex64, generator=rng))
        for w in ((10, 11), (0, 1), (3, 2), (4, 5), (6, 7), (12, 13), (1, 2), (8, 9))
    ]
    instructions = (
        make_circuit(Case("brickwork", 14, 1, 2), gates, torch.device("cpu"))
        .to_ir()
        .instructions
    )
    sites = {
        i: torch.randn(1, 2, 2, 2, dtype=torch.complex64, generator=rng)
        for i in range(12)
    }
    right = sites.pop(11)
    sites[5] = sites[5][..., :1]
    cfg = MPSConfig(max_bond=2)
    state = RankOwnedMPSState(14, 1, 0, 2, cfg, sites, (tuple(range(11)), (11, 12, 13)))
    cache: dict[int, _PreparedMPSOutput] = {4: (sites[6],)}
    combined = boundary_bucket(
        instructions, 0, state, cache, sites[10], right, gates[0][1]
    )
    assert combined is not None and set(cache) == {1, 4}
    output, bucket_size = combined
    assert bucket_size == 2
    assert cache[4][0] is sites[6]
    for position, pair, result in [
        (0, (sites[10], right), output),
        (1, (sites[0], sites[1]), cache[1]),
    ]:
        assert len(result) == 3
        a, b, info = result
        x, y, ref = apply_two_mps_tensors_with_info(
            *pair, gates[position][1], cfg, balanced=True
        )
        torch.testing.assert_close(
            a.flatten(1, 2) @ b.flatten(2),
            x.flatten(1, 2) @ y.flatten(2),
            atol=2e-5,
            rtol=2e-5,
        )
        assert info["discarded_weight"] == pytest.approx(
            ref["discarded_weight"], rel=2e-5
        )
    assert (
        boundary_bucket(instructions, 0, state, cache, sites[10], right, gates[0][1])
        is None
    )


def test_structural_rank_native_input_checked():
    from benchmarks.mps_sharded_forward import make_circuit

    case = Case("brickwork", 4, 2, 4)
    gates = gates_for(case)
    ir = make_circuit(case, gates, torch.device("cpu"), native_cx=True).to_ir()
    assert [g.name for g in ir if len(g.wires) == 2] == ["cx"] * 3
    for bad in [((1, 2), torch.eye(4)), ((0, 3), gates[-1][1])]:
        with pytest.raises(ValueError, match="adjacent CX"):
            make_circuit(case, [bad], torch.device("cpu"), native_cx=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_stream_routes_initialized_before_circuit_work(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    from benchmarks import mps_sharded_forward as bench

    device = torch.device("cuda:0")
    events: list[torch.device] = []

    def prepare(target: torch.device) -> float:
        events.append(target)
        return 0.01

    def stop(
        case: Case,
        frozen: bool,
        *,
        auto_overlap: bool,
        repeats: int,
        layout: bool | None,
        reverse_layout: bool,
    ) -> None:
        assert not auto_overlap and repeats == 5 and layout is None
        assert not reverse_layout
        assert not torch.is_grad_enabled()
        raise RuntimeError("circuit setup")

    monkeypatch.setattr(bench, "warmup_mps_neighbor_communicators", prepare)
    monkeypatch.setattr(bench, "_agree_inputs", stop)
    with pytest.raises(RuntimeError, match="circuit setup"):
        bench.measure(Case("ghz", 4, 1, 2, 302), device, 5, stream_ordered=enabled)
    assert events == ([device] if enabled else [])


def test_forward_timing_marks_preserve_rank_duration() -> None:
    from benchmarks.mps_sharded_forward import HOST_PHASES, _phase_durations
    from benchmarks.mps_strong_scaling import _check_host_phases

    marks = [(phase, 1.0 + 0.125 * i) for i, phase in enumerate(HOST_PHASES, 1)]
    sample = _phase_durations(1.0, marks)
    assert sample == dict.fromkeys(HOST_PHASES, 125.0)
    _check_host_phases([sample], [750.0])
    with pytest.raises(ValueError, match="out-of-order"):
        _phase_durations(1.0, list(reversed(marks)))
    with pytest.raises(ValueError, match="interval"):
        _phase_durations(2.0, marks)
    with pytest.raises(ValueError, match="interval"):
        _phase_durations(float("nan"), marks)


def test_staggered_checkerboard_cuts_and_load_guard() -> None:
    from benchmarks.mps_sharded_forward import plan_sites

    for case, changed in (
        (Case("brickwork", 64, 16, 64), True),
        (Case("brickwork", 32, 14, 32), False),
        (Case("ghz", 64, 1, 2), False),
    ):
        gates = gates_for(case)
        original = plan_sites(case, gates, 16, cost_floor=0.35)
        plan = plan_sites(case, gates, 16, cost_floor=0.35, stagger_cuts=True)
        assert (plan != original) is changed
        if changed:
            assert any(len(part) % 2 == 0 for part in original[1:-1])
            assert all(len(part) % 2 for part in plan[1:-1])


def test_staggered_coverage_for_small_chains() -> None:
    from flagquantum.runtime.executors.mps.state import (
        gate_aligned_cost_aware_mps_ownership as plan,
    )

    with pytest.raises(ValueError, match="alignment=1"):
        plan([1, 2, 2, 1], 2, stagger_cuts=True)
    for n in range(1, 26):
        bonds = [1] + [2 ** (q % 5) for q in range(1, n)] + [1]
        for world in range(1, n + 1):
            parts = plan(bonds, world, alignment=1, stagger_cuts=True)
            assert len(parts) == world and all(parts)
            assert [q for part in parts for q in part] == list(range(n))
            assert parts == plan(bonds, world, alignment=1, stagger_cuts=True)


def test_report_failure_reaches_waiting_peers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from benchmarks import mps_sharded_forward as bench

    messages: list[str | None] = []
    calls: list[int] = []

    def gather(error: str | None) -> tuple[str | None, None]:
        messages.append(error)
        return messages[0], None

    def measure(*args: object, **kwargs: object) -> dict[str, object] | None:
        calls.append(len(messages))
        return {"passed": True} if not messages else None

    monkeypatch.setattr(bench, "all_gather_json", gather)
    monkeypatch.setattr(bench, "measure", measure)
    monkeypatch.setattr(bench.dist, "init_process_group", lambda *args: None)
    monkeypatch.setattr(bench.dist, "destroy_process_group", lambda: None)
    monkeypatch.setattr(bench.os, "environ", {})
    monkeypatch.setattr(
        "sys.argv",
        [
            "bench",
            "--output",
            str(tmp_path),
            "--cases",
            "ghz-64-1-2-302",
            "brickwork-32-14-32-302",
        ],
    )
    with pytest.raises(IsADirectoryError):
        bench.main()
    with pytest.raises(RuntimeError, match="IsADirectoryError"):
        bench.main()
    assert calls == [0, 1]
    assert messages[0] and messages[0].startswith("IsADirectoryError:")
    assert messages[1] is None


def test_exact_cx_proof_requires_all_routed_pairs_and_counts_both_directions() -> None:
    from benchmarks.mps_sharded_forward import exact_cx_widths

    h, pair = gates_for(Case("ghz", 2, 1, 2))
    cx = pair[1]
    gates = [h, pair, ((1, 0), cx), ((1, 2), cx)]
    assert exact_cx_widths(gates, 4) == {0: 4, 1: 2}
    assert not exact_cx_widths(gates, 3)
    assert not exact_cx_widths([h], 64)
    assert not exact_cx_widths([pair] * 7, 128)
    assert not exact_cx_widths([pair, ((0, 2), cx)], 4)
    perturbed = cx.clone()
    perturbed[0, 1] = 1e-8
    assert not exact_cx_widths([pair, ((1, 2), perturbed)], 4)


def test_expanded_cuts_still_require_gate_ownership() -> None:
    gates = gates_for(Case("ghz", 2, 1, 2))
    rows = [
        dict(
            rank=i,
            sites=[i],
            bytes=32,
            local_gates=int(i == 0),
            boundary_gates=1,
            boundary_messages=0,
            boundary_bytes=0,
        )
        for i in range(2)
    ]
    assert ownership_check(rows, 2, gates, expanded_cx=True)
    assert not ownership_check(rows, 2, gates)
    for field in ("boundary_messages", "boundary_bytes", "boundary_gates"):
        bad = [rows[0], dict(rows[1], **{field: 2})]
        assert not ownership_check(bad, 2, gates, expanded_cx=True)


@pytest.mark.parametrize("world,n", [(8, 56), (8, 64), (16, 68), (16, 64)])
def test_saturated_placement_is_shape_driven(world, n):
    from benchmarks.mps_sharded_forward import plan_sites

    c = Case("brickwork", n, 16, 64, 777)
    gates = gates_for(c)
    opts = dict(cost_floor=0.35, stagger_cuts=True)
    plan = plan_sites(c, gates, world, saturated_cuts=True, **opts)
    assert plan == plan_sites(c, gates, world, edge_sites=5, **opts)
    assert plan != plan_sites(c, gates, world, **opts)
    assert [q for rank in plan for q in rank] == list(range(n))
    assert all(len(part) >= 3 and len(part) % 2 == 1 for part in plan)
    with pytest.raises(ValueError, match="Automatic saturated"):
        plan_sites(c, gates, world, edge_sites=5, saturated_cuts=True, **opts)


@pytest.mark.parametrize(
    "world,n,cap,dip",
    [
        (1, 64, 64, False),
        (4, 64, 64, False),
        (8, 63, 64, False),
        (16, 48, 64, False),
        (8, 64, 32, False),
        (8, 64, 64, True),
        (16, 1024, 64, False),
    ],
)
def test_saturated_placement_falls_back_on_unsupported_profiles(world, n, cap, dip):
    from flagquantum.runtime.executors.mps.state import (
        gate_aligned_cost_aware_mps_ownership as plan,
    )

    widths = [min(cap, 1 << min(i, n - i)) for i in range(n + 1)]
    if dip:
        widths[n // 2] = 32
    opts = dict(alignment=1, stagger_cuts=True, cost_floor=0.35)
    assert plan(widths, world, saturated_cuts=True, **opts) == plan(
        widths, world, **opts
    )
    with pytest.raises(ValueError, match="requires stagger_cuts"):
        plan(widths, world, saturated_cuts=True)


@pytest.mark.parametrize(
    "world,n,expected", [(8, 64, 6), (16, 64, 6), (16, 52, 5), (16, 56, 6), (8, 68, 6)]
)
def test_outward_splits_keep_at_least_three_interior_sites(world, n, expected):
    from benchmarks.mps_sharded_forward import plan_sites

    c = Case("brickwork", n, 16, 64, 302)
    gates = gates_for(c)
    plan = plan_sites(
        c, gates, world, stagger_cuts=True, saturated_cuts=True, outward_splits=True
    )
    assert len(plan[0]) == len(plan[-1]) == expected
    assert all(len(p) >= 3 and len(p) % 2 for p in plan[1:-1])
    assert [q for p in plan for q in p] == list(range(n))
    with pytest.raises(ValueError, match="Outward splits"):
        plan_sites(c, gates, world, stagger_cuts=True, outward_splits=True)


@pytest.mark.parametrize(
    "switch,direct,a,b",
    [
        ("fused-report", "fused-report", "separate", "fused"),
        ("single-eigh", "batch-single-eigh", "scalar", "batched"),
        ("refine-projection", "refine-projection", "double", "refined"),
        ("narrow-jacobi", "narrow-jacobi", "standard", "narrow"),
        ("controlled-projection", "controlled-projection", "full", "compact"),
        ("fast-sweep", "fast-sweep", "serial", "prefix"),
        ("deferred-sweep", "deferred-sweep", "immediate", "deferred"),
        ("narrow-sweep", "narrow-sweep", "wide", "narrow"),
        ("long-sweep", "long-sweep", "eight", "twelve"),
        ("compact-gates", "compact-gates", "wide", "reduced"),
        ("edge-graphs", "edge-graphs", "eager", "captured"),
        ("edge-layers", "edge-layers", "individual", "grouped"),
        ("packed-sites", "packed-sites", "individual", "packed"),
        ("bucket-graphs", "bucket-graphs", "eager", "captured"),
        ("linked-projection", "linked-projection", "separate", "linked"),
        ("defer-sends", "defer-sends", "immediate", "deferred"),
        ("direct-p2p", "direct-p2p", "batched", "direct"),
        ("gram-graphs", "gram-graphs", "eager", "captured"),
        ("full-balance", "full-balance", "gap", "balance"),
    ],
)
def test_abba_runs_full_fixed_suite(monkeypatch, tmp_path, switch, direct, a, b):
    import json

    from benchmarks import mps_sharded_forward as bench
    from benchmarks.mps_strong_scaling import CASES

    out = tmp_path / "abba.json"
    env = {"LOCAL_RANK": "0"}

    def measure(case, device, repeats, **kwargs):
        assert repeats == 5 and kwargs["check_cuquantum"]
        return dict(
            name=case.name,
            passed=True,
            batch_single_eigh=env.get("FQ_MPS_BATCH_SINGLE_EIGH") == "1",
            refine_projection=env.get("FQ_MPS_REFINE_PROJECTION") == "1",
            narrow_jacobi=env.get("FQ_MPS_NARROW_JACOBI") == "1",
            controlled_projection=env.get("FQ_MPS_CONTROLLED_PROJECTION") == "1",
            fast_sweep=env.get("FQ_MPS_FAST_SWEEP") == "1",
            deferred_sweep=env.get("FQ_MPS_DEFERRED_SWEEP") == "1",
            narrow_sweep=env.get("FQ_MPS_NARROW_SWEEP") == "1",
            long_sweep=env.get("FQ_MPS_LONG_SWEEP") == "1",
            compact_gates=env.get("FQ_MPS_COMPACT_GATES") == "1",
            edge_graphs=env.get("FQ_MPS_EDGE_GRAPHS") == "1",
            edge_layers=env.get("FQ_MPS_EDGE_LAYERS") == "1",
            packed_sites=env.get("FQ_MPS_PACKED_SITES") == "1",
            bucket_graphs=env.get("FQ_MPS_BUCKET_GRAPHS") == "1",
            linked_projection=env.get("FQ_MPS_LINKED_PROJECTION") == "1",
            defer_sends=env.get("FQ_MPS_DEFER_SENDS") == "1",
            direct_p2p=env.get("FQ_MPS_DIRECT_P2P") == "1",
            gram_graphs=env.get("FQ_MPS_GRAM_GRAPHS") == "1",
            full_balance=env.get("FQ_MPS_FULL_BALANCE") == "1",
            fused_report=env.get("FQ_MPS_FUSED_REPORT") == "1",
            median_ms=1.0,
            fidelity_vs_local=1.0,
        )

    monkeypatch.setattr(bench, "measure", measure)
    monkeypatch.setattr(bench, "all_gather_json", lambda x: (x, None))
    monkeypatch.setattr(bench.dist, "init_process_group", lambda *args, **kw: None)
    monkeypatch.setattr(bench.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(bench.dist, "destroy_process_group", lambda: None)
    monkeypatch.setattr(bench.torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(bench.os, "environ", env)
    args = [
        "bench",
        "--compare-" + switch,
        "--projection-graphs",
        "--structural-rank",
        "--planned-exchange",
        "--device",
        "cuda",
        "--triton",
        "--buckets",
        "--streams",
        "--check-cuquantum",
        "--output",
        str(out),
        "--repeats",
        "5",
    ]
    monkeypatch.setattr("sys.argv", args)
    if switch in ("narrow-sweep", "long-sweep", "deferred-sweep", "compact-gates"):
        with pytest.raises(SystemExit):
            bench.main()
        args.extend(
            ["--fast-sweep", "--chain-graphs", "--inward"]
            if switch in ("narrow-sweep", "long-sweep", "deferred-sweep")
            else ["--controlled-projection"]
        )
    if switch == "edge-layers":
        with pytest.raises(SystemExit):
            bench.main()
        args.append("--edge-graphs")
    if switch in ("direct-p2p", "defer-sends"):
        with pytest.raises(SystemExit):
            bench.main()
        args.append("--stream-ordered")
    if switch == "linked-projection":
        with pytest.raises(SystemExit):
            bench.main()
        args.append("--refine-projection")
        with pytest.raises(SystemExit):
            bench.main()
        args.append("--gram-graphs")
    if switch == "fast-sweep":
        with pytest.raises(SystemExit):
            bench.main()
        args.extend(["--chain-graphs", "--inward"])
    bench.main()
    rows = json.loads(out.read_text())
    assert [r["name"] for r in rows] == [c.name for c in CASES]
    for row in rows:
        assert [r["implementation"] for r in row["paired"]] == [a, b, b, a]
    args.append("--" + direct)
    with pytest.raises(SystemExit):
        bench.main()


@pytest.mark.parametrize("available", [True, False])
def test_peak_uses_all_pool_allocated_bytes_without_flattening(
    monkeypatch: pytest.MonkeyPatch, available: bool
) -> None:
    device = torch.device("cuda:3")

    def stats(selected: torch.device) -> dict[str, object]:
        assert selected == device
        return (
            {
                "allocated_bytes": {
                    "all": {"current": 42, "peak": 2**35},
                    "large_pool": {"peak": 1024},
                },
                "reserved_bytes": {"all": {"peak": 2**36}},
            }
            if available
            else {}
        )

    monkeypatch.setattr(torch.cuda, "memory_stats_as_nested_dict", stats)
    assert _peak_allocated_bytes(device) == (2**35 if available else 0)
