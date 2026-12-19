"""Check offline CUDA cost selection without starting the CUDA runtime."""

import pytest
import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.statevector.triton import cost as triton_cost
from flagquantum.simulation.statevector.triton import schedule as triton_schedule
from flagquantum.simulation.statevector.triton import tiles as triton_tiles

pytestmark = pytest.mark.unit


def test_six_wire_schedule_respects_dependencies_and_uses_measured_savings() -> None:
    costs = triton_cost._A100_WIDE_MATRICES[30]
    qubits = ((0, 1), (2, 3), (4, 5), (4, 6), (4, 7), (8, 9))
    steps = tuple(("dense_region", i, i + 1) for i in range(len(qubits)))
    assert tuple(triton_schedule._factor_steps(iter(steps), qubits, 30, costs)) == (
        ("factor_triple", 0, 3),
        ("dense_region", 3, 4),
        ("factor_pair", 4, 6),
    )
    assert (
        triton_schedule._factor_layout_us(
            ((26, 27), (28, 29), (24, 25)), 30, costs.factor_triple
        )
        is None
    )


@pytest.mark.parametrize(
    ("qubits", "expected"),
    [
        (((0, 1), (2, 3), (4, 5), (6, 7)), ("factor_quad",)),
        (((0, 29), (2, 3), (4, 5), (6, 7)), ("factor_quad",)),
        (((0, 29), (2, 27), (4, 5), (6, 7)), ("factor_triple", "dense_region")),
        (((0, 1), (2, 3), (4, 5), (6, 0)), ("factor_pair", "factor_pair")),
    ],
)
def test_eight_wire_schedule_checks_layout_and_dependencies(qubits, expected) -> None:
    costs = triton_cost._A100_WIDE_MATRICES[30]
    steps = tuple(("dense_region", i, i + 1) for i in range(len(qubits)))
    selected = triton_schedule._factor_steps(
        iter(steps), qubits, 30, costs, factor_quads=True
    )
    assert tuple(kind for kind, _, _ in selected) == expected
    fallback = triton_schedule._factor_steps(iter(steps), qubits, 30, costs)
    assert all(kind != "factor_quad" for kind, _, _ in fallback)


def test_wide_aot_keeps_six_wire_schedule_without_eight_wire_artifact(monkeypatch):
    from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot

    qubits = tuple((i, i + 1) for i in range(0, 12, 2))
    names = (triton_schedule.PRECOMPOSED_GATE,) * len(qubits)
    monkeypatch.setattr(
        triton_schedule,
        "cuda_wide_matrix_costs",
        lambda device, n_qubits: triton_cost._A100_WIDE_MATRICES[n_qubits],
    )
    requested = []

    def load(device, kinds):
        requested.append(kinds)
        return None if "factor-quad" in kinds else dict.fromkeys(kinds, object())

    monkeypatch.setattr(runtime_tile_aot, "wide_matrix_aot_functions", load)
    execute = triton_schedule.prepare_wide_factor_aot(
        qubits, names, 30, torch.device("cuda")
    )
    assert execute is not None
    assert set(requested[0]) == {"factor-quad", "factor-pair"}
    assert requested[1:] == [("factor-triple",)]


def test_wide_basis_prefix_stops_at_dependency_and_reschedules_suffix(monkeypatch):
    from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot

    qubits = (*((i, i + 1) for i in range(0, 16, 2)), (0, 5), (6, 7), (8, 9))
    steps = tuple(("dense_region", i, i + 1) for i in range(len(qubits)))
    assert triton_schedule._wide_basis_prefix_length(steps, qubits) == 8
    names = (triton_schedule.PRECOMPOSED_GATE,) * len(qubits)
    monkeypatch.setattr(
        triton_schedule,
        "cuda_wide_matrix_costs",
        lambda device, n_qubits: triton_cost._A100_WIDE_MATRICES[n_qubits],
    )
    monkeypatch.setattr(
        runtime_tile_aot, "indexed_product_aot_function", lambda device, *, wide: 1
    )
    requested = []

    def load(device, kinds):
        requested.append(kinds)
        return dict.fromkeys(kinds, object())

    monkeypatch.setattr(runtime_tile_aot, "wide_matrix_aot_functions", load)
    assert triton_schedule.prepare_wide_factor_aot(
        qubits, names, 30, torch.device("cuda"), basis_matrices=lambda length: ()
    )
    assert requested == [("factor-triple",)]


def test_wide_aot_accepts_two_final_single_wire_updates(monkeypatch):
    from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot

    qubits = (*((i, i + 1) for i in range(0, 8, 2)), (0,), (27,))
    names = (triton_schedule.PRECOMPOSED_GATE,) * 4 + ("rx", "ry")
    monkeypatch.setattr(
        triton_schedule,
        "cuda_wide_matrix_costs",
        lambda device, n_qubits: triton_cost._A100_WIDE_MATRICES[n_qubits],
    )
    requested = []

    def load(device, kinds):
        requested.append(kinds)
        return dict.fromkeys(kinds, object())

    monkeypatch.setattr(runtime_tile_aot, "wide_matrix_aot_functions", load)
    assert triton_schedule.prepare_wide_factor_aot(
        qubits, names, 28, torch.device("cuda")
    )
    assert requested == [("factor-quad", "matrix1")]


def test_four_wire_fusion_requires_disjoint_profitable_layouts() -> None:
    costs = triton_cost._A100_WIDE_MATRICES[30]
    qubits = ((2, 0), (1, 3), (4, 5), (5, 6), (26, 27), (28, 29))
    steps = tuple(("dense_region", i, i + 1) for i in range(len(qubits)))
    assert tuple(
        triton_schedule._factor_pair_steps(iter(steps), qubits, 30, costs)
    ) == (
        ("factor_pair", 0, 2),
        ("dense_region", 2, 3),
        ("factor_pair", 3, 5),
        ("dense_region", 5, 6),
    )
    assert triton_schedule._factor_pair_us((26, 27), (28, 29), 30, costs) is None


def test_replayed_pair_fusion_prices_jit_separately_from_state_scans() -> None:
    baseline = triton_tiles._DenseCandidate("ordinary", 40_000)
    execution = triton_tiles._DenseExecution(((0, 3, (0, 1)),))
    fused = triton_tiles._DenseCandidate("precomposed", 20_000, execution=execution)
    cold = frozenset({2})
    _, first = triton_tiles._dense_cache_scenarios((baseline, fused), cold, 100)
    _, replay = triton_tiles._dense_cache_scenarios(
        (baseline, fused), cold, 100, replaying=True
    )
    assert first[frozenset()].selected.execution is None
    assert replay[frozenset()].selected.execution is execution


@pytest.mark.parametrize("n_qubits", [28, 29, 30, 31])
def test_wide_fusion_requires_room_for_two_buffers(monkeypatch, n_qubits: int) -> None:
    costs = triton_cost._A100_WIDE_MATRICES[n_qubits]
    device = torch.device("cuda:0")
    unary = tuple(
        Instruction("ry", (wire,), params={"theta": 0.3}) for wire in range(12)
    )
    pairs = tuple(
        Instruction("rxx", (wire, wire + 1), params={"theta": 0.2})
        for wire in range(0, 12, 2)
    )
    instructions = (unary + pairs) * 4
    budget = 2 * (8 << n_qubits)
    monkeypatch.setattr(triton_tiles, "cuda_wide_matrix_costs", lambda *_: costs)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (budget - 1, budget))
    assert (
        triton_tiles.select_precomposed_regions(instructions, n_qubits, device) is None
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (budget, budget))
    selected = triton_tiles.select_precomposed_regions(instructions, n_qubits, device)
    assert selected is not None and len(selected.regions) == 24


def test_profile_is_specific_to_measured_device_and_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = {0: "NVIDIA A100-SXM4-40GB", 1: "NVIDIA H100 80GB HBM3"}
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu126")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda device: names[device.index]
    )
    monkeypatch.setattr(triton_cost, "version", lambda _: "3.7.1")
    lookup = triton_cost.cuda_launch_costs.__wrapped__

    assert lookup(torch.device("cuda:0"), 24) is not None
    assert lookup(torch.device("cuda:0"), 28) is None
    for n_qubits in (28, 29, 30, 31):
        assert triton_cost.cuda_wide_matrix_costs.__wrapped__(
            torch.device("cuda:0"), n_qubits
        )
        assert (
            triton_cost.cuda_wide_matrix_costs.__wrapped__(
                torch.device("cuda:1"), n_qubits
            )
            is None
        )
    assert lookup(torch.device("cuda:1"), 24) is None
    assert lookup(torch.device("cpu"), 24) is None
    monkeypatch.setattr(triton_cost, "version", lambda _: "3.7.0")
    assert lookup(torch.device("cuda:0"), 24) is None


def test_calibrated_schedule_cost_accounts_for_matrix_layout_and_products() -> None:
    costs = triton_cost._A100_SXM4_40GB[24]
    schedule = triton_schedule._MatrixSchedule(
        order=(),
        qubits=((0, 1), (0, 23), (0,), (0,), (1,), (22, 23), (21, 22)),
        steps=(
            ("matrix", 0, 1),
            ("matrix", 1, 2),
            ("single_qubit_region", 2, 5),
            ("diagonal_region", 5, 7),
        ),
        scans=4.6,
    )
    assert triton_schedule._calibrated_schedule_us(schedule, 24, costs) == (
        costs.matrix_2q[0]
        + costs.matrix_2q[1]
        + costs.matrix_product
        + costs.two_local[0]
        + costs.diagonal_region[0]
    )


@pytest.mark.parametrize(
    ("predicted_us", "expected_index"),
    [
        ((64_000, 62_400, 63_000, 64_200), 1),
        ((64_000, 62_400, 62_200, 64_200), 1),
        ((64_000, 62_400, 61_000, 64_200), 2),
    ],
)
def test_calibration_only_replaces_weighted_choice_with_a_clear_gain(
    predicted_us: tuple[int, ...],
    expected_index: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schedules = tuple(
        triton_schedule._MatrixSchedule((index,), (), (), scans)
        for index, scans in enumerate((80, 77, 78, 79))
    )
    candidates = iter(schedules)
    monkeypatch.setattr(
        triton_schedule, "_matrix_schedule", lambda *a, **k: next(candidates)
    )
    monkeypatch.setattr(
        triton_schedule,
        "_calibrated_schedule_us",
        lambda schedule, *_: predicted_us[schedule.order[0]],
    )
    select = triton_schedule._search_diagonal_schedule.__wrapped__
    assert (
        select((), (), 26, True, triton_cost._A100_SXM4_40GB[26])
        is schedules[expected_index]
    )


def test_runtime_tile_estimate_prices_gate_mix_and_layout() -> None:
    costs = triton_cost._A100_SXM4_40GB[24]
    assert costs.runtime_tile_us(3, 0, 8, 8) > costs.runtime_tile_us(3, 0, 8, 0)
    assert costs.runtime_tile_us(3, 0, 8, 0) > costs.runtime_tile_us(3, 3, 8, 0)


def test_dense_regions_price_disk_load_separately_from_compilation() -> None:
    qubits = ((25, 23), (23,), (24, 23), (24,), (25, 24), (25,)) * 16
    names = ("cx", "ry", "cz", "rx", "rzz", "ry") * 16
    costs = triton_cost._A100_SXM4_40GB[26]

    def scenarios(qubits, names, warm):
        regions = triton_tiles.dense_region_layout(qubits, names)
        estimates = triton_tiles._estimate_dense_candidates(
            qubits, names, 26, torch.device("cuda:0"), regions, warm, costs
        )
        cold = (
            frozenset(width for candidate in estimates for width in candidate.widths)
            - warm
        )
        return triton_tiles._dense_cache_scenarios(
            estimates, cold, 2 * costs.matrix_1q[0]
        )

    expected = ((0, len(qubits), (23, 24, 25)),)
    matmul = triton_tiles._DenseExecution(expected, matmul=True)
    triton = triton_tiles._DenseExecution(expected)
    probe, decisions = scenarios(qubits, names, frozenset())
    assert probe == {3}
    assert decisions[frozenset()].selected.execution == matmul
    hit = decisions[frozenset({3})]
    assert hit.selected.execution == triton
    assert hit.selected.startup_us == triton_tiles._DENSE_REGION_DISK_LOAD_US
    assert hit.selected.preparation_us > 0
    assert hit.reason == "estimated_gain"

    probe, warm = scenarios(qubits, names, frozenset({3}))
    assert not probe
    assert warm[frozenset()].selected.execution == triton
    assert warm[frozenset()].selected.startup_us == 0

    probe, short = scenarios(qubits[:6], names[:6], frozenset())
    assert not probe
    assert short[frozenset()].selected.execution is None
    assert short[frozenset()].reason == "gain_below_margin"


def test_dense_regions_probe_only_widths_that_change_the_execution() -> None:
    dense = triton_tiles._DenseExecution(((0, 20, (0, 1)), (20, 50, (2, 3, 4))))
    precomposed = triton_tiles._DenseCandidate("precomposed", 100_000, execution=dense)
    choose = triton_tiles._dense_cache_scenarios
    widths = frozenset({2, 3})

    ordinary = triton_tiles._DenseCandidate("ordinary", 700_000)
    probe, decisions = choose((ordinary, precomposed), widths, 1500)
    assert probe == {3}
    assert decisions[frozenset({2})].selected.execution is None
    assert decisions[frozenset({3})].selected.execution == dense

    expensive = triton_tiles._DenseCandidate("ordinary", 1_500_000)
    probe, decisions = choose((expensive, precomposed), widths, 1500)
    assert not probe
    assert all(decision.selected.execution == dense for decision in decisions.values())


def test_cached_runtime_tile_can_still_beat_precomposition() -> None:
    widths = frozenset({3})
    dense = triton_tiles._DenseExecution(((0, 8, (0, 1, 2)),))
    estimates = (
        triton_tiles._DenseCandidate("ordinary", 20_000),
        triton_tiles._DenseCandidate("tile", 4_000, tile_widths=widths),
        triton_tiles._DenseCandidate("precomposed", 5_000, execution=dense),
    )
    probe, decisions = triton_tiles._dense_cache_scenarios(estimates, widths, 200)
    assert not probe
    assert decisions[frozenset()].selected.kind == "ordinary"
    assert decisions[widths].selected.kind == "tile"


def test_dense_only_artifact_does_not_make_runtime_tiles_available() -> None:
    widths = frozenset({3})
    dense = triton_tiles._DenseExecution(((0, 8, (0, 1, 2)),))
    estimates = (
        triton_tiles._DenseCandidate("ordinary", 20_000),
        triton_tiles._DenseCandidate("tile", 4_000, tile_widths=widths),
        triton_tiles._DenseCandidate("precomposed", 5_000, execution=dense),
    )
    _, decisions = triton_tiles._dense_cache_scenarios(estimates, widths, 200, widths)
    assert decisions[frozenset()].selected.execution == dense
    assert decisions[widths].selected.kind == "tile"


def test_automatic_tiles_account_for_each_cold_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qubits = ((0,), (0, 1), (1,), (2,), (2, 3), (3, 4))
    names = ("ry", "cx", "rx", "ry", "cx", "cz")
    steps = tuple(
        triton_tiles._matrix_program_steps(
            qubits, names, n_qubits=24, cuda=True, gradients=False
        )
    )
    candidate = triton_tiles._MatrixSchedule(
        (), qubits, (("amplitude_tile", 0, 3), ("amplitude_tile", 3, 6)), 2
    )
    monkeypatch.setattr(triton_tiles, "_dependency_tile_schedule", lambda *_: candidate)
    monkeypatch.setattr(
        triton_tiles,
        "_calibrated_schedule_us",
        lambda schedule, *_: 1_000_000 if schedule is candidate else 2_000_000,
    )
    select = triton_tiles._automatic_tile_schedule.__wrapped__
    costs = triton_cost._A100_SXM4_40GB[24]

    assert select(steps, qubits, names, 24, costs, frozenset()) is None
    assert select(steps, qubits, names, 24, costs, frozenset({2})) is candidate


def test_automatic_tiles_keep_baseline_when_gain_is_small(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qubits = ((0,), (0, 1), (1,))
    names = ("ry", "cx", "rx")
    steps = (
        ("single_qubit_region", 0, 1),
        ("matrix", 1, 2),
        ("single_qubit_region", 2, 3),
    )
    candidate = triton_tiles._MatrixSchedule((), qubits, (("amplitude_tile", 0, 3),), 1)
    monkeypatch.setattr(triton_tiles, "_dependency_tile_schedule", lambda *_: candidate)
    monkeypatch.setattr(
        triton_tiles,
        "_calibrated_schedule_us",
        lambda schedule, *_: 19_500 if schedule is candidate else 20_000,
    )
    select = triton_tiles._automatic_tile_schedule.__wrapped__
    assert (
        select(
            steps, qubits, names, 24, triton_cost._A100_SXM4_40GB[24], frozenset({2})
        )
        is None
    )


@pytest.mark.triton
def test_runtime_tiles_use_matching_disk_binary_before_any_tile_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("triton")
    qubits = ((0,), (0, 1), (2,))
    names = ("ry", "cx", "ry")
    steps = (("matrix", 0, 1), ("matrix", 1, 2), ("matrix", 2, 3))
    candidate = triton_tiles._MatrixSchedule((), qubits, (("amplitude_tile", 0, 3),), 1)
    monkeypatch.setattr(triton_tiles, "_dependency_tile_schedule", lambda *_: candidate)
    monkeypatch.setattr(
        triton_tiles,
        "_calibrated_schedule_us",
        lambda schedule, *_: 8_000 if schedule is candidate else 22_000,
    )
    device = torch.device("cuda:0")
    monkeypatch.setattr(triton_tiles, "_launched_runtime_tiles", set())
    from flagquantum.simulation.kernels.triton.statevector.tiles import (
        amplitude as amplitude_tile,
    )

    monkeypatch.setattr(amplitude_tile, "runtime_tile_aot_function", lambda *_: None)
    checked = []
    available = set()

    def probe(device, width):
        checked.append(width)
        return width in available

    monkeypatch.setattr(amplitude_tile, "runtime_tile_has_disk_binary", probe)
    costs = triton_cost._A100_SXM4_40GB[26]
    args = steps, qubits, names, 26, device, costs
    triton_tiles._automatic_tile_schedule.cache_clear()
    try:
        assert triton_tiles._select_runtime_tiles(*args) is None
        assert checked == [3]
        available.add(3)
        assert triton_tiles._select_runtime_tiles(*args) is candidate
        assert checked == [3, 3]
    finally:
        triton_tiles._automatic_tile_schedule.cache_clear()


@pytest.mark.parametrize("width", range(22, 32))
def test_h800_uses_only_measured_wide_costs(monkeypatch, width):
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu126")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "NVIDIA H800")
    monkeypatch.setattr(triton_cost, "version", lambda _: "3.7.1")
    lookup = triton_cost.cuda_wide_matrix_costs.__wrapped__
    costs = lookup(device, width)
    assert costs is triton_cost._H800_WIDE_MATRICES[width]
    assert costs != triton_cost._A100_WIDE_MATRICES.get(width)
    assert costs.full_factors == (22 <= width <= 27)
    assert costs.independent_tables == (25 <= width <= 30)
    assert costs.phase_layers == (22 <= width <= 30)
    assert lookup(device, 21) is None
    assert lookup(device, 32) is None
    assert triton_cost.cuda_launch_costs.__wrapped__(device, 24) is None
    for timings, count in (
        (costs.matrix_1q, 2),
        (costs.matrix_2q, 3),
        (costs.two_local, 3),
        (costs.factor_pair, 3),
        (costs.factor_triple, 4),
        (costs.factor_quad, 2),
    ):
        assert len(timings) == count and min(timings) > 0
    monkeypatch.setattr(triton_cost, "version", lambda _: "3.7.0")
    assert lookup(device, width) is None
    monkeypatch.setattr(triton_cost, "version", lambda _: "3.7.1")
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu130")
    assert lookup(device, width) is None


@pytest.mark.parametrize("bundled", [True, False])
def test_wide_cold_selection_requires_a_complete_offline_schedule(monkeypatch, bundled):
    n = 28
    wires = []
    names = []
    for layer in range(18):
        wires.extend((i,) for i in range(n))
        names.extend(["u3"] * n)
        for i in range(layer % 2, n - 1, 2):
            wires.append((i, i + 1))
            names.append("cz" if layer % 2 else "cx")
    probes = []

    def resolve(lowered, gates, width, device):
        probes.append((len(lowered), gates.count(triton_tiles.PRECOMPOSED_GATE)))
        return object() if bundled else None

    monkeypatch.setattr(triton_tiles, "prepare_wide_factor_aot", resolve)
    selected = triton_tiles._estimate_wide_pair_schedule(
        tuple(wires),
        tuple(names),
        n,
        torch.device("cuda:0"),
        triton_cost._H800_WIDE_MATRICES[n],
        replaying=False,
    )
    assert probes == [(245, 243)]
    assert (selected is not None) == bundled


def test_offline_cost_lookup_skips_device_properties_without_a_driver(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu126")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda _: pytest.fail("driver lookup")
    )
    device = torch.device("cuda:0")
    assert triton_cost.cuda_launch_costs.__wrapped__(device, 26) is None
    assert triton_cost.cuda_wide_matrix_costs.__wrapped__(device, 28) is None


def test_factor_masks_preserve_gaps_and_barriers() -> None:
    costs = triton_cost._H800_WIDE_MATRICES[27]
    wires = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11))
    steps = (
        ("dense_region", 0, 1),
        ("dense_region", 2, 3),
        ("matrix", 3, 4),
        ("dense_region", 4, 5),
        ("dense_region", 5, 6),
    )
    packed = triton_schedule._factor_steps(
        iter(steps), wires, 27, costs, factor_quads=True
    )
    assert tuple(packed) == steps[:3] + (("factor_pair", 4, 6),)
