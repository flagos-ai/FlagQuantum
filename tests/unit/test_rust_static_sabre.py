"""Check native SABRE layout evidence and static compiler routing limits."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_sabre_preserves_operand_order_and_wire_dependencies() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    neighbors = [[1], [0, 2], [1, 3], [2]]
    wires = [[3], [3, 0], [0], [1, 2], [2, 0], [0, 2]]
    events, final_layout = rust.route_static_sabre(neighbors, wires, 19, 20)
    assert (events, final_layout) == rust.route_static_sabre(neighbors, wires, 19, 20)

    layout = list(range(len(neighbors)))
    seen: list[int] = []
    for index, physical in events:
        if len(physical) == 2:
            assert physical[1] in neighbors[physical[0]]
        if index is None:
            a, b = (layout.index(wire) for wire in physical)
            layout[a], layout[b] = layout[b], layout[a]
        else:
            assert physical == [layout[wire] for wire in wires[index]]
            seen.append(index)
    assert layout == final_layout
    assert sorted(seen) == list(range(len(wires)))
    assert any(index is None for index, _ in events)
    for wire in range(len(neighbors)):
        assert [index for index in seen if wire in wires[index]] == [
            index for index, operands in enumerate(wires) if wire in operands
        ]


def test_sabre_rejects_cross_component_interactions() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    neighbors = [[1], [0], []]
    assert rust.route_static_sabre(neighbors, [[1, 0], [2]], 19, 20)[1] == [0, 1, 2]
    with pytest.raises(ValueError, match="disconnected components"):
        rust.route_static_sabre(neighbors, [[0, 2]], 19, 20)


def test_sabre_preserves_qiskit_lookahead_frontier_across_trials() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    neighbors = [[1, 2], [0, 3, 4], [0, 5, 6], [1, 7], [1], [2], [2], [3]]
    # Ordered interaction DAG and trial prefixes captured from Qiskit 2.6.2
    # SabreSwap with the decay heuristic and seed 19.
    wires = [
        [0, 1],
        [2, 3],
        [1, 2],
        [4, 5],
        [3, 4],
        [2, 3],
        [6, 7],
        [0, 7],
        [0, 1],
        [1, 2],
        [5, 6],
        [4, 5],
        [3, 4],
        [2, 3],
        [6, 7],
        [0, 7],
        [0, 1],
        [1, 2],
        [5, 6],
        [4, 5],
        [3, 4],
        [6, 7],
        [0, 7],
        [5, 6],
    ]
    for trials, expected_swaps in ((1, 28), (2, 23), (6, 22), (16, 19), (20, 19)):
        events, layout = rust.route_static_sabre(neighbors, wires, 19, trials)
        assert sum(source is None for source, _ in events) == expected_swaps
    assert layout == [0, 3, 7, 1, 4, 6, 5, 2]


def test_static_compiler_accounts_for_sabre_restoration_in_budget() -> None:
    rust = pytest.importorskip("flagquantum.compiler._rust")
    edges = [(0, 1), (1, 2)]
    operations = [("cx", [2, 0], [])]
    with pytest.raises(ValueError, match="cannot be routed within budget"):
        rust.compile_static_rx_rz_cz(3, edges, operations, 1, use_sabre=True)
    records, layout, _ = rust.compile_static_rx_rz_cz(
        3, edges, operations, 2, use_sabre=True
    )
    assert [record[1] for record in records] == [1, 0, 2]
    assert sorted(layout) == [0, 1, 2]
    assert records[1][2] == [layout[2], layout[0]]
    assert set(records[0][2]) == set(records[-1][2])
