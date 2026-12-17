"""Numerical invariants for diagonal and staggered statevector schedules."""

import numpy as np
import pytest

from flagquantum.simulation.statevector import triton_layers as layers
from flagquantum.simulation.statevector import triton_product as product
from flagquantum.simulation.statevector import triton_program as program

pytestmark = pytest.mark.unit


def test_controlled_phase_tables_and_deferred_swaps():
    # Defer two noncommuting swaps and consume each phase at its first mixer.
    word = (
        ("cz", (0, 3), ()),
        ("swap", (0, 2), ()),
        ("cz", (1, 2), ()),
        ("h", (2,), ()),
        ("swap", (2, 3), ()),
    )
    steps, permutation = layers._lower(4, word)
    ((kind, (table, matrix), bits),) = steps
    assert kind == "phase-rotation"
    assert bits == (3, 1)
    expected = [(-1) ** ((i & 1) + (i >> 2)) for i in range(8)]
    np.testing.assert_allclose(np.kron(table[2:], table[:2]), expected)
    np.testing.assert_allclose(matrix, np.array([[1, 1], [1, -1]]) / np.sqrt(2))
    for i in range(16):
        a, b, c, d = f"{i:04b}"
        assert permutation[i & 3] | permutation[4 + (i >> 2)] == int(d + b + a + c, 2)


def test_phases_cannot_move_across_mixer_on_control():
    word = (("cz", (1, 3), ()), ("h", (1,), ()), ("cz", (1, 3), ()), ("h", (3,), ()))
    steps, _ = layers._lower(4, word)
    assert [s[2][0] for s in steps] == [2, 0]
    assert layers._lower(4, word[:-1]) is None


def test_parity_tables_match_direct_phases():
    gates = tuple(
        ("rzz", pair, (("theta", angle),))
        for pair, angle in (((0, 1), 0.3), ((4, 3), -0.9), ((1, 4), 0.7), ((0, 3), 0.4))
    )
    packed = layers._parity_terms(5, gates)
    terms = packed[:96].reshape(16, 6)
    tables = packed[98:].view(np.complex64)
    for i in range(32):
        z = tables[i & 3] * tables[4 + (i >> 2)]
        for a, b, er, ei, orr, oi in terms:
            odd = ((i >> int(a)) ^ (i >> int(b))) & 1
            z *= complex(orr, oi) if odd else complex(er, ei)
        expected = 1
        for _, (a, b), ((_, angle),) in gates:
            odd = ((i >> (4 - a)) ^ (i >> (4 - b))) & 1
            expected *= np.exp((1 if odd else -1) * 0.5j * angle)
        np.testing.assert_allclose(z, expected, atol=1e-6)
    assert layers._parity_terms(5, (gates[-1],) * 17) is None


def test_interleaved_parity_layers_respect_per_wire_order():
    edge = ("rzz", (0, 1), (("theta", 0.4),))
    mixers = tuple(("h", (i,), ()) for i in range(8))
    edges = tuple(("rzz", (i, i + 1), edge[2]) for i in range(0, 8, 2))
    word = (edge, *mixers[:2], *edges[1:], *mixers[2:], *edges, *mixers)
    steps, _ = layers._lower(8, word)
    assert [s[0] for s in steps] == ["parity-phases", "factor-quad"] * 2
    assert layers._lower(8, (edge, *mixers[:3])) is None


@pytest.mark.parametrize("start", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_staggered_tiles_preserve_gate_order_on_every_wire(start, reverse):
    pairs = tuple((i, i + 1) for k in (start, 1 - start) for i in range(k, 25, 2))
    names = (program.PRECOMPOSED_GATE,) * len(pairs)
    order, tiles = program._staggered_order(pairs, names, 0, 28, 0, 3, reverse)
    assert tiles
    assert sorted(order) == list(range(len(pairs)))
    for w in range(28):
        assert [i for i in order if w in pairs[i]] == [
            i for i, p in enumerate(pairs) if w in p
        ]
    for idx in tiles:
        first = pairs[order[idx]][0]
        assert [pairs[i] for i in order[idx : idx + 7]] == [
            (first + j, first + j + 1) for j in (0, 2, 4, 6, 1, 3, 5)
        ]


def test_staggered_schedule_rejects_overlapping_first_layer():
    pairs = ((0, 1), (2, 3), (3, 4), (6, 7), (1, 2), (3, 4), (5, 6))
    names = (program.PRECOMPOSED_GATE,) * len(pairs)
    order, tiles = program._staggered_order(pairs, names, 0, 28, 0, 3, False)
    assert not tiles
    assert order == tuple(range(len(pairs)))


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("kind", ["phase-rotation", "parity-phases", "staggered"])
def test_layer_kernel_matches_sequential_updates(kind):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector import (
        runtime_tile_aot as aot,
    )
    from flagquantum.simulation.kernels.triton.statevector.program import launch_matrix

    device = torch.device("cuda:0")
    functions = aot.wide_matrix_aot_functions(device, (kind,))
    if functions is None:
        pytest.skip("requires precompiled layer kernels")
    state = torch.randn((1, 4096), dtype=torch.complex64, device=device)
    if kind == "staggered":
        wires = tuple((i, i + 1) for i in (1, 3, 5, 7, 2, 4, 6))
        matrices = torch.randn((7, 4, 4), dtype=torch.complex64, device=device) * 0.4
        args = (matrices,)
        bits = (3,)
    else:
        if kind == "parity-phases":
            word = tuple(
                ("rzz", pair, (("theta", 0.7),)) for pair in ((1, 2), (5, 7), (8, 10))
            )
        else:
            word = (("cz", (3, 5), ()), ("cz", (5, 10), ()), ("h", (5,), ()))
        wires = tuple(g[1] for g in word)
        matrices = tuple(
            torch.tensor(layers._matrix(g), device=device, dtype=torch.complex64)
            for g in word
        )
        steps, _ = layers._prepare(12, word, device)
        ((_, args, bits),) = steps
    expected = state
    for op, pair in zip(matrices, wires, strict=True):
        expected = launch_matrix(expected, op, pair)
    actual = aot.launch_wide_matrix_aot(functions[kind], kind, state, args, bits)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("width", [28, 29, 30])
def test_independent_prefix_preserves_each_wire_order(width):
    pairs = tuple(
        (a, a + 1) for layer in range(10) for a in range(layer % 2, width - 1, 2)
    )
    order, tables = product.independent_prefix(pairs, width, width // 2)
    assert sorted(order) == list(range(len(pairs)))
    assert width // 2 + 8 <= tables.length < len(order)
    assert max(order[: tables.length]) > min(order[tables.length :])
    assert all(len(group) <= 16 for group in tables.groups)
    for i in order[: tables.length]:
        assert any(set(pairs[i]) <= set(group) for group in tables.groups)
    for wire in range(width):
        indices = [i for i in order if wire in pairs[i]]
        assert indices == sorted(indices)


def test_independent_prefix_requires_savings():
    assert product.independent_prefix(((0, 27),) * 40, 28, 8) is None
    assert product.independent_prefix(((0, 1),) * 15, 28, 8) is None
    assert product.independent_prefix(((0, 1),) * 513, 28, 8) is None


def test_component_cache_tracks_gate_values_and_wire_order():
    gate = np.eye(4, dtype=np.complex64)[[2, 3, 0, 1]]
    identity = np.eye(4, dtype=np.complex64)
    for pair, matrix, index in (
        ((0, 1), gate, 256),
        ((7, 8), gate, 2),
        ((0, 8), gate, 256),
        ((8, 0), gate, 1),
        ((8, 0), identity, 0),
    ):
        state = product._component_vector(9, ((pair, matrix.tobytes()),))
        assert not state.flags.writeable
        expected = np.zeros(512)
        expected[index] = 1
        np.testing.assert_array_equal(state, expected)


def test_cut_bounds_and_fallback():
    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.statevector.triton_cut import _choose_split, _Partition

    line = tuple(Instruction("cx", (i, i + 1)) for i in range(27))
    assert _choose_split(line * 9, 28) == _Partition(14)
    assert _choose_split(line * 12, 28) is None
    assert _choose_split(line[:-1] * 8, 28) is None
    assert _choose_split(line * 8 + (Instruction("swap", (0, 1)),), 28) is None
    assert _choose_split(line * 8 + (Instruction("cx", (0, 2)),), 28) == _Partition(14)
    assert (
        _choose_split(
            line * 8 + (Instruction("rx", (0,), params={"theta": np.array([1.0])}),), 28
        )
        is None
    )


@pytest.mark.parametrize("split", [2, 3, 4])
@pytest.mark.parametrize("limit", [2, 4])
@pytest.mark.parametrize("use_rxx", [False, True])
def test_cut_matches_full_state_with_reversed_controls(split, limit, use_rxx):
    from flagquantum.simulation.statevector.triton_cut import _lower
    from flagquantum.simulation.statevector.triton_dense import evolve_local_vector

    rng = np.random.default_rng(135)
    word = []
    for layer in range(8):
        for i in range(6):
            params = tuple(
                zip(("theta", "phi", "lbd"), rng.normal(size=3).tolist(), strict=True)
            )
            word.append(("u3", (i,), params))
        for i in range(layer % 2, 5, 2):
            wires = (i, i + 1) if layer % 4 < 2 else (i + 1, i)
            if use_rxx:
                word.append(("rxx", wires, (("theta", -0.23 * (layer + 1)),)))
            else:
                word.append(("cx" if layer < 4 else "cz", wires, ()))
    word.extend([("h", (2,), ()), ("s", (3,), ())])
    steps, packed = _lower(6, tuple(word), split, limit)
    widths = (split, 6 - split)
    states = [np.eye(1, 1 << w, dtype=complex) for w in widths]
    for side, bits, offset, branch in steps:
        if side == 2 and len(states) == 2:
            states.append((states[0].T @ states[1]).reshape(1, -1))
        width = 6 if side == 2 else widths[side]
        wires = tuple(width - 1 - b for b in bits)
        dim = 1 << len(bits)
        states[side] = np.stack(
            [
                evolve_local_vector(
                    row, width, ((wires, m[: dim * dim].reshape(dim, dim)),)
                )
                for m in packed[offset : offset + 1 + int(branch)]
                for row in states[side]
            ]
        )
    assert states[0].shape[0] == states[1].shape[0] == 1 << limit
    expected = evolve_local_vector(
        np.eye(1, 64)[0], 6, ((g[1], layers._matrix(g)) for g in word)
    )
    actual = states[2] if limit < 4 else states[0].T @ states[1]
    np.testing.assert_allclose(actual.ravel(), expected, atol=2e-6)


def test_graph_cut_separates_interleaved_clusters_and_rejects_dense_graph():
    from itertools import combinations

    from flagquantum.simulation.statevector.triton_cut import _graph_partition

    even = tuple(combinations(range(0, 28, 2), 2))
    odd = tuple(combinations(range(1, 28, 2), 2))
    edges = even + odd + ((3, 0),) * 5
    plan = _graph_partition(28, edges)
    assert plan.split == 14
    assert sorted(plan.positions) == list(range(28))
    assert all((p < 14) == (w % 2 == 0) for w, p in enumerate(plan.positions))
    assert _graph_partition(28, tuple(combinations(range(28), 2))) is None


@pytest.mark.parametrize("n", [28, 29, 30])
def test_graph_cut_finds_relabelled_chain(n):
    from flagquantum.simulation.statevector.triton_cut import _graph_partition

    nodes = np.random.default_rng(87).permutation(n).tolist()
    edges = tuple(zip(nodes[:-1], nodes[1:], strict=True)) * 9
    plan = _graph_partition(n, edges)
    assert n - 16 <= plan.split <= 16
    left = {w for w, p in enumerate(plan.positions) if p < plan.split}
    assert sum((a in left) != (b in left) for a, b in edges) == 9


def test_cut_restores_logical_order_after_packed_execution():
    import torch

    from flagquantum.simulation.statevector.triton_cut import _Partition, _prepare
    from flagquantum.simulation.statevector.triton_dense import evolve_local_vector

    # A non-self-inverse permutation across unequal factors catches a reversed mapping.
    plan = _Partition(2, (3, 0, 4, 2, 1))
    word = (
        ("h", (1,), ()),
        ("cx", (1, 3), ()),
        ("s", (3,), ()),
        ("x", (2,), ()),
        ("cz", (3, 4), ()),
        ("cx", (2, 0), ()),
    )
    steps, matrices, permutation = _prepare(5, word, plan, torch.device("cpu"))
    states = [np.eye(1, 4, dtype=complex), np.eye(1, 8, dtype=complex)]
    for side, bits, index, branch in steps:
        width = (2, 3)[side]
        wires = tuple(width - 1 - b for b in bits)
        dim = 1 << len(bits)
        states[side] = np.stack(
            [
                evolve_local_vector(
                    row, width, ((wires, m.numpy()[: dim * dim].reshape(dim, dim)),)
                )
                for m in matrices[index : index + 1 + int(branch)]
                for row in states[side]
            ]
        )
    packed = (states[0].T @ states[1]).ravel()
    indices = permutation.numpy()
    expected = evolve_local_vector(
        np.eye(1, 32)[0], 5, ((g[1], layers._matrix(g)) for g in word)
    )
    np.testing.assert_allclose(
        packed[(indices[4:, None] | indices[:4]).ravel()], expected, atol=2e-6
    )


def test_temporal_cut_for_dense_matching_preserves_branch_budget():
    from flagquantum.simulation.statevector.triton_cut import (
        _graph_partition,
        _lower,
        _temporal_partition,
    )

    rng = np.random.default_rng(271)
    edges = tuple(
        tuple(map(int, pair))
        for _ in range(10)
        for pair in rng.permutation(28).reshape(-1, 2)
    )
    assert _graph_partition(28, edges) is None
    plan = _temporal_partition(28, edges)
    assert plan.temporal and 4 <= plan.limit <= 8
    pos = plan.positions or tuple(range(28))
    word = tuple(("cx", (pos[a], pos[b]), ()) for a, b in edges)
    steps, _ = _lower(28, word, plan.split, plan.limit)
    assert sum(s.branch for s in steps) == 2 * plan.limit
    assert 24 < sum(s.side == 2 for s in steps) < len(edges) - 28
    assert _temporal_partition(28, ((0, 1),) * 100) is None


def test_window_order_preserves_each_wire_including_single_qubit_barriers():
    from flagquantum.simulation.statevector.triton_cut import _Step, _window_order

    rng = np.random.default_rng(781)
    pairs = [(0, 4), (1, 5), (6, 7), (8, 9), (10, 11), (7,)]
    pairs.extend(
        tuple(map(int, pair))
        for _ in range(8)
        for pair in rng.permutation(28).reshape(-1, 2)
    )
    steps = tuple(_Step(2, bits, i, False) for i, bits in enumerate(pairs))
    ordered = _window_order(steps)
    assert ordered != steps
    assert sorted(s.offset for s in ordered) == list(range(len(steps)))
    for wire in range(28):
        assert [s for s in ordered if wire in s.bits] == [
            s for s in steps if wire in s.bits
        ]


@pytest.mark.parametrize("intervening", [(0, 1), (0, 2), (3, 4)])
def test_full_state_pair_composition_respects_intervening_operations(intervening):
    from flagquantum.simulation.statevector.triton_cut import _lower
    from flagquantum.simulation.statevector.triton_dense import evolve_local_vector

    # Force the first crossing onto the full state. Only a disjoint operation
    # can be bypassed when the next pair has its control and target reversed.
    word = (
        ("cx", (2, 3), ()),
        ("ry", (2,), (("theta", 0.64),)),
        ("cz", intervening, ()),
        ("cx", (3, 2), ()),
        ("s", (2,), ()),
        ("h", (3,), ()),
    )
    steps, packed = _lower(6, word, 3, limit=0)
    full = [s for s in steps if s.side == 2]
    assert len(full) == (1 if intervening == (0, 1) else 3)
    assert all(len(s.bits) == 2 for s in full)
    rng = np.random.default_rng(379)
    initial = rng.normal(size=64) + 1j * rng.normal(size=64)
    expected = evolve_local_vector(
        initial, 6, ((g[1], layers._matrix(g)) for g in word)
    )
    if intervening == (0, 1):
        initial = evolve_local_vector(
            initial, 6, ((intervening, layers._matrix(word[2])),)
        )
    actual = evolve_local_vector(
        initial,
        6,
        ((tuple(5 - b for b in s.bits), packed[s.offset].reshape(4, 4)) for s in full),
    )
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_full_factors_without_cut_preserve_mixed_pairs():
    from flagquantum.simulation.statevector.triton_cut import _FULL, _lower
    from flagquantum.simulation.statevector.triton_dense import evolve_local_vector

    word = (
        ("h", (2,), ()),
        ("rzz", (1, 2), (("theta", 0.7),)),
        ("cx", (3, 0), ()),
        ("rxx", (2, 1), (("theta", -0.3),)),
        ("cphase", (1, 0), (("theta", 0.4),)),
        ("s", (0,), ()),
    )
    steps, packed = _lower(4, word, split=0)
    assert len(steps) == 3 and all(s.side == _FULL and not s.branch for s in steps)
    rng = np.random.default_rng(563)
    state = rng.normal(size=16) + 1j * rng.normal(size=16)
    expected = evolve_local_vector(state, 4, ((g[1], layers._matrix(g)) for g in word))
    actual = evolve_local_vector(
        state,
        4,
        ((tuple(3 - b for b in s.bits), packed[s.offset].reshape(4, 4)) for s in steps),
    )
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_fanout_flushes_repeated_targets_and_control_mixers():
    from flagquantum.simulation.statevector.triton_dense import evolve_local_vector

    word = (
        ("ry", (1,), (("theta", 0.2),)),
        ("cx", (2, 1), ()),
        ("h", (1,), ()),
        ("cz", (3, 2), ()),
        ("cphase", (2, 0), (("theta", -0.4),)),
        ("cx", (2, 1), ()),
        ("h", (2,), ()),
        ("cx", (2, 0), ()),
        ("rz", (0,), (("theta", 0.9),)),
    )
    steps, _ = layers._fanout(4, word, 2)
    assert sum(k == "phase-rotation" for k, _, _ in steps) == 3
    rng = np.random.default_rng(889)
    state = rng.normal(size=16) + 1j * rng.normal(size=16)
    expected = evolve_local_vector(state, 4, ((g[1], layers._matrix(g)) for g in word))
    for kind, matrices, bits in steps:
        if kind == "phase-rotation":
            table, op = matrices
            wire, split = bits
            indices = np.arange(16)
            compressed = (indices & ((1 << wire) - 1)) | (
                (indices >> (wire + 1)) << wire
            )
            phases = (
                table[compressed % (1 << split)]
                * table[(1 << split) + (compressed >> split)]
            )
            state = state * np.where(indices & (1 << wire), phases, 1)
            state = evolve_local_vector(state, 4, (((3 - wire,), op),))
        else:
            width = 1 if kind == "matrix1" else 2
            for i, matrix in enumerate(matrices):
                wires = tuple(3 - b for b in bits[i * width : (i + 1) * width])
                state = evolve_local_vector(state, 4, ((wires, matrix),))
    np.testing.assert_allclose(state, expected, atol=2e-6)
