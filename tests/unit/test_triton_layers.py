"""Numerical invariants for diagonal and staggered statevector schedules."""

import pytest

from flagquantum.simulation.statevector import triton_layers as layers
from flagquantum.simulation.statevector import triton_product as product
from flagquantum.simulation.statevector import triton_schedule as program

pytestmark = pytest.mark.unit


def test_controlled_phase_tables_and_deferred_swaps():
    # Defer two noncommuting swaps and consume each phase at its first mixer.
    np = pytest.importorskip("numpy")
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
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    word = (("cz", (1, 3), ()), ("h", (1,), ()), ("cz", (1, 3), ()), ("h", (3,), ()))
    steps, _ = layers._lower(4, word)
    assert [s[2][0] for s in steps] == [2, 0]
    assert layers._lower(4, word[:-1]) is None


def test_parity_tables_match_direct_phases():
    np = pytest.importorskip("numpy")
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
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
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
    np = pytest.importorskip("numpy")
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
    np = pytest.importorskip("numpy")
    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.statevector.triton_cut import _choose_split, _Partition

    line = tuple(Instruction("cx", (i, i + 1)) for i in range(27))
    assert _choose_split(line[:23] * 4, 24) == _Partition(12)
    assert _choose_split(line[:22] * 4, 23) == _Partition(11)
    assert _choose_split(line[:21] * 4, 22) is None
    assert _choose_split(line[:23] * 53, 24) is None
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
@pytest.mark.parametrize("rotation", [None, "rxx", "rzz", "cphase"])
def test_cut_matches_full_state_with_reversed_controls(split, limit, rotation):
    np = pytest.importorskip("numpy")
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
            if rotation:
                word.append((rotation, wires, (("theta", -0.23 * (layer + 1)),)))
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
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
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
    np = pytest.importorskip("numpy")
    from flagquantum.simulation.statevector.triton_cut import _graph_partition

    nodes = np.random.default_rng(87).permutation(n).tolist()
    edges = tuple(zip(nodes[:-1], nodes[1:], strict=True)) * 9
    plan = _graph_partition(n, edges)
    assert n - 16 <= plan.split <= 16
    left = {w for w, p in enumerate(plan.positions) if p < plan.split}
    assert sum((a in left) != (b in left) for a, b in edges) == 9


def test_cut_restores_logical_order_after_packed_execution():
    np = pytest.importorskip("numpy")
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
    np = pytest.importorskip("numpy")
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
    np = pytest.importorskip("numpy")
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
    np = pytest.importorskip("numpy")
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
    np = pytest.importorskip("numpy")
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
    np = pytest.importorskip("numpy")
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


@pytest.mark.parametrize("control", [0, 2, 4])
@pytest.mark.parametrize("limit", [1, 2, 7])
def test_fanout_prefix_shares_projection_until_next_control_mixer(control, limit):
    np = pytest.importorskip("numpy")
    from flagquantum.simulation.statevector.triton_dense import evolve_local_vector

    a, b, c, d = [i for i in range(5) if i != control]
    word = (
        ("h", (control,), ()),
        ("h", (b,), ()),
        ("cx", (control, a), ()),
        ("ry", (a,), (("theta", 0.27),)),
        ("cphase", (b, control), (("theta", -0.53),)),
        ("cx", (control, a), ()),
        ("h", (control,), ()),
        ("cx", (control, c), ()),
        ("cz", (a, control), ()),
        ("ry", (control,), (("theta", 0.93),)),
        ("cx", (control, d), ()),
    )
    stop, left, right = layers._fanout_prefix(5, word, control, limit)
    assert stop == {1: 7, 2: 10, 7: len(word)}[limit]
    assert left.shape[0] == right.shape[0] == 1 << min(limit, 3)
    expected = evolve_local_vector(
        np.eye(1, 32)[0], 5, ((g[1], layers._matrix(g)) for g in word[:stop])
    )
    np.testing.assert_allclose((left.T @ right).ravel(), expected, atol=2e-6)


def test_sparse_windows_keep_shared_control_and_diagonal_layers_separate():
    np = pytest.importorskip("numpy")
    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.statevector.triton_cut import _choose_split

    rng = np.random.default_rng(379)
    edges = [tuple(map(int, rng.choice(26, 2, replace=False))) for _ in range(100)]
    word = tuple(
        Instruction(("rxx", "rzz", "cphase")[i % 3], edge, params={"theta": 0.1})
        for i, edge in enumerate(edges)
    )
    partition = _choose_split(word, 26)
    assert partition is not None and partition.temporal
    assert 10 <= partition.split <= 16 and partition.limit <= 8
    assert (
        _choose_split(tuple(Instruction("cx", (0, 1 + i % 25)) for i in range(100)), 26)
        is None
    )
    assert (
        _choose_split(
            tuple(Instruction("rzz", e, params={"theta": 0.1}) for e in edges), 26
        )
        is None
    )


def test_structure_reuse_rebinds_parameters_without_changing_prior_output():
    np = pytest.importorskip("numpy")
    from flagquantum.simulation.statevector.triton_cut import _lower
    from flagquantum.simulation.statevector.triton_dense import evolve_local_vector

    previous = None
    for angle in (0.37, -1.4, 0.0, 0.37):
        word = (
            ("ry", (0,), (("theta", angle),)),
            ("rx", (0,), (("theta", -angle),)),
            ("cx", (0, 1), ()),
            ("rzz", (1, 0), (("theta", angle),)),
            ("ry", (1,), (("theta", angle + 0.2),)),
            ("rz", (0,), (("theta", angle),)),
        )
        steps, packed = _lower(2, word, split=0)
        if previous is not None:
            old_steps, old_packed, snapshot = previous
            assert old_steps is steps
            np.testing.assert_array_equal(old_packed, snapshot)
            assert not np.shares_memory(packed, old_packed)
        assert len(steps) == 1
        expected = evolve_local_vector(
            np.eye(1, 4)[0], 2, ((g[1], layers._matrix(g)) for g in word)
        )
        np.testing.assert_allclose(
            packed[steps[0].offset].reshape(4, 4)[:, 0], expected, atol=2e-6
        )
        previous = steps, packed, packed.copy()


def test_parity_index_rebinds_more_than_eight_local_edges():
    np = pytest.importorskip("numpy")
    import torch

    edges = [(i, j) for i in range(5) for j in range(i)] + [(3, 9), (7, 8)]
    for angle in (0.14, -0.8):
        gates = tuple(
            ("rzz", e, (("theta", angle / (k + 1)),)) for k, e in enumerate(edges)
        )
        word = gates + tuple(("rx", (w,), (("theta", angle),)) for w in range(10))
        steps, _ = layers._prepare(10, word, torch.device("cpu"))
        assert all(t.data_ptr() % 16 == 0 for _, group, _ in steps for t in group)
        table = steps[0][1][0].numpy()[98:].view(np.complex64)
        indices = np.arange(1024)
        expected = np.ones(1024, dtype=complex)
        for gate in gates:
            a, b = (9 - w for w in gate[1])
            if (a < 5) == (b < 5):
                odd = ((indices >> a) ^ (indices >> b)) & 1
                expected *= layers._matrix(gate).diagonal()[odd]
        np.testing.assert_allclose(
            table[indices & 31] * table[32 + (indices >> 5)], expected, atol=2e-6
        )


def _policy_groups(steps, policy):
    from flagquantum.simulation.statevector import triton_cut as cut
    from flagquantum.simulation.statevector.triton_cost import _H800_WIDE_MATRICES

    _, plan = cut._fusion_plans(steps, _H800_WIDE_MATRICES[27], (policy,))[policy]
    return [tuple(steps[i] for i in indices) for _, indices, _ in plan]


@pytest.mark.parametrize("reserve", [False, True])
def test_bridge_frontier_respects_each_wire_and_single_qubit_barriers(reserve):
    np = pytest.importorskip("numpy")
    from flagquantum.simulation.statevector import triton_cut as cut

    rng = np.random.default_rng(719)
    start = [(4, 3), (6, 5), (8, 7), (10, 9), (4, 5), (7, 10)]
    for _ in range(20):
        pairs = start + [(3,)]
        pairs.extend(
            tuple(map(int, rng.choice(25, 1 if i % 11 == 0 else 2, replace=False)))
            for i in range(125)
        )
        steps = tuple(cut._Step(2, bits, i, False) for i, bits in enumerate(pairs))
        groups = _policy_groups(steps, "reserve" if reserve else "greedy")
        flat = [s for group in groups for s in group]
        assert sorted(s.offset for s in flat) == list(range(len(steps)))
        assert any(len(g) == 6 for g in groups)
        for bit in range(25):
            assert [s for s in flat if bit in s.bits] == [
                s for s in steps if bit in s.bits
            ]
        for g in groups:
            if len(g) == 6:
                assert len({b for s in g[:4] for b in s.bits}) == 8
                assert all(b in g[i].bits for i, b in enumerate(g[4].bits + g[5].bits))


def test_bridge_can_wait_for_a_disjoint_path_in_the_next_layer():
    from flagquantum.simulation.statevector import triton_cut as cut

    # The second path needs two predecessor gates on wires 7 and 9.
    pairs = [
        (3, 4),
        (5, 6),
        (7, 8),
        (9, 10),
        (11, 12),
        (13, 14),
        (4, 5),
        (7, 15),
        (9, 16),
        (7, 9),
    ]
    steps = tuple(cut._Step(2, bits, i, False) for i, bits in enumerate(pairs))
    greedy = _policy_groups(steps, "greedy")
    assert all(len(group) < 6 for group in greedy)
    first, second = _policy_groups(steps, "reserve")
    assert {s.offset for s in first} == {2, 3, 4, 5}
    assert {s.offset for s in second[:4]} == {0, 1, 7, 8}
    assert {s.offset for s in second[4:]} == {6, 9}
    assert _policy_groups(steps, "greedy") == greedy


def test_bridge_uses_live_artifacts_and_costs(monkeypatch):
    from dataclasses import replace

    import torch

    from flagquantum.simulation.kernels.triton.statevector import (
        runtime_tile_aot as aot,
    )
    from flagquantum.simulation.statevector import triton_cut as cut
    from flagquantum.simulation.statevector.triton_cost import _H800_WIDE_MATRICES

    pairs = [(4, 3), (6, 5), (8, 7), (10, 9), (4, 5), (7, 10)] * 12
    steps = tuple(cut._Step(2, bits, i, False) for i, bits in enumerate(pairs))
    target = torch.device("cuda:0")
    costs = _H800_WIDE_MATRICES[27]
    monkeypatch.setattr(cut, "cuda_wide_matrix_costs", lambda *_: costs)
    monkeypatch.setattr(aot, "wide_matrix_aot_functions", lambda *_: {})
    attempts = []
    planner = cut._fusion_plans

    def trace(steps, costs, policies, limit):
        attempts.append(policies)
        return planner(steps, costs, policies, limit)

    monkeypatch.setattr(cut, "_fusion_plans", trace)
    cut._suffix_choices.cache_clear()
    try:
        fast = cut._suffix(steps, 27, target)
        assert attempts == [("greedy", "reserve", "chain", "extended")]
        assert all(k == "factor-bridge" for k, _, _ in fast)
        monkeypatch.setattr(aot, "wide_matrix_aot_functions", lambda *_: None)
        fallback = cut._suffix(steps, 27, target)
        assert all(k != "factor-bridge" for k, _, _ in fallback)
        costs = replace(costs, factor_bridge=(1e6,) * 3)
        cut._suffix_choices.cache_clear()
        monkeypatch.setattr(aot, "wide_matrix_aot_functions", lambda *_: {})
        assert cut._suffix(steps, 27, target) == fallback
        assert attempts == [("greedy", "reserve", "chain", "extended")] * 2
    finally:
        cut._suffix_choices.cache_clear()


def test_bridge_rejects_out_of_range_and_unrelated_bits():
    import torch

    from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
        _bridge_operands,
    )

    matrices = (torch.eye(4),) * 6
    for bits in [
        (0, 1, 2, 3, 4, 5, 6, 12, 1, 2, 5, 6),
        (0, 1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 6),
    ]:
        with pytest.raises(ValueError):
            _bridge_operands(matrices, bits, 4096)


def test_ordered_chain_respects_pending_dependencies() -> None:
    np = pytest.importorskip("numpy")
    from flagquantum.simulation.statevector import triton_cut as cut

    left = [(4, 3), (5, 4), (6, 5)]
    right = [(7, 8), (9, 8), (9, 10)]

    def schedule(pairs):
        steps = tuple(cut._Step(2, b, i, False) for i, b in enumerate(pairs))
        groups = _policy_groups(steps, "chain")
        for wire in range(12):
            assert [s for g in groups for s in g if wire in s.bits] == [
                s for s in steps if wire in s.bits
            ]
        return groups

    assert len(schedule(left + right)) == 1
    for blocked in (
        [(4, 3), (5, 4), (6, 4)],
        [(4, 3), (5, 4), (6,), (6, 5)],
        [(4, 3), (5, 4), (3, 5)],
    ):
        assert len(schedule(blocked + right)[0]) < 6
    rng = np.random.default_rng(2746)
    for _ in range(10):
        schedule(
            [
                tuple(map(int, rng.choice(12, 1 if i % 13 == 0 else 2, replace=False)))
                for i in range(130)
            ]
        )


def test_chain_schedule_requires_live_artifact(monkeypatch) -> None:
    import torch

    from flagquantum.simulation.kernels.triton.statevector import (
        runtime_tile_aot as aot,
    )
    from flagquantum.simulation.statevector import triton_cut as cut
    from flagquantum.simulation.statevector.triton_cost import _H800_WIDE_MATRICES

    pairs = [(3, 4), (4, 5), (5, 6), (7, 8), (8, 9), (9, 10)]
    pairs = (pairs + pairs[::-1]) * 4
    steps = tuple(cut._Step(2, pair, i, False) for i, pair in enumerate(pairs))
    target = torch.device("cuda:0")
    monkeypatch.setattr(
        cut, "cuda_wide_matrix_costs", lambda *_: _H800_WIDE_MATRICES[27]
    )
    monkeypatch.setattr(aot, "wide_matrix_aot_functions", lambda *_: {})
    cut._suffix_choices.cache_clear()
    try:
        fast = cut._suffix(steps, 27, target)
        assert fast and any(kind == "factor-chain" for kind, _, _ in fast)
        monkeypatch.setattr(aot, "wide_matrix_aot_functions", lambda *_: None)
        fallback = cut._suffix(steps, 27, target)
        assert fallback and all(kind != "factor-chain" for kind, _, _ in fallback)
    finally:
        cut._suffix_choices.cache_clear()


@pytest.mark.parametrize(
    ("left", "right", "kind"),
    [
        ([(4, 3), (3, 5), (6, 3)], [(7, 8), (9, 8), (8, 10)], "factor-star"),
        ([(4, 3), (5, 4), (6, 5)], [(7, 8), (9, 8), (8, 10)], "factor-mixed"),
        (
            [(4, 3), (5, 4), (6, 5), (3, 6)],
            [(7, 8), (9, 8), (9, 10), (7, 10)],
            "factor-ring",
        ),
    ],
)
def test_extended_tile_order_and_orientation(left, right, kind) -> None:
    from flagquantum.simulation.statevector import triton_cut as cut
    from flagquantum.simulation.statevector.triton_cost import _H800_WIDE_MATRICES

    steps = tuple(cut._Step(2, pair, i, False) for i, pair in enumerate(left + right))
    costs = _H800_WIDE_MATRICES[27]
    price, plan = cut._fusion_plans(steps, costs, ("extended",))["extended"]
    assert len(plan) == 1
    name, offsets, _ = plan[0]
    assert name == kind
    assert price == getattr(costs, kind.replace("-", "_"))[0]
    assert sorted(offsets) == list(range(len(steps)))
    for bit in range(3, 11):
        assert [i for i in offsets if bit in steps[i].bits] == [
            s.offset for s in steps if bit in s.bits
        ]


def test_ring_cannot_cross_an_intervening_gate() -> None:
    from flagquantum.simulation.statevector import triton_cut as cut

    pairs = [(3, 4), (4, 5), (5, 6), (3,), (6, 3), (7, 8), (8, 9), (9, 10), (10, 7)]
    steps = tuple(cut._Step(2, pair, i, False) for i, pair in enumerate(pairs))
    groups = _policy_groups(steps, "extended")
    assert len(groups[0]) == 6
    assert [s.offset for group in groups for s in group if 3 in s.bits] == [0, 3, 4]


def test_ring_keeps_previous_schedule_for_older_packages(monkeypatch) -> None:
    import torch

    from flagquantum.simulation.kernels.triton.statevector import (
        runtime_tile_aot as aot,
    )
    from flagquantum.simulation.statevector import triton_cut as cut
    from flagquantum.simulation.statevector.triton_cost import _H800_WIDE_MATRICES

    pairs = [(3, 4), (4, 5), (5, 6), (6, 3), (7, 8), (8, 9), (9, 10), (10, 7)] * 5
    steps = tuple(cut._Step(2, pair, i, False) for i, pair in enumerate(pairs))
    device = torch.device("cuda:0")
    monkeypatch.setattr(
        cut, "cuda_wide_matrix_costs", lambda *_: _H800_WIDE_MATRICES[27]
    )
    monkeypatch.setattr(aot, "wide_matrix_aot_functions", lambda *_: {})
    cut._suffix_choices.cache_clear()
    try:
        fast = cut._suffix(steps, 27, device)
        assert fast and all(k == "factor-ring" for k, _, _ in fast)
        monkeypatch.setattr(
            aot,
            "wide_matrix_aot_functions",
            lambda _, kinds: None if "factor-ring" in kinds else {},
        )
        fallback = cut._suffix(steps, 27, device)
        assert fallback and any(k == "factor-chain" for k, _, _ in fallback)
    finally:
        cut._suffix_choices.cache_clear()


def test_fusion_search_prices_shared_prefix_once(monkeypatch) -> None:
    from flagquantum.simulation.statevector import triton_cut as cut
    from flagquantum.simulation.statevector.triton_cost import _H800_WIDE_MATRICES

    costs = _H800_WIDE_MATRICES[27]
    steps = tuple(cut._Step(2, (4, 5), i, False) for i in range(40))
    calls = []
    price = cut._priced_pass

    def record(group, costs):
        calls.append(group)
        return price(group, costs)

    monkeypatch.setattr(cut, "_priced_pass", record)
    plans = cut._fusion_plans(steps, costs, tuple(cut._REQUIRED))
    assert len(calls) == len(steps)
    assert len(plans) == 4 and len(set(plans.values())) == 1


def test_shared_search_matches_isolated_policies() -> None:
    np = pytest.importorskip("numpy")
    from flagquantum.simulation.statevector import triton_cut as cut
    from flagquantum.simulation.statevector.triton_cost import _H800_WIDE_MATRICES

    costs = _H800_WIDE_MATRICES[27]
    rng = np.random.default_rng(312)
    for _ in range(16):
        pairs = [(3, 4), (4, 5), (5, 6), (6, 3), (7, 8), (8, 9), (9, 10), (10, 7)]
        pairs.extend(
            tuple(map(int, rng.choice(27, 1 if i % 13 == 0 else 2, replace=False)))
            for i in range(140)
        )
        steps = tuple(cut._Step(2, bits, i, False) for i, bits in enumerate(pairs))
        plans = cut._fusion_plans(steps, costs, tuple(cut._REQUIRED))
        for policy, result in plans.items():
            assert result == cut._fusion_plans(steps, costs, (policy,))[policy]


@pytest.mark.parametrize("length", [1200, 1201, 2401, 6001])
def test_full_factor_windows_keep_state_and_gate_order(monkeypatch, length):
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    import torch

    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.kernels.triton.statevector import (
        runtime_tile_aot as aot,
    )
    from flagquantum.simulation.statevector import triton_cut as cut
    from flagquantum.simulation.statevector.triton_cost import _A100_FACTORS

    # Use the real lowering with repeated CX pairs and a noncommuting final X.
    device = torch.device("cpu")
    gates = (
        (Instruction("x", (1,)),)
        + (Instruction("cx", (0, 1)),) * (length - 2)
        + (Instruction("x", (0,)),)
    )
    monkeypatch.setattr(cut, "available_state_bytes", lambda _: 1 << 32)
    monkeypatch.setattr(cut, "cuda_ampere_factor_costs", lambda *_: _A100_FACTORS[22])
    monkeypatch.setattr(cut, "cuda_wide_matrix_costs", lambda *_: None)
    monkeypatch.setattr(
        aot, "wide_matrix_aot_functions", lambda _, kinds: dict.fromkeys(kinds)
    )
    calls = []

    def launch(fn, kind, state, matrices, bits):
        calls.append(kind)
        dim = 1 << len(bits)
        return (
            matrices[0][: dim * dim]
            .reshape(dim, dim)
            .matmul(state.reshape(dim, -1))
            .reshape(1, -1)
        )

    monkeypatch.setattr(aot, "launch_wide_matrix_aot", launch)
    result = cut.try_full_factors(gates, 22, device)
    assert calls == ["grouped-matrix"] * (length // 1200) + ["matrix1"] * (
        length % 1200
    )
    assert result[0, 3 << 20] == 1
    assert torch.count_nonzero(result) == 1
    if length == 1201:
        monkeypatch.setattr(
            aot,
            "wide_matrix_aot_functions",
            lambda _, kinds: None if "matrix1" in kinds else dict.fromkeys(kinds),
        )
        assert cut.try_full_factors(gates, 22, device) is None


@pytest.mark.parametrize("n", [23, 24, 27, 30])
def test_temporal_bitsets_match_forward_dependency_scan(n):
    np = pytest.importorskip("numpy")
    from flagquantum.simulation.statevector import triton_cut as cut

    rng = np.random.default_rng(314 + n)
    edges = tuple(
        tuple(map(int, pair))
        for _ in range(9)
        for pair in rng.permutation(n)[: n - n % 2].reshape(-1, 2)
    )
    windows = (n, 2 * n, 3 * n)
    best = None
    maximum = n // 2
    for end in windows:
        for weight, mask in cut._balanced_masks(n, edges[:end]):
            left = {w for w in range(n) if mask & (1 << w)}
            assert n - 1 not in left
            assert weight == sum((a in left) != (b in left) for a, b in edges[:end])
            for limit in range(4, 9):
                blocked = set()
                branches = compact = 0
                for a, b in edges:
                    crossing = (a in left) != (b in left)
                    if a in blocked or b in blocked or (crossing and branches == limit):
                        blocked.update((a, b))
                    else:
                        compact += 1
                        branches += crossing
                permuted = left != set(range(len(left)))
                saved = compact - 4 * permuted - (1 << branches) / 16
                if saved > maximum:
                    maximum = saved
                    best = left, limit
    plan = cut._score_windows(n, edges, windows, n // 2)
    assert plan is not None
    positions = plan.positions or tuple(range(n))
    assert ({w for w, p in enumerate(positions) if p < plan.split}, plan.limit) == best


def test_layer_scan_checks_structure_before_scalar_operands(monkeypatch):
    np = pytest.importorskip("numpy")
    from flagquantum.core.ir.circuit import Instruction

    pairs = tuple(Instruction("cx", (i, i + 1)) for i in range(16))
    with monkeypatch.context() as patch:
        patch.setattr(
            layers, "_can_precompose", lambda _: pytest.fail("unexpected scan")
        )
        assert layers.try_layers(pairs * 2, 22, None) is None

    prefix = tuple(Instruction("h", (i,)) for i in range(16))
    diagonal = tuple(Instruction("cz", gate.wires) for gate in pairs)
    for gate in (
        Instruction("rx", (0,), params={"theta": np.array([0.1])}),
        Instruction("h", (0,), metadata={"is_dynamic": True}),
    ):
        assert layers.try_layers((gate,) + prefix + diagonal, 22, None) is None


@pytest.mark.parametrize("n", [22, 23, 27, 30])
def test_batched_windows_preserve_order_and_multiplicity(n):
    np = pytest.importorskip("numpy")
    from flagquantum.simulation.statevector import triton_cut as cut

    rng = np.random.default_rng(143 + n)
    edges = tuple(
        tuple(map(int, rng.choice(n, 2, replace=False))) for _ in range(3 * n)
    )
    windows = (n, n + n // 2, 2 * n, 3 * n)
    expected = [pair for end in windows for pair in cut._balanced_masks(n, edges[:end])]
    assert expected
    assert list(cut._window_masks(n, edges, windows)) == expected
    assert not list(cut._window_masks(n, edges, ()))
