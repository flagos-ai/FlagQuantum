"""Check binary subtree refinement, gradients and replay admission."""

from unittest.mock import Mock

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.tensor_network import (
    slice_replay,
    training_cuts,
    training_rotations,
)
from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
    execute_sliced_tn_explicit_reverse,
)
from flagquantum.runtime.executors.tensor_network.training_subtrees import (
    _splits,
    refine_subtrees,
)
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)
from flagquantum.simulation.tensor_network.path_search import _path_score

pytestmark = pytest.mark.unit


def test_every_unordered_split_once() -> None:
    for subset in range(1, 128):
        pairs = _splits(subset)
        assert len(set(pairs)) == len(pairs) == (1 << (subset.bit_count() - 1)) - 1
        for a, b in pairs:
            assert a > b > 0 and a | b == subset and not a & b


def test_large_capture_requires_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    mib = 1024**2
    device = torch.device("cuda:0")
    free = Mock(return_value=32 * 64 * mib)
    monkeypatch.setattr(slice_replay, "cuda_free_bytes", free)
    assert slice_replay._capture_fits(device, 32 * mib)
    assert not slice_replay._capture_fits(device, 64 * mib + 1)
    free.assert_not_called()
    assert slice_replay._capture_fits(device, 64 * mib)
    free.assert_called_once_with(device)
    free.return_value -= 1
    assert not slice_replay._capture_fits(device, 64 * mib)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_refined_training_path_matches_dense(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = 12
    circuit = fq.Circuit(n, device="cpu", dtype=dtype)
    real = torch.float32 if dtype == torch.complex64 else torch.float64
    angles = [
        torch.tensor(0.05 + i * 0.013, dtype=real, requires_grad=True) for i in range(n)
    ]
    for layer in range(6):
        for i, theta in enumerate(angles):
            if layer % 2:
                circuit.ry(i, theta=theta)
            else:
                circuit.rx(i, theta=theta)
        for i in range(n):
            circuit.cx(i, (i + 1) % n)
    expected = circuit.expectation_ps(z=[0]).real.sum()
    grads = torch.autograd.grad(expected, angles)
    plan = build_tensor_network_expectation(circuit, z=[0])
    initial = plan.slicing_plan(sliced_labels=(13, 14))
    with monkeypatch.context() as patch:
        patch.setattr(training_rotations, "refine_subtrees", lambda *_: False)
        training_cuts._project_binary_cuts.cache_clear()
        original = training_cuts.select_training_cuts(plan, initial)
    training_cuts._project_binary_cuts.cache_clear()
    chosen = training_cuts.select_training_cuts(plan, initial)
    previous = _path_score(original.contraction_path)
    current = _path_score(chosen.contraction_path)
    assert chosen.n_slices == original.n_slices == 4
    assert (
        current[0] <= previous[0]
        and current[1] < previous[1]
        and current[2] < previous[2]
    )
    result = execute_sliced_tn_explicit_reverse(
        plan, chosen, angles, compiled_reverse=True, slice_batch_size=2
    )
    torch.testing.assert_close(result.value.real.sum(), expected)
    torch.testing.assert_close(result.parameter_gradients, grads)


def test_cycle_reconfiguration_preserves_boundary_and_peak() -> None:
    # Four vertices on a cycle, with four binary bonds on each edge.
    # Contracting opposite vertices first creates two outer products.
    leaves = [0xF00F, 0x00FF, 0x0FF0, 0xFF00]
    masks = leaves + [0xFFFF, 0xFFFF, 0]
    links = [(-1, -1)] * 4 + [(0, 2), (1, 3), (4, 5)]
    original = links.copy()
    assert not refine_subtrees(links, masks, 4, 255)
    assert links == original and masks == leaves + [0xFFFF, 0xFFFF, 0]
    assert refine_subtrees(links, masks, 4, 256)
    assert masks[:4] == leaves and masks[-1] == 0
    assert sorted(x for pair in links[4:] for x in pair) == list(range(6))
    assert all(masks[i] == masks[a] ^ masks[b] for i, (a, b) in enumerate(links[4:], 4))
    assert [m.bit_count() for m in masks[4:]] == [8, 8, 0]
    assert not refine_subtrees(links, masks, 4, 256)


@pytest.mark.parametrize("count", [2, 3])
def test_cut_reselection_restores_unsliced_bonds(
    monkeypatch: pytest.MonkeyPatch,
    count: int,
) -> None:
    from dataclasses import replace

    n = 14
    circuit = fq.Circuit(n, device="cpu", dtype=torch.complex128)
    angles = [
        torch.tensor(0.05 + i * 0.013, dtype=torch.float64, requires_grad=True)
        for i in range(n)
    ]
    for layer in range(7):
        for wire, angle in enumerate(angles):
            if layer == 6:
                circuit.rx(wire, theta=angle)
            else:
                circuit.ry(wire, theta=angle)
        for wire in range(n):
            circuit.cx(wire, (wire + 1) % n)
    expected = circuit.expectation_ps(z=[0]).real.sum()
    gradients = torch.autograd.grad(expected, angles)
    plan = build_tensor_network_expectation(circuit, z=[0])
    initial = plan.slicing_plan(sliced_labels=tuple(range(n + 1, n + 1 + count)))
    training_cuts._project_binary_cuts.cache_clear()
    with monkeypatch.context() as patch:
        if count == 2:
            patch.setattr(training_cuts, "_restore_bonds", lambda *_: ())
        else:
            patch.setattr(
                training_cuts, "_project_binary_cuts", training_cuts._direct_binary_cuts
            )
        prior = training_cuts.select_training_cuts(plan, initial)
    training_cuts._project_binary_cuts.cache_clear()
    updated = training_cuts.select_training_cuts(plan, initial)
    assert updated.slice_shape == prior.slice_shape == (2,) * count
    assert set(updated.sliced_labels) != set(prior.sliced_labels)
    before = _path_score(prior.contraction_path)
    after = _path_score(updated.contraction_path)
    assert all(a <= b for a, b in zip(after, before, strict=True))
    assert after[1] < before[1]
    result = execute_sliced_tn_explicit_reverse(
        plan, updated, angles, compiled_reverse=True, slice_batch_size=2
    )
    torch.testing.assert_close(result.value.real.sum(), expected)
    torch.testing.assert_close(result.parameter_gradients, gradients)

    specs = tuple((v.name, v.labels, tuple(v.tensor.shape)) for v in plan.nodes)
    path = updated.contraction_path
    restored = training_rotations._restore_bonds(path, specs, plan.output_labels)
    assert len(restored) == len(path)
    assert set(updated.sliced_labels).issubset(
        {k for step in restored for k in step.left_labels + step.right_labels}
    )
    ambiguous = (specs[1], *specs[1:])
    assert not training_rotations._restore_bonds(path, ambiguous, plan.output_labels)
    stale = (replace(path[0], left="missing"), *path[1:])
    assert not training_rotations._restore_bonds(stale, specs, plan.output_labels)


def test_unchanged_cut_preserves_existing_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    circuit = fq.Circuit(16, device="cpu", dtype=torch.complex128)
    for _ in range(6):
        for wire in range(16):
            circuit.ry(
                wire, theta=torch.tensor(0.12, dtype=torch.float64, requires_grad=True)
            )
        for wire in range(16):
            circuit.cx(wire, (wire + 1) % 16)
    plan = build_tensor_network_expectation(circuit, z=[0])
    initial = plan.slicing_plan(sliced_labels=(17, 18))
    training_cuts._project_binary_cuts.cache_clear()
    with monkeypatch.context() as patch:
        patch.setattr(training_cuts, "_restore_bonds", lambda *_: ())
        prior = training_cuts.select_training_cuts(plan, initial)
    training_cuts._project_binary_cuts.cache_clear()
    updated = training_cuts.select_training_cuts(plan, initial)
    assert prior.peak_size >= 65536
    assert prior.contraction_path
    assert updated == prior


def test_cached_frontier_rechecks_branch_cost_and_peak() -> None:
    from flagquantum.runtime.executors.tensor_network.training_subtrees import (
        _rebuild,
        _solve_frontier,
    )

    frontier = (0xF00F, 0x0FF0, 0x00FF, 0xFF00)
    _solve_frontier.cache_clear()
    links = [(-1, -1)] * 4 + [(0, 1), (2, 3), (4, 5)]
    masks = [*frontier, 65535, 65535, 0]
    original = links.copy()
    leaves, branch = list(range(4)), [6, 4, 5]
    assert not _rebuild(links, masks, leaves, branch, 255, 196608, 131073)
    assert not _rebuild(links, masks, leaves, branch, 256, 1, 131073)
    assert not _rebuild(links, masks, leaves, branch, 256, 196608, 1)
    assert links == original
    assert _rebuild(links, masks, leaves, branch, 256, 196608, 131073)
    assert _solve_frontier.cache_info().hits == 2
    assert links != original
    assert all(masks[i] == masks[x] ^ masks[y] for i, (x, y) in enumerate(links[4:], 4))


@pytest.mark.parametrize("leaves", [2, 31, 65, 513, 4096])
def test_live_operands_match_dynamic_pair_positions(leaves: int) -> None:
    import random

    from flagquantum.runtime.executors.tensor_network.training_sweep import (
        _LiveOperands,
    )

    rng = random.Random(45)
    live = _LiveOperands(leaves)
    reference = list(range(leaves))
    for slot in range(leaves, 2 * leaves - 1):
        i, j = rng.sample(range(len(reference)), 2)
        assert live.merge(reference[i], reference[j]) == slot
        assert live.pairs[-1] == (i, j)
        reference.pop(max(i, j))
        reference.pop(min(i, j))
        reference.append(slot)
    assert len(live.pairs) == leaves - 1


def test_live_operands_reject_reused_or_unavailable_slots() -> None:
    from flagquantum.runtime.executors.tensor_network.training_sweep import (
        _LiveOperands,
    )

    live = _LiveOperands(3)
    assert live.merge(2, 0) == 3
    for left, right in [(1, 1), (1, 4), (2, 3), (3, 0)]:
        with pytest.raises(ValueError, match="two live operands"):
            live.merge(left, right)
    assert live.merge(3, 1) == 4
    assert live.pairs == [(2, 0), (1, 0)]


def test_skipping_small_roots_preserves_seeded_rotations() -> None:
    from flagquantum.runtime.executors.tensor_network.training_subtrees import (
        anneal_tree,
    )

    # Small internal pairs consume a side-selection draw even though they
    # cannot rotate. Closing the large bonds changes which roots are active.
    masks = [3, 5, 6, 24, 40, 48, 255 << 6, 255 << 14, 255 << 6, 255 << 14]
    small = [(0, 1), (3, 4), (10, 11), (2, 5), (12, 13)]
    links = [(-1, -1)] * 10 + small + [(6, 7), (8, 9), (15, 14), (17, 16)]
    for a, b in links[10:]:
        masks.append(masks[a] ^ masks[b])

    # Exact orders from the original per-visit rank checks.
    for seed, expected in enumerate(
        [
            [(7, 9), (15, 17), (8, 6), (16, 14)],
            [(17, 16), (8, 6), (7, 9), (15, 14)],
        ]
    ):
        result = anneal_tree(links.copy(), masks.copy(), 10, seed)
        assert result[10:] == small + expected


def test_seeded_rotations_preserve_leaves_and_global_rng() -> None:
    import random

    from flagquantum.runtime.executors.tensor_network.training_subtrees import (
        anneal_tree,
    )

    # The starting order builds two outer products even though both
    # pairs of equal bond sets can close independently.
    leaves = [255, 255 << 8, 255, 255 << 8]
    links = [(-1, -1)] * 4 + [(0, 1), (2, 3), (4, 5)]
    masks = leaves + [65535, 65535, 0]
    state = random.getstate()
    result = anneal_tree(links.copy(), masks.copy(), 4, 0)
    assert result == anneal_tree(links.copy(), masks.copy(), 4, 0)
    assert random.getstate() == state
    assert sorted(x for pair in result[4:] for x in pair) == list(range(6))

    def evaluate(tree: list[tuple[int, int]], root: int) -> tuple[int, int]:
        if root < 4:
            return leaves[root], 0
        x, y = tree[root]
        a, left = evaluate(tree, x)
        b, right = evaluate(tree, y)
        return a ^ b, left + right + (1 << (a | b).bit_count())

    mask, cost = evaluate(result, 6)
    assert mask == 0 and cost < evaluate(links, 6)[1]


@pytest.mark.parametrize("count", [0, 1, 2, 7, 8, 9, 127, 128, 129, 1223])
def test_root_shuffle_preserves_seeded_rotation_stream(
    count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    import random

    from flagquantum.runtime.executors.tensor_network import training_subtrees

    shuffle = training_subtrees._shuffle_roots
    checked = 0

    def compare(
        order: list[int], draws: list[tuple[int, int]], rng: random.Random
    ) -> None:
        nonlocal checked
        expected = order.copy()
        reference = random.Random(0)
        reference.setstate(rng.getstate())
        reference.shuffle(expected)
        shuffle(order, draws, rng)
        assert order == expected
        assert rng.getstate() == reference.getstate()
        checked += 1

    monkeypatch.setattr(training_subtrees, "_shuffle_roots", compare)
    n = count + 1
    links = [(-1, -1)] * n
    for i in range(count):
        links.append((0 if not i else n + i - 1, i + 1))
    training_subtrees.anneal_tree(links, [0] * len(links), n, 13)
    assert checked > 0


def test_rotation_projections_keep_uncut_bonds_and_unit_axes() -> None:
    from flagquantum.simulation.tensor_network.contraction import (
        _pair_steps_from_dynamic_path,
    )

    operands = (
        ("a", (8, 3, 4), (1, 2, 2)),
        ("b", (3, 7), (2, 2)),
        ("c", (4, 7, 8), (2, 2, 1)),
    )
    inputs = training_rotations._rotation_inputs(operands)
    path = _pair_steps_from_dynamic_path(inputs.leaves, (), ((0, 1), (0, 1)))
    for cut in (frozenset({3}), frozenset({4, 8}), frozenset()):
        tree = training_rotations._rotation_tree(path, operands, cut)
        assert tree is not None
        for i, (node, original) in enumerate(
            zip(tree.leaves, inputs.leaves, strict=True)
        ):
            assert (node is original) == cut.isdisjoint(original.labels)
            assert node.labels == tuple(k for k in original.labels if k not in cut)
            assert tuple(node.tensor.shape) == tuple(
                1 if k == 8 else 2 for k in node.labels
            )
            assert tree.masks[i] == sum(inputs.bits.get(k, 0) for k in node.labels)
        assert tree.masks[-1] == 0
        tree.masks[0] = -1
        tree.leaves.clear()
    assert training_rotations._rotation_inputs(operands) is inputs
    assert inputs.masks[0] == 3


def test_fixed_tree_slots_preserve_shared_axes_and_reject_consumed_inputs() -> None:
    from flagquantum.simulation.tensor_network.contraction import (
        _pair_steps,
        _pair_steps_from_dynamic_path,
    )

    leaves = training_rotations._rotation_inputs(
        (
            ("a", (1, 2), (2, 1)),
            ("b", (1, 3), (2, 3)),
            ("c", (1, 2, 3), (2, 1, 3)),
            ("d", (2,), (1,)),
        )
    ).leaves
    dynamic = ((2, 0), (2, 1), (0, 1))
    fixed = ((2, 0), (4, 3), (1, 5))
    expected = _pair_steps_from_dynamic_path(leaves, (2,), dynamic)
    assert _pair_steps(leaves, (2,), fixed, fixed_slots=True) == expected
    assert expected[0].output_labels == (1, 2, 3)
    for invalid in (((2, 0), (4, 0), (1, 5)), ((2, 0), (4, 3), (4, 5))):
        with pytest.raises(ValueError, match="live operands"):
            _pair_steps(leaves, (2,), invalid, fixed_slots=True)
    with pytest.raises(ValueError, match="out of range"):
        _pair_steps(leaves, (2,), ((4, 0),), fixed_slots=True)
    with pytest.raises(ValueError, match="did not reduce"):
        _pair_steps(leaves, (2,), fixed[:-1], fixed_slots=True)
