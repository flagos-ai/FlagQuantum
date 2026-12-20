"""Compare CUDA reductions and seeded path selection against exact host scores."""

import pytest
import torch

from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkNode,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.triton,
    pytest.mark.integration,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


@pytest.mark.parametrize("width", [0, 1, 255, 256, 257, 1025])
def test_integer_reductions(width: int) -> None:
    from flagquantum.simulation.kernels.triton.numerics.path_scores import reduce_paths

    metrics = torch.arange(7 * 2 * width, dtype=torch.int64).reshape(7, 2, width)
    if width:
        metrics[:, 1, -1] += 2**53 + 1
        metrics[0, 0, 0] += 2**40
    expected = [
        [max(sizes, default=0), sum(costs), sum(sizes)]
        for sizes, costs in metrics.tolist()
    ]
    assert reduce_paths(metrics.to("cuda")).tolist() == expected


def test_seeded_device_selection_matches_host() -> None:
    nodes = tuple(
        TensorNetworkNode(torch.empty((2, 2), device="meta"), (i, i + 1), str(i))
        for i in range(9)
    )
    plan = TensorNetworkContractionPlan(10, 1, nodes, (0, 9), ())
    expected = plan.quality_multistart_path(repeats=32)
    assert (
        plan.quality_multistart_path(repeats=32, triton_device=torch.device("cuda"))
        == expected
    )


@pytest.mark.parametrize("width", [0, 257])
def test_compact_input_is_widened_before_accumulation(width: int) -> None:
    from flagquantum.simulation.kernels.triton.numerics.path_scores import reduce_paths

    value = 2**31 - 1
    metrics = torch.full((3, 2, width), value, dtype=torch.int32, device="cuda")
    scores = reduce_paths(metrics)
    assert scores.dtype == torch.int64
    assert (
        scores.tolist() == [[value if width else 0, width * value, width * value]] * 3
    )


def test_device_search_crosses_batch_boundary_and_matches_draws() -> None:
    from flagquantum.simulation.tensor_network.device_search import (
        _generate,
        _incidence,
        _winner,
    )
    from flagquantum.simulation.tensor_network.path_search import _contract_nodes_greedy

    device = torch.device("cuda")
    labels = ((1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (5, 6), (7, 8))
    nodes = tuple(
        TensorNetworkNode(torch.empty(2, 2, device="meta"), term, str(i))
        for i, term in enumerate(labels)
    )
    plan = TensorNetworkContractionPlan(8, 1, nodes, (6, 8), ())
    rng = torch.Generator(device=device).manual_seed(17)
    draws = torch.cat(
        [
            torch.zeros((1, 6), dtype=torch.float64),
            *[
                torch.rand(
                    (n, 6), device=device, generator=rng, dtype=torch.float64
                ).cpu()
                for n in (128, 3)
            ],
        ]
    )
    pairs, metrics = _generate(
        _incidence(nodes, plan.output_labels, torch.device("cpu")), draws
    )
    sizes, costs = metrics.unbind(1)
    scores = torch.stack((sizes.amax(1), costs.sum(1), sizes.sum(1)), dim=1)
    replay = pairs[_winner(scores).item()].tolist()
    expected = _contract_nodes_greedy(
        nodes, plan.output_labels, dry_run=True, replay_pairs=replay
    )[1]
    assert plan.device_multistart_path(device=device, repeats=131, seed=17) == expected


def test_sparse_cuda_chain_replays_all_128_nodes() -> None:
    nodes = tuple(
        TensorNetworkNode(torch.empty(2, 2, device="meta"), (i, i + 1), str(i))
        for i in range(128)
    )
    plan = TensorNetworkContractionPlan(129, 1, nodes, (0, 128), ())
    steps = plan.device_multistart_path(device=torch.device("cuda"), repeats=8, seed=39)
    assert len(steps) == 127
    assert set(steps[-1].output_labels) == {0, 128}
    assert all(
        step.estimated_cost == 8 and step.intermediate_size == 4 for step in steps
    )


def test_device_search_rejects_unsafe_metric() -> None:
    nodes = tuple(
        TensorNetworkNode(
            torch.empty((2,) * 32, device="meta"), tuple(range(i, i + 32)), str(i)
        )
        for i in (0, 32)
    )
    plan = TensorNetworkContractionPlan(64, 1, nodes, (), ())
    with pytest.raises(OverflowError, match="unsafe device"):
        plan.device_multistart_path(device=torch.device("cuda"), repeats=1)


@pytest.mark.parametrize("multiplicity", [1, 5])
@pytest.mark.parametrize("treewidth_first", [False, True])
def test_fused_bond_generation_matches_every_sparse_step(
    multiplicity: int, treewidth_first: bool
) -> None:
    from flagquantum.simulation.tensor_network.device_search import (
        _bond_masks,
        _generate,
        _incidence,
        _sparse_edges,
    )

    device = torch.device("cuda")
    # A ring with chords, parallel bonds, open legs and non-power-of-two edge count.
    terms: list[list[int]] = [[] for _ in range(35)]
    label = 0
    for i in range(35):
        for _ in range(multiplicity):
            terms[i].append(label)
            terms[(i + 1) % 35].append(label)
            label += 1
    for i in range(0, 27, 3):
        terms[i].append(label)
        terms[i + 7].append(label)
        label += 1
    terms[0].append(label)
    terms[17].append(label + 1)
    outputs = (label, label + 1)
    nodes = tuple(
        TensorNetworkNode(
            torch.empty((2,) * len(term), device="meta"), tuple(term), str(i)
        )
        for i, term in enumerate(terms)
    )
    graph = _sparse_edges(nodes, device)
    network = _incidence(nodes, outputs, device)
    masks = _bond_masks(nodes, outputs, graph)
    assert masks is not None
    draws = torch.rand(
        (17, 34),
        generator=torch.Generator(device=device).manual_seed(12),
        device=device,
        dtype=torch.float64,
    )
    draws[0].zero_()
    draws[1].fill_(0.999999)
    expected = _generate(network, draws, graph=graph, treewidth_first=treewidth_first)
    actual = _generate(
        network, draws, graph=graph, treewidth_first=treewidth_first, bond_masks=masks
    )
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


def test_fused_budget_retains_winner_and_respects_trial_cap() -> None:
    from benchmarks.runners.tn.device_search_budget import grid
    from flagquantum.simulation.tensor_network.device_search import search_device_trials
    from flagquantum.simulation.tensor_network.path_search import _path_score

    plan = grid(8, 8)
    device = torch.device("cuda")
    initial = plan.device_multistart_path(device=device, repeats=32, seed=7)
    expired = search_device_trials(
        plan.nodes, (), device=device, repeats=2050, seed=7, max_time=1e-10
    )
    assert expired.trials == 33
    assert expired.steps == initial
    capped = search_device_trials(
        plan.nodes, (), device=device, repeats=2050, seed=7, max_time=60.0
    )
    assert capped.trials == 2051
    assert _path_score(capped.steps) <= _path_score(initial)
    assert capped.steps == plan.device_multistart_path(
        device=device, repeats=2050, seed=7
    )


@pytest.mark.parametrize(
    "name,amplitude", [("qaoa", False), ("qaoa", True), ("butterfly", False)]
)
def test_fused_circuit_execution(name: str, amplitude: bool) -> None:
    from benchmarks.runners.tn.circuit_path_execution import _execute, _workload
    from flagquantum.simulation.tensor_network.device_search import search_device_trials

    device = torch.device("cuda")
    plan, expected = _workload(name, amplitude, device)
    result = search_device_trials(
        plan.nodes, plan.output_labels, device=device, repeats=1056, seed=0
    )
    assert result.trials == 1057
    actual = _execute(plan, result)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize(
    "name,amplitude", [("qaoa", False), ("qaoa", True), ("butterfly", False)]
)
def test_graph_replay_updates_inputs_and_keeps_prior_output(
    name: str, amplitude: bool
) -> None:
    from dataclasses import replace

    from benchmarks.runners.tn.circuit_path_execution import _workload
    from flagquantum.runtime.executors.tensor_network.graph_replay import (
        capture_pair_steps,
    )
    from flagquantum.simulation.tensor_network.stages import execute_pair_steps

    device = torch.device("cuda")
    plan, expected = _workload(name, amplitude, device)
    steps = plan.device_multistart_path(device=device, repeats=32)
    graph = capture_pair_steps(plan.nodes, plan.output_labels, steps)
    snapshot = graph.pack(plan.nodes)
    original = graph.replay(snapshot)
    changed = list(plan.nodes)
    changed[0] = replace(changed[0], tensor=changed[0].tensor.flip(-1))
    reference = execute_pair_steps(changed, plan.output_labels, steps)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        updated = graph.run(changed)
        stream.synchronize()
    torch.testing.assert_close(updated, reference, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(original.reshape(-1), expected, atol=2e-6, rtol=2e-5)
    assert updated.data_ptr() != original.data_ptr()
    assert not torch.equal(original, updated)
    torch.testing.assert_close(graph.replay(snapshot), original)
    with pytest.raises(ValueError, match="packed"):
        graph.replay(snapshot[:-1])
    with pytest.raises(ValueError, match="packed"):
        graph.replay(snapshot.requires_grad_())


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_training_replay_pending_forwards(dtype: torch.dtype) -> None:
    from flagquantum.runtime.executors.tensor_network.graph_replay import (
        capture_training_pair_steps,
    )
    from flagquantum.simulation.tensor_network.path_search import _contract_nodes_greedy

    def nodes(x: torch.Tensor) -> tuple[TensorNetworkNode, ...]:
        return (
            TensorNetworkNode(x, (0, 1), "left"),
            TensorNetworkNode(x.mH, (1, 2), "right"),
        )

    xs = [
        torch.randn(3, 2, device="cuda", dtype=dtype, requires_grad=True)
        for _ in range(2)
    ]
    _, steps = _contract_nodes_greedy(nodes(xs[0]), (0, 2), dry_run=True)
    graph = capture_training_pair_steps(nodes(xs[0]), (0, 2), steps)
    results = [graph.run(nodes(x)) for x in xs]
    for x, y in reversed(list(zip(xs, results, strict=True))):
        expected = x @ x.mH
        torch.testing.assert_close(y, expected)
        seed = torch.randn_like(y).T
        torch.testing.assert_close(
            torch.autograd.grad(y, x, seed)[0],
            torch.autograd.grad(expected, x, seed)[0],
        )
    with pytest.raises(RuntimeError, match="first-order"):
        torch.autograd.grad(
            graph.run(nodes(xs[0])).real.sum(), xs[0], create_graph=True
        )
