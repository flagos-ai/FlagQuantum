"""Experimental search drivers, delayed scores and worker shutdown."""

import math

import pytest

from flagquantum.simulation.tensor_network import array_examples, planning
from flagquantum.simulation.tensor_network.planning.samplers.de import HyperDESampler
from flagquantum.simulation.tensor_network.planning.samplers.pe import HyperPESampler
from flagquantum.simulation.tensor_network.planning.samplers.scipy import (
    HyperScipySampler,
)

pytestmark = pytest.mark.unit

SPACE = {
    "x": {"type": "FLOAT", "min": -1.0, "max": 1.0},
    "y": {"type": "INT", "min": 1, "max": 8},
}


@pytest.mark.parametrize(
    "cls,last",
    [(HyperDESampler, 0.7490240040382155), (HyperPESampler, -0.7353853924380873)],
)
def test_generation_feedback(cls, last):
    # Frozen 0.8.3 experimental modules with only their relative imports fixed.
    sampler = cls(SPACE, seed=23, population_size=6)
    for n in (8, 2, 6, 4, 1, 9, 2, 6):
        batch = [sampler.ask() for _ in range(n)]
        for token, d in reversed(batch):
            sampler.tell(token, d["x"] ** 2 + d["y"])
    token, d = batch[-1]
    assert token == 52 and d["y"] == 1
    assert d["x"] == pytest.approx(last)
    assert not sampler._trial_map


@pytest.mark.parametrize(
    "name,options",
    [
        ("de", {}),
        ("diffev", {}),
        ("pe", {}),
        ("parallelev", {}),
        ("pymoo", {"sampler_opts": {"pop_size": 6}}),
        ("smac", {"n_trials": 12}),
        *[
            ("scipy", {"method": method})
            for method in ("differential_evolution", "dual_annealing", "direct", "shgo")
        ],
    ],
)
@pytest.mark.ftqc_reference
def test_experimental_search(name, options):
    pytest.importorskip("networkx")
    if name in ("scipy", "smac", "pymoo"):
        pytest.importorskip(name)
    con = array_examples.rand_equation(12, 3, seed=42)
    opt = planning.HyperOptimizer(
        methods=["greedy"],
        parallel=False,
        max_repeats=12,
        optlib=name,
        optlib_opts=options,
        on_trial_error="raise",
    )
    tree = opt.search(con.inputs, con.output, con.size_dict)
    assert len(tree.get_path()) == 11
    assert len(opt.scores) == 12 and all(map(math.isfinite, opt.scores))
    assert min(opt.scores) == opt.best_score


@pytest.mark.ftqc_reference
def test_scipy_out_of_order():
    pytest.importorskip("scipy")
    sampler = HyperScipySampler(SPACE, n_workers=2)
    try:
        first, _ = sampler.ask()
        second, _ = sampler.ask()
        with pytest.raises(RuntimeError, match="awaiting"):
            sampler.ask()
        sampler.tell(second, 1)
        third, _ = sampler.ask()
        assert third > second
        sampler.tell(first, 2)
        threads = [worker._thread for worker in sampler._workers]
    finally:
        sampler.stop()
    assert all(not thread.is_alive() for thread in threads)


@pytest.mark.ftqc_reference
def test_scipy_exception():
    pytest.importorskip("scipy")
    sampler = HyperScipySampler(SPACE, invalid_scipy_option=True)
    try:
        with pytest.raises(TypeError, match="invalid_scipy_option"):
            sampler.ask()
    finally:
        sampler.stop()


@pytest.mark.parametrize("name", ["pymoo", "scipy"])
def test_feedback_required(name):
    with pytest.raises(ValueError, match="feedback"):
        planning.HyperOptimizer(
            methods=["greedy"], optlib=name, max_training_steps=1, parallel=False
        )
