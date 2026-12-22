"""Check full sampler histories including delayed and failed observations."""

import random

import pytest

from flagquantum.simulation.tensor_network import planning as native
from flagquantum.simulation.tensor_network.array_examples import rand_equation
from flagquantum.simulation.tensor_network.planning import optlib

pytestmark = pytest.mark.unit

LIBS = ("sses", "neldermead", "neldermead-adapt", "sbplx")


@pytest.mark.parametrize("name", LIBS)
def test_settings_out_of_order(name):
    ref = pytest.importorskip("cotengra.hyperoptimizers.hyper")
    methods = ["greedy", "labels"]
    space = native.get_hyper_space()
    samplers = []
    for module in (optlib, ref):
        sampler = module._OPTLIB_FNS[name]()
        sampler.setup(methods, space, seed=31, **module._OPTLIB_DEFAULTS[name])
        samplers.append(sampler)
    for step in range(48):
        pending = [[sampler.get_setting() for _ in range(3)] for sampler in samplers]
        assert pending[0] == pending[1]
        for i in [2, 0, 1]:
            score = (
                float("inf") if step % 17 == 0 and i == 1 else (step * 19 + i) % 23 / 23
            )
            for sampler, settings in zip(samplers, pending, strict=True):
                sampler.report_result(settings[i], {}, score)


@pytest.mark.parametrize("name", LIBS)
def test_seeded_tree_feedback(name):
    ctg = pytest.importorskip("cotengra")
    problem = rand_equation(12, 3, seed=13)
    opts = dict(
        methods=["greedy"],
        max_repeats=32,
        parallel=False,
        optlib=name,
        optlib_opts={"seed": 42},
        slicing_opts=None,
        reconf_opts=None,
        slicing_reconf_opts=None,
        simulated_annealing_opts=None,
        on_trial_error="raise",
    )
    state = random.getstate()
    histories = []
    try:
        for package in (native, ctg):
            random.seed(143)
            opt = package.HyperOptimizer(**opts)
            tree = opt.search(problem.inputs, problem.output, problem.size_dict)
            histories.append(
                (
                    opt.param_choices,
                    opt.costs_flops,
                    opt.costs_size,
                    opt.costs_write,
                    tree.get_path(),
                )
            )
    finally:
        random.setstate(state)
    assert histories[0] == histories[1]
