"""Exercise installed optional samplers against actual path costs."""

import pytest

from flagquantum.simulation.tensor_network import planning as tn
from flagquantum.simulation.tensor_network.array_examples import rand_equation

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("library", ["optuna", "cmaes", "nevergrad", "skopt"])
def test_real_feedback(library):
    pytest.importorskip(library)
    problem = rand_equation(12, 3, seed=13)
    opt = tn.HyperOptimizer(
        methods=["greedy", "labels"],
        max_repeats=16,
        parallel=False,
        optlib=library,
        slicing_opts=None,
        reconf_opts=None,
        slicing_reconf_opts=None,
        simulated_annealing_opts=None,
        on_trial_error="raise",
    )
    tree = opt.search(problem.inputs, problem.output, problem.size_dict)
    assert tree.is_complete()
    assert len(opt.scores) == len(opt.param_choices) == 16
    assert set(opt.method_choices) <= {"greedy", "labels"}
    assert tree.total_flops() in opt.costs_flops
    assert all(v > 0 for v in opt.costs_flops)


def test_optuna_logging():
    optuna = pytest.importorskip("optuna")
    from flagquantum.simulation.tensor_network.planning.samplers.optuna import (
        OptunaOptLib,
    )

    before = optuna.logging.get_verbosity()
    sampler = OptunaOptLib()
    sampler.setup(["greedy"], tn.get_hyper_space(), sampler_opts={"seed": 14})
    for score in (float("inf"), 2.0, 1.0):
        proposal = sampler.get_setting()
        sampler.report_result(proposal, {}, score)
    assert optuna.logging.get_verbosity() == before
    assert sampler._study.best_value == 1.0


def test_cmaes_recovery():
    pytest.importorskip("cmaes")
    from flagquantum.simulation.tensor_network.planning.samplers.cmaes import (
        CMAESOptLib,
    )

    sampler = CMAESOptLib()
    sampler.setup(["greedy"], tn.get_hyper_space(), seed=173)
    driver = sampler._optimizers["greedy"]
    pending = [sampler.get_setting() for _ in range(driver.opt.population_size)]
    for setting in reversed(pending):
        sampler.report_result(setting, {}, float("inf"))
    assert not driver._batch and not driver._trial_store
    assert sampler.get_setting()["method"] == "greedy"
