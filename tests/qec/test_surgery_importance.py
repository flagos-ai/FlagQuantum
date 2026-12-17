"""Validate mixture likelihoods, nominal decoding and guarded shot accounting."""

import itertools
import json
import math

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery.sampling import importance as imp

pytestmark = pytest.mark.unit
stim = pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def _plan(c: fq.Circuit) -> dict:
    return qec.compile_surgery_execution(
        c,
        qec.optimize_surgery_resources(
            c,
            distances=(3,),
            parallelism=(2,),
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
        ),
    )


def test_exhaustive_correlated_mechanisms() -> None:
    model = stim.DetectorErrorModel(
        "error(0.02) D0 L0\nerror(0.05) D1\nerror(0.007) D0 D1 L0"
    )
    proposal, z = imp._tilt(model, 12)
    assert [op.targets_copy() for op in model] == [op.targets_copy() for op in proposal]

    def mass(dem: stim.DetectorErrorModel, bits: tuple[int, ...]) -> float:
        probs = [op.args_copy()[0] for op in dem]
        return math.prod(p if b else 1 - p for b, p in zip(bits, probs, strict=True))

    total = failed = 0.0
    for bits in itertools.product((0, 1), repeat=3):
        p, q = mass(model, bits), mass(proposal, bits)
        mixture = 0.2 * p + 0.8 * q
        w = imp._weights(np.array([sum(bits) * math.log(12) - z]), 0.2)[0]
        assert w == pytest.approx(p / mixture)
        total += mixture * w
        if bits[0] ^ bits[2]:
            failed += mixture * w
    assert total == pytest.approx(1)
    assert failed == pytest.approx(0.02 * 0.993 + 0.98 * 0.007)


def test_log_domain() -> None:
    values = imp._weights(np.array([-1e6, 0.0, 1e6]), 0.125)
    np.testing.assert_allclose(values, [8, 1, 0])
    assert imp._weights(np.array([12.0]), 1)[0] == 1


@pytest.mark.parametrize("backend", ["pymatching", "native"])
def test_identity_and_replay(backend: str) -> None:
    if backend == "native":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    plan = _plan(fq.Circuit(2).h(0).cx(0, 1).cx(0, 1).h(0))
    args = dict(
        expected="00",
        noise=0.001,
        odds_multiplier=1,
        shots=259,
        batch_shots=128,
        matching_backend=backend,
    )
    r = qec.estimate_surgery_importance(plan, **args)
    assert json.loads(json.dumps(r)) == qec.estimate_surgery_importance(plan, **args)
    assert r["failure_rate"] == r["proposal_failures"] / 259
    assert r["mean_weight"] == 1 and r["effective_sample_size"] == 259
    assert r["lower"] <= r["failure_rate"] <= r["upper"]


def test_sub_micro_estimate() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0))
    r = qec.estimate_surgery_importance(
        plan, expected="0", noise=1e-6, odds_multiplier=8000, shots=8192
    )
    assert 0 < r["failure_rate"] < 1e-6 and r["proposal_failures"] > 10
    assert 0 < r["standard_error"] < r["failure_rate"]
    assert r["failure_effective_sample_size"] > 5
    assert abs(r["mean_weight"] - 1) < 0.15 and not r["underflowed_weights"]


def test_guarded_trajectory_weights() -> None:
    plan = _plan(fq.Circuit(1).h(0).t(0).tdg(0).h(0))
    state = imp._Readout(plan, 32, 133, 64)
    vm = imp._WeightedVM(
        plan, 32, 133, 0.001, 9, 3, False, faults=(), trace=False, hybrid=state
    )
    sizes = []

    class Law:
        def __init__(self, program: imp._Program):
            self.program = program

        def draw(
            self, mask: np.ndarray, rng: np.random.Generator
        ) -> tuple[np.ndarray, ...]:
            n = len(mask)
            sizes.append(n)
            graph = self.program.graph
            return (
                np.zeros((n, graph.num_detectors), dtype=np.uint8),
                np.zeros((n, graph.num_observables), dtype=np.uint8),
                np.full(n, len(self.program.rounds) * 0.001),
            )

    samples, weights = vm.sample(plan, Law, np.random.default_rng(55), 0.1)
    assert min(sizes) < 32 and not samples.any()
    np.testing.assert_allclose(
        weights, imp._weights(np.full(32, plan["cycles"] * 0.001), 0.1)
    )


def test_noiseless_mask_and_zero_failures() -> None:
    plan = _plan(fq.Circuit(2).h(0).x(1))
    r = qec.estimate_surgery_importance(
        plan, expected="*1", noise=0, odds_multiplier=50, shots=25
    )
    assert r["proposal_failures"] == 0 and r["upper"] > 0
    assert r["standard_error"] is None and r["failure_effective_sample_size"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        dict(odds_multiplier=0.5),
        dict(odds_multiplier=float("inf")),
        dict(nominal_fraction=0),
        dict(nominal_fraction=float("nan")),
        dict(expected="*"),
        dict(noise=0.01),
        dict(shots=0),
        dict(batch_shots=False),
        dict(matching_backend="fused"),
        dict(confidence=1),
        dict(window=3, commit=3),
    ],
)
def test_invalid(bad: dict) -> None:
    with pytest.raises(ValueError):
        qec.estimate_surgery_importance(
            _plan(fq.Circuit(1).h(0)),
            **{"expected": "0", "noise": 0.001, "odds_multiplier": 10, **bad},
        )
