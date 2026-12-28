"""Routes must substantiate their device and match the analytic value and gradient."""

import importlib.util

import pytest

from examples.training.backend_gradient_check import check

pytestmark = pytest.mark.unit


def test_torch_reports_cold_warm_and_repeated_calls():
    report = check("torch", "cpu", repeats=2)
    assert report["engine"] == "pytorch_statevector"
    assert report["device"] == "cpu"
    assert len(report["repetitions"]) == 2
    for row in [report["first_call"], report["warmup"], *report["repetitions"]]:
        assert row["seconds"] >= 0
        assert row["value_and_gradient"] == pytest.approx(report["reference"], abs=2e-6)


@pytest.mark.jax
@pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="optional JAX dependency"
)
def test_jax_uses_its_own_engine():
    assert check("jax", "cpu", repeats=1)["engine"] == "jax_statevector"


def test_invalid_route_fails_before_execution():
    with pytest.raises(ValueError, match="unsupported"):
        check("triton", "cpu")
