"""Compare circuit contractions with independent statevector execution."""

import pytest
import torch

from benchmarks.runners.tn.circuit_path_execution import _execute, _select, _workload

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "name,amplitude", [("qaoa", False), ("qaoa", True), ("butterfly", False)]
)
@pytest.mark.parametrize("method", ["quality_greedy", "cotengra"])
def test_circuit_contraction(name: str, amplitude: bool, method: str) -> None:
    if method == "cotengra" and pytest.importorskip("cotengra").__version__ != "0.8.3":
        pytest.skip("requires pinned cotengra")
    plan, expected = _workload(name, amplitude, torch.device("cpu"))
    result = _select(plan, method)
    assert len(result.steps) == len(plan.nodes) - 1
    assert expected.numel() == (1 if amplitude else 65536)
    torch.testing.assert_close(_execute(plan, result), expected, atol=2e-6, rtol=2e-5)
