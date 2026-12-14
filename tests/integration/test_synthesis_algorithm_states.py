"""Public-readout comparisons with independent analytic states."""

import pytest

from benchmarks.synthesis.algorithm_states import check

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("name", ["qft", "qpe", "grover"])
def test_transform_amplitudes_and_marginals(name: str) -> None:
    result = check(name, "cpu", False)
    assert result["auto_path"] == "statevector"
