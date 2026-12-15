"""Public-readout comparisons with independent analytic states."""

import pytest

from benchmarks.synthesis.algorithm_states import WIDTHS, check
from benchmarks.synthesis.dense_algorithms import check_dense

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("name", tuple(WIDTHS))
def test_transform_amplitudes_and_marginals(name: str) -> None:
    result = check(name, "cpu", False)
    assert result["auto_path"] == (
        "sparse" if name in ("bv", "deutsch_jozsa") else "statevector"
    )


@pytest.mark.parametrize("name", tuple(WIDTHS))
def test_single_precision_named_readout(name: str) -> None:
    row = check_dense(name, "cpu", "complex64")
    assert row["named_readout"] == "passed"
    assert isinstance(row["mass_error"], float)
    assert abs(row["mass_error"]) <= 1e-6
