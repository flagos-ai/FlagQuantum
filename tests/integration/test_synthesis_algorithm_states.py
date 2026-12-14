"""Public-readout comparisons with independent analytic states."""

import pytest

from benchmarks.synthesis.algorithm_states import WIDTHS, check

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("name", tuple(WIDTHS))
def test_transform_amplitudes_and_marginals(name: str) -> None:
    result = check(name, "cpu", False)
    assert result["auto_path"] == (
        "sparse" if name in ("bv", "deutsch_jozsa") else "statevector"
    )
