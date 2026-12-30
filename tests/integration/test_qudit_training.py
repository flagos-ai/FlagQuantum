"""Exercise the public CPU workflow from circuit creation to SGD."""

import pytest

from examples.simulation.qudit_training import main


@pytest.mark.integration
def test_qudit_training(capsys: pytest.CaptureFixture[str]) -> None:
    main()
    before, after = capsys.readouterr().out.splitlines()
    assert float(before.split()[-1]) == pytest.approx(0.117579, abs=1e-6)
    assert 0.94 < float(after.split()[-1]) <= 1.0
