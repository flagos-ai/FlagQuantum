"""Twin projection, independent selection and circuit replay."""

import math
import sys
from pathlib import Path

import pytest
import torch

from examples.qec.twin_predecoder import main, synthetic_twin
from flagquantum.errors import ValidationError
from flagquantum.qec import (
    DetectorErrorModel,
    RepetitionCode,
    RotatedSurfaceCode,
    get_decoder,
)
from flagquantum.qec.decoders._ai.assessment import PairedCounts, baseline_decode
from flagquantum.qec.decoders._ai.predecoder import Predecoder
from flagquantum.qec.execution.twin_noise import memory_noise
from flagquantum.runtime.qec_workflow import (
    QECWorkflowResult,
    _select,
    train_twin_predecoder,
)

pytestmark = pytest.mark.integration


def test_surface_calibration_in_matrix_order() -> None:
    code = RotatedSurfaceCode(3)
    noise = memory_noise(synthetic_twin(17).noise_model, code, round_seconds=2e-6)
    assert noise.data_flip_per_qubit == pytest.approx(
        [-math.expm1(-2 / (32 + i)) / 2 for i in range(9)]
    )
    checks = sorted(code.checks, key=lambda c: bool(c.stabilizer.x_qubits))
    assert noise.measurement_flip_per_check == pytest.approx(
        [0.014 + c.ancilla_qubit * 0.001 for c in checks]
    )


def test_reject_inconsistent_calibration() -> None:
    twin = synthetic_twin(5)
    code = RepetitionCode(3)
    with pytest.raises(ValidationError, match="mapping"):
        train_twin_predecoder(twin, RotatedSurfaceCode(3), round_seconds=2e-6)
    twin.noise_model.readout_rules.clear()
    with pytest.raises(ValidationError, match="Missing readout"):
        memory_noise(twin.noise_model, code, round_seconds=2e-6)
    with pytest.raises(ValidationError, match="modified"):
        train_twin_predecoder(twin, code, round_seconds=2e-6)


def test_validation_requires_significant_improvement() -> None:
    assert _select(PairedCounts(20, 10, 0, 10, 0)) == "hybrid"
    assert _select(PairedCounts(20, 0, 10, 0, 10)) == "matching"
    assert _select(PairedCounts(20, 1, 0, 1, 0)) == "matching"
    assert _select(PairedCounts(20, 1, 1, 0, 0)) == "matching"


@pytest.mark.parametrize("family", ["repetition", "surface"])
def test_checkpoint_and_paired_replay(
    family: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("stim")
    path = tmp_path / "model.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "example",
            "--save",
            str(path),
            "--code",
            family,
            "--shots",
            "65",
            "--steps",
            "3",
            "--validation-shots",
            "4",
        ],
    )
    main()
    state = torch.load(path, weights_only=True)
    report = state["report"]
    assert report["shots"] == 65
    assert report["validation"]["shots"] == 4
    assert report["selected_decoder"] == "matching"
    assert report["selected_failures"] == report["baseline_failures"]
    assert (
        report["baseline_failures"] - report["hybrid_failures"]
        == report["wins"] - report["losses"]
    )
    assert (
        len(
            set(
                report["training_seeds"]
                + report["evaluation_seeds"]
                + [report["validation_seed"]]
            )
        )
        == 3
    )
    dem = DetectorErrorModel.from_stim_text(state["dem"])
    model = Predecoder(dem)
    model.load_state_dict(state["model"])
    result = QECWorkflowResult(model.eval(), dem, report)
    bits = model.sample(16, torch.Generator().manual_seed(7)).sample.detectors
    expected = baseline_decode(
        bits, get_decoder("minimum_weight_matching", dem), dem.num_observables
    )
    assert torch.equal(result.decode(bits), expected)
