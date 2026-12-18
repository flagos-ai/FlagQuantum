"""Parity message semantics, logical optimization and paired experiments."""

import pytest
import torch

from examples.qec.twin_predecoder import synthetic_twin
from flagquantum.errors import ValidationError
from flagquantum.qec import DetectorErrorModel, RepetitionCode, RotatedSurfaceCode
from flagquantum.qec.decoders._ai.logical_graph import LogicalGraph, fit_logical
from flagquantum.qec.decoders._ai.predecoder import Predecoder
from flagquantum.runtime.logical_benchmark import _choose, compare_logical_decoders

pytestmark = pytest.mark.integration


def source_for(text: str) -> Predecoder:
    return Predecoder(
        DetectorErrorModel.from_stim_text(
            text + "\ndetector D0\ndetector D1\nlogical_observable L0\n"
        )
    )


def test_logical_parity_on_two_observed_errors() -> None:
    source = source_for("error(0.1) D0 L0\nerror(0.12) D1 L0")
    graph = LogicalGraph(source)
    bits = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    assert graph.decode(bits).flatten().tolist() == [0, 1, 1, 0]
    with pytest.raises(ValueError, match="binary"):
        graph(bits + 1)
    with pytest.raises(ValueError, match="binary"):
        graph(bits[:, :1])


def test_temporal_message_reaches_logical_boundary() -> None:
    # D1 alone identifies a readout error whose other endpoint is D0.
    source = source_for("error(0.2) D0 L0\nerror(0.1) D0 D1")
    bits = torch.tensor([[1, 0], [1, 1]])
    assert LogicalGraph(source, depth=1).decode(bits).flatten().tolist() == [1, 1]
    assert LogicalGraph(source).decode(bits).flatten().tolist() == [1, 0]


def test_fit_updates_message_parameters_reproducibly() -> None:
    source = source_for("error(0.2) D0 L0\nerror(0.1) D0 D1\nerror(0.15) D1")
    a, b = LogicalGraph(source), LogicalGraph(source)
    losses = fit_logical(a, source, steps=5, batch_size=64, seed=10)
    assert losses == fit_logical(b, source, steps=5, batch_size=64, seed=10)
    assert a.log_gain.abs().sum() > 0
    for x, y in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(x, y)
        assert x.grad is not None and torch.isfinite(x.grad).all()


def test_gate_requires_correct_direction_and_corrected_threshold() -> None:
    rows = {
        "graph": {
            "wins": 12,
            "losses": 1,
            "paired_p_value": 0.004,
            "hybrid_failures": 2,
        },
        "local": {
            "wins": 0,
            "losses": 15,
            "paired_p_value": 0.0001,
            "hybrid_failures": 28,
        },
    }
    assert _choose(rows, 0.025) == "graph"
    assert _choose(rows, 0.05 / 32) == "matching"


@pytest.mark.parametrize(
    "code,width", [(RepetitionCode(3), 5), (RotatedSurfaceCode(3), 17)]
)
def test_paired_experiment(
    code: RepetitionCode | RotatedSurfaceCode, width: int
) -> None:
    pytest.importorskip("stim")
    twin = synthetic_twin(width)
    results = [
        compare_logical_decoders(
            twin,
            code,
            round_seconds=2e-6,
            steps=steps,
            shots=64,
            validation_shots=4,
            cells=2,
        )
        for steps in (1, 3)
    ]
    a, b = [result.report for result in results]
    assert a["baseline_ler"] == b["baseline_ler"]
    assert a["logical_loss_first_last"][0] == b["logical_loss_first_last"][0]
    for result in results:
        report = result.report
        assert result.selected == "matching"
        assert report["selected_ler"] == report["baseline_ler"]
        assert report["cutoff"] == 0.05 / 4
        assert (
            len(
                {
                    report[key]
                    for key in ("seed", "training_seed", "validation_seed", "test_seed")
                }
            )
            == 4
        )
        for row in report["test"].values():
            assert row["baseline_failures"] == 64 * report["baseline_ler"]
            assert (
                row["wins"] - row["losses"]
                == row["baseline_failures"] - row["hybrid_failures"]
            )
    with pytest.raises(ValidationError, match="positive"):
        compare_logical_decoders(twin, code, round_seconds=2e-6, steps=0)
