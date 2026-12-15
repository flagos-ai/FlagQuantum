"""Confidence blending, component equivalence, and held-out policy replay."""

import itertools
import sys
from pathlib import Path

import pytest
import torch

from examples.qec.hybrid_sweep import main
from flagquantum.errors import CapabilityError
from flagquantum.qec import DetectorErrorModel, MatchingDecodeResult
from flagquantum.qec.decoders._ai.hybrid_matching import HybridMatching, _verify
from flagquantum.qec.decoders._ai.logical_graph import LogicalGraph
from flagquantum.qec.decoders._ai.predecoder import Predecoder
from flagquantum.runtime.hybrid_benchmark import HybridExperiment

pytestmark = pytest.mark.integration


def _matcher(errors: list[str], width: int) -> HybridMatching:
    text = "\n".join(
        [*errors, *(f"detector D{i}" for i in range(width)), "logical_observable L0"]
    )
    return HybridMatching(
        LogicalGraph(Predecoder(DetectorErrorModel.from_stim_text(text)))
    )


def test_cost_mapping_confidence_and_parallel_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matcher = _matcher(
        [
            "error(0.1) D1 L0",
            "error(0.12) D0 L0",
            "error(0.13) D0",
            "error(0.01) D0 D1",
        ],
        2,
    )
    bits = torch.tensor([[1, 0], [0, 1]])
    assert matcher.order == [2, 0, 1, 3]
    prior = matcher.model.prior_llr[matcher.order]
    monkeypatch.setattr(
        matcher.model,
        "edge_llr",
        lambda _: torch.tensor([[0.0] * 4, [100.0, -100.0, 100.0, 100.0]]),
    )
    costs = matcher.costs(bits)
    torch.testing.assert_close(costs[0], prior)
    torch.testing.assert_close(costs[1], prior * torch.tensor([1.5, 1.5, 0.5, 1.5]))
    assert matcher._match([0], costs[1].tolist()).observables == (0,)
    assert matcher._match([0], None).observables == ()


def test_components_preserve_global_cost_parity_and_logical_labels() -> None:
    matcher = _matcher(
        [
            "error(0.15) D0 D2",
            "error(0.1) D0 L0",
            "error(0.2) D2",
            "error(0.1) D1 D3",
            "error(0.15) D3 L0",
        ],
        4,
    )
    for bits in itertools.product((0, 1), repeat=4):
        defects = [i for i, x in enumerate(bits) if x]
        expected = matcher.base.decode(defects)
        result = matcher._match(defects, None)
        assert result.weight == pytest.approx(expected.weight)
        assert result.observables == expected.observables
        assert set(result.error_edges) == set(expected.error_edges)
    with pytest.raises(RuntimeError, match="parity"):
        _verify(MatchingDecodeResult((), (), 0.0), [0], 4)


def test_many_independent_defects_preserve_all_shots() -> None:
    matcher = _matcher([f"error(0.1) D{i} L0" for i in range(23)], 23)
    with pytest.raises(CapabilityError):
        matcher.base.decode(range(23))
    bits = torch.ones((3, 23), dtype=torch.int8)
    bits[1, 0] = 0
    for enabled in (True, False):
        assert matcher.decode(bits, enabled=enabled).flatten().tolist() == [1, 0, 1]


def test_disabled_policy_bypasses_neural_path() -> None:
    matcher = _matcher(["error(0.1) D0 L0"], 1)
    with torch.no_grad():
        matcher.model.log_gain.fill_(float("nan"))
    bits = torch.tensor([[1], [0], [1]])
    assert torch.equal(matcher.decode(bits, enabled=False), bits)
    with pytest.raises(ValueError, match="nonfinite"):
        matcher.decode(bits, enabled=True)
    with pytest.raises(ValueError, match="binary"):
        matcher.decode(bits + 1, enabled=False)


def test_cli_validation_and_restore(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("stim")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "example",
            "--index",
            "6",
            "--steps",
            "2",
            "--shots",
            "67",
            "--validation-shots",
            "4",
            "--save",
            str(tmp_path),
        ],
    )
    main()
    saved = torch.load(tmp_path / "cell-06.pt", weights_only=True)
    report = saved["report"]
    assert report["cutoff"] == 0.05 / 12
    assert report["training_seed"] == 410
    assert report["validation_seed"] == 411 and report["test_seed"] == 412
    assert report["validation"]["shots"] == 4
    assert report["test"]["shots"] == 67
    assert not report["enabled"]
    assert report["selected_failures"] == report["test"]["baseline_failures"]
    source = Predecoder(DetectorErrorModel.from_stim_text(saved["dem"]))
    graph = LogicalGraph(source)
    graph.load_state_dict(saved["graph"])
    experiment = HybridExperiment(
        HybridMatching(graph.eval()), report["enabled"], report
    )
    bits = source.sample(10, torch.Generator().manual_seed(8)).sample.detectors
    expected = [
        int(
            0
            in experiment.matcher.base.decode(
                row.nonzero().flatten().tolist()
            ).observables
        )
        for row in bits
    ]
    assert experiment.decode(bits).flatten().tolist() == expected
