"""Differential tests for the private CPU sum-product batch reference."""

from itertools import product

import pytest
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders._batch_bp import decode, prepare_bp
from flagquantum.qec.decoders.belief_propagation import BeliefPropagationDecoder
from flagquantum.qec.dem import DemError, DetectorErrorModel

pytestmark = pytest.mark.unit

PAIR = DetectorErrorModel(
    2,
    1,
    (
        DemError(0.1, (0,), (0,)),
        DemError(0.2, (1,)),
        DemError(0.1, (0, 1)),
    ),
)
DUPLICATE = DetectorErrorModel(
    1,
    1,
    (
        DemError(0.1, (0,)),
        DemError(0.1, (0,), (0,)),
    ),
)
HYPER = DetectorErrorModel(
    3,
    2,
    (
        DemError(0.12, (0, 1, 2), (0, 1)),
        DemError(0.5, (0, 1), (1,)),
        DemError(0.07, (1, 2), (0,)),
        DemError(0.02, (0, 2), (0,)),
    ),
)
STAR = DetectorErrorModel(
    2,
    2,
    tuple(
        DemError(0.01 + k / 100, (0, k % 2) if k % 2 else (0,), (k % 2,))
        for k in range(24)
    ),
)
PRIOR = DetectorErrorModel(
    2,
    2,
    (
        DemError(0.75, (0,), (0,)),
        DemError(1e-25, (1,), (0, 1)),
        DemError(0.9, (), (0,)),
    ),
)


@pytest.mark.parametrize("model", [PAIR, DUPLICATE, HYPER, STAR, PRIOR])
@pytest.mark.parametrize("limit", [1, 8])
def test_every_syndrome(model: DetectorErrorModel, limit: int) -> None:
    oracle = BeliefPropagationDecoder(model, max_iterations=limit)
    rows = list(product((False, True), repeat=model.num_detectors))
    bits = torch.tensor(rows[::-1] + rows[:2])
    before = bits.clone()
    expected = [oracle.decode(row.nonzero().flatten().tolist()) for row in bits]
    plan = prepare_bp(model, max_iterations=limit)
    small = prepare_bp(
        model, max_iterations=limit, budget_bytes=2 * plan.workspace_per_row
    )
    assert small.chunk_rows == 2
    for current in (plan, small, plan):
        result = decode(current, bits, fallback="cpu_retry")
        assert result.predictions.dtype == torch.bool
        assert result.predictions.shape == (len(bits), model.num_observables)
        assert result.iterations.dtype == torch.int32
        assert result.valid.all()
        assert result.retry_count == sum(not a.converged for a in expected)
        assert result.model_digest == plan.model_digest
        assert result.requested_device == result.actual_device == "cpu"
        assert result.transfer_bytes == 0
        for i, answer in enumerate(expected):
            assert result.retried[i].item() == (not answer.converged)
            assert result.converged[i].item() == answer.converged
            assert result.iterations[i].item() == answer.iterations
            assert result.predictions[i].nonzero().flatten().tolist() == list(
                answer.observables
            )
    assert torch.equal(bits, before)


def test_tensor_path_freezes_rows_without_scalar_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object) -> None:
        pytest.fail("unexpected scalar retry")

    monkeypatch.setattr(BeliefPropagationDecoder, "decode", forbidden)
    bits = torch.tensor([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=torch.bool)
    result = decode(prepare_bp(PAIR), bits)
    assert result.iterations.tolist() == [0, 2, 3, 3]
    assert result.predictions[:, 0].tolist() == [False, False, False, True]
    assert result.converged.all() and not result.retried.any()


def test_retry_is_explicit_and_keeps_original_row_number() -> None:
    plan = prepare_bp(DUPLICATE, max_iterations=1)
    bits = torch.tensor([[False], [False], [True], [False]])
    chunked = prepare_bp(
        DUPLICATE, max_iterations=1, budget_bytes=plan.workspace_per_row
    )
    with pytest.raises(CapabilityError, match="row 2"):
        decode(chunked, bits)
    result = decode(chunked, bits, fallback="cpu_retry")
    assert result.retried.tolist() == [False, False, True, False]
    assert result.valid.all() and not result.converged[2]
    with pytest.raises(CapabilityError, match="row 2.*off"):
        decode(
            prepare_bp(DUPLICATE, max_iterations=1, osd=False),
            bits,
            fallback="cpu_retry",
        )


def test_empty_and_unreachable() -> None:
    plan = prepare_bp(DetectorErrorModel(2, 0), max_iterations=2)
    for n in (0, 3):
        result = decode(plan, torch.zeros(n, 2, dtype=torch.bool))
        assert result.predictions.shape == (n, 0)
        assert result.iterations.tolist() == [0] * n
    with pytest.raises(CapabilityError, match="row 1"):
        decode(
            plan, torch.tensor([[False, False], [True, False]]), fallback="cpu_retry"
        )


def test_reject_invalid_requests() -> None:
    plan = prepare_bp(PAIR)
    bits = torch.zeros(3, 2, dtype=torch.bool)
    with pytest.raises(TypeError):
        decode(plan, bits.byte())
    for bad in (
        bits.flatten(),
        bits[:, :1].contiguous(),
        bits.unsqueeze(0),
        bits.repeat(1, 2)[:, ::2],
    ):
        with pytest.raises(ValueError):
            decode(plan, bad)
    with pytest.raises(CapabilityError):
        decode(plan, bits.to("meta"))
    with pytest.raises(CapabilityError):
        decode(plan, bits, output_device="cuda")
    with pytest.raises(CapabilityError):
        prepare_bp(PAIR, device="cuda")
    with pytest.raises(CapabilityError):
        prepare_bp(PAIR, precision=torch.float32)
    with pytest.raises(CapabilityError):
        prepare_bp(PAIR, budget_bytes=plan.workspace_per_row - 1)
    with pytest.raises(ValueError):
        prepare_bp(PAIR, max_iterations=0)
    for error in (DemError(0.0, (0,)), DemError(0.1, (0,), error_id=0)):
        with pytest.raises(CapabilityError):
            prepare_bp(DetectorErrorModel(1, 0, (error,)))


def test_ordered_exclusion_at_zero_and_saturation() -> None:
    """Pin edge messages even when an OSD retry would hide numerical drift."""
    from flagquantum.qec.decoders._batch_bp import _exchange
    from flagquantum.qec.decoders.belief_propagation import (
        _check_messages,
        _factor_graph,
    )

    plan = prepare_bp(STAR)
    graph = _factor_graph(STAR)
    edges = [
        (m, slot)
        for check, slots in zip(graph.checks, graph.check_slots, strict=True)
        for m, slot in zip(check, slots, strict=True)
    ]
    assert plan._variables.numel() == len(edges)
    signs = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float64)[
        :, plan._checks
    ]
    messages = [
        [(0.0 if m == 0 else (-1) ** m * (100 if m % 3 else 1.2)) for _ in col]
        for m, col in enumerate(graph.columns)
    ]
    outgoing = torch.tensor(
        [[messages[m][s] for m, s in edges]] * 2, dtype=torch.float64
    )
    expected = [
        [v for check in _check_messages(graph, mask, messages) for v in check]
        for mask in (2, 1)
    ]
    assert _exchange(plan, outgoing, signs).tolist() == expected
