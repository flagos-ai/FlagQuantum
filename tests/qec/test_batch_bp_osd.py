"""Posterior handoff must never call scalar BP, even on an OSD tie."""

import pytest
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.dem import DemError, DetectorErrorModel

pytestmark = pytest.mark.unit
DEVICES = [
    ("cpu", torch.float64),
    *[
        pytest.param(
            "cuda:0",
            dtype,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        )
        for dtype in (torch.float32, torch.float64)
    ],
]


def _model(rate: float) -> DetectorErrorModel:
    return DetectorErrorModel(1, 2, (DemError(rate, (0,)), DemError(0.1, (0,), (0, 1))))


@pytest.mark.parametrize("device,dtype", DEVICES)
@pytest.mark.parametrize("rate", [0.2, 0.1, 0.1000000001])
def test_osd_reuses_posteriors(
    device: str, dtype: torch.dtype, rate: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model(rate)
    kernel = "reference" if device == "cpu" else "native"
    plan = bp.prepare_bp(
        model,
        device=device,
        kernel=kernel,
        precision=dtype,
        max_iterations=1,
        budget_bytes=1024,
    )
    bits = torch.tensor(
        [[0], [1], [1], [0], [1], [0], [1], [1]], dtype=torch.bool, device=device
    )
    assert plan.chunk_rows < len(bits)
    old = bp.decode(plan, bits, fallback="cpu_retry")

    def forbidden(*args: object) -> None:
        pytest.fail("posteriors were discarded and CPU BP restarted")

    monkeypatch.setattr(bp.BeliefPropagationDecoder, "decode", forbidden)
    result = bp.decode(plan, bits, fallback="cpu_osd")
    assert result.fallback == "cpu_osd" and result.valid.all()
    assert torch.equal(result.predictions, old.predictions)
    assert torch.equal(result.iterations, old.iterations)
    assert torch.equal(result.converged, old.converged)
    assert torch.equal(result.retried, bits.flatten())
    assert result.refined_count == (5 if dtype == torch.float32 and rate != 0.2 else 0)
    if device == "cpu":
        assert result.transfer_bytes == result.posterior_bytes == 0
    else:
        assert (
            result.posterior_bytes
            == 5 * 2 * plan._priors.element_size() + result.refined_count * 2 * 8
        )
        if not result.refined_count:
            assert (
                result.transfer_bytes
                == len(bits) + 5 * (8 + 1 + 2) + result.posterior_bytes
            )
    assert bp.decode(plan, bits[:0], fallback="cpu_osd").retry_count == 0


@pytest.mark.parametrize("device,dtype", DEVICES)
def test_inconsistent_row_keeps_global_index(device: str, dtype: torch.dtype) -> None:
    plan = bp.prepare_bp(
        DetectorErrorModel(2, 0),
        device=device,
        precision=dtype,
        kernel="reference" if device == "cpu" else "native",
        max_iterations=2,
        budget_bytes=256,
    )
    bits = torch.zeros((4, 2), device=device, dtype=torch.bool)
    result = bp.decode(plan, bits, fallback="cpu_osd")
    assert result.retry_count == 0 and result.posterior_bytes == 0
    bits[3, 0] = True
    with pytest.raises(CapabilityError, match="row 3.*no set"):
        bp.decode(plan, bits, fallback="cpu_osd")


def test_invalid_osd_policy_and_nonfinite(monkeypatch: pytest.MonkeyPatch) -> None:
    bits = torch.tensor([[True]])
    model = _model(0.2)
    with pytest.raises(CapabilityError, match="enabled"):
        bp.decode(bp.prepare_bp(model, osd=False), bits, fallback="cpu_osd")
    with pytest.raises(CapabilityError, match="reference"):
        bp.decode(bp.prepare_bp(model, kernel="native"), bits, fallback="cpu_osd")
    plan = bp.prepare_bp(model, max_iterations=1)
    original = bp._run_chunk

    def damaged(
        plan: bp.BPPlan, bits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pred, ok, it, beliefs = original(plan, bits)
        return pred, ok, it, torch.full_like(beliefs, float("nan"))

    monkeypatch.setattr(bp, "_run_chunk", damaged)
    with pytest.raises(CapabilityError, match="row 0.*non-finite"):
        bp.decode(plan, bits, fallback="cpu_osd")
