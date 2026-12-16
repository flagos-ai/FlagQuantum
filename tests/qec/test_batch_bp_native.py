"""Device-native BP, including message precision and retry boundaries."""

import pytest
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders._batch_bp import _exchange, decode, prepare_bp
from flagquantum.qec.dem import DemError, DetectorErrorModel

pytestmark = pytest.mark.unit

BACKENDS = [
    ("cpu", torch.float64),
    ("cpu", torch.float32),
    *[
        pytest.param(
            "cuda:0",
            dtype,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires a CUDA GPU"
            ),
        )
        for dtype in (torch.float32, torch.float64)
    ],
    pytest.param(
        "mps",
        torch.float32,
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="requires an Apple GPU"
        ),
    ),
]
PAIR = DetectorErrorModel(
    2,
    1,
    (
        DemError(0.1, (0,), (0,)),
        DemError(0.2, (1,)),
        DemError(0.1, (0, 1)),
    ),
)


@pytest.mark.parametrize("device,dtype", BACKENDS)
def test_native_rounds_and_no_python_math(
    device: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = prepare_bp(
        PAIR, device=device, precision=dtype, kernel="native", max_iterations=5
    )
    bits = torch.tensor(
        [[0, 0], [0, 1], [1, 1], [1, 0]], dtype=torch.bool, device=device
    )

    def forbidden(*args: object) -> None:
        pytest.fail("scalar callback or host convergence poll")

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "apply_", forbidden)
        guard.setattr(torch.Tensor, "__bool__", forbidden)
        got = decode(plan, bits)
    assert got.kernel == "native" and got.precision == dtype
    assert got.actual_device == str(bits.device)
    assert got.transfer_bytes == (4 if device != "cpu" else 0)
    assert got.predictions.device == bits.device
    assert got.predictions.cpu().flatten().tolist() == [False, False, False, True]
    assert got.iterations.cpu().tolist() == [0, 2, 3, 3]
    assert got.retry_count == 0
    assert decode(plan, bits[:0]).predictions.shape == (0, 1)


@pytest.mark.parametrize("device,dtype", BACKENDS)
def test_native_edges_are_finite(device: str, dtype: torch.dtype) -> None:
    model = DetectorErrorModel(
        4,
        0,
        tuple(
            DemError(0.1, (i,)) for i, d in enumerate((1, 2, 3, 8)) for _ in range(d)
        ),
    )
    plan = prepare_bp(model, device=device, kernel="native", precision=dtype)
    messages = torch.tensor(
        [
            [100.0] * 14,
            [-100.0] * 14,
            [20.0] * 14,
            [0.0, 0.1, -0.2, 0.0, 20.0, -20.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        ],
        dtype=torch.float64,
    )
    signs = torch.ones_like(messages)
    signs[:, 3:6] = -1
    expected = _exchange(prepare_bp(model), messages.clone(), signs)
    got = _exchange(
        plan,
        messages.to(device=device, dtype=dtype),
        signs.to(device=device, dtype=dtype),
    )
    assert got.device == plan._priors.device
    assert torch.isfinite(got).all()
    torch.testing.assert_close(
        got.cpu().double(),
        expected,
        rtol=0,
        atol=2e-5 if dtype == torch.float32 else 1e-10,
    )


@pytest.mark.parametrize("device,dtype", BACKENDS)
def test_strong_prior_and_singleton(device: str, dtype: torch.dtype) -> None:
    model = DetectorErrorModel(1, 1, (DemError(1e-9, (0,), (0,)),))
    plan = prepare_bp(
        model, kernel="native", device=device, precision=dtype, max_iterations=1
    )
    got = decode(plan, torch.ones(2, 1, dtype=torch.bool, device=device))
    assert got.predictions.all() and got.converged.all()
    assert got.iterations.cpu().tolist() == [1, 1]


@pytest.mark.parametrize("device,dtype", BACKENDS)
def test_chunked_retry_mask_and_accounting(device: str, dtype: torch.dtype) -> None:
    model = DetectorErrorModel(1, 1, (DemError(0.1, (0,)), DemError(0.1, (0,), (0,))))
    budget = prepare_bp(model, kernel="native", precision=dtype).workspace_per_row * 2
    plan = prepare_bp(
        model,
        kernel="native",
        device=device,
        precision=dtype,
        max_iterations=2,
        budget_bytes=budget,
    )
    bits = torch.tensor([[0], [0], [1], [0], [1]], device=device, dtype=torch.bool)
    with pytest.raises(CapabilityError, match="row 2"):
        decode(plan, bits)
    got = decode(plan, bits, fallback="cpu_retry")
    expected = decode(
        prepare_bp(model, max_iterations=2), bits.cpu(), fallback="cpu_retry"
    )
    assert torch.equal(got.predictions.cpu(), expected.predictions)
    assert torch.equal(got.iterations.cpu(), expected.iterations)
    assert got.retried.cpu().tolist() == [False, False, True, False, True]
    assert got.transfer_bytes == (5 + 2 * (8 + 1 + 1 + 1 + 4) if device != "cpu" else 0)


@pytest.mark.parametrize("device,dtype", BACKENDS)
def test_empty_graph_and_unreachable_row(device: str, dtype: torch.dtype) -> None:
    plan = prepare_bp(
        DetectorErrorModel(1, 0),
        kernel="native",
        device=device,
        precision=dtype,
        max_iterations=2,
    )
    bits = torch.zeros(2, 1, dtype=torch.bool, device=device)
    assert decode(plan, bits).predictions.shape == (2, 0)
    bits[1, 0] = True
    with pytest.raises(CapabilityError, match="row 1"):
        decode(plan, bits, fallback="cpu_retry")


def test_native_rejects_incompatible_devices() -> None:
    with pytest.raises(CapabilityError):
        prepare_bp(PAIR, kernel="native", device="mps", precision=torch.float64)
    with pytest.raises(CapabilityError):
        prepare_bp(PAIR, kernel="native", device="cpu", precision=torch.float16)
    with pytest.raises(CapabilityError):
        decode(
            prepare_bp(PAIR, kernel="native"),
            torch.ones(2, 2, dtype=torch.bool),
            output_device="mps",
        )


def test_cuda_device_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(CapabilityError, match="native"):
        prepare_bp(PAIR, device="cuda")
    with pytest.raises(CapabilityError, match="FP32"):
        prepare_bp(PAIR, kernel="native", device="cuda", precision=torch.float16)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(CapabilityError, match="unavailable"):
        prepare_bp(PAIR, kernel="native", device="cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(CapabilityError, match="cuda:1"):
        prepare_bp(PAIR, kernel="native", device="cuda:1")
