"""A800 auto policy, explicit overrides and real training dispatch."""

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import run_mps, training_policy
from flagquantum.simulation.mps.svd_streams import _workers
from flagquantum.simulation.mps.training_rotations import _training_launcher

pytestmark = pytest.mark.unit
_FLAGS = (
    "FQ_MPS_SVD_DRIVER",
    "FQ_MPS_TRAINING_ROTATIONS",
    "FQ_MPS_TRAINING_Z_ZZ",
    "FQ_MPS_SVD_PROJECTION",
    "FQ_MPS_SVD_STREAMS",
)


def test_auto_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FQ_MPS_AUTO", raising=False)
    device = torch.device("cuda:0")
    assert not training_policy._auto_enabled(device)
    monkeypatch.setenv("FQ_MPS_AUTO", "1")
    assert not training_policy._auto_enabled(torch.device("cpu"))
    monkeypatch.setattr(
        training_policy, "cuda_stream_is_capturing", lambda device: False
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "NVIDIA H100")
    assert not training_policy._auto_enabled(device)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda device: "NVIDIA A800-SXM4-80GB"
    )
    assert training_policy._auto_enabled(device)
    with torch.inference_mode():
        assert not training_policy._auto_enabled(device)
    monkeypatch.setattr(
        training_policy, "cuda_stream_is_capturing", lambda device: True
    )
    assert not training_policy._auto_enabled(device)


def test_auto_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda:0")
    monkeypatch.setattr(training_policy, "_auto_enabled", lambda device: True)
    monkeypatch.setattr(training_policy, "find_spec", lambda name: object())
    for flag, default in (
        ("FQ_MPS_TRAINING_ROTATIONS", "triton"),
        ("FQ_MPS_SVD_STREAMS", "1"),
    ):
        monkeypatch.delenv(flag, raising=False)
        assert training_policy._training_mode(flag, device) == default
        monkeypatch.setenv(flag, "0")
        assert training_policy._training_mode(flag, device) == "0"
    monkeypatch.delenv("FQ_MPS_TRAINING_ROTATIONS")
    monkeypatch.setattr(training_policy, "find_spec", lambda name: None)
    assert (
        training_policy._training_mode("FQ_MPS_TRAINING_ROTATIONS", device) == "torch"
    )


def test_svd_driver_auto_policy_and_explicit_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda:0")
    monkeypatch.delenv("FQ_MPS_SVD_DRIVER", raising=False)
    monkeypatch.setattr(training_policy, "_auto_enabled", lambda _: False)
    assert training_policy.mps_svd_driver(device) == "gesvd"
    monkeypatch.setattr(training_policy, "_auto_enabled", lambda _: True)
    assert training_policy.mps_svd_driver(device) == "auto"
    monkeypatch.setenv("FQ_MPS_SVD_DRIVER", "gram_eigh_fp64")
    assert training_policy.mps_svd_driver(device) == "gram_eigh_fp64"
    monkeypatch.setattr(training_policy, "_auto_enabled", lambda _: False)
    assert training_policy.mps_svd_driver(device) == "gram_eigh_fp64"


def test_run_mps_propagates_resolved_svd_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.mps import entrypoints

    monkeypatch.setattr(entrypoints, "mps_svd_driver", lambda _: "auto")
    state = run_mps(fq.Circuit(1), device="cpu")
    assert state.config.svd_driver == "auto"


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_auto_training(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _FLAGS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("FQ_MPS_AUTO", "1")
    if not training_policy._auto_enabled(torch.device("cuda")):
        pytest.skip("Automatic selection is limited to A800")
    torch.manual_seed(23)
    p = (0.8 * torch.randn(7, 32, 2, device="cuda")).requires_grad_()
    c = fq.Circuit(32, device=p.device)
    for layer in range(7):
        for i in range(32):
            c.ry(i, theta=p[layer, i, 0]).rz(i, theta=p[layer, i, 1])
        for i in range(layer % 2, 31, 2):
            c.cx(i, i + 1)
    for active in (False, True):
        monkeypatch.setenv("FQ_MPS_AUTO", str(int(active)))
        before = _training_launcher.cache_info(), _workers.cache_info()
        state = run_mps(c, max_bond=32, truncated_gradient="projected_stop_subspace")
        loss = state.expectation_z_zz_chain(
            z_coefficients={0: 0.1}, zz_coefficients={7: -1.0}
        ).mean()
        grad = torch.autograd.grad(loss, p)[0]
        assert (_training_launcher.cache_info() != before[0]) == active
        assert (_workers.cache_info() != before[1]) == active
        if not active:
            reference = grad
        else:
            torch.testing.assert_close(grad, reference, atol=1e-5, rtol=1e-5)


def test_large_projection_preserves_per_bond_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(training_policy, "_auto_enabled", lambda device: True)
    monkeypatch.delenv("FQ_MPS_SVD_PROJECTION", raising=False)
    small = torch.empty(9, 1, 64, 64, dtype=torch.complex64)
    large = torch.empty(9, 1, 256, 256, dtype=torch.complex64)
    assert training_policy._projection_mode(small, 32) == "torch"
    assert training_policy._projection_mode(small, 33) is None
    assert training_policy._projection_mode(small.expand(9, 2, 64, 64), 32) is None
    assert training_policy._projection_mode(large, 128) is None
    monkeypatch.setenv("FQ_MPS_SVD_PROJECTION", "torch")
    assert training_policy._projection_mode(large, 128) == "torch"
    monkeypatch.setenv("FQ_MPS_SVD_PROJECTION", "0")
    assert training_policy._projection_mode(small, 32) == "0"
