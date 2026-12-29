import pytest
import torch

from flagquantum.simulation.mps import site_kernels
from flagquantum.simulation.mps.site_kernels import (
    apply_ry_bucket,
    apply_two_site_gate_contraction_bucket,
    environment_transfer,
    environment_transfer_channels,
    reset_site_kernel_stats,
    site_kernel_cache_events,
    site_kernel_stats,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_eager_two_site_contraction_keeps_complex_math_and_gradients(
    monkeypatch, dtype
):
    def reject_real_channel(*args, **kwargs):
        raise AssertionError(
            "eager complex contraction must not use real-channel GEMMs"
        )

    monkeypatch.setattr(site_kernels, "_run", reject_real_channel)
    generator = torch.Generator().manual_seed(37)
    left = torch.randn(
        2, 3, 2, 2, 3, dtype=dtype, generator=generator, requires_grad=True
    )
    right = torch.randn(
        2, 3, 3, 2, 4, dtype=dtype, generator=generator, requires_grad=True
    )
    matrix = torch.randn(2, 4, 4, dtype=dtype, generator=generator, requires_grad=True)
    actual = apply_two_site_gate_contraction_bucket(left, right, matrix, compiled=False)
    expected = torch.stack(
        [
            torch.einsum(
                "ij,bljr->blir",
                matrix[k],
                torch.einsum("blsm,bmtr->blstr", left[k], right[k]).reshape(3, 2, 4, 4),
            ).reshape(3, 4, 8)
            for k in range(2)
        ]
    )
    torch.testing.assert_close(actual, expected)
    inputs = (left, right, matrix)
    actual_grads = torch.autograd.grad(
        actual.abs().square().sum(), inputs, retain_graph=True
    )
    expected_grads = torch.autograd.grad(expected.abs().square().sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.gpu
def test_eager_two_site_contraction_preserves_precision_with_tf32_enabled():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA-compatible accelerator")
    generator = torch.Generator().manual_seed(39)
    left = torch.randn(2, 1, 3, 2, 4, dtype=torch.complex64, generator=generator)
    right = torch.randn(2, 1, 4, 2, 3, dtype=torch.complex64, generator=generator)
    matrix = torch.randn(2, 1, 4, 4, dtype=torch.complex64, generator=generator)
    expected = apply_two_site_gate_contraction_bucket(
        left, right, matrix, compiled=False
    )
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        actual = apply_two_site_gate_contraction_bucket(
            left.cuda(), right.cuda(), matrix.cuda(), compiled=False
        )
        assert torch.backends.cuda.matmul.allow_tf32 is True
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.mark.parametrize(
    ("route", "kind"),
    (
        ("identity", "transfer_i"),
        ("channels", "transfer_observable_channels"),
    ),
)
def test_catalog_routes_report_actual_triton_compiler(
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    kind: str,
) -> None:
    monkeypatch.setattr(
        site_kernels,
        "triton_compiler_provenance",
        lambda: ("flagtree", "0.7.0", "flagtree", "resolved"),
    )
    reset_site_kernel_stats(clear_cache=True)
    tensor = torch.ones(1, 1, 2, 1, dtype=torch.complex64)
    if route == "identity":
        environment = torch.ones(1, 1, 1, dtype=torch.complex64)
        monkeypatch.setattr(
            site_kernels,
            "_try_apply_cataloged_mps_environment",
            lambda *args, **kwargs: environment,
        )
        environment_transfer(environment, tensor, z=False, compiled=False)
    else:
        channels = torch.ones(2, 1, 1, 1, dtype=torch.complex64)
        monkeypatch.setattr(
            site_kernels,
            "_try_apply_cataloged_mps_environment_channels",
            lambda *args, **kwargs: channels,
        )
        environment_transfer_channels(channels, tensor, compiled=False)

    (record,) = site_kernel_cache_events()
    event = dict(record)
    assert isinstance(event.pop("time_ns"), int)
    assert event == {
        "event": "catalog_route",
        "kind": kind,
        "provider": "triton",
        "compiler_distribution": "flagtree",
        "compiler_version": "0.7.0",
        "compiler_identity_source": "python_package_metadata",
        "compiler_identity_status": "resolved",
        "integration_path": "flagtree",
    }


def test_wire_probability_route_keeps_counts_and_deduplicates_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        site_kernels,
        "triton_compiler_provenance",
        lambda: ("flagtree", "0.7.0", "flagtree", "resolved"),
    )
    reset_site_kernel_stats(clear_cache=True)

    site_kernels._record_mps_qubit_probability_route()
    site_kernels._record_mps_qubit_probability_route()

    assert site_kernel_stats()["triton_qubit_probability_calls"] == 2
    (event,) = site_kernel_cache_events()
    assert event["kind"] == "wire_probabilities"
    assert event["semantic_id"] == "mps.measurement.wire_probabilities.local"
    assert event["implementation_id"] == "FQKI-TRITON-MPS-007-A"


def test_rank_local_ry_bucket_matches_eager_values_and_gradients():
    torch.manual_seed(7)
    tensors = torch.randn(3, 2, 2, 2, 3, dtype=torch.complex64, requires_grad=True)
    angles = torch.randn(3, 2, requires_grad=True)
    matrices = torch.zeros(3, 2, 2, 2, dtype=torch.complex64)
    matrices[..., 0, 0] = torch.cos(angles / 2)
    matrices[..., 0, 1] = -torch.sin(angles / 2)
    matrices[..., 1, 0] = torch.sin(angles / 2)
    matrices[..., 1, 1] = torch.cos(angles / 2)
    actual = apply_ry_bucket(tensors, matrices, compiled=False)
    expected = torch.stack(
        [torch.einsum("bpq,blqr->blpr", matrices[i], tensors[i]) for i in range(3)]
    )
    torch.testing.assert_close(actual, expected)
    actual.abs().square().sum().backward()
    assert tensors.grad is not None and torch.isfinite(tensors.grad).all()
    assert angles.grad is not None and torch.isfinite(angles.grad).all()


@pytest.mark.parametrize("z", (False, True))
def test_real_channel_environment_transfer_matches_complex_einsum(z):
    torch.manual_seed(8)
    tensor = torch.randn(2, 3, 2, 4, dtype=torch.complex64)
    env = torch.randn(2, 3, 3, dtype=torch.complex64)
    signs = tensor.real.new_tensor((1.0, -1.0) if z else (1.0, 1.0))
    expected = torch.einsum(
        "bij,bipr,bjps->brs",
        env,
        tensor.conj(),
        tensor * signs.reshape(1, 1, 2, 1),
    )
    actual = environment_transfer(env, tensor, z=z, compiled=False)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_observable_channel_transfer_fuses_terms_and_preserves_gradients():
    torch.manual_seed(98)
    channels = torch.randn(5, 2, 3, 3, dtype=torch.complex64, requires_grad=True)
    tensor = torch.randn(2, 3, 2, 4, dtype=torch.complex64, requires_grad=True)
    actual = environment_transfer_channels(channels, tensor, compiled=False)
    expected = torch.stack(
        [
            torch.einsum("bij,bipr,bjps->brs", channel, tensor.conj(), tensor)
            for channel in channels
        ]
    )
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    actual.abs().square().sum().backward()
    assert channels.grad is not None and torch.isfinite(channels.grad).all()
    assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


def test_rank_local_rxx_bucket_matches_individual_contractions():
    torch.manual_seed(9)
    left = torch.randn(3, 2, 2, 2, 3, dtype=torch.complex64)
    right = torch.randn(3, 2, 3, 2, 2, dtype=torch.complex64)
    matrix = torch.randn(3, 2, 4, 4, dtype=torch.complex64)
    actual = apply_two_site_gate_contraction_bucket(left, right, matrix, compiled=False)
    expected = []
    for bond in range(3):
        theta = torch.einsum("blsm,bmtr->blstr", left[bond], right[bond])
        theta = theta.reshape(2, 2, 4, 2)
        theta = torch.einsum("bij,bljr->blir", matrix[bond], theta)
        expected.append(theta.reshape(2, 4, 4))
    torch.testing.assert_close(actual, torch.stack(expected), atol=2e-5, rtol=2e-5)


def test_compiled_rxx_nonfinite_output_recovers_with_eager_kernel(monkeypatch):
    left = torch.ones(1, 1, 1, 2, 1, dtype=torch.complex64)
    right = torch.ones(1, 1, 1, 2, 1, dtype=torch.complex64)
    matrix = torch.eye(4, dtype=torch.complex64).reshape(1, 1, 4, 4)

    def nonfinite_compiled(*args, **kwargs):
        eager = site_kernels._two_site_gate_contraction_real(*args[1])
        return torch.full_like(eager, float("nan"))

    monkeypatch.setattr(site_kernels, "_run", nonfinite_compiled)
    reset_site_kernel_stats()
    actual = apply_two_site_gate_contraction_bucket(left, right, matrix, compiled=True)
    assert torch.isfinite(actual).all()
    stats = site_kernel_stats()
    assert stats["nonfinite_compiled_outputs"] == 1
    assert stats["nonfinite_eager_recoveries"] == 1


def test_compiled_rxx_norm_bound_violation_recovers_with_eager_kernel(monkeypatch):
    left = torch.ones(1, 1, 1, 2, 1, dtype=torch.complex64)
    right = torch.ones(1, 1, 1, 2, 1, dtype=torch.complex64)
    matrix = torch.eye(4, dtype=torch.complex64).reshape(1, 1, 4, 4)

    def corrupted_compiled(*args, **kwargs):
        return 1.0e10 * site_kernels._two_site_gate_contraction_real(*args[1])

    monkeypatch.setattr(site_kernels, "_run", corrupted_compiled)
    reset_site_kernel_stats()
    actual = apply_two_site_gate_contraction_bucket(left, right, matrix, compiled=True)
    assert torch.isfinite(actual).all()
    assert site_kernel_stats()["nonfinite_eager_recoveries"] == 1


def test_compiled_ry_norm_violation_recovers_with_eager_kernel(monkeypatch):
    tensor = torch.ones(1, 1, 1, 2, 1, dtype=torch.complex64)
    matrix = torch.eye(2, dtype=torch.complex64).reshape(1, 1, 2, 2)

    def corrupted_compiled(*args, **kwargs):
        return 1.0e10 * site_kernels._ry_bucket_real(*args[1])

    monkeypatch.setattr(site_kernels, "_run", corrupted_compiled)
    reset_site_kernel_stats()
    actual = apply_ry_bucket(tensor, matrix, compiled=True)
    torch.testing.assert_close(actual, tensor)
    stats = site_kernel_stats()
    assert stats["nonfinite_compiled_outputs"] == 1
    assert stats["nonfinite_eager_recoveries"] == 1


def test_kernel_stats_distinguish_eager_from_compiled_claims():
    reset_site_kernel_stats()
    tensor = torch.ones(1, 1, 1, 2, 1, dtype=torch.complex64)
    matrix = torch.eye(2, dtype=torch.complex64).reshape(1, 1, 2, 2)
    apply_ry_bucket(tensor, matrix, compiled=False)
    stats = site_kernel_stats()
    assert stats["ry_bucket_calls"] == 1
    assert stats["compiled_calls"] == 0
    assert stats["dynamo_graphs"] == 0


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("shared", [True, False])
def test_eager_ry_bucket_matches_split_channel_pullback(dtype, shared):
    rng = torch.Generator().manual_seed(947)
    sites = (
        torch.randn(3, 2, 5, 2, 4, generator=rng, dtype=dtype)
        .transpose(2, 4)
        .requires_grad_()
    )
    shape = (3, 2, 2) if shared else (3, 2, 2, 2)
    gates = torch.randn(*shape, generator=rng, dtype=dtype, requires_grad=True)
    expanded = gates.unsqueeze(1).expand(-1, 2, -1, -1) if shared else gates
    expected = torch.view_as_complex(
        site_kernels._ry_bucket_real(
            torch.view_as_real(sites), torch.view_as_real(expanded)
        ).contiguous()
    )
    actual = apply_ry_bucket(sites, gates, compiled=False)
    incoming = torch.randn(*actual.shape, 2, generator=rng, dtype=dtype)[..., 0]
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (sites, gates), incoming),
        torch.autograd.grad(expected, (sites, gates), incoming),
    )
