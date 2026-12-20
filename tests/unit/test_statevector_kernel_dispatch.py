"""Statevector accelerated-kernel dispatch policy contracts."""

import importlib.util

import pytest
import torch

import flagquantum.runtime.executors.statevector.kernel_dispatch as kernel_dispatch
import flagquantum.simulation.kernels.provenance as kernel_provenance
from flagquantum.runtime.executors.statevector.kernel_dispatch import (
    KernelDispatchEvidence,
    select_cataloged_triton_kernel,
    select_triton_kernel,
    triton_available,
    triton_compiler_provenance,
)
from flagquantum.runtime.executors.statevector.local_gate_dispatch import (
    _flat_local_address_supported,
    _prefer_separate_local_gates,
    _shard_fusion_shard,
    _streaming_shard,
    _triton_local_1q_decision,
    _triton_local_1q_requested,
    _triton_local_cx_decision,
    _triton_local_cx_requested,
)
from flagquantum.simulation.kernels.catalog import KernelRequest

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def clear_triton_compiler_provenance_cache():
    triton_compiler_provenance.cache_clear()
    yield
    triton_compiler_provenance.cache_clear()


def _local_1q_request(**overrides):
    values = {
        "semantic_id": "statevector.apply.matrix_1q.local",
        "device": "cuda",
        "dtype": "complex64",
        "layout": "flat_statevector",
        "direction": "forward",
        "addressing": ("local",),
        "providers": ("triton",),
    }
    values.update(overrides)
    return KernelRequest(**values)


def test_triton_availability_probe_is_cached(monkeypatch):
    calls = 0

    def available(name):
        nonlocal calls
        calls += 1
        assert name == "triton"
        return object()

    monkeypatch.setattr(importlib.util, "find_spec", available)
    triton_available.cache_clear()
    try:
        assert triton_available()
        assert triton_available()
        assert calls == 1
    finally:
        triton_available.cache_clear()


def test_dispatch_selects_accelerated_kernel_when_eligible(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")

    decision = select_triton_kernel(
        "local_1q", requested=True, supported=True, available=True
    )

    assert decision.accelerated
    assert decision.summary() == {
        "feature": "local_1q",
        "selected": "triton",
        "accelerated": True,
        "reason": "eligible",
    }


def test_cataloged_dispatch_records_canonical_route_identity(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setattr(
        kernel_dispatch,
        "triton_compiler_provenance",
        lambda: ("triton", "3.7.1", "direct", "resolved"),
    )

    decision = select_cataloged_triton_kernel(
        "local_1q",
        request=_local_1q_request(),
        implementation_id="FQKI-TRITON-SV-001-A",
        requested=True,
        available=True,
        device_runtime_provider="pytorch",
        compiler_backend="cuda",
        capture_compiler_identity=True,
    )

    assert decision.accelerated
    assert decision.summary()["kernel_route"] == {
        "semantic_id": "statevector.apply.matrix_1q.local",
        "implementation": "triton",
        "integration_path": "direct",
        "fallback": False,
        "implementation_id": "FQKI-TRITON-SV-001-A",
        "catalog_mismatches": (),
    }


@pytest.mark.parametrize(
    ("kernel_request", "mismatch"),
    (
        (_local_1q_request(device="cpu"), "device"),
        (_local_1q_request(dtype="complex128"), "dtype"),
        (_local_1q_request(direction="backward"), "direction"),
    ),
)
def test_cataloged_dispatch_rejects_undeclared_capabilities(
    monkeypatch, kernel_request, mismatch
):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")

    decision = select_cataloged_triton_kernel(
        "local_1q",
        request=kernel_request,
        implementation_id="FQKI-TRITON-SV-001-A",
        requested=True,
        available=True,
        device_runtime_provider="pytorch",
        compiler_backend="cuda",
        capture_compiler_identity=True,
    )

    assert decision.reason == "input_not_supported"
    assert decision.implementation_id is None
    assert decision.catalog_mismatches == (mismatch,)
    assert decision.summary()["kernel_route"]["implementation_id"] is None


def test_cataloged_dispatch_preserves_policy_precedence(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "portable")

    decision = select_cataloged_triton_kernel(
        "local_1q",
        request=_local_1q_request(device="cpu"),
        implementation_id="FQKI-TRITON-SV-001-A",
        requested=True,
        available=True,
    )

    assert decision.reason == "portable_mode"
    assert decision.catalog_mismatches == ("device",)


@pytest.mark.parametrize(
    ("requested", "supported", "available", "reason"),
    (
        (False, True, True, "disabled_by_policy"),
        (True, True, False, "triton_unavailable"),
        (True, False, True, "input_not_supported"),
    ),
)
def test_dispatch_records_portable_fallback_reason(
    monkeypatch, requested, supported, available, reason
):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")

    decision = select_triton_kernel(
        "local_cx",
        requested=requested,
        supported=supported,
        available=available,
    )

    assert not decision.accelerated
    assert decision.selected == "pytorch"
    assert decision.reason == reason


def test_portable_mode_has_precedence_over_accelerator_availability(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "portable")

    decision = select_triton_kernel(
        "vjp_adjoint", requested=True, supported=True, available=True
    )

    assert not decision.accelerated
    assert decision.reason == "portable_mode"


def test_dispatch_keeps_an_unaddressable_shard_on_the_index_path(monkeypatch):
    """A state past the flat-local addressing contract must not reach a kernel."""

    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_1Q", "1")

    cx = _triton_local_cx_decision(
        device_type="cuda",
        dtype="complex64",
        addressable=False,
        shape=(1, 1 << 24),
    )
    local_1q = _triton_local_1q_decision(
        device_type="cuda",
        dtype="complex64",
        addressable=False,
        shape=(1, 1 << 24),
    )

    assert not cx.accelerated
    assert not local_1q.accelerated
    assert cx.reason == "input_not_supported"
    assert local_1q.reason == "input_not_supported"


def test_dispatch_accelerates_an_addressable_shard(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", "1")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    triton_available.cache_clear()

    try:
        decision = _triton_local_cx_decision(
            device_type="cuda",
            dtype="complex64",
            addressable=True,
            shape=(1, 1 << 24),
        )
    finally:
        triton_available.cache_clear()

    assert decision.accelerated


def test_the_local_kernel_window_applies_only_without_an_override(monkeypatch):
    """The measured window bounds a shape; the override replaces it outright."""

    monkeypatch.delenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", raising=False)
    assert _triton_local_cx_requested((1, 1 << 24))
    assert not _triton_local_cx_requested((1, 1 << 20))

    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", "1")
    assert _triton_local_cx_requested((1, 1 << 20))

    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", "0")
    assert not _triton_local_cx_requested((1, 1 << 24))


def test_the_flat_local_address_limit_matches_the_kernel_contract():
    import flagquantum.runtime.executors.statevector.local_gate_dispatch as policy
    import flagquantum.simulation.kernels.triton as triton_kernels

    assert policy.FLAT_LOCAL_MAX_AMPLITUDES == triton_kernels.FLAT_LOCAL_MAX_AMPLITUDES

    limit = policy.FLAT_LOCAL_MAX_AMPLITUDES
    assert _flat_local_address_supported(torch.empty(limit, device="meta"))
    assert not _flat_local_address_supported(torch.empty(limit + 1, device="meta"))


def test_dispatch_evidence_aggregates_actual_decisions(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    evidence = KernelDispatchEvidence()

    evidence.record(
        select_triton_kernel("local_1q", requested=True, available=True), count=3
    )
    evidence.record(
        select_triton_kernel("local_cx", requested=True, available=False), count=2
    )

    summary = evidence.summary()
    assert summary["triton_execution_count"] == 3
    assert summary["pytorch_fallback_count"] == 2


def test_dispatch_records_direct_triton_compiler_identity(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setattr(
        kernel_dispatch,
        "triton_compiler_provenance",
        lambda: ("triton", "3.7.1", "direct", "resolved"),
    )

    decision = select_triton_kernel(
        "local_1q",
        requested=True,
        supported=True,
        available=True,
        device_runtime_provider="pytorch",
        device_type="cuda",
        compiler_backend="cuda",
        capture_compiler_identity=True,
    )

    assert decision.summary() == {
        "feature": "local_1q",
        "selected": "triton",
        "accelerated": True,
        "reason": "eligible",
        "device_runtime": {"provider": "pytorch", "device_type": "cuda"},
        "kernel_compiler": {
            "distribution": "triton",
            "version": "3.7.1",
            "backend": "cuda",
            "identity_source": "python_package_metadata",
            "identity_status": "resolved",
        },
        "kernel_route": {
            "semantic_id": "statevector.local_1q",
            "implementation": "triton",
            "integration_path": "direct",
            "fallback": False,
        },
    }


def test_dispatch_records_direct_pytorch_fallback_without_compiler_claim(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")

    decision = select_triton_kernel(
        "local_1q",
        requested=True,
        supported=False,
        available=True,
        device_runtime_provider="pytorch",
        device_type="cpu",
        compiler_backend="cuda",
        capture_compiler_identity=True,
    )

    summary = decision.summary()
    assert summary["kernel_compiler"] is None
    assert summary["kernel_route"] == {
        "semantic_id": "statevector.local_1q",
        "implementation": "pytorch_eager",
        "integration_path": "pytorch",
        "fallback": True,
    }


@pytest.mark.parametrize(
    ("owner", "version", "integration_path"),
    (
        ("triton", "3.7.1", "direct"),
        ("FlagTree", "0.6.0", "flagtree"),
    ),
)
def test_triton_compiler_provenance_resolves_module_owner(
    monkeypatch, owner, version, integration_path
):
    monkeypatch.setattr(
        kernel_provenance,
        "_triton_module_owners",
        lambda: iter([owner]),
    )
    monkeypatch.setattr(
        kernel_provenance.metadata,
        "version",
        lambda distribution: version,
    )

    assert triton_compiler_provenance() == (
        owner.casefold(),
        version,
        integration_path,
        "resolved",
    )


def test_triton_compiler_provenance_does_not_guess_without_metadata(monkeypatch):
    monkeypatch.setattr(
        kernel_provenance,
        "_triton_module_owners",
        lambda: iter([]),
    )

    assert triton_compiler_provenance() == (None, None, "unknown", "missing")


def test_triton_compiler_provenance_rejects_ambiguous_owners(monkeypatch):
    monkeypatch.setattr(
        kernel_provenance,
        "_triton_module_owners",
        lambda: iter(["triton", "flagtree"]),
    )

    assert triton_compiler_provenance() == (
        None,
        None,
        "unknown",
        "ambiguous",
    )


def test_triton_compiler_provenance_requires_owner_version_metadata(monkeypatch):
    monkeypatch.setattr(
        kernel_provenance,
        "_triton_module_owners",
        lambda: iter(["flagtree"]),
    )

    def missing_version(distribution):
        raise kernel_provenance.metadata.PackageNotFoundError(distribution)

    monkeypatch.setattr(kernel_provenance.metadata, "version", missing_version)

    assert triton_compiler_provenance() == (
        "flagtree",
        None,
        "unknown",
        "missing_metadata",
    )


def test_triton_compiler_provenance_reports_unknown_distribution(monkeypatch):
    monkeypatch.setattr(
        kernel_provenance,
        "_triton_module_owners",
        lambda: iter(["vendor_triton"]),
    )
    monkeypatch.setattr(
        kernel_provenance.metadata,
        "version",
        lambda distribution: "1.2.3",
    )

    assert triton_compiler_provenance() == (
        "vendor-triton",
        "1.2.3",
        "unknown",
        "unsupported_distribution",
    )


def test_triton_owner_discovery_checks_only_matching_wheel_files(tmp_path, monkeypatch):
    def wheel(name, top_level=None, record=None):
        info = tmp_path / f"{name}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n")
        if top_level is not None:
            (info / "top_level.txt").write_text(top_level)
        if record is not None:
            (info / "RECORD").write_text(record)
        return kernel_provenance.metadata.PathDistribution(info)

    (tmp_path / "triton").mkdir()
    (tmp_path / "triton" / "__init__.py").touch()
    monkeypatch.setattr(
        kernel_provenance.metadata,
        "distributions",
        lambda: (
            wheel("Triton", record="triton/__init__.py,,\nunrelated/missing.py,,\n"),
            wheel("FlagTree", top_level="triton\n"),
            wheel("Orphan", record="triton/missing.py,,\n"),
            wheel(
                "Unrelated", top_level="unrelated\n", record="triton/__init__.py,,\n"
            ),
        ),
    )
    assert list(kernel_provenance._triton_module_owners()) == ["Triton", "FlagTree"]


def test_dispatch_records_flagtree_substitution_without_importing_flagtree(monkeypatch):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setattr(
        kernel_dispatch,
        "triton_compiler_provenance",
        lambda: ("flagtree", "0.6.0", "flagtree", "resolved"),
    )

    decision = select_triton_kernel(
        "local_1q",
        requested=True,
        supported=True,
        available=True,
        device_runtime_provider="pytorch",
        device_type="cuda",
        compiler_backend="cuda",
        capture_compiler_identity=True,
    )

    summary = decision.summary()
    assert summary["kernel_compiler"] == {
        "distribution": "flagtree",
        "version": "0.6.0",
        "backend": "cuda",
        "identity_source": "python_package_metadata",
        "identity_status": "resolved",
    }
    assert summary["kernel_route"]["integration_path"] == "flagtree"


@pytest.mark.parametrize(
    ("request_kernel", "flag", "non_sharded_20"),
    [
        (
            _triton_local_1q_requested,
            "FQ_STATEVECTOR_TRITON_LOCAL_1Q",
            True,
        ),
        (
            _triton_local_cx_requested,
            "FQ_STATEVECTOR_TRITON_LOCAL_CX",
            False,
        ),
    ],
)
def test_sharded_forward_local_kernel_window(
    monkeypatch, request_kernel, flag, non_sharded_20
):
    monkeypatch.delenv(flag, raising=False)
    for bits in range(20, 31):
        shape = (1, 1 << bits)
        assert request_kernel(shape, sharded_forward=True)
        assert request_kernel(shape) == (
            bits == 24 or (bits == 20 and non_sharded_20)
        )
    for shape in ((1, 1 << 19), (2, 1 << 22), (1, (1 << 23) + 1), (1, 1 << 31)):
        assert not request_kernel(shape, sharded_forward=True)
    monkeypatch.setenv(flag, "0")
    assert not request_kernel((1, 1 << 26), sharded_forward=True)


def test_shard_fusion_uses_the_streaming_shard_window():
    shapes = (
        (1, 1 << 19),
        (1, 1 << 20),
        (1, 1 << 21),
        (1, 1 << 26),
        (2, 1 << 20),
        (1, (1 << 23) + 1),
        (1, 1 << 31),
    )
    assert not _shard_fusion_shard((1, 1 << 19))
    assert _shard_fusion_shard((1, 1 << 20))
    assert _shard_fusion_shard((1, 1 << 26))
    for shape in shapes:
        assert _shard_fusion_shard(shape) == _streaming_shard(shape)
    for shape in ((2, 1 << 20), (1, (1 << 23) + 1), (1, 1 << 31)):
        assert not _shard_fusion_shard(shape)


@pytest.mark.parametrize("width", [2, 3, 4])
def test_shard_block_cost_requires_selected_local_kernel(monkeypatch, width):
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.delenv("FQ_STATEVECTOR_LOCAL_BLOCK_FUSION", raising=False)
    selected = select_triton_kernel("local_1q", requested=True, available=True)
    missing = select_triton_kernel("local_1q", requested=True, available=False)
    assert _prefer_separate_local_gates(width, selected)
    assert not _prefer_separate_local_gates(width, missing)
    assert not _prefer_separate_local_gates(5, selected)
    monkeypatch.setenv("FQ_STATEVECTOR_LOCAL_BLOCK_FUSION", "1")
    assert not _prefer_separate_local_gates(width, selected)


@pytest.mark.parametrize(
    "choose", [_triton_local_1q_decision, _triton_local_cx_decision]
)
def test_sharded_forward_keeps_catalog_guards(monkeypatch, choose):
    monkeypatch.delenv("FQ_STATEVECTOR_TRITON_LOCAL_1Q", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", raising=False)
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    options = {
        "shape": (1, 1 << 26),
        "device_type": "cuda",
        "dtype": "complex64",
        "sharded_forward": True,
    }
    assert choose(**options, addressable=False).reason == "input_not_supported"
    assert choose(**options, runtime_supported=False).reason == "input_not_supported"
    assert not choose(**{**options, "dtype": "complex128"}).accelerated
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "portable")
    assert choose(**options).reason == "portable_mode"
