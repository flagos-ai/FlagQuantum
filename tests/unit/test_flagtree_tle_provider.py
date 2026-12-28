"""Dependency-light contracts for the FlagTree TLE provider boundary."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import flagquantum.simulation.kernels.flagtree as provider

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clear_capability_cache():
    provider.require_flagtree_tle_primitive.cache_clear()
    yield
    provider.require_flagtree_tle_primitive.cache_clear()


def test_tle_capability_maps_cuda_target_to_nvidia_registry(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []
    tle = SimpleNamespace(
        require_tle=lambda backend, primitive: calls.append((backend, primitive))
    )
    monkeypatch.setattr(
        provider,
        "triton_compiler_provenance",
        lambda: ("flagtree", "0.7.0", "flagtree", "resolved"),
    )
    monkeypatch.setattr(
        provider,
        "import_module",
        lambda module, package=None: tle,
    )

    registry_backend = provider.require_flagtree_tle_primitive(
        "load",
        backend="cuda",
    )

    assert registry_backend == "nvidia"
    assert calls == [("nvidia", "load")]


def test_tle_routed_check_validates_target_and_propagates_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def require_tle(primitive: str) -> None:
        calls.append(primitive)
        if primitive != "load":
            raise RuntimeError("unsupported primitive")

    driver = SimpleNamespace(get_current_target=lambda: SimpleNamespace(backend="cuda"))
    modules = {
        "triton.experimental.tle": SimpleNamespace(require_tle=require_tle),
        "triton.runtime": SimpleNamespace(driver=SimpleNamespace(active=driver)),
    }
    monkeypatch.setattr(
        provider,
        "triton_compiler_provenance",
        lambda: ("flagtree", "0.8.0+tileir3.6", "flagtree", "resolved"),
    )
    monkeypatch.setattr(provider, "import_module", modules.__getitem__)

    assert provider.require_flagtree_tle_primitive("load", backend="cuda") == "nvidia"
    with pytest.raises(RuntimeError, match="unsupported primitive"):
        provider.require_flagtree_tle_primitive("missing", backend="cuda")
    with pytest.raises(RuntimeError, match="nvidia.*requested backend 'ascend'"):
        provider.require_flagtree_tle_primitive("load", backend="npu")
    assert calls == ["load", "missing"]


def test_tle_capability_accepts_language_primitive_without_require_tle(
    monkeypatch,
) -> None:
    modules = {
        "triton.experimental.tle": SimpleNamespace(BACKEND="ascend"),
        "triton.experimental.tle.language": SimpleNamespace(
            load=lambda *_args, **_kwargs: None
        ),
    }
    monkeypatch.setattr(
        provider,
        "triton_compiler_provenance",
        lambda: ("flagtree", "0.7.0", "flagtree", "resolved"),
    )
    monkeypatch.setattr(
        provider,
        "import_module",
        lambda module, package=None: modules[module],
    )

    assert provider.require_flagtree_tle_primitive("load", backend="ascend") == (
        "ascend"
    )


def test_tle_capability_maps_ascend_target_to_ascend_language(
    monkeypatch,
) -> None:
    modules = {
        "triton.experimental.tle": SimpleNamespace(BACKEND="ascend"),
        "triton.experimental.tle.language": SimpleNamespace(
            load=lambda *_args, **_kwargs: None
        ),
    }
    monkeypatch.setattr(
        provider,
        "triton_compiler_provenance",
        lambda: ("flagtree", "0.7.0+ascend3.5", "flagtree", "resolved"),
    )
    monkeypatch.setattr(
        provider,
        "import_module",
        lambda module, package=None: modules[module],
    )

    assert provider.require_flagtree_tle_primitive("load", backend="npu") == "ascend"


def test_tle_capability_resolves_active_backend_from_backends_module(
    monkeypatch,
) -> None:
    modules = {
        "triton.experimental.tle": SimpleNamespace(
            backends=SimpleNamespace(BACKEND="nvidia")
        ),
        "triton.experimental.tle.language": SimpleNamespace(
            load=lambda *_args, **_kwargs: None
        ),
    }
    monkeypatch.setattr(
        provider,
        "triton_compiler_provenance",
        lambda: ("flagtree", "0.7.0", "flagtree", "resolved"),
    )
    monkeypatch.setattr(
        provider,
        "import_module",
        lambda module, package=None: modules[module],
    )

    assert provider.require_flagtree_tle_primitive("load", backend="cuda") == ("nvidia")


def test_tle_capability_rejects_missing_language_primitive(monkeypatch) -> None:
    modules = {
        "triton.experimental.tle": SimpleNamespace(BACKEND="ascend"),
        "triton.experimental.tle.language": SimpleNamespace(),
    }
    monkeypatch.setattr(
        provider,
        "triton_compiler_provenance",
        lambda: ("flagtree", "0.7.0", "flagtree", "resolved"),
    )
    monkeypatch.setattr(
        provider,
        "import_module",
        lambda module, package=None: modules[module],
    )

    with pytest.raises(RuntimeError, match="does not provide.*'load'.*'ascend'"):
        provider.require_flagtree_tle_primitive("load", backend="ascend")


def test_tle_capability_rejects_backend_mismatch(monkeypatch) -> None:
    modules = {
        "triton.experimental.tle": SimpleNamespace(BACKEND="ascend"),
        "triton.experimental.tle.language": SimpleNamespace(
            load=lambda *_args, **_kwargs: None
        ),
    }
    monkeypatch.setattr(
        provider,
        "triton_compiler_provenance",
        lambda: ("flagtree", "0.7.0", "flagtree", "resolved"),
    )
    monkeypatch.setattr(
        provider,
        "import_module",
        lambda module, package=None: modules[module],
    )

    with pytest.raises(
        RuntimeError,
        match="active FlagTree TLE backend 'ascend'.*requested backend 'nvidia'",
    ):
        provider.require_flagtree_tle_primitive("load", backend="cuda")


def test_tle_capability_rejects_stock_triton_before_import(monkeypatch) -> None:
    monkeypatch.setattr(
        provider,
        "triton_compiler_provenance",
        lambda: ("triton", "3.7.1", "direct", "resolved"),
    )
    monkeypatch.setattr(
        provider,
        "import_module",
        lambda *args, **kwargs: pytest.fail("TLE must not be imported"),
    )

    with pytest.raises(RuntimeError, match="flagtree distribution"):
        provider.require_flagtree_tle_primitive("load", backend="cuda")


def test_tle_capability_reports_missing_backend_primitive(monkeypatch) -> None:
    def reject(_backend: str, _primitive: str) -> None:
        raise RuntimeError("unsupported")

    monkeypatch.setattr(
        provider,
        "triton_compiler_provenance",
        lambda: ("flagtree", "0.7.0", "flagtree", "resolved"),
    )
    monkeypatch.setattr(
        provider,
        "import_module",
        lambda module, package=None: SimpleNamespace(require_tle=reject),
    )

    with pytest.raises(RuntimeError, match="does not provide.*'load'.*'nvidia'"):
        provider.require_flagtree_tle_primitive("load", backend="cuda")


def test_tle_local_1q_rejects_cpu_before_import(monkeypatch) -> None:
    monkeypatch.setattr(
        provider,
        "require_flagtree_tle_primitive",
        lambda *args, **kwargs: pytest.fail("capability probe must not run"),
    )
    state = torch.zeros(1, 8, dtype=torch.complex64)
    matrix = torch.eye(2, dtype=torch.complex64)

    with pytest.raises(ValueError, match="contiguous CUDA complex64"):
        provider.apply_complex64_local_1q_tle(
            state,
            matrix,
            bit_position=0,
        )


def test_tle_transpose_1q_rejects_cpu_before_capability_probe(monkeypatch) -> None:
    monkeypatch.setattr(
        provider,
        "require_flagtree_tle_primitive",
        lambda *args, **kwargs: pytest.fail("capability probe must not run"),
    )
    state = torch.zeros(1, 8, dtype=torch.complex64)
    received = torch.zeros(1, 4, dtype=torch.complex64)
    matrix = torch.eye(2, dtype=torch.complex64)

    with pytest.raises(ValueError, match="matching contiguous CUDA complex64"):
        provider.apply_complex64_transpose_1q_tle_inplace(
            state,
            received,
            matrix,
            bit_position=0,
            exchanged_bit_value=0,
        )


def test_tle_sharded_vjp_rejects_cpu_before_capability_probe(monkeypatch) -> None:
    monkeypatch.setattr(
        provider,
        "require_flagtree_tle_primitive",
        lambda *args, **kwargs: pytest.fail("capability probe must not run"),
    )
    local_before = torch.zeros(1, 4, dtype=torch.complex64)
    remote_before = torch.zeros_like(local_before)
    local_adjoint = torch.zeros_like(local_before)
    remote_adjoint = torch.zeros_like(local_before)
    matrix = torch.eye(2, dtype=torch.complex64)

    with pytest.raises(ValueError, match="matching nonempty contiguous CUDA"):
        provider.fused_complex64_sharded_1q_vjp_adjoint_tle(
            local_before,
            remote_before,
            local_adjoint,
            remote_adjoint,
            matrix,
            matrix,
            rank_basis=0,
        )


def test_tle_control_pack_rejects_cpu_before_capability_probe(monkeypatch) -> None:
    monkeypatch.setattr(
        provider,
        "require_flagtree_tle_primitive",
        lambda *args, **kwargs: pytest.fail("capability probe must not run"),
    )
    state = torch.zeros(1, 8, dtype=torch.complex64)

    with pytest.raises(ValueError, match="contiguous CUDA complex64"):
        provider.pack_complex64_control_one_tle(
            state,
            bit_position=0,
            compressed_start=0,
            compressed_end=4,
        )


def test_tle_control_unpack_rejects_cpu_before_capability_probe(monkeypatch) -> None:
    monkeypatch.setattr(
        provider,
        "require_flagtree_tle_primitive",
        lambda *args, **kwargs: pytest.fail("capability probe must not run"),
    )
    packed = torch.zeros(1, 4, dtype=torch.complex64)
    output = torch.zeros(1, 8, dtype=torch.complex64)

    with pytest.raises(ValueError, match="matching contiguous CUDA complex64"):
        provider.unpack_complex64_control_one_tle(
            packed,
            output,
            bit_position=0,
            compressed_start=0,
        )


@pytest.mark.parametrize("target", ["cuda", "hip", "iluvatar", "mthreads"])
def test_flagos_uses_concrete_target_and_preserves_index(monkeypatch, target):
    from contextlib import contextmanager

    import flagquantum.compute.local as local

    selected = []

    @contextmanager
    def device_context(device):
        selected.append(device)
        yield

    monkeypatch.setattr(local, "resolve_platform_device", lambda device: device)
    monkeypatch.setattr(
        torch, "flagos", SimpleNamespace(device=device_context), raising=False
    )
    monkeypatch.setattr(
        provider,
        "import_module",
        lambda _: SimpleNamespace(
            driver=SimpleNamespace(
                active=SimpleNamespace(
                    get_current_target=lambda: SimpleNamespace(backend=target)
                )
            )
        ),
    )
    monkeypatch.setattr(
        provider,
        "require_flagtree_tle_primitive",
        lambda primitive, *, backend: backend,
    )
    assert provider.require_flagos_tle("flagos:1") == target
    assert selected == ["flagos:1"]
