"""Cold CUDA launches verify packaged kernels before importing Triton."""

import ctypes
import hashlib
import json
import os
import subprocess
import sys
from textwrap import dedent
from typing import get_args

import pytest
import torch

from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot as aot

pytestmark = pytest.mark.unit
DEVICE = torch.device("cuda:0")


def _write(directory, kind):
    binary = kind.encode()
    name = aot._artifact_name(kind, 90)
    digest = aot._source_digest(kind)
    assert digest is not None
    metadata = aot._identity(digest, kind=kind, source_file=True, arch=90)
    metadata["sha256"] = hashlib.sha256(binary).hexdigest()
    (directory / f"{name}.json").write_text(json.dumps(metadata))
    (directory / f"{name}.cubin").write_bytes(binary)


@pytest.fixture
def offline(tmp_path, monkeypatch):
    monkeypatch.setenv("FQ_TRITON_AOT_DIRECTORY", str(tmp_path))
    for name in aot._TRITON_JIT_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(aot, "_device_arch", lambda _: 90)
    monkeypatch.setattr(aot, "_can_skip_triton_import", lambda: True)
    monkeypatch.setattr(aot, "_triton_allows_aot", lambda: pytest.fail("loaded Triton"))
    monkeypatch.setattr(
        aot,
        "_load_on_device",
        lambda device, entries: tuple(
            ctypes.c_void_p(i + 1) for i in range(len(entries))
        ),
    )
    return tmp_path


def test_source_verified_families(offline, monkeypatch):
    kinds = get_args(aot.WideArtifactKind)
    products = ("product-prefix", "wide-product-prefix", "product-expansion")
    for kind in (*kinds, *products):
        _write(offline, kind)
    functions = aot.wide_matrix_aot_functions(DEVICE, kinds)
    assert tuple(functions) == kinds
    for kind in products:
        assert aot._product_aot_function(DEVICE, kind) == 1
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    assert aot.wide_matrix_aot_functions(DEVICE, kinds) is None
    assert aot.product_expansion_aot_function(DEVICE) is None


@pytest.mark.parametrize("loaded", [True, False])
def test_live_hooks_and_invalid_binaries_do_not_take_shortcut(
    offline, monkeypatch, loaded
):
    for kind in ("factor-quad", "product-expansion"):
        _write(offline, kind)
        if not loaded:
            (offline / f"{aot._artifact_name(kind, 90)}.cubin").write_bytes(b"changed")
    monkeypatch.setattr(aot, "_can_skip_triton_import", lambda: not loaded)
    monkeypatch.setattr(aot, "_triton_allows_aot", lambda: False)
    assert aot.wide_matrix_aot_functions(DEVICE, ("factor-quad",)) is None
    assert aot.product_expansion_aot_function(DEVICE) is None


def test_nested_phase_source_invalidation(tmp_path, monkeypatch):
    monkeypatch.setattr(aot, "__file__", str(tmp_path / "runtime_tile_aot.py"))
    for name in ("layers", "factor_quad", "inplace_matrix"):
        (tmp_path / f"{name}.py").write_text(name)
    digest = aot._source_digest.__wrapped__
    before = digest("staggered")
    assert before is not None
    (tmp_path / "inplace_matrix.py").write_text("changed")
    assert digest("staggered") != before
    (tmp_path / "factor_quad.py").unlink()
    assert digest("staggered") is None


@pytest.mark.gpu
@pytest.mark.triton
def test_packaged_wide_launch_without_triton_import():
    if not torch.cuda.is_available() or not os.getenv("FQ_TRITON_AOT_DIRECTORY"):
        pytest.skip("requires packaged CUDA kernels")
    arch = aot._device_arch(DEVICE)
    root = aot._artifact_directory(os.environ["FQ_TRITON_AOT_DIRECTORY"])
    if arch is None or any(
        aot._source_binary(root, k, arch) is None
        for k in (*get_args(aot.WideArtifactKind), "product-expansion")
    ):
        pytest.skip("requires source-verified offline kernels")
    script = dedent("""
        import sys
        import torch
        from typing import get_args
        from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot as aot
        device=torch.device("cuda:0")
        funcs=aot.wide_matrix_aot_functions(device,get_args(aot.WideArtifactKind))
        assert funcs and aot.product_expansion_aot_function(device)
        state=torch.ones((1,1<<16),device=device,dtype=torch.complex64)
        identity=torch.eye(4,device=device,dtype=torch.complex64)
        for kind,count in (("factor-triple",3),("factor-quad",4)):
            out=aot.launch_wide_matrix_aot(funcs[kind],kind,state,(identity,)*count,tuple(range(2*count)))
            assert torch.equal(out,state)
        assert "triton" not in sys.modules
    """)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr
