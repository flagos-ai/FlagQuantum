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
from flagquantum.simulation.kernels.triton.statevector.aot import catalog, validation

pytestmark = pytest.mark.unit
DEVICE = torch.device("cuda:0")


def _write(directory, kind):
    binary = kind.encode()
    name = validation._artifact_name(kind, 90)
    digest = validation._source_digest(kind)
    assert digest is not None
    metadata = validation._identity(digest, kind=kind, source_file=True, arch=90)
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
    kinds = get_args(catalog.WideArtifactKind)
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
            (offline / f"{validation._artifact_name(kind, 90)}.cubin").write_bytes(
                b"changed"
            )
    monkeypatch.setattr(aot, "_can_skip_triton_import", lambda: not loaded)
    monkeypatch.setattr(aot, "_triton_allows_aot", lambda: False)
    assert aot.wide_matrix_aot_functions(DEVICE, ("factor-quad",)) is None
    assert aot.product_expansion_aot_function(DEVICE) is None


def test_catalog_sources_resolve_in_the_kernel_package(monkeypatch) -> None:
    """Every source-verified artifact must include its packaged JIT dependencies."""
    monkeypatch.setattr(
        validation, "_source_files_digest", validation._source_files_digest.__wrapped__
    )
    for kind in (*catalog._SOURCE_FILES, "matrix1", "matrix2"):
        assert validation._source_digest(kind) is not None, kind


def test_nested_phase_source_invalidation(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "__file__", str(tmp_path / "aot/validation.py"))
    for name in ("tiles/layers", "factors/quad", "tiles/inplace"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / f"{name}.py").write_text(name)
    monkeypatch.setattr(
        validation, "_source_files_digest", validation._source_files_digest.__wrapped__
    )
    digest = validation._source_digest
    before = digest("staggered")
    assert before is not None
    (tmp_path / "tiles/inplace.py").write_text("changed")
    assert digest("staggered") != before
    (tmp_path / "factors/quad.py").unlink()
    assert digest("staggered") is None


@pytest.mark.gpu
@pytest.mark.triton
def test_packaged_wide_launch_without_triton_import():
    if not torch.cuda.is_available() or not os.getenv("FQ_TRITON_AOT_DIRECTORY"):
        pytest.skip("requires packaged CUDA kernels")
    arch = aot._device_arch(DEVICE)
    root = aot._artifact_directory(os.environ["FQ_TRITON_AOT_DIRECTORY"])
    if arch is None or any(
        validation._source_binary(root, k, arch) is None
        for k in (*catalog.wide_artifact_kinds(arch), "product-expansion")
    ):
        pytest.skip("requires source-verified offline kernels")
    script = dedent("""
        import sys
        import torch
        from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot as aot
        from flagquantum.simulation.kernels.triton.statevector.aot import launch as cuda_launch
        from flagquantum.simulation.kernels.triton.statevector.aot import catalog, validation
        device=torch.device("cuda:0")
        kinds=catalog.wide_artifact_kinds(aot._device_arch(device))
        funcs=aot.wide_matrix_aot_functions(device,kinds)
        assert funcs and aot.product_expansion_aot_function(device)
        state=torch.ones((1,1<<16),device=device,dtype=torch.complex64)
        identity=torch.eye(4,device=device,dtype=torch.complex64)
        for kind,count in (("factor-triple",3),("factor-quad",4)):
            out=cuda_launch.launch_wide_matrix_aot(funcs[kind],kind,state,(identity,)*count,tuple(range(2*count)))
            assert torch.equal(out,state)
        assert "triton" not in sys.modules
    """)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr


def test_hopper_only_tiles_are_packaged_for_sm90() -> None:
    hopper = set(catalog.wide_artifact_kinds(90))
    assert hopper == set(get_args(catalog.WideArtifactKind))
    assert hopper - set(catalog.wide_artifact_kinds(80)) == {
        "factor-star",
        "factor-mixed",
        "factor-ring",
    }


def test_ampere_factor_costs_do_not_enable_hopper_replay(monkeypatch):
    from flagquantum.simulation.statevector.triton import cost

    monkeypatch.setattr(
        cost, "_matches_profile", lambda _, model: model == "NVIDIA A100-SXM4-40GB"
    )
    # Exercise uncached selectors so a synthetic profile never escapes the test.
    factors = cost.cuda_ampere_factor_costs.__wrapped__
    wide = cost.cuda_wide_matrix_costs.__wrapped__
    assert factors(DEVICE, 21) is None
    assert factors(DEVICE, 28) is None
    for n in range(22, 28):
        profile = factors(DEVICE, n)
        assert profile.phase_layers and profile.full_factors
        assert profile.independent_tables == (n >= 23)
        assert not (profile.factor_star or profile.factor_mixed or profile.factor_ring)
        assert profile.factor_counts([24, 96, 384, 1536], True)[0] == 4
        assert wide(DEVICE, n) is None
    monkeypatch.setattr(cost, "_matches_profile", lambda *_: False)
    assert factors(DEVICE, 25) is None


def test_compact_product_precedes_ampere_factors(monkeypatch):
    from flagquantum.core.ir.circuit import CircuitIR, Instruction
    from flagquantum.runtime.executors.statevector import triton_local as local

    prefix = tuple(Instruction("h", (q,)) for q in range(24))
    tail = (Instruction("cx", (0, 1)), Instruction("cz", (1, 2))) * 8
    expected = torch.ones(1)
    monkeypatch.setattr(local, "cuda_stream_is_capturing", lambda _: False)
    monkeypatch.setattr(local, "cuda_launch_costs", lambda *_: object())
    monkeypatch.setattr(
        local, "cuda_ampere_factor_costs", lambda *_: pytest.fail("factor search")
    )
    monkeypatch.setattr(local, "cuda_wide_matrix_costs", lambda *_: None)

    def compact(word, remaining, n, target):
        assert len(word) == 24 and remaining == tail
        return object()

    monkeypatch.setattr(local, "prepare_product_subsystem", compact)
    monkeypatch.setattr(local, "materialize_product_subsystem", lambda *_: expected)
    assert (
        local.execute_local_triton(
            CircuitIR(24, prefix + tail), device="cuda:0", precision="complex64"
        )
        is expected
    )


@pytest.mark.gpu
@pytest.mark.triton
def test_ampere_public_run_with_empty_cache(tmp_path):
    from flagquantum.simulation.statevector.triton.cost import cuda_ampere_factor_costs

    if not torch.cuda.is_available() or cuda_ampere_factor_costs(DEVICE, 22) is None:
        pytest.skip("requires the A100-SXM4-40GB profile")
    root = aot._artifact_directory(os.getenv("FQ_TRITON_AOT_DIRECTORY"))
    if any(
        validation._source_binary(root, kind, 80) is None
        for kind in catalog.wide_artifact_kinds(80)
    ):
        pytest.skip("requires the source-verified SM80 bundle")
    script = dedent("""
        import sys
        import flagquantum as fq
        import torch

        c = fq.Circuit(22, dtype=torch.complex64)
        for q in range(22):
            c.h(q)
        for q in range(0,22,2):
            c.cx(q,q+1)
        for q in range(1,21,2):
            c.cz(q,q+1)
        options = fq.ExecutionOptions(backend="triton", device="cuda:0",
                                      method="statevector", require_gradients=False)
        bell = fq.Circuit(22, dtype=torch.complex64).h(0).cx(0, 21)
        pair = fq.run(bell, options=options).statevector().flatten()
        reference = torch.zeros_like(pair)
        reference[0] = reference[(1 << 21) | 1] = 2**-0.5
        torch.testing.assert_close(pair, reference)
        assert "triton" not in sys.modules
        state = fq.run(c,options=options).statevector().flatten()
        # CNOT preserves the uniform superposition. Each CZ adds a sign.
        indices = torch.arange(1 << 22, device=state.device)
        parity = torch.zeros_like(indices)
        for q in range(1,21,2):
            parity ^= ((indices >> (20-q)) & 3) == 3
        expected = ((1-2*parity) / 2048).to(state.dtype)
        torch.testing.assert_close(state,expected,atol=1e-8,rtol=1e-5)
        assert "triton" not in sys.modules
    """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "TRITON_CACHE_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.rglob("*.cubin"))


@pytest.mark.parametrize(
    "damage", ["none", "binary", "abi", "source", "index", "missing"]
)
def test_bundled_index_checks_each_kernel(tmp_path, monkeypatch, damage):
    monkeypatch.setattr(validation, "_artifact_directory", lambda _: tmp_path)
    kind = "matrix1"
    _write(tmp_path, kind)
    name = validation._artifact_name(kind, 90)
    sidecar = tmp_path / f"{name}.json"
    row = json.loads(sidecar.read_text())
    if damage == "binary":
        (tmp_path / f"{name}.cubin").write_bytes(b"modified")
    if damage == "abi":
        row["abi"] += 1
    if damage == "source":
        row["source_sha256"] = "bad"
    index = {} if damage == "missing" else {name: row}
    (tmp_path / "index-v1.json").write_text(
        "{" if damage == "index" else json.dumps(index)
    )
    if damage == "none":
        sidecar.unlink()
        assert validation._artifact_present(tmp_path, name)
        assert validation._source_binary(tmp_path, kind, 90) == kind.encode()
    else:
        assert validation._source_binary(tmp_path, kind, 90) is None


def test_external_artifacts_keep_sidecar_checks(tmp_path):
    _write(tmp_path, "matrix1")
    (tmp_path / "index-v1.json").write_text("{}")
    assert validation._source_binary(tmp_path, "matrix1", 90) == b"matrix1"


def test_matrix_cache_keeps_launch_conditions_live(offline, monkeypatch):
    for kind in ("matrix1", "matrix2"):
        _write(offline, kind)
    widths = (1, 2)
    assert aot.small_matrix_aot_functions(DEVICE, widths) is not None
    with monkeypatch.context() as changed:
        changed.setenv("TRITON_DEBUG", "1")
        assert aot.small_matrix_aot_functions(DEVICE, widths) is None
    with monkeypatch.context() as changed:
        changed.setenv("FQ_TRITON_AOT_DIRECTORY", str(offline / "missing"))
        assert aot.small_matrix_aot_functions(DEVICE, widths) is None
    with monkeypatch.context() as changed:
        changed.setattr(aot, "_can_skip_triton_import", lambda: False)
        changed.setattr(aot, "_triton_allows_aot", lambda: False)
        assert aot.small_matrix_aot_functions(DEVICE, widths) is None
    with monkeypatch.context() as changed:
        changed.setattr(aot, "_load_on_device", lambda *_: None)
        assert aot.small_matrix_aot_functions(DEVICE, widths) is None
    assert aot.small_matrix_aot_functions(DEVICE, widths) is not None


def test_captured_matrix_rechecks_live_launch_controls(offline, monkeypatch):
    monkeypatch.setattr(aot, "matrix_context", lambda _: 7)
    assert aot.matrix_replay_allowed(DEVICE, 7)
    assert not aot.matrix_replay_allowed(DEVICE, 8)
    for name in aot._TRITON_JIT_ENV:
        monkeypatch.setenv(name, "")
        assert not aot.matrix_replay_allowed(DEVICE, 7)
        monkeypatch.delenv(name)
    with monkeypatch.context() as changed:
        changed.setattr(os, "environ", {"TRITON_DEBUG": "1"})
        assert not aot.matrix_replay_allowed(DEVICE, 7)
    monkeypatch.setattr(aot, "_can_skip_triton_import", lambda: False)
    monkeypatch.setattr(aot, "_triton_allows_aot", lambda: False)
    assert not aot.matrix_replay_allowed(DEVICE, 7)


@pytest.mark.parametrize(
    "name, version, provider, expected",
    [
        ("triton", "3.7.1", "direct", True),
        ("triton", "3.8.0", "direct", True),
        ("triton", "3.8.1", "direct", False),
        ("flagtree", "3.8.0", "flagtree", False),
    ],
)
def test_aot_runtime_and_compiler_versions_are_independent(
    tmp_path, monkeypatch, name, version, provider, expected
):
    from importlib import metadata
    from types import SimpleNamespace

    from flagquantum.simulation.kernels import provenance

    origin = tmp_path / "triton/__init__.py"
    monkeypatch.setattr(
        provenance,
        "triton_compiler_provenance",
        lambda: (name, version, provider, "resolved"),
    )
    monkeypatch.setattr(
        metadata,
        "distribution",
        lambda _: SimpleNamespace(locate_file=lambda _: origin),
    )
    check = aot._is_direct_triton_installation.__wrapped__
    assert check(str(origin)) is expected
    assert not check(str(tmp_path / "shadow/triton/__init__.py"))
    identity = validation._identity("hash", kind="matrix1", source_file=True, arch=80)
    assert identity["triton"] == catalog.TRITON_VERSION == "3.7.1"


def test_triton_380_live_hooks_require_jit(monkeypatch):
    from types import SimpleNamespace

    runtime = SimpleNamespace(
        debug=False,
        interpret=False,
        override_arch=None,
        jit_cache_hook=None,
        jit_post_compile_hook=None,
        add_stages_inspection_hook=None,
        launch_enter_hook=SimpleNamespace(calls=[]),
        launch_exit_hook=SimpleNamespace(calls=[]),
        kernel_load_start_hook=SimpleNamespace(calls=[]),
        kernel_load_end_hook=SimpleNamespace(calls=[]),
        kernel_unload_hook=SimpleNamespace(calls=[]),
    )
    compilation = SimpleNamespace(
        listener=None,
        always_compile=False,
        instrumentation_mode="",
        override=False,
        dump_ir=False,
        enable_asan=False,
        front_end_debugging=False,
    )
    triton = SimpleNamespace(
        __version__="3.8.0",
        __file__="triton/__init__.py",
        knobs=SimpleNamespace(runtime=runtime, compilation=compilation),
    )
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setattr(
        aot, "_is_direct_triton_installation", lambda origin: origin == triton.__file__
    )
    assert aot._triton_allows_aot()
    for target, name, value in [
        (runtime, "debug", True),
        (runtime.kernel_unload_hook, "calls", [object()]),
        (compilation, "listener", object()),
        (runtime.launch_exit_hook, "calls", [object()]),
        (triton, "__version__", "3.8.1"),
    ]:
        with monkeypatch.context() as changed:
            changed.setattr(target, name, value)
            assert not aot._triton_allows_aot()
    monkeypatch.setattr(aot, "_is_direct_triton_installation", lambda _: False)
    assert not aot._triton_allows_aot()
