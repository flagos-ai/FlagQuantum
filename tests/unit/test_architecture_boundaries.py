import subprocess
import sys
from pathlib import Path

import pytest

from tools.architecture.check_architecture import (
    CONFIG,
    _approved_module_capture_import,
    _approved_training_compile_import,
    _imports_jax_executor,
    architecture_errors,
    eager_import_cycles,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("prefix", ("", "flagquantum."))
def test_module_capture_permission_is_one_frontend_entry(prefix):
    importer = "flagquantum/runtime/training/module.py"
    module = prefix + "compiler.frontends.torch._module_builder"
    assert _approved_module_capture_import(importer, module, "capture_module_builder")
    assert _approved_module_capture_import(importer, module, "CapturedModuleBuilder")
    assert not _approved_module_capture_import(importer, module, "unreviewed_entry")
    assert not _approved_module_capture_import(
        importer, prefix + "compiler", "module_builder"
    )
    assert not _approved_module_capture_import(
        importer, module + ".other", "capture_module_builder"
    )
    for other in (
        "flagquantum/runtime/executors/jax/kernel.py",
        "flagquantum/runtime/builder_compilation.py",
        "flagquantum/simulation/statevector/kernels.py",
    ):
        assert not _approved_module_capture_import(
            other, module, "capture_module_builder"
        )
    boundary = CONFIG["module_builder_capture_boundary"]
    assert (ROOT / boundary["approval"]).is_file()


def test_checked_architecture_boundaries_pass():
    assert architecture_errors() == ()


def test_core_boundary_rejects_current_layers_and_root_package_aliases(monkeypatch):
    import tools.architecture.check_architecture as checker

    original = checker._imports

    def with_reverse_imports(path):
        imports = original(path)
        if path == ROOT / "flagquantum/core/target_capabilities.py":
            return imports + (
                ("flagquantum.runtime.execution", "run"),
                ("flagquantum.compute.remote.jobs", "deploy_circuit"),
                ("flagquantum", "ecosystem"),
            )
        return imports

    monkeypatch.setattr(checker, "_imports", with_reverse_imports)
    errors = architecture_errors()
    for layer in (
        "flagquantum.runtime.execution",
        "flagquantum.compute.remote.jobs",
        "flagquantum.ecosystem",
    ):
        assert (
            f"flagquantum/core/target_capabilities.py: core imports forbidden layer {layer}"
            in errors
        )


@pytest.mark.parametrize("prefix", ("", "flagquantum."))
def test_training_compilation_permission_is_one_lifecycle_entry(prefix):
    importer = "flagquantum/runtime/training/__init__.py"
    module = prefix + "compiler.frontends.torch._training"
    assert _approved_training_compile_import(
        importer, module, "compile_training_callable"
    )
    assert not _approved_training_compile_import(importer, module, "unreviewed_entry")
    assert not _approved_training_compile_import(
        importer, prefix + "compiler", "training"
    )
    for other in (
        "flagquantum/runtime/training/module.py",
        "flagquantum/runtime/executors/statevector/training.py",
        "flagquantum/simulation/statevector/program.py",
    ):
        assert not _approved_training_compile_import(
            other, module, "compile_training_callable"
        )
    boundary = CONFIG["training_callable_compilation_boundary"]
    assert (ROOT / boundary["approval"]).is_file()


def test_package_check_enforces_the_training_compilation_exception(monkeypatch):
    import tools.architecture.check_architecture as checker

    original = checker._imports
    admitted_name = "compile_training_callable"

    def with_training(path):
        imports = original(path)
        if (
            path.relative_to(ROOT).as_posix()
            == "flagquantum/runtime/training/__init__.py"
        ):
            return imports + (("compiler.frontends.torch._training", admitted_name),)
        return imports

    monkeypatch.setattr(checker, "_imports", with_training)
    assert architecture_errors() == ()
    admitted_name = "unreviewed_entry"
    assert any(
        "training/__init__.py: new Runtime dependency on Compiler" in error
        for error in architecture_errors()
    )


@pytest.mark.parametrize(
    "importer,module,name,forbidden",
    (
        (
            "flagquantum/runtime/training/compilation.py",
            "flagquantum",
            "compiler",
            True,
        ),
        (
            "flagquantum/simulation/statevector/local.py",
            "compiler.frontends.torch._training",
            "compile_training_callable",
            True,
        ),
        (
            "flagquantum/simulation/statevector/local.py",
            "flagquantum",
            "compiler",
            True,
        ),
        (
            "flagquantum/simulation/statevector/local.py",
            "torch.compiler",
            "disable",
            False,
        ),
    ),
)
def test_compiler_permission_does_not_escape_through_root_aliases_or_simulation(
    monkeypatch,
    importer,
    module,
    name,
    forbidden,
):
    import tools.architecture.check_architecture as checker

    original = checker._imports

    def injected(path):
        imports = original(path)
        return (
            imports + ((module, name),)
            if path.relative_to(ROOT).as_posix() == importer
            else imports
        )

    monkeypatch.setattr(checker, "_imports", injected)
    errors = architecture_errors()
    assert bool(errors) is forbidden
    if forbidden:
        assert any(
            importer in error
            and "Compiler" in error
            or importer in error
            and "forbidden layer" in error
            for error in errors
        )


def test_package_check_enforces_the_capture_exception(monkeypatch):
    import tools.architecture.check_architecture as checker

    original = checker._imports
    admitted_name = "capture_module_builder"

    def with_capture(path):
        imports = original(path)
        if (
            path.relative_to(ROOT).as_posix()
            == "flagquantum/runtime/training/module.py"
        ):
            return imports + (
                ("compiler.frontends.torch._module_builder", admitted_name),
            )
        return imports

    monkeypatch.setattr(checker, "_imports", with_capture)
    assert architecture_errors() == ()
    admitted_name = "unreviewed_entry"
    assert any(
        "module.py: new Runtime dependency on Compiler" in error
        for error in architecture_errors()
    )


def test_eager_import_cycle_is_rejected_but_delayed_references_are_allowed(tmp_path):
    package = tmp_path / "flagquantum"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "first.py").write_text(
        "from flagquantum import second\n", encoding="utf-8"
    )
    (package / "second.py").write_text(
        "from flagquantum import first\n", encoding="utf-8"
    )
    (package / "delayed.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from flagquantum import first\n"
        "def load():\n"
        "    from flagquantum import first\n",
        encoding="utf-8",
    )

    assert eager_import_cycles(package) == (
        ("flagquantum.first", "flagquantum.second"),
    )


@pytest.mark.parametrize(
    "source",
    (
        "from ..jax import plan\n",
        "from flagquantum.runtime.executors.jax import plan\n",
        "from flagquantum.runtime.executors import jax\n",
    ),
)
def test_non_jax_backend_import_check_resolves_relative_and_absolute_imports(
    monkeypatch, tmp_path, source
):
    path = tmp_path / "flagquantum/runtime/executors/mps/example.py"
    path.parent.mkdir(parents=True)
    path.write_text(source, encoding="utf-8")

    import tools.architecture.check_architecture as check_architecture

    monkeypatch.setattr(check_architecture, "ROOT", tmp_path)
    assert _imports_jax_executor(path)


def test_top_level_package_layout_is_explicitly_frozen():
    allowed = set(CONFIG["package_layout"]["allowed_top_level_directories"])
    assert allowed == {
        "algorithms",
        "compiler",
        "compute",
        "core",
        "drawer",
        "ecosystem",
        "experimental",
        "qec",
        "runtime",
        "simulation",
        "synth",
        "twin",
    }


def test_stable_root_import_is_lazy_and_does_not_initialize_runtimes():
    code = """
import sys
import flagquantum
forbidden = ('flagquantum.runtime_stack', 'flagquantum.deployment', 'flagquantum.drawer', 'jax', 'jaxlib')
assert not any(name.startswith(forbidden) for name in sys.modules), sorted(sys.modules)
# The public surface is snapshot-governed in public_api_v1.json. Keep this
# guard as a coarse emergency ceiling without contradicting that snapshot.
assert len(flagquantum.__all__) <= 64
assert 'flagquantum.api' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_kernel_package_import_is_lazy_and_does_not_initialize_optional_runtimes():
    code = """
import sys
import flagquantum.simulation.kernels
import flagquantum.simulation.kernels.triton
forbidden = ('triton', 'torch_fl')
assert not any(name.startswith(forbidden) for name in sys.modules), sorted(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_stable_api_preserves_behavior_without_v01_device_surface():
    import flagquantum as fq

    circuit = fq.Circuit(2).h(0).cx(0, 1)
    assert circuit.state().shape[-1] == 4
    assert not hasattr(fq, "DistributedQuantumDevice")


def test_dependency_graph_and_architecture_policy_are_checked_in():
    graph = (ROOT / "docs" / "architecture" / "ARCHITECTURE_DEPENDENCIES.md").read_text(
        encoding="utf-8"
    )
    policy = (ROOT / "config/architecture.toml").read_text(encoding="utf-8")

    assert "flowchart TD" in graph
    assert "Executors emit backend-neutral" in graph
    assert "legacy_exceptions" not in policy
    assert "[legacy_subsystems.v01_dtensor_device]" not in policy
