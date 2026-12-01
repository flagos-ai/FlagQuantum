"""Public values and offline workers survive implementation relocation."""

from __future__ import annotations

import base64
import importlib
import json
import os
import pickle
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import get_origin, get_type_hints

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms import HamiltonianTerm, VQEResult
from flagquantum.compute.local import registry
from flagquantum.compute.local.contracts import MemorySnapshot
from flagquantum.compute.remote.packages import CloudBackendProfile, DeploymentPackage
from flagquantum.core.operators.registry import OperatorRegistry
from flagquantum.runtime.results.counts import PauliMeasurementPlan
from flagquantum.runtime.results.trajectories import MPSMonteCarloResult

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "path",
    (
        "flagquantum/lindblad/__init__.py",
        "flagquantum/operators/registry.py",
        "flagquantum/services/ground_state.py",
        "flagquantum/services/managed_simulator.py",
        "flagquantum/services/preflight.py",
        "flagquantum/services/synthesis.py",
        "flagquantum/simulation/lindblad.py",
        "flagquantum/simulation/lindblad_adjoint.py",
    ),
)
def test_service_and_evolution_public_locators(path: str) -> None:
    ledger = json.loads(
        (
            Path(__file__).parents[2]
            / "docs/development/migration/internal-forwarder-retirement.json"
        ).read_text()
    )
    row = next(row for row in ledger["retained_public"] if row["path"] == path)
    module_name = path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
    facade = importlib.import_module(module_name)
    owners = [
        importlib.import_module(
            owner.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        )
        for owner in row["owners"]
    ]
    for name in row["module_exports"]:
        value = getattr(facade, name)
        assert any(value is getattr(owner, name, None) for owner in owners), (
            path,
            name,
        )
        if get_origin(value) is not None:
            assert pickle.loads(pickle.dumps(value, protocol=4)) == value
        elif isinstance(value, type) or callable(value):
            assert pickle.loads(pickle.dumps(value, protocol=4)) is value
        if isinstance(value, type):
            get_type_hints(value)


def test_remote_public_serialization_locators() -> None:
    ledger = json.loads(
        (
            Path(__file__).parents[2]
            / "docs/development/migration/internal-forwarder-retirement.json"
        ).read_text()
    )
    entries = [
        row
        for row in ledger["retained_public"]
        if row["path"].startswith("flagquantum/remote/")
        and "realtime" not in row["path"]
    ]
    assert len(entries) == 20
    for row in entries:
        path = row["path"].removesuffix(".py").removesuffix("/__init__")
        facade = importlib.import_module(path.replace("/", "."))
        owners = [
            importlib.import_module(
                path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
            )
            for path in row["owners"]
        ]
        for name in row["module_exports"]:
            value = getattr(facade, name)
            assert any(value is getattr(owner, name, None) for owner in owners), (
                path,
                name,
            )
            if get_origin(value) is not None:
                assert pickle.loads(pickle.dumps(value, protocol=4)) == value
            elif isinstance(value, type) or callable(value):
                assert pickle.loads(pickle.dumps(value, protocol=4)) is value, (
                    path,
                    name,
                )
            if isinstance(value, type):
                get_type_hints(value)


@pytest.mark.parametrize(
    "child",
    (
        "research_capabilities",
        "research_execution",
        "research_options",
        "research_schemas",
    ),
)
def test_research_service_serialization_locators(child: str) -> None:
    historical = importlib.import_module("flagquantum.services." + child)
    canonical = importlib.import_module("flagquantum.algorithms.optimization._" + child)
    ledger = json.loads(
        (
            Path(__file__).parents[2]
            / "docs/development/migration/internal-forwarder-retirement.json"
        ).read_text()
    )
    entry = next(
        row
        for row in ledger["retained_public"]
        if row["path"] == "flagquantum/services/" + child + ".py"
    )
    for name in entry["module_exports"]:
        value = getattr(historical, name)
        assert value is getattr(canonical, name)
        assert value.__module__ == historical.__name__
        assert pickle.loads(pickle.dumps(value, protocol=4)) is value
        if isinstance(value, type):
            get_type_hints(value)


@pytest.mark.parametrize("child", ("active_space", "orbital_rotation", "problem"))
def test_documented_chemistry_model_locators_preserve_identity(child: str) -> None:
    historical = importlib.import_module(
        "flagquantum.algorithms.chemistry_domain." + child
    )
    canonical = importlib.import_module(
        "flagquantum.algorithms.chemistry.models." + child
    )
    parent = importlib.import_module("flagquantum.algorithms.chemistry_domain")
    assert getattr(parent, child) is historical
    ledger = json.loads(
        (
            Path(__file__).parents[2]
            / "docs/development/migration/internal-forwarder-retirement.json"
        ).read_text()
    )
    entry = next(
        row
        for row in ledger["retained_public"]
        if row["path"] == "flagquantum/algorithms/chemistry_domain/" + child + ".py"
    )
    for name in entry["module_exports"]:
        value = getattr(historical, name)
        assert value is getattr(canonical, name)
        assert value.__module__ == historical.__name__
        assert pickle.loads(pickle.dumps(value, protocol=4)) is value
        assert get_type_hints(value)


def test_relocated_registry_and_public_entry_share_provider_state(monkeypatch) -> None:
    provider = object()
    monkeypatch.setattr(registry, "_PLATFORMS", {"test": provider})
    assert registry.get_platform_runtime("test") is provider
    assert fq.compute.get_platform_runtime("test") is provider


def test_observable_pickle_keeps_its_public_identity_and_executes() -> None:
    observable = fq.X(0)
    payload = pickle.dumps(observable, protocol=4)
    assert b"flagquantum.observables" in payload
    assert b"flagquantum.core.operators" not in payload
    restored = pickle.loads(payload)
    assert type(restored) is fq.Observable
    circuit = fq.Circuit(1).h(0)
    result = fq.run(circuit, outputs=fq.expectation(restored))
    expectation = result.expectation()
    torch.testing.assert_close(expectation, torch.ones_like(expectation))


def test_platform_value_pickle_reads_through_the_original_module() -> None:
    value = MemorySnapshot(allocated_bytes=12, reserved_bytes=32)
    restored = pickle.loads(pickle.dumps(value, protocol=4))
    assert type(restored) is MemorySnapshot
    assert restored == value
    assert MemorySnapshot.__module__ == "flagquantum.compute.contracts"


@pytest.mark.parametrize(
    "cls",
    (
        fq.Observable,
        fq.OutputRequest,
        HamiltonianTerm,
        VQEResult,
        OperatorRegistry,
        CloudBackendProfile,
        DeploymentPackage,
        PauliMeasurementPlan,
        MPSMonteCarloResult,
    ),
)
def test_public_class_annotations_resolve_after_mixed_namespace_split(cls) -> None:
    assert get_type_hints(cls)


@pytest.mark.parametrize(
    "module",
    ("flagquantum.compute.realtime", "flagquantum.simulation.kernels.catalog"),
)
def test_metadata_and_protocol_imports_do_not_activate_compute(module: str) -> None:
    source = (
        "import importlib, sys; "
        f"importlib.import_module({module!r}); "
        "assert 'torch' not in sys.modules; "
        "assert 'triton' not in sys.modules; "
        "assert 'flagquantum.runtime' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", source], check=True, timeout=30)


def test_source_snapshot_runs_the_authoritative_worker_entrypoint(
    tmp_path: Path,
) -> None:
    from flagquantum.compute.remote.compute._managed_program import _source_archive

    _, compressed = _source_archive()
    archive = tmp_path / "source.tar.gz"
    archive.write_bytes(compressed)
    unpacked = tmp_path / "unpacked"
    with tarfile.open(archive) as bundle:
        bundle.extractall(unpacked, filter="data")
    script = tmp_path / "entry.py"
    script.write_text(
        "def main():\n"
        "    import flagquantum\n"
        "    return {'value': 7, 'package': flagquantum.__file__}\n",
        encoding="utf-8",
    )
    environment = dict(os.environ, PYTHONPATH=str(unpacked))
    for index, module in enumerate(("flagquantum.compute.remote.compute._worker",)):
        output = tmp_path / f"result-{index}.json"
        subprocess.run(
            [sys.executable, "-m", module, str(script), str(output), "compatibility"],
            cwd=tmp_path,
            env=environment,
            check=True,
            timeout=60,
        )
        result = json.loads(output.read_text())
        assert result["run_id"] == "compatibility"
        assert result["value"]["value"] == 7
        assert result["worker"] == {"requested_gpus": 0}
        assert Path(result["value"]["package"]).is_relative_to(unpacked)


def test_relocated_environment_still_installs_the_repository_checkout() -> None:
    root = Path(__file__).resolve().parents[2]
    recipe = root / "config/environments/environment.yml"
    editable = next(
        line.strip().removeprefix("- -e ")
        for line in recipe.read_text().splitlines()
        if line.strip().startswith("- -e ")
    )
    checkout, extras = editable.split("[", 1)
    assert (recipe.parent / checkout).resolve() == root
    assert extras == "dev,jax]"
    assert (root / "pyproject.toml").is_file()


@pytest.mark.parametrize(
    "domain", ("compute/realtime", "core", "compiler", "runtime", "simulation")
)
def test_relocated_realtime_keeps_its_dependency_and_consumer_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, domain: str
) -> None:
    from tools.architecture import check_architecture as checker

    package = tmp_path / "flagquantum"
    path = package / domain / "consumer.py"
    path.parent.mkdir(parents=True)
    source = (
        "from flagquantum.runtime.results import ExecutionResult\n"
        if domain == "compute/realtime"
        else "from flagquantum.compute.realtime.protocol import RPCHeader\n"
    )
    path.write_text(source)
    monkeypatch.setattr(checker, "ROOT", tmp_path)
    monkeypatch.setattr(checker, "PACKAGE", package)
    assert checker._realtime_dependency_errors(path)


def test_relocated_kernels_cannot_import_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.architecture import check_architecture as checker

    original = checker._imports
    target = checker.PACKAGE / "simulation/kernels/catalog/__init__.py"
    assert target.is_file()

    def with_forbidden_import(path: Path) -> tuple[tuple[str, str], ...]:
        imports = original(path)
        if path == target:
            return imports + (("flagquantum.runtime.results", "ExecutionResult"),)
        return imports

    monkeypatch.setattr(checker, "_imports", with_forbidden_import)
    assert any(
        "kernel imports forbidden layer" in error
        for error in checker.architecture_errors()
    )


@pytest.mark.parametrize(
    "historical,canonical,symbol",
    (
        (
            "flagquantum.remote.compute.jiuding",
            "flagquantum.compute.remote.compute.jiuding",
            "JiudingClient",
        ),
        (
            "flagquantum.noise.channels",
            "flagquantum.core.operators.channels",
            "KrausChannel",
        ),
        (
            "flagquantum.operators.superoperator",
            "flagquantum.core.operators.superoperator",
            "SuperOperator",
        ),
    ),
)
def test_standard_public_import_after_canonical_import_shares_identity(
    historical: str, canonical: str, symbol: str
) -> None:
    source = (
        "import importlib; "
        f"canonical = importlib.import_module({canonical!r}); "
        f"import {historical} as historical; "
        f"assert historical.{symbol} is canonical.{symbol}"
    )
    subprocess.run([sys.executable, "-c", source], check=True, timeout=30)


@pytest.mark.parametrize(
    "first",
    (
        "flagquantum.compiler.formats.translate",
        "flagquantum.compiler.translate",
    ),
    ids=("implementation-first", "published-first"),
)
def test_public_translate_remains_callable_after_submodule_import(first: str) -> None:
    source = f"""
import importlib
importlib.import_module({first!r})
import flagquantum as fq
import flagquantum.compiler as compiler
owner = importlib.import_module("flagquantum.compiler.formats.translate")
published = importlib.import_module("flagquantum.compiler.translate")
assert compiler.translate is owner.translate is published.translate
assert "qubit[2] q;" in compiler.translate(fq.Circuit(2).h(0).cx(0, 1))
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=30)


def test_internal_imports_are_absent_even_after_loading_their_replacements() -> None:
    source = """
import base64
import importlib
import sys
from pathlib import Path
import flagquantum
import tools
tools.__path__ = [str(Path(flagquantum.__file__).resolve().parents[1] / "tools")]
# A pre-existing editable installation must not resolve paths from another checkout.
sys.meta_path[:] = [finder for finder in sys.meta_path
                    if not getattr(finder, "__module__", "").startswith("__editable___flagquantum")]
pairs = (
    ('flagquantum.compiler._torch', 'flagquantum.compiler.frontends.torch'),
    ('flagquantum.compiler._hybrid', 'flagquantum.compiler.frontends._structured'),
    ('flagquantum.core._gate_methods', 'flagquantum.compiler.construction.gate_methods'),
    ('flagquantum.core._composition', 'flagquantum.compiler.construction.composition'),
    ('flagquantum.simulation.jax', 'flagquantum.simulation.numerics.jax'),
    ('flagquantum.kernels', 'flagquantum.simulation.kernels.catalog'),
    ('flagquantum.core.algebra', 'flagquantum.core.operators.pauli'),
    ('flagquantum.runtime.training_compilation', 'flagquantum.runtime.training.compilation'),
    ('tools.check_architecture', 'tools.architecture.check_architecture'),
)
for old, current in pairs:
    importlib.import_module(current)
    assert old not in sys.modules, old
    try:
        importlib.import_module(old)
    except ModuleNotFoundError as error:
        assert error.name == old, (old, error)
    else:
        raise AssertionError(f'retired internal import still resolves: {old}')
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=30)


def test_pickles_written_before_internal_retirement_still_execute() -> None:
    from flagquantum.runtime.evolution import LindbladPlan, run
    from flagquantum.simulation.dynamics.problem import CollapseOperator

    path = Path(__file__).parents[1] / "fixtures/structure/pre_retirement_pickles.json"
    fixtures = json.loads(path.read_text())["fixtures"]
    expected = {
        "MemorySnapshot": MemorySnapshot,
        "CollapseOperator": CollapseOperator,
        "LindbladPlan": LindbladPlan,
    }
    values = {}
    for row in fixtures:
        value = pickle.loads(base64.b64decode(row["pickle_base64"]))
        assert type(value) is expected[row["type"]]
        assert type(value).__module__ == row["module"]
        values[row["type"]] = value
    assert values["MemorySnapshot"].allocated_bytes == 12
    assert values["CollapseOperator"].rate == 0.2
    result = run(values["LindbladPlan"])
    torch.testing.assert_close(
        result.expectation(), torch.ones_like(result.expectation())
    )


def test_public_pickle_locators_do_not_forward_internal_helpers() -> None:
    import flagquantum.lindblad._plan as public_plan
    import flagquantum.observables as public_observables
    import flagquantum.simulation.lindblad_request as public_request

    assert public_plan.__all__ == ("LindbladPlan",)
    assert public_request.__all__ == ("CollapseOperator", "EvolutionValidationError")
    assert not hasattr(public_plan, "_decode_request")
    assert not hasattr(public_request, "_complex_tensor")
    assert not hasattr(public_observables, "_real_scalar")

    from flagquantum.runtime.audit import engine as audit_engine
    from flagquantum.simulation.mps.state import MPSState

    assert not hasattr(audit_engine, "_claim_evidence_type")
    assert not hasattr(audit_engine, "_release_capacity_evidence_errors")
    assert not hasattr(audit_engine, "_release_training_evidence_errors")
    assert not hasattr(MPSState, "_sample_indices")

    from flagquantum.runtime.distributed import context
    from flagquantum.runtime.executors.jax import common as jax_common
    from flagquantum.runtime.executors.statevector import planning

    assert not hasattr(context, "_resolve_local_world_size")
    assert not hasattr(context, "_node_count")
    assert not hasattr(context, "resolve_local_world_size")
    assert not hasattr(context, "resolve_node_count")
    assert not hasattr(jax_common, "node_count")
    assert not hasattr(planning, "_node_count")


_PUBLIC_ANNOTATION_CASES = json.loads(
    (
        Path(__file__).parents[1] / "fixtures/structure/public_class_annotations.json"
    ).read_text()
)["supported_classes"]


@pytest.mark.parametrize("reference", _PUBLIC_ANNOTATION_CASES)
def test_pre_retirement_public_class_field_annotations_still_resolve(
    reference: str,
) -> None:
    module, _, name = reference.rpartition(".")
    cls = getattr(importlib.import_module(module), name)
    assert cls.__module__ == module
    assert get_type_hints(cls)


def test_runtime_watchdog_reads_original_public_payload() -> None:
    import hashlib
    from types import FunctionType

    from flagquantum.runtime.observability.watchdog import (
        PhaseAwareWatchdog,
        ProgressSnapshot,
        StallDiagnosis,
    )

    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures/runtime_watchdog/original-public-types-v0.4.pickle.b64"
    )
    raw = base64.b64decode(fixture.read_text(encoding="ascii").strip(), validate=True)
    assert hashlib.sha256(raw).hexdigest() == (
        "6710083a60095a2e93e65c2cf1f789f2d99602ff1e82149714a407d0b3a48361"
    )
    values = pickle.loads(raw)
    assert len(values) == 21
    assert values[:3] == [ProgressSnapshot, StallDiagnosis, PhaseAwareWatchdog]
    for value in values:
        if isinstance(value, (type, FunctionType)):
            assert value.__module__ == "flagquantum.testing.watchdog"
    assert values[3] == ProgressSnapshot(1.0, "input", "read", 1, 100)
    assert values[4] == StallDiagnosis("stalled_input", "input", "read", "none", 0, 0)
    watchdog = values[5]
    assert type(watchdog) is PhaseAwareWatchdog
    assert vars(watchdog) == {
        "stall_seconds": 5,
        "bounded": {"compile": 30, "checkpoint": 45},
        "_first": values[3],
        "_last": ProgressSnapshot(3.0, "input", "read", 1, 100),
    }
    assert pickle.loads(pickle.dumps(values, protocol=5))[:3] == values[:3]
    diagnosis = values[6](ProgressSnapshot(10.0, "input", "read", 1, 100))
    assert type(diagnosis) is StallDiagnosis
    assert diagnosis == StallDiagnosis("stalled_input", "input", "read", "none", 0, 0)


def test_runtime_placement_counts_keep_optional_engines_cold() -> None:
    source = (
        "import sys; "
        "from flagquantum.runtime.distributed import placement; "
        "assert placement.resolve_local_world_size(4) == 2; "
        "assert placement.resolve_local_world_size(4, subgroup=True) == 4; "
        "assert placement.resolve_node_count(4, 2) == 2; "
        "assert 'torch' not in sys.modules; "
        "assert 'jax' not in sys.modules; "
        "assert 'flagquantum.compiler' not in sys.modules; "
        "assert 'flagquantum.runtime.planner' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-c", source],
        env=dict(os.environ, LOCAL_WORLD_SIZE="2", NPROC_PER_NODE="8"),
        check=True,
        timeout=30,
    )
