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
from typing import get_type_hints

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms import HamiltonianTerm, VQEResult
from flagquantum.compute.local import registry
from flagquantum.compute.local.contracts import MemorySnapshot
from flagquantum.compute.remote.package import CloudBackendProfile, DeploymentPackage
from flagquantum.core.operators.registry import OperatorRegistry
from flagquantum.runtime.results.counts import PauliMeasurementPlan
from flagquantum.runtime.results.trajectories import MPSMonteCarloResult
from tests._reference_dependencies import unavailable_reference

pytestmark = pytest.mark.unit


_CUTOVER = json.loads(
    (
        Path(__file__).parents[2] / "contracts/post-1084-namespace-cutover.json"
    ).read_text()
)["module_replacements"]
_SIMULATION_CUTOVER = json.loads(
    (
        Path(__file__).parents[2] / "contracts/simulation-namespace-cutover.json"
    ).read_text()
)["module_replacements"]
_CUTOVER.update(_SIMULATION_CUTOVER)


@pytest.mark.parametrize("historical,owners", tuple(_CUTOVER.items()))
def test_removed_namespace_stays_unavailable_after_importing_owners(
    historical: str, owners: list[str]
) -> None:
    for owner in owners:
        if owner == "flagquantum_validation":
            continue
        importlib.import_module(owner)
    with pytest.raises(ModuleNotFoundError) as error:
        importlib.import_module(historical)
    assert historical == error.value.name or historical.startswith(
        error.value.name + "."
    )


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


@pytest.mark.parametrize(
    "historical,owner,name",
    (
        ("artifacts.operand_array", "operands.operand_array", "OperandArray"),
        ("artifacts.operand_identity", "operands.operand_identity", "OperandIdentity"),
        ("artifacts.phase_angle", "operands.phase_angle", "PhaseAngle128"),
        (
            "formats.legacy_component_library",
            "formats.component_library.library",
            "ComponentLibrary",
        ),
        ("resource_reporting", "resource_analysis.reporting", "resource_model_report"),
    ),
)
def test_compiler_owner_relocations_preserve_published_identity(
    historical: str, owner: str, name: str
) -> None:
    if name == "ComponentLibrary":
        try:
            importlib.import_module("numpy")
        except ModuleNotFoundError as error:
            if error.name != "numpy":
                raise
            unavailable_reference(error)
    published = importlib.import_module(f"flagquantum.compiler.{historical}")
    canonical = importlib.import_module(f"flagquantum.compiler.{owner}")
    value = getattr(published, name)
    assert value is getattr(canonical, name)
    assert value.__module__ == published.__name__
    assert pickle.loads(pickle.dumps(value, protocol=4)) is value
    if name == "OperandArray":
        assert get_type_hints(value)["_owner"]


@pytest.mark.parametrize(
    "historical,owner,name",
    (
        ("_artifacts", "artifacts.program.v1", "ProgramArtifact"),
        ("_artifacts", "artifacts.program.v2", "ProgramArtifactV2"),
        ("_artifacts", "artifacts.program.v3", "ProgramArtifactV3"),
        ("_artifacts", "artifacts.program.binding", "CircuitArtifactBindingResult"),
        (
            "_compilation_evidence",
            "artifacts.compilation._v1",
            "CompilationEvidenceBundle",
        ),
        (
            "_compilation_evidence_v2",
            "artifacts.compilation._v2",
            "CompilationEvidenceBundleV2",
        ),
        (
            "_compilation_evidence_v3",
            "artifacts.compilation._v3",
            "PhysicalPlanEvidenceV3",
        ),
        (
            "_compilation_evidence_v4",
            "artifacts.compilation._v4",
            "CompilationEvidenceBundleV4",
        ),
        ("target_capabilities", "targets.model", "TargetCapabilitySnapshot"),
    ),
)
def test_core_contract_relocations_preserve_published_identity(
    historical: str, owner: str, name: str
) -> None:
    legacy = importlib.import_module(f"flagquantum.core.{historical}")
    current = importlib.import_module(f"flagquantum.core.{owner}")
    value = getattr(legacy, name)
    assert value is getattr(current, name)
    assert value.__module__ == legacy.__name__
    assert pickle.loads(pickle.dumps(value, protocol=4)) is value
    assert get_type_hints(value)


@pytest.mark.parametrize(
    "module,class_name",
    (
        ("cobyla", "CobylaOptimizer"),
        ("nelder_mead", "NelderMeadOptimizer"),
        ("spsa", "SPSAOptimizer"),
    ),
)
def test_classical_optimizer_relocation_preserves_public_pickle(
    module: str, class_name: str
) -> None:
    namespace = importlib.import_module("flagquantum.algorithms")
    published = importlib.import_module(f"flagquantum.algorithms.{module}")
    canonical = importlib.import_module(
        f"flagquantum.algorithms.optimization.classical.{module}"
    )
    optimizer = getattr(canonical, class_name)
    assert getattr(namespace, class_name) is getattr(published, class_name) is optimizer
    assert optimizer.__module__ == published.__name__
    assert pickle.loads(pickle.dumps(optimizer, protocol=4)) is optimizer


def test_relocated_registry_and_public_entry_share_provider_state(monkeypatch) -> None:
    provider = object()
    monkeypatch.setattr(registry, "_PLATFORMS", {"test": provider})
    assert registry.get_platform_runtime("test") is provider
    assert fq.compute.get_platform_runtime("test") is provider


def test_observable_pickle_keeps_its_public_identity_and_executes() -> None:
    observable = fq.X(0)
    payload = pickle.dumps(observable, protocol=4)
    assert b"flagquantum.core.operators.observable" in payload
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
    ('flagquantum.compiler._hybrid', 'flagquantum.compiler.frontends.structured'),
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


def test_historical_pickles_observe_the_namespace_cutover() -> None:
    path = Path(__file__).parents[1] / "fixtures/structure/pre_retirement_pickles.json"
    fixtures = json.loads(path.read_text())["fixtures"]
    expected = {"MemorySnapshot": MemorySnapshot}
    values = {}
    for row in fixtures:
        payload = base64.b64decode(row["pickle_base64"])
        if row["module"] in _CUTOVER:
            with pytest.raises(ModuleNotFoundError):
                pickle.loads(payload)
            continue
        value = pickle.loads(payload)
        assert type(value) is expected[row["type"]]
        assert type(value).__module__ == row["module"]
        values[row["type"]] = value
    assert values["MemorySnapshot"].allocated_bytes == 12


@pytest.mark.parametrize(
    "owner,names",
    (
        (
            "flagquantum.simulation.dynamics.lindblad.evolution",
            (
                "EvolutionPlan",
                "EvolutionResult",
                "amplitude_damping",
                "evolve_density_matrix",
                "plan_density_matrix_evolution",
            ),
        ),
        ("flagquantum.simulation.dynamics.lindblad.adjoint", ("adjoint_gradient",)),
        (
            "flagquantum.simulation.dynamics.problem",
            ("CollapseOperator", "EvolutionValidationError"),
        ),
        (
            "flagquantum.simulation.numerics.matrix_free.hamiltonian",
            ("PauliSum", "PauliSumTerm"),
        ),
    ),
)
def test_simulation_cutover_writes_pickle_at_canonical_owners(
    owner: str, names: tuple[str, ...]
) -> None:
    import flagquantum.simulation as simulation

    for name in names:
        definition = getattr(importlib.import_module(owner), name)
        assert definition.__module__ == owner
        assert pickle.loads(pickle.dumps(definition, protocol=4)) is definition
        if name in simulation.__all__:
            assert getattr(simulation, name) is definition


def test_simulation_dynamics_aliases_and_new_collapse_pickle() -> None:
    import flagquantum.simulation as simulation

    assert simulation.lindblad is importlib.import_module(
        "flagquantum.simulation.dynamics.lindblad"
    )
    for name in simulation.lindblad.__all__:
        assert getattr(simulation.lindblad, name) is getattr(simulation, name)
    assert simulation.lindblad_adjoint is importlib.import_module(
        "flagquantum.simulation.dynamics.lindblad.adjoint"
    )
    operator = simulation.amplitude_damping(0.2, 0)
    current = pickle.dumps(operator, protocol=4)
    assert b"flagquantum.simulation.dynamics.problem" in current
    restored = pickle.loads(current)
    assert type(restored) is simulation.CollapseOperator
    assert restored == operator


def test_public_owners_do_not_forward_internal_helpers() -> None:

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
    owners = _CUTOVER.get(module, [module])
    candidates = tuple(importlib.import_module(owner) for owner in owners)
    matches = [
        getattr(candidate, name) for candidate in candidates if hasattr(candidate, name)
    ]
    assert matches, reference
    cls = matches[0]
    if module in _CUTOVER:
        assert cls.__module__ not in _CUTOVER
    else:
        assert cls.__module__ == module
    assert get_type_hints(cls)


def test_runtime_watchdog_writes_pickle_at_the_current_owner() -> None:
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
    with pytest.raises(ModuleNotFoundError, match="flagquantum.testing"):
        pickle.loads(raw)

    record = ProgressSnapshot(1.0, "input", "read", 1, 100)
    diagnosis = StallDiagnosis("stalled_input", "input", "read", "none", 0, 0)
    values = (PhaseAwareWatchdog, ProgressSnapshot, StallDiagnosis, record, diagnosis)
    current = pickle.dumps(values, protocol=5)
    assert b"flagquantum.runtime.observability.watchdog" in current
    assert pickle.loads(current) == values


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
