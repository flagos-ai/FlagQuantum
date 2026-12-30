from __future__ import annotations

import dataclasses
import inspect
import json
from pathlib import Path
from typing import get_args

import pytest

import flagquantum as fq

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "public_api_v1.json"
CANDIDATE = ROOT / "contracts" / "public-api-v1-candidate.json"
BASELINE = ROOT / "contracts" / "public-api-v0.2-baseline.json"
EXECUTION_OPTIONS = ROOT / "contracts" / "execution-options-v1-candidate.json"
EXECUTION_PLAN = ROOT / "contracts" / "execution-plan-v1-candidate.json"
MODULE_TRAINING = ROOT / "contracts" / "module-training-v1-candidate.json"
ERRORS_MODULE = ROOT / "contracts" / "errors-module-boundary-v1-candidate.json"
EXTENSION_PROTOCOL = ROOT / "contracts" / "extension-protocol-v1-candidate.json"
REMOTE_JOBS = ROOT / "contracts" / "remote-jobs-v1-candidate.json"
OBSERVABLE_OUTPUTS = ROOT / "contracts" / "observable-outputs-v1-candidate.json"
TWIN = ROOT / "contracts" / "twin-v1-candidate.json"
GRADIENT = ROOT / "contracts" / "gradient-api-v1-candidate.json"
OPENQASM_IMPORT = ROOT / "contracts" / "openqasm-import-v1-candidate.json"
DISTRIBUTED_SCOPE = ROOT / "contracts" / "distributed-scope-v1-candidate.json"


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _classified_symbols(candidate: dict[str, object]) -> list[str]:
    stable_core = candidate["stable_core"]
    assert isinstance(stable_core, dict)
    symbols = list(stable_core["retain"])
    for section_name in ("stable_extensions", "experimental"):
        sections = candidate[section_name]
        assert isinstance(sections, list)
        for section in sections:
            assert isinstance(section, dict)
            symbols.extend(section["symbols"])
    removals = candidate["remove_before_public"]
    assert isinstance(removals, list)
    symbols.extend(removals)
    return symbols


def test_candidate_classifies_every_historical_stable_export_exactly_once() -> None:
    baseline = _load(BASELINE)
    candidate = _load(CANDIDATE)
    exports = baseline["exports"]
    assert isinstance(exports, dict)

    classified = _classified_symbols(candidate)

    assert len(classified) == len(set(classified))
    options_contract = _load(EXECUTION_OPTIONS)
    authorized_additions = (
        {options_contract["root_addition"]}
        if options_contract["root_manifest_authorized"] is True
        else set()
    )
    plan_contract = _load(EXECUTION_PLAN)
    if plan_contract["root_manifest_authorized"] is True:
        authorized_additions.add(plan_contract["root_addition"])
    module_training_contract = _load(MODULE_TRAINING)
    stable_extension = module_training_contract["stable_extension"]
    assert isinstance(stable_extension, dict)
    if module_training_contract["implementation_authorized"] is True:
        authorized_additions.update(stable_extension["additions"])
    errors_module_contract = _load(ERRORS_MODULE)
    errors_extension = errors_module_contract["stable_extension"]
    assert isinstance(errors_extension, dict)
    if errors_module_contract["implementation_authorized"] is True:
        authorized_additions.update(errors_extension["additions"])
    pre_public_renames = candidate["pre_public_renames"]
    assert isinstance(pre_public_renames, dict)
    authorized_additions.update(
        replacement.rsplit(".", 1)[-1] for replacement in pre_public_renames.values()
    )
    extension_contract = _load(EXTENSION_PROTOCOL)
    if extension_contract["implementation_authorized"] is True:
        if extension_contract["root_manifest_change"] is True:
            authorized_additions.update(extension_contract["root_additions"])
        for extension in extension_contract["stable_extensions"]:
            authorized_additions.update(extension["additions"])
    observable_outputs = _load(OBSERVABLE_OUTPUTS)
    authorized_additions.update(observable_outputs["root_additions"])
    jobs_contract = _load(REMOTE_JOBS)
    if jobs_contract["implementation_authorized"] is True:
        authorized_additions.update(jobs_contract["root_additions"])
    authorized_additions.update(candidate.get("approved_namespace_additions", ()))
    twin_contract = _load(TWIN)
    if twin_contract["implementation_authorized"] is True:
        authorized_additions.add(twin_contract["root_addition"])
    gradient_contract = _load(GRADIENT)
    if gradient_contract["implementation_authorized"] is True:
        authorized_additions.update(gradient_contract["root_additions"])
    openqasm_import_contract = _load(OPENQASM_IMPORT)
    if openqasm_import_contract["implementation_authorized"] is True:
        authorized_additions.update(openqasm_import_contract["root_additions"])
    experiment = _load(ROOT / "contracts" / "experiment-file-v1-candidate.json")
    if experiment["implementation_authorized"] is True:
        authorized_additions.update(experiment["root_additions"])
    distributed_scope = _load(DISTRIBUTED_SCOPE)
    if distributed_scope["implementation_authorized"] is True:
        authorized_additions.update(distributed_scope["root_additions"])
    register_contract = json.loads(
        (ROOT / "contracts/register-circuit-v1-candidate.json").read_text()
    )
    assert register_contract["root_additions"] == ["Register"]
    authorized_additions.update(register_contract["root_additions"])
    spins = json.loads(
        (ROOT / "contracts/qudit-observables-v1-candidate.json").read_text()
    )
    assert spins["root_additions"] == ["Sx", "Sy", "Sz"]
    authorized_additions.update(spins["root_additions"])
    assert set(classified) == set(exports) | authorized_additions


def test_pre_public_renames_have_one_stable_destination() -> None:
    candidate = _load(CANDIDATE)
    pre_public_renames = candidate["pre_public_renames"]
    assert isinstance(pre_public_renames, dict)
    stable_extensions = {
        f"{section['namespace']}.{symbol}"
        for section in candidate["stable_extensions"]
        for symbol in section["symbols"]
    }

    assert set(pre_public_renames) <= set(candidate["remove_before_public"])
    root_exports = {
        f"flagquantum.{symbol}" for symbol in candidate["stable_core"]["retain"]
    }
    assert set(pre_public_renames.values()) <= stable_extensions | root_exports


def test_current_manifest_is_the_implemented_stable_core() -> None:
    manifest = _load(MANIFEST)
    candidate = _load(CANDIDATE)
    stable_core = candidate["stable_core"]
    assert isinstance(stable_core, dict)

    assert set(manifest["stable_exports"]) == set(stable_core["retain"])
    assert not set(stable_core["planned_additions"]) & set(manifest["stable_exports"])
    assert set(fq.__all__) == set(manifest["stable_exports"])


def test_migrated_exports_are_not_discoverable_at_root() -> None:
    candidate = _load(CANDIDATE)
    migrated = {
        symbol
        for section_name in ("stable_extensions", "experimental")
        for section in candidate[section_name]
        for symbol in section["symbols"]
    }
    migrated.update(candidate["remove_before_public"])

    assert migrated.isdisjoint(dir(fq))


def test_non_root_exports_are_not_accessible_at_root() -> None:
    candidate = _load(CANDIDATE)
    replacements = {
        symbol
        for section_name in ("stable_extensions", "experimental")
        for section in candidate[section_name]
        for symbol in section["symbols"]
    }
    removals = set(candidate["remove_before_public"])
    module_training_contract = _load(MODULE_TRAINING)
    stable_extension = module_training_contract["stable_extension"]
    assert isinstance(stable_extension, dict)
    new_namespace_only = set(stable_extension["new_namespace_only"])
    errors_module_contract = _load(ERRORS_MODULE)
    errors_extension = errors_module_contract["stable_extension"]
    assert isinstance(errors_extension, dict)
    new_namespace_only.update(errors_extension["new_namespace_only"])
    extension_contract = _load(EXTENSION_PROTOCOL)
    for extension in extension_contract["stable_extensions"]:
        new_namespace_only.update(extension["new_namespace_only"])
    pre_public_renames = candidate["pre_public_renames"]
    assert isinstance(pre_public_renames, dict)
    new_namespace_only.update(
        replacement.rsplit(".", 1)[-1] for replacement in pre_public_renames.values()
    )
    new_namespace_only.difference_update(candidate["stable_core"]["retain"])

    for name in sorted(replacements | removals | new_namespace_only):
        with pytest.raises(AttributeError):
            getattr(fq, name)


def test_candidate_stable_core_stays_within_reviewed_root_budget() -> None:
    candidate = _load(CANDIDATE)
    stable_core = candidate["stable_core"]
    rules = candidate["rules"]
    assert isinstance(stable_core, dict)
    assert isinstance(rules, dict)

    final_core = set(stable_core["retain"]) | set(stable_core["planned_additions"])

    jobs_contract = _load(REMOTE_JOBS)
    assert jobs_contract["implementation_authorized"] is True
    assert set(jobs_contract["root_additions"]) == {"submit", "restore_job"}
    assert set(jobs_contract["root_additions"]) <= final_core
    twin_contract = _load(TWIN)
    assert twin_contract["root_manifest_authorized"] is True
    assert twin_contract["root_addition"] in final_core
    gradient_contract = _load(GRADIENT)
    assert gradient_contract["implementation_authorized"] is True
    assert set(gradient_contract["root_additions"]) == {
        "gradient",
        "jacobian",
        "jvp",
        "vjp",
    }
    assert set(gradient_contract["root_additions"]) <= final_core
    openqasm_import_contract = _load(OPENQASM_IMPORT)
    assert openqasm_import_contract["implementation_authorized"] is True
    assert set(openqasm_import_contract["root_additions"]) == {"from_openqasm"}
    assert set(openqasm_import_contract["root_additions"]) <= final_core
    experiment = _load(ROOT / "contracts/experiment-file-v1-candidate.json")
    assert experiment["implementation_authorized"] is True
    assert set(experiment["root_additions"]) == {"save", "load"}
    assert set(experiment["root_additions"]) <= final_core
    distributed_scope = _load(DISTRIBUTED_SCOPE)
    assert distributed_scope["implementation_authorized"] is True
    assert set(distributed_scope["root_additions"]) == {"distributed"}
    assert set(distributed_scope["root_additions"]) <= final_core
    dynamics = _load(ROOT / "contracts/dynamics-dqme-v1.json")
    assert dynamics["root_addition"] == "dynamics"
    assert "dynamics" in final_core
    assert {
        "Register",
        "Sx",
        "Sy",
        "Sz",
        "Sm",
        "Sp",
        "boson",
        "fermion",
        "states",
    } <= final_core
    assert len(final_core) == 54
    assert len(final_core) <= rules["root_export_budget"]
    assert {"Circuit", "Module", "ExecutionOptions", "ExecutionPlan"} <= final_core
    assert {"plan", "run", "train", "ExecutionResult", "TrainingResult"} <= final_core


def test_twin_candidate_protects_public_method_signatures() -> None:
    contract = _load(TWIN)
    signatures = contract["public_method_signatures"]
    assert isinstance(signatures, dict)

    actual = {}
    for qualified_name in signatures:
        class_name, method_name = qualified_name.split(".", 1)
        class_object = getattr(fq.twin, class_name)
        actual[qualified_name] = str(
            inspect.signature(getattr(class_object, method_name))
        )

    assert actual == signatures


def test_twin_candidate_protects_public_function_signatures() -> None:
    contract = _load(TWIN)
    signatures = contract["public_signatures"]
    assert isinstance(signatures, dict)

    actual = {
        name: str(inspect.signature(getattr(fq.twin, name))) for name in signatures
    }

    assert actual == signatures


def test_twin_candidate_protects_public_class_signatures() -> None:
    contract = _load(TWIN)
    signatures = contract["public_class_signatures"]
    assert isinstance(signatures, dict)

    actual = {
        name: str(inspect.signature(getattr(fq.twin, name))) for name in signatures
    }

    assert actual == signatures


def test_twin_candidate_protects_namespace_dataclasses_and_schemas() -> None:
    contract = _load(TWIN)
    assert tuple(fq.twin.__all__) == tuple(contract["public_symbols"])

    expected_fields = contract["public_dataclass_fields"]
    expected_properties = contract["public_properties"]
    expected_schemas = contract["public_schema_defaults"]
    assert isinstance(expected_fields, dict)
    assert isinstance(expected_properties, dict)
    assert isinstance(expected_schemas, dict)

    for class_name, field_names in expected_fields.items():
        class_object = getattr(fq.twin, class_name)
        assert dataclasses.is_dataclass(class_object)
        assert class_object.__dataclass_params__.frozen is True
        fields = dataclasses.fields(class_object)
        assert [field.name for field in fields] == field_names
        if class_name in expected_schemas:
            schema = next(field for field in fields if field.name == "schema")
            assert schema.default == expected_schemas[class_name]

    actual_properties = {}
    for class_name in expected_properties:
        class_object = getattr(fq.twin, class_name)
        actual_properties[class_name] = sorted(
            name
            for name, value in inspect.getmembers(class_object)
            if not name.startswith("_") and isinstance(value, property)
        )
    assert actual_properties == expected_properties


def test_twin_candidate_protects_status_values_and_construction_boundary() -> None:
    contract = _load(TWIN)
    literal_values = contract["public_literal_values"]
    assert isinstance(literal_values, dict)
    assert (
        list(get_args(fq.twin.TwinEvidenceStatus))
        == literal_values["TwinEvidenceStatus"]
    )

    removed = contract["removed_before_freeze"]
    assert isinstance(removed, list)
    for qualified_name in removed:
        class_name, method_name = qualified_name.split(".", 1)
        assert not hasattr(getattr(fq.twin, class_name), method_name)


def test_candidate_records_approval_but_is_not_yet_frozen() -> None:
    candidate = _load(CANDIDATE)
    rules = candidate["rules"]
    approval = candidate["approval"]
    assert isinstance(rules, dict)
    assert isinstance(approval, dict)

    assert candidate["status"] == "approved"
    assert approval["scope"] == "Stable Core disposition and namespace migration"
    assert rules["breaking_changes_require_approved_proposal"] is True
    assert rules["candidate_is_frozen_contract"] is False
