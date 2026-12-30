#!/usr/bin/env python3
"""Validate the implemented Stable Core against the migration baseline.

The v0.2 baseline remains an immutable audit record of the historical surface.
The current manifest selects the retained subset while the final frozen
contract is still being built. Updating either artifact requires an explicitly
authorized API review; neither may be regenerated merely to make CI pass.

The presence and type of ``fq.__version__`` remain part of the stable surface,
but its release-specific literal is intentionally not compared with the v0.2
value. Package metadata and runtime version identity derive from the same source
in ``flagquantum.version`` and are verified by the distribution checks.
"""

from __future__ import annotations

import sys as _entry_sys
from pathlib import Path as _EntryPath

if __package__ in (None, ""):
    _entry_sys.path.insert(0, str(_EntryPath(__file__).resolve().parents[2]))


import argparse
import dataclasses
import difflib
import hashlib
import inspect
import json
import re
from enum import Enum
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "public_api_v1.json"
BASELINE = ROOT / "contracts" / "public-api-v0.2-baseline.json"
NAMESPACE_CUTOVER = ROOT / "contracts" / "post-1084-namespace-cutover.json"
EXECUTION_OPTIONS_CONTRACT = ROOT / "contracts" / "execution-options-v1-candidate.json"
EXECUTION_PLAN_CONTRACT = ROOT / "contracts" / "execution-plan-v1-candidate.json"
EXECUTION_RESULT_CONTRACT = ROOT / "contracts" / "execution-result-v1-candidate.json"
MODULE_TRAINING_CONTRACT = ROOT / "contracts" / "module-training-v1-candidate.json"
ERRORS_MODULE_CONTRACT = ROOT / "contracts" / "errors-module-boundary-v1-candidate.json"
EXTENSION_PROTOCOL_CONTRACT = (
    ROOT / "contracts" / "extension-protocol-v1-candidate.json"
)
OBSERVABLE_OUTPUTS_CONTRACT = (
    ROOT / "contracts" / "observable-outputs-v1-candidate.json"
)
TWIN_CONTRACT = ROOT / "contracts" / "twin-v1-candidate.json"
GRADIENT_CONTRACT = ROOT / "contracts" / "gradient-api-v1-candidate.json"
OPENQASM_IMPORT_CONTRACT = ROOT / "contracts" / "openqasm-import-v1-candidate.json"
EXPERIMENT_CONTRACT = ROOT / "contracts" / "experiment-file-v1-candidate.json"
INITIAL_STATE_CONTRACT = (
    ROOT / "contracts" / "execution-initial-state-v1-candidate.json"
)
RUNTIME_INPUTS_CONTRACT = ROOT / "contracts/execution-runtime-inputs-v1-candidate.json"
DISTRIBUTED_SCOPE_CONTRACT = ROOT / "contracts" / "distributed-scope-v1-candidate.json"
ADDRESS = re.compile(r"0x[0-9a-fA-F]+")


def qualified_name(value: Any) -> str:
    module = getattr(value, "__module__", type(value).__module__)
    name = getattr(value, "__qualname__", type(value).__qualname__)
    return f"{module}.{name}"


def annotation_text(annotation: Any) -> str | None:
    if annotation is inspect.Parameter.empty:
        return None
    if isinstance(annotation, str):
        return annotation
    return inspect.formatannotation(annotation)


def stable_value(value: Any) -> object:
    if value is inspect.Parameter.empty or value is dataclasses.MISSING:
        return {"kind": "missing"}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"kind": "literal", "value": value}
    if isinstance(value, Enum):
        return {
            "kind": "enum",
            "type": qualified_name(type(value)),
            "name": value.name,
        }
    if isinstance(value, (tuple, list)):
        return {
            "kind": type(value).__name__,
            "items": [stable_value(item) for item in value],
        }
    if isinstance(value, dict):
        return {
            "kind": "mapping",
            "items": [
                [str(key), stable_value(item)]
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            ],
        }
    return {
        "kind": "object",
        "type": qualified_name(type(value)),
        "repr": ADDRESS.sub("<address>", repr(value)),
    }


def signature_record(value: Any) -> dict[str, object] | None:
    try:
        signature = inspect.signature(value, eval_str=False)
    except (TypeError, ValueError):
        return None
    return {
        "parameters": [
            {
                "name": parameter.name,
                "kind": parameter.kind.name,
                "annotation": annotation_text(parameter.annotation),
                "default": stable_value(parameter.default),
            }
            for parameter in signature.parameters.values()
        ],
        "return": annotation_text(signature.return_annotation),
    }


def dataclass_record(value: type[Any]) -> list[dict[str, object]] | None:
    if not dataclasses.is_dataclass(value):
        return None
    fields = []
    for field in dataclasses.fields(value):
        default_factory: object = {"kind": "missing"}
        if field.default_factory is not dataclasses.MISSING:
            default_factory = {
                "kind": "factory",
                "value": qualified_name(field.default_factory),
            }
        fields.append(
            {
                "name": field.name,
                "type": annotation_text(field.type),
                "default": stable_value(field.default),
                "default_factory": default_factory,
                "init": field.init,
                "keyword_only": field.kw_only,
            }
        )
    parameters = getattr(value, "__dataclass_params__")
    return [
        {
            "class_frozen": bool(parameters.frozen),
            "class_order": bool(parameters.order),
        },
        *fields,
    ]


def describe(value: Any) -> dict[str, object]:
    if isinstance(value, ModuleType):
        return {"kind": "module", "module": value.__name__}
    if inspect.isclass(value):
        record: dict[str, object] = {
            "kind": "class",
            "qualified_name": qualified_name(value),
            "constructor": signature_record(value),
        }
        dataclass_fields = dataclass_record(value)
        if dataclass_fields is not None:
            record["dataclass"] = dataclass_fields
        if issubclass(value, Enum):
            record["enum_members"] = [item.name for item in value]
        return record
    if callable(value):
        return {
            "kind": "callable",
            "qualified_name": qualified_name(value),
            "signature": signature_record(value),
        }
    return {
        "kind": "value",
        "qualified_type": qualified_name(type(value)),
        "value": stable_value(value),
    }


def generate() -> dict[str, object]:
    import flagquantum as fq

    manifest = json.loads(MANIFEST.read_bytes())
    names = manifest["stable_exports"]
    return {
        "stable_exports": list(names),
        "exports": {name: describe(getattr(fq, name)) for name in names},
    }


def render(payload: dict[str, object]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def validate() -> tuple[str, ...]:
    import flagquantum as fq

    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    options_contract = json.loads(
        EXECUTION_OPTIONS_CONTRACT.read_text(encoding="utf-8")
    )
    plan_contract = json.loads(EXECUTION_PLAN_CONTRACT.read_text(encoding="utf-8"))
    result_contract = json.loads(EXECUTION_RESULT_CONTRACT.read_text(encoding="utf-8"))
    module_training_contract = json.loads(
        MODULE_TRAINING_CONTRACT.read_text(encoding="utf-8")
    )
    errors_module_contract = json.loads(
        ERRORS_MODULE_CONTRACT.read_text(encoding="utf-8")
    )
    extension_protocol_contract = json.loads(
        EXTENSION_PROTOCOL_CONTRACT.read_text(encoding="utf-8")
    )
    observable_outputs_contract = json.loads(
        OBSERVABLE_OUTPUTS_CONTRACT.read_text(encoding="utf-8")
    )
    jobs_contract = json.loads(
        (ROOT / "contracts/remote-jobs-v1-candidate.json").read_text()
    )
    twin_contract = json.loads(TWIN_CONTRACT.read_text(encoding="utf-8"))
    gradient_contract = json.loads(GRADIENT_CONTRACT.read_text(encoding="utf-8"))
    openqasm_import_contract = json.loads(
        OPENQASM_IMPORT_CONTRACT.read_text(encoding="utf-8")
    )
    experiment_contract = json.loads(EXPERIMENT_CONTRACT.read_text(encoding="utf-8"))
    distributed_scope_contract = json.loads(
        DISTRIBUTED_SCOPE_CONTRACT.read_text(encoding="utf-8")
    )
    actual = generate()
    actual_exports = actual["exports"]
    assert isinstance(actual_exports, dict)
    names = actual["stable_exports"]
    assert isinstance(names, list)
    historical_exports = baseline["exports"]
    assert isinstance(historical_exports, dict)
    # Compare the additive register signature and every retained keyword
    # against their own contracts. Keep the historical release file immutable.
    registers = json.loads(
        (ROOT / "contracts/register-circuit-v1-candidate.json").read_text()
    )
    if registers["root_additions"] != ["Register"] or "Register" not in names:
        return ("The register circuit contract requires fq.Register",)
    historical_exports["Register"] = registers["Register"]
    spins = json.loads(
        (ROOT / "contracts/qudit-observables-v1-candidate.json").read_text()
    )
    if spins["root_additions"] != ["Sx", "Sy", "Sz"]:
        return ("Unexpected spin observable exports",)
    for amendment in (registers, spins):
        if (
            amendment.get("status") != "implementation_authorized"
            or amendment.get("approval_record")
            != "docs/api-changes/FQ-MIXED-CIRCUITS-20261228.md"
            or not (ROOT / amendment["approval_record"]).is_file()
        ):
            return ("Missing register or spin observable approval",)
    for name in spins["root_additions"]:
        historical_exports[name] = {
            "kind": "callable",
            "qualified_name": spins["module"] + "." + name,
            "signature": spins["signature"],
        }
    parameters = historical_exports["Circuit"]["constructor"]["parameters"]
    if parameters[0]["name"] != "n_qubits":
        return ("Unexpected historical Circuit constructor",)
    parameters[:1] = registers["circuit_prefix"]
    register_exports = json.loads(
        (ROOT / "contracts/dynamics-registers-v1.json").read_text()
    )
    if set(register_exports) != {
        "Register",
        "Sx",
        "Sy",
        "Sz",
        "Sm",
        "Sp",
        "boson",
        "fermion",
        "states",
    } or not set(register_exports) <= set(names):
        return ("Missing physical register exports",)
    historical_exports.update(register_exports)
    dynamics = json.loads((ROOT / "contracts/dynamics-dqme-v1.json").read_text())
    authorized_changes: set[str] = set()
    if (
        options_contract.get("implementation_authorized") is True
        and options_contract.get("root_manifest_authorized") is True
    ):
        authorized_changes = {
            str(options_contract["root_addition"]),
            *(
                name
                for name in options_contract.get("public_signatures", {})
                if "." not in name
            ),
        }
    authorized_changes.add(dynamics["root_addition"])
    if plan_contract.get("implementation_authorized") is True:
        authorized_changes.update(
            name
            for name in plan_contract.get("proposed_signatures", {})
            if "." not in name
        )
    if plan_contract.get("root_manifest_authorized") is True:
        authorized_changes.add(str(plan_contract["root_addition"]))
    if result_contract.get("implementation_authorized") is True:
        authorized_changes.update(result_contract.get("protected_root_changes", ()))
    if errors_module_contract.get("implementation_authorized") is True:
        authorized_changes.update(
            errors_module_contract.get("protected_root_changes", ())
        )
    if (
        extension_protocol_contract.get("implementation_authorized") is True
        and extension_protocol_contract.get("root_manifest_change") is True
    ):
        authorized_changes.update(extension_protocol_contract.get("root_additions", ()))
        authorized_changes.update(
            extension_protocol_contract.get("protected_root_changes", ())
        )
    authorized_changes.update(observable_outputs_contract.get("root_additions", ()))
    authorized_changes.update(observable_outputs_contract.get("root_removals", ()))
    if jobs_contract.get("implementation_authorized") is True:
        authorized_changes.update(jobs_contract["root_additions"])
    if (
        twin_contract.get("implementation_authorized") is True
        and twin_contract.get("root_manifest_authorized") is True
    ):
        authorized_changes.add(str(twin_contract["root_addition"]))
    if gradient_contract.get("implementation_authorized") is True:
        authorized_changes.update(gradient_contract.get("root_additions", ()))
        authorized_changes.update(gradient_contract.get("root_removals", ()))
    if openqasm_import_contract.get("implementation_authorized") is True:
        authorized_changes.update(openqasm_import_contract.get("root_additions", ()))
        authorized_changes.update(openqasm_import_contract.get("root_removals", ()))
    if experiment_contract.get("implementation_authorized") is True:
        authorized_changes.update(experiment_contract["root_additions"])
    if distributed_scope_contract.get("implementation_authorized") is True:
        authorized_changes.update(distributed_scope_contract.get("root_additions", ()))
        authorized_changes.update(distributed_scope_contract.get("root_removals", ()))
    missing = sorted(set(names) - set(historical_exports) - authorized_changes)
    if missing:
        return (
            "current stable exports are absent from the reviewed baseline and "
            f"require an approved additive API contract: {', '.join(missing)}",
        )
    # A version export cannot retain the historical release's literal while a
    # new distribution is cut. Keep the name in the manifest and baseline, but
    # leave its release-specific value to the package artifact checks.
    compared_names = [
        name
        for name in names
        if name not in authorized_changes and name != "__version__"
    ]
    expected: dict[str, object] = {
        "stable_exports": compared_names,
        "exports": {name: historical_exports[name] for name in compared_names},
    }
    compared_actual: dict[str, object] = {
        "stable_exports": compared_names,
        "exports": {name: actual_exports[name] for name in compared_names},
    }
    errors: list[str] = []
    cutover = json.loads(NAMESPACE_CUTOVER.read_text())
    if cutover["implementation_authorized"] is True:
        for name, change in cutover["root_qualified_name_changes"].items():
            if historical_exports[name]["qualified_name"] != change["before"]:
                errors.append(f"namespace cutover baseline did not match {name}")
                continue
            owner, _, symbol = change["after"].rpartition(".")
            current = describe(getattr(import_module(owner), symbol))
            if current["qualified_name"] != change["after"]:
                errors.append(f"namespace cutover qualified name differs for {name}")
            if name in compared_names:
                expected["exports"][name]["qualified_name"] = change["after"]
    if expected != compared_actual:
        difference = "".join(
            difflib.unified_diff(
                render(expected).splitlines(keepends=True),
                render(compared_actual).splitlines(keepends=True),
                fromfile="reviewed retained API",
                tofile="actual public API",
            )
        )
        errors.append(
            "public API baseline changed; do not regenerate it without an approved "
            "API change proposal\n" + difference
        )
    expected_signatures = dict(options_contract.get("public_signatures", {}))
    if plan_contract.get("implementation_authorized") is True:
        expected_signatures.update(plan_contract.get("proposed_signatures", {}))
    if result_contract.get("implementation_authorized") is True:
        expected_signatures.update(result_contract.get("public_signatures", {}))
    if module_training_contract.get("implementation_authorized") is True:
        expected_signatures.update(
            module_training_contract.get("public_signatures", {})
        )
    if errors_module_contract.get("implementation_authorized") is True:
        expected_signatures.update(errors_module_contract.get("public_signatures", {}))
    if extension_protocol_contract.get("implementation_authorized") is True:
        expected_signatures.update(
            extension_protocol_contract.get("root_signatures", {})
        )
    if experiment_contract.get("implementation_authorized") is True:
        expected_signatures.update(experiment_contract["signatures"])
    if distributed_scope_contract.get("implementation_authorized") is True:
        expected_signatures.update(distributed_scope_contract.get("signatures", {}))
    expected_signatures.update(observable_outputs_contract.get("signatures", {}))
    if observable_outputs_contract["rules"].get(
        "tensor_request_equality_by_object_identity"
    ):
        request_contract = observable_outputs_contract.get("output_request", {})
        if dataclass_record(fq.OutputRequest) != request_contract.get("dataclass"):
            errors.append("OutputRequest fields differ from approved proposal 080")
        if list(fq.OutputRequest.__slots__) != request_contract.get("slots"):
            errors.append("OutputRequest slots differ from approved proposal 080")
    if gradient_contract.get("implementation_authorized") is True:
        expected_signatures.update(gradient_contract.get("signatures", {}))
    if openqasm_import_contract.get("implementation_authorized") is True:
        expected_signatures.update(openqasm_import_contract.get("signatures", {}))
    initial_state_contract = json.loads(INITIAL_STATE_CONTRACT.read_text())
    errors.extend(_validate_authorized_initial_state(initial_state_contract))
    errors.extend(_validate_authorized_runtime_inputs())
    expected_signatures["plan"] = dynamics["plan"]
    if list(fq.dynamics.__all__) != dynamics["exports"]:
        errors.append("dynamics namespace differs from its public contract")
    expected_signatures["run"] = _initial_state_run_signature(
        expected_signatures["run"]
    )
    errors.extend(
        _validate_authorized_execution_options(
            options_contract,
            names,
            expected_signatures=expected_signatures,
        )
    )
    if plan_contract.get("root_manifest_authorized") is True:
        errors.extend(_validate_authorized_execution_plan(plan_contract, names))
    if result_contract.get("implementation_authorized") is True:
        errors.extend(_validate_authorized_execution_result(result_contract))
    if module_training_contract.get("implementation_authorized") is True:
        errors.extend(_validate_authorized_module_training(module_training_contract))
    if errors_module_contract.get("implementation_authorized") is True:
        errors.extend(_validate_authorized_errors_module(errors_module_contract))
    if extension_protocol_contract.get("implementation_authorized") is True:
        errors.extend(
            _validate_authorized_extension_protocol(extension_protocol_contract)
        )
    if jobs_contract.get("implementation_authorized") is True:
        from flagquantum.compute.remote import jobs

        for name, expected_signature in jobs_contract["public_signatures"].items():
            obj: object = jobs
            for component in name.split("."):
                obj = getattr(obj, component)
            if not callable(obj) or str(inspect.signature(obj)) != expected_signature:
                errors.append(f"authorized remote job API signature changed: {name}")
        import flagquantum as fq

        for name in jobs_contract["root_additions"]:
            if name not in names or name not in fq.__all__:
                errors.append(f"authorized remote job root API missing: {name}")
    if twin_contract.get("implementation_authorized") is True:
        import flagquantum as fq

        name = str(twin_contract["root_addition"])
        value = getattr(fq, name)
        if name not in names or name not in fq.__all__:
            errors.append(f"authorized Twin root namespace missing: {name}")
        if not isinstance(value, ModuleType) or value.__name__ != "flagquantum.twin":
            errors.append("authorized Twin root object must be flagquantum.twin")
        else:
            missing_symbols = sorted(
                set(twin_contract["public_symbols"]) - set(value.__all__)
            )
            if missing_symbols:
                errors.append(
                    "authorized Twin public API missing: " + ", ".join(missing_symbols)
                )
            for symbol, expected_signature in twin_contract[
                "public_signatures"
            ].items():
                if str(inspect.signature(getattr(value, symbol))) != expected_signature:
                    errors.append(f"authorized Twin API signature changed: {symbol}")
    errors.extend(
        _validate_authorized_distributed_scope(distributed_scope_contract, names)
    )
    return tuple(errors)


def _validate_authorized_distributed_scope(
    contract: dict[str, Any], names: list[str]
) -> list[str]:
    """Protect the reviewed distributed scope export and its runtime identity."""

    if contract.get("implementation_authorized") is not True:
        return []
    import flagquantum as fq
    from flagquantum.runtime import distributed as runtime_distributed

    errors: list[str] = []
    if contract.get("root_additions") != ["distributed"]:
        errors.append("distributed scope contract root additions differ from approval")
    if contract.get("root_removals") != []:
        errors.append("distributed scope contract root removals differ from approval")
    if contract.get("release_authorized") is not False:
        errors.append("distributed scope contract must not claim release authorization")
    record = contract.get("authorization_record")
    if not isinstance(record, str) or not (ROOT / record).is_file():
        errors.append("distributed scope authorization record is missing")
    if "distributed" not in names or "distributed" not in fq.__all__:
        errors.append("authorized distributed root API is missing")
    if fq.distributed is not runtime_distributed.distributed:
        errors.append(
            "fq.distributed must resolve to "
            "flagquantum.runtime.distributed.distributed"
        )
    expected_invariants = {
        "root_runtime_identity": True,
        "single_rank_creates_no_transport": True,
        "single_rank_masks_unrelated_default_group": True,
        "caller_owned_groups_are_not_destroyed": True,
        "owned_scope_groups_are_destroyed": True,
        "nested_scopes_are_rejected": True,
    }
    if contract.get("invariants") != expected_invariants:
        errors.append("distributed scope contract invariants differ from approval")
    return errors


def _initial_state_run_signature(signature: str) -> str:
    contract = json.loads(INITIAL_STATE_CONTRACT.read_text())
    if contract.get("implementation_authorized") is not True:
        return signature
    signature = signature.replace(
        "name: 'str | None' = None)",
        "name: 'str | None' = None, initial_state: 'Tensor | None' = None)",
    )
    return _dynamics_run_signature(_runtime_inputs_run_signature(signature))


def _dynamics_run_signature(signature: str) -> str:
    """Layer DQME admission over the historical circuit input contracts."""
    contract = json.loads((ROOT / "contracts/dynamics-dqme-v1.json").read_text())
    signature = signature.replace(
        "initial_state: 'Tensor | None'",
        f"initial_state: '{contract['run_initial_state']}'",
    ).replace(
        ") -> 'ExecutionResult'", f", {contract['run_keywords']}) -> 'ExecutionResult'"
    )
    return signature.replace(
        " | SynthesisProgram'", f" | SynthesisProgram | {contract['run_admission']}'"
    ).replace(
        "-> 'ExecutionResult'", f"-> 'ExecutionResult | {contract['run_result']}'"
    )


def _runtime_inputs_run_signature(signature: str) -> str:
    contract = json.loads(RUNTIME_INPUTS_CONTRACT.read_text())
    if contract.get("implementation_authorized") is not True:
        return signature
    return signature.replace(
        "initial_state: 'Tensor | None' = None)",
        "initial_state: 'Tensor | None' = None, inputs: 'Mapping[str, float | Tensor] | None' = None)",
    )


def _validate_authorized_runtime_inputs() -> list[str]:
    import flagquantum as fq

    contract = json.loads(RUNTIME_INPUTS_CONTRACT.read_text())
    proposal = json.loads((ROOT / contract["proposal"]).read_text())
    previous = json.loads(INITIAL_STATE_CONTRACT.read_text())["run_signature"]
    expected = {
        "schema": "flagquantum.execution_runtime_inputs",
        "version": "1.0",
        "status": "implemented_candidate",
        "proposal": "contracts/execution-runtime-inputs-proposal.json",
        "authorization_record": "docs/api-changes/FQ-EXECUTION-RUNTIME-INPUTS-20261112.md",
        "implementation_authorized": True,
        "release_authorized": False,
        "previous_run_signature": previous,
        "run_signature": _runtime_inputs_run_signature(previous),
        "plan_signature_unchanged": True,
        "outer_plan_schema_unchanged": True,
        "runtime_inputs_extension": {
            "namespace": "flagquantum.execution",
            "kind": "runtime_inputs",
            "version": "1.0",
            "payload": {"parameters": "sorted_unique_symbolic_names"},
        },
        "scope": "exact_unbatched_cpu_pytorch_statevector_real_scalar_angles",
        "consumer_tests": "tests/api_contract/test_execution_runtime_inputs.py",
    }
    approval = proposal.get("api_owner_approval") or {}
    if (
        contract != expected
        or any(
            type(contract.get(key)) is not bool
            for key in (
                "implementation_authorized",
                "release_authorized",
                "plan_signature_unchanged",
                "outer_plan_schema_unchanged",
            )
        )
        or proposal.get("implementation_authorized") is not True
        or approval
        != {
            "kind": "explicit_human_user_approval",
            "date": "2026-11-12",
            "request": "Approved",
            "record": expected["authorization_record"],
        }
        or not (ROOT / expected["authorization_record"]).is_file()
        or str(inspect.signature(fq.run, eval_str=False))
        != _dynamics_run_signature(expected["run_signature"])
    ):
        return [
            "runtime-input API differs from its explicitly approved additive contract"
        ]
    return []


def _validate_authorized_initial_state(contract: dict[str, Any]) -> list[str]:
    import flagquantum as fq

    proposal = json.loads(
        (ROOT / "contracts/execution-initial-state-proposal.json").read_text()
    )
    errors: list[str] = []
    historical_signature = json.loads(
        (ROOT / "contracts/synthesis-program-run-v1-candidate.json").read_text()
    )["run_signature"]
    expected_signature = historical_signature.replace(
        "name: 'str | None' = None)",
        "name: 'str | None' = None, initial_state: 'Tensor | None' = None)",
    )
    expected = {
        "schema": "flagquantum.execution_initial_state",
        "version": "1.0",
        "status": "implemented_candidate",
        "proposal": "contracts/execution-initial-state-proposal.json",
        "authorization_record": "docs/api-changes/FQ-EXECUTION-INITIAL-STATE-20261112.md",
        "implementation_authorized": True,
        "release_authorized": False,
        "run_signature": expected_signature,
        "plan_signature_unchanged": True,
        "outer_plan_schema_unchanged": True,
        "initial_state_extension": {
            "namespace": "flagquantum.execution",
            "kind": "initial_state",
            "version": "1.0",
            "payload": {"representation": "statevector"},
        },
        "scope": "exact_unbatched_cpu_pytorch_statevector",
        "consumer_tests": "tests/api_contract/test_execution_initial_state.py",
    }
    if contract != expected or any(
        type(contract.get(key)) is not bool
        for key in (
            "implementation_authorized",
            "release_authorized",
            "plan_signature_unchanged",
            "outer_plan_schema_unchanged",
        )
    ):
        errors.append(
            "initial-state candidate exceeds the approved signature or execution scope"
        )
    approval = proposal.get("api_owner_approval", {})
    if (
        proposal.get("implementation_authorized") is not True
        or approval.get("kind") != "explicit_human_user_approval"
        or approval.get("date") != "2026-11-12"
        or approval.get("review_commit") != "c420795e2e6d668a2039cbc986945449f7da345f"
        or not (ROOT / expected["authorization_record"]).is_file()
    ):
        errors.append("initial-state API-owner approval record is missing")
    if (
        proposal["public_api"]["current_run_signature"] != historical_signature
        or proposal["public_api"]["proposed_run_signature"] != expected_signature
        or str(inspect.signature(fq.run, eval_str=False))
        != _dynamics_run_signature(_runtime_inputs_run_signature(expected_signature))
    ):
        errors.append("fq.run differs from the approved initial_state keyword addition")
    return errors


def _validate_authorized_execution_options(
    contract: dict[str, Any],
    names: list[str],
    *,
    expected_signatures: dict[str, str],
) -> list[str]:
    import flagquantum as fq

    errors: list[str] = []
    root_name = str(contract["root_addition"])
    if root_name not in names or root_name not in fq.__all__:
        errors.append(f"authorized root API {root_name} is missing")
    expected_fields = [item["name"] for item in contract["contract"]["fields"]]
    actual_fields = [item.name for item in dataclasses.fields(fq.ExecutionOptions)]
    if actual_fields != expected_fields:
        errors.append("ExecutionOptions fields differ from the approved proposal")
    if not fq.ExecutionOptions.__dataclass_params__.frozen:
        errors.append("ExecutionOptions must remain frozen")
    if hasattr(fq.ExecutionOptions(), "__dict__"):
        errors.append("ExecutionOptions must remain slots-based")
    objects = {
        "plan": fq.plan,
        "run": fq.run,
        "Circuit.plan": fq.Circuit.plan,
        "Circuit.run": fq.Circuit.run,
        "RuntimePolicy": fq.RuntimePolicy,
        "Module": fq.Module,
        "Module.forward": fq.Module.forward,
        "Module.execute": fq.Module.execute,
        "Module.save_checkpoint": fq.Module.save_checkpoint,
        "Module.load_checkpoint": fq.Module.load_checkpoint,
        "compile": fq.compile,
        "counts": fq.counts,
        "density_matrix": fq.density_matrix,
        "distributed": fq.distributed,
        "expectation": fq.expectation,
        "from_openqasm": fq.from_openqasm,
        "gradient": fq.gradient,
        "jacobian": fq.jacobian,
        "jvp": fq.jvp,
        "probabilities": fq.probabilities,
        "samples": fq.samples,
        "save": fq.save,
        "load": fq.load,
        "train": fq.train,
        "vjp": fq.vjp,
        "vn_entropy": fq.vn_entropy,
    }
    for name, expected_signature in expected_signatures.items():
        actual_signature = str(inspect.signature(objects[name], eval_str=False))
        if actual_signature != expected_signature:
            errors.append(
                f"authorized API signature changed: {name}: "
                f"{actual_signature} != {expected_signature}"
            )
    return errors


def _validate_authorized_execution_plan(
    contract: dict[str, Any], names: list[str]
) -> list[str]:
    import flagquantum as fq
    from flagquantum.runtime.execution_plan import ExecutionPlan

    errors: list[str] = []
    expected_presence = {
        "proposal": "docs/development/API_CHANGE_PROPOSAL_092_RYDBERG_PRESENCE_TRAJECTORY.md",
        "record": "docs/api-changes/FQ-RYDBERG-PRESENCE-TRAJECTORY-20261025.md",
        "implementation_authorized": True,
        "delivery_stage": "runtime",
        "production_implemented": True,
        "operation": "rydberg.measure_presence",
        "source_version": "1.4",
        "lindblad_plan_version": "1.8",
        "root_admission": "fq.run(LindbladPlan), sampled 1.8 only",
        "result_plan_annotation_addition": "LindbladPlan",
        "additional_result_fields": [],
        "additional_result_classes": [],
        "environment_protocol_version": "1.1",
        "rng_requirement": "rng_torch_version",
        "consumer_tests": "tests/unit/test_rydberg_presence_contract.py",
        "compatibility_tests": "tests/unit/test_rydberg_presence_compatibility.py",
    }
    if contract.get("native_rydberg_presence_admission") != expected_presence:
        errors.append(
            "native Rydberg presence admission differs from approved proposal 092"
        )
    approved_run_signature = "(program_or_plan: 'Circuit | CircuitIR | ExecutionPlan | IsingBraidProgram | LindbladPlan', *, options: 'ExecutionOptions | None' = None, outputs: 'OutputRequest | Sequence[OutputRequest] | None' = None, noise_model: 'NoiseModel | None' = None, compiler: 'str | None' = None, target: 'str | None' = None, target_qubits: 'Sequence[int] | None' = None, shots: 'int | None' = None, name: 'str | None' = None) -> 'ExecutionResult'"
    synthesis = json.loads(
        (ROOT / "contracts/synthesis-program-run-v1-candidate.json").read_text()
    )
    errors.extend(_validate_authorized_synthesis_run(synthesis))
    if synthesis.get("implementation_authorized") is True:
        # The old presence approval remains intact; only the separately reviewed
        # synthesis input is added to the current aggregate root signature.
        approved_run_signature = approved_run_signature.replace(
            " | LindbladPlan'", " | LindbladPlan | SynthesisProgram'"
        )
    if (
        str(inspect.signature(fq.run))
        != _initial_state_run_signature(approved_run_signature)
        or contract["proposed_signatures"]["run"] != approved_run_signature
    ):
        errors.append("proposal 092 root input union differs from approval")
    from flagquantum.core.rydberg import RydbergProgram

    presence = getattr(RydbergProgram, "measure_presence", None)
    if not callable(presence) or str(inspect.signature(presence)) != (
        "(self, atom: 'str', *, at: 'float', efficiency: 'float') -> 'RydbergProgram'"
    ):
        errors.append("proposal 092 Core presence signature differs from approval")
    root_name = str(contract["root_addition"])
    if root_name not in names or root_name not in fq.__all__:
        errors.append(f"authorized root API {root_name} is missing")
        return errors
    if fq.ExecutionPlan is not ExecutionPlan:
        errors.append("fq.ExecutionPlan must be the canonical compilation model")
    dataclass_fields = {field.name for field in dataclasses.fields(ExecutionPlan)}
    for entry in contract["contract"]["properties"]:
        name = str(entry["name"])
        descriptor = getattr(ExecutionPlan, name, None)
        if name not in dataclass_fields and not isinstance(descriptor, property):
            errors.append(f"ExecutionPlan stable property is missing: {name}")
    for name in contract["contract"]["methods"]:
        if not callable(getattr(ExecutionPlan, str(name), None)):
            errors.append(f"ExecutionPlan stable method is missing: {name}")
    native = contract.get("native_ising_admission")
    expected_native = {
        "proposal": "docs/development/API_CHANGE_PROPOSAL_085_ISING_BRAID_PROGRAMS.md",
        "record": "docs/api-changes/FQ-ISING-BRAID-PROGRAMS-20261023.md",
        "frontend": "flagquantum.experimental.simulation.IsingBraidProgram",
        "plan_version": "1.1",
        "analysis_annotation": "CircuitAnalysis | None",
        "additional_payload_field": "outputs",
        "unread_observation": {
            "proposal": "docs/development/API_CHANGE_PROPOSAL_089_ISING_UNREAD_OBSERVATION.md",
            "record": "docs/api-changes/FQ-ISING-UNREAD-OBSERVATION-20261024.md",
            "implementation_authorized": True,
            "delivery_stage": "implemented",
            "operation": "ising.dephase_pair",
            "new_operation_source_and_plan_version": "1.2",
            "braid_only_source_and_plan_version": "1.1",
            "production_implemented": True,
            "consumer_tests": "tests/unit/test_ising_unread_contract.py",
            "compatibility_tests": "tests/unit/test_ising_unread_compatibility.py",
        },
    }
    expected_native["sampled_observation"] = {
        "proposal": "docs/development/API_CHANGE_PROPOSAL_091_ISING_SAMPLED_OBSERVATION.md",
        "record": "docs/api-changes/FQ-ISING-SAMPLED-OBSERVATION-20261024.md",
        "implementation_authorized": True,
        "delivery_stage": "implemented",
        "operation": "ising.measure_pair",
        "new_operation_source_and_plan_version": "1.3",
        "environment_protocol_version": "1.1",
        "rng_requirement": "rng_torch_version",
        "production_implemented": True,
        "consumer_tests": "tests/unit/test_ising_sampled_contract.py",
        "compatibility_tests": "tests/unit/test_ising_sampled_compatibility.py",
    }
    if native != expected_native:
        errors.append("native Ising admission differs from approved proposals 085/089")
    else:
        from flagquantum.core.ising import IsingBraidProgram
        from flagquantum.experimental import simulation
        from flagquantum.runtime._ising_plan import plan_ising

        if simulation.IsingBraidProgram is not IsingBraidProgram:
            errors.append("native Ising frontend must resolve to its Core authority")
        sampled = getattr(IsingBraidProgram, "measure_pair", None)
        if not callable(sampled) or str(inspect.signature(sampled)) != (
            "(self) -> 'IsingBraidProgram'"
        ):
            errors.append(
                "native Ising sampled source must expose measure_pair(self) -> IsingBraidProgram"
            )
        annotations = {
            field.name: str(field.type) for field in dataclasses.fields(ExecutionPlan)
        }
        if annotations["analysis"] != native["analysis_annotation"]:
            errors.append("ExecutionPlan.analysis differs from proposal 085")
        selected = plan_ising(IsingBraidProgram())
        if (
            selected.schema_version != native["plan_version"]
            or selected.analysis is not None
        ):
            errors.append("native Ising plan must use reviewed 1.1 semantics")
        if native["additional_payload_field"] not in selected.to_dict():
            errors.append("native Ising plan must seal ordered outputs")
        if "IsingBraidProgram" in fq.__all__:
            errors.append("IsingBraidProgram must remain an experimental export")
    return errors


def _validate_authorized_execution_result(contract: dict[str, Any]) -> list[str]:
    import flagquantum as fq

    errors: list[str] = []
    result_contract = contract["result_contract"]
    annotations = result_contract["field_annotations"]
    result_fields = {
        field.name: str(field.type) for field in dataclasses.fields(fq.ExecutionResult)
    }
    measurement_fields = {
        field.name: str(field.type)
        for field in dataclasses.fields(fq.MeasurementResult)
    }
    approved_plan_annotation = (
        "ExecutionPlan | RuntimePlanContract | MPSProductionPlan | LindbladPlan | None"
    )
    if annotations["ExecutionResult.plan"] != approved_plan_annotation:
        errors.append("proposal 092 result-plan annotation differs from approval")
    if result_fields["plan"] != annotations["ExecutionResult.plan"]:
        errors.append("ExecutionResult.plan annotation changed")
    if measurement_fields["value"] != annotations["MeasurementResult.value"]:
        errors.append("MeasurementResult.value annotation changed")
    for name in result_contract["accessors"]:
        if not callable(getattr(fq.ExecutionResult, str(name), None)):
            errors.append(f"ExecutionResult stable accessor is missing: {name}")
    for name in result_contract.get("properties", ()):
        if not isinstance(getattr(fq.ExecutionResult, str(name), None), property):
            errors.append(f"ExecutionResult stable property is missing: {name}")
    if "__getattr__" in fq.ExecutionResult.__dict__:
        errors.append("ExecutionResult must not delegate backend-native attributes")
    summary = fq.ExecutionResult().summary()
    if summary.get("schema") != result_contract["summary_schema"]:
        errors.append("ExecutionResult summary schema changed")
    if summary.get("version") != result_contract["summary_version"]:
        errors.append("ExecutionResult summary version changed")
    errors.extend(
        _validate_terminal_instrument_admission(
            contract.get("terminal_instrument_sampling")
        )
    )
    return errors


_SYNTH_PROGRAM_EXPORTS = (
    "ConstructionBudget",
    "InputState",
    "Program",
    "SynthesisError",
    "UInt",
    "qfunc",
    "synthesize",
    "Output",
    "Const",
    "QNum",
    "QBit",
    "allocate",
    "hadamard_transform",
)

_SYNTH_CLEANUP_EXPORTS = ("within", "apply", "adjoint")
_SYNTH_PAIR_EXPORTS = ("CX", "SWAP", "CRX")
_SYNTH_ACTIVE_EXPORTS = (
    *_SYNTH_PROGRAM_EXPORTS,
    "phase",
    *_SYNTH_CLEANUP_EXPORTS,
    *_SYNTH_PAIR_EXPORTS,
    "R",
    "U",
    "prepare_uniform_interval_state",
    "control",
    "X",
    "RZ",
    "PHASE",
    "RZZ",
    "prepare_bell_state",
    "prepare_ghz_state",
    "prepare_amplitudes",
    "prepare_state",
    "inplace_prepare_amplitudes",
    "inplace_prepare_state",
    "drop",
    "qpe",
    "select_rotation",
    "QArray",
    "H",
    "S",
    "RX",
    "qft",
    "qct_type2",
    "qst_type2",
    "qct_qst_type2",
    "qct_qst_type1",
    "unitary",
    "modular_exp",
    "suzuki_trotter",
    "qdrift",
    "min",
    "max",
    "RESET",
    "quantize",
)


_SYNTH_ARRAY_SIGNATURES = {
    "allocate": "(size_or_out: 'int | QNum | QArray[QBit]', out: 'QNum | QArray[QBit] | None' = None, /) -> 'None'",
    "hadamard_transform": "(out: 'QNum | QArray[QBit]', /) -> 'None'",
    "prepare_uniform_interval_state": "(start: 'int', stop: 'int', target: 'QNum | QArray[QBit]', /) -> 'None'",
    "RZZ": "(angle: 'float', target: 'QNum | QArray[QBit]', /) -> 'None'",
    "prepare_bell_state": "(state: 'int', target: 'QNum | QArray[QBit]', /) -> 'None'",
    "prepare_ghz_state": "(size: 'int', target: 'QNum | QArray[QBit]', /) -> 'None'",
    "prepare_amplitudes": "(amplitudes: 'Sequence[float]', bound: 'float', target: 'QNum | QArray[QBit]', /) -> 'None'",
    "prepare_state": "(probabilities: 'Sequence[float]', bound: 'float', target: 'QNum | QArray[QBit]', /) -> 'None'",
}


def _validate_authorized_synthesis_run(contract: dict[str, Any]) -> list[str]:
    """Protect the exact reviewed synthesis extension, not arbitrary input types."""
    import flagquantum as fq
    import flagquantum.synth as synth
    from flagquantum.synth import _workflow as synthesis

    errors: list[str] = []
    proposal = json.loads(
        (ROOT / "contracts/synthesis-program-run-admission-proposal.json").read_text()
    )
    exports = (
        "ConstructionBudget",
        "InputState",
        "Program",
        "SynthesisError",
        "UInt",
        "qfunc",
        "synthesize",
    )
    expected = {
        "schema": "flagquantum.synthesis_program_run_admission",
        "version": "1.0",
        "status": "implemented_candidate_pending_trials",
        "proposal": "docs/api-changes/FQ-SYNTH-RUN-ADMISSION-20261029.md",
        "authorization_record": "docs/api-changes/FQ-SYNTH-RUN-IMPLEMENTATION-20261029.md",
        "implementation_authorized": True,
        "release_authorized": False,
        "human_trial_records": [],
        "namespace": "flagquantum.synth",
        "namespace_classification": "maintained_domain_extension_candidate",
        "namespace_exports": list(exports),
        "type_owner": "flagquantum.services.synthesis.Program",
        "root_annotation_alias": "SynthesisProgram",
        "authorization_source": {
            "kind": "explicit_human_user_instruction",
            "request": "Merge PR #963 and proceed to the next step",
            "proposal_merge": "8011f20300d7bf2f4b66ce6b15409fc8176d1224",
        },
        "non_none_overrides_rejected": [
            "options",
            "outputs",
            "noise_model",
            "compiler",
            "target",
            "target_qubits",
            "shots",
            "name",
        ],
        "result_type": "flagquantum.runtime.result.ExecutionResult",
        "result_plan_type": "flagquantum.runtime.execution_plan.ExecutionPlan",
        "root_exports_added": [],
        "plan_schema_change": False,
        "new_executor": False,
        "generic_duck_typing": False,
        "to_ir_coercion": False,
        "subclasses_accepted": False,
        "ordinary_circuit_eager_import": False,
        "program_constructor_public": False,
        "program_methods": ["probabilities"],
        "program_properties": ["circuit", "report", "execution"],
        "scope": "exact_single_batch_cpu_torch_statevector",
        "consumer_tests": "tests/api_contract/test_synthesis_run_admission.py",
    }
    signature_keys = {
        "run_signature",
        "probabilities_signature",
        "synthesize_signature",
    }
    if set(contract) != set(expected) | signature_keys or any(
        contract.get(key) != value for key, value in expected.items()
    ):
        errors.append(
            "synthesis run admission differs from reviewed implementation scope"
        )
    if any(
        type(contract.get(key)) is not bool
        for key, value in expected.items()
        if type(value) is bool
    ):
        errors.append("synthesis admission flags must be explicit booleans")
    for key in ("proposal", "authorization_record"):
        if (
            not isinstance(contract.get(key), str)
            or not (ROOT / contract[key]).is_file()
        ):
            errors.append("synthesis run approval record is missing")
    expected_run = proposal["current_run_signature"].replace(
        " | LindbladPlan'", " | LindbladPlan | SynthesisProgram'"
    )
    if (
        proposal["proposed_run_signature"] != expected_run
        or contract.get("run_signature") != expected_run
        or str(inspect.signature(fq.run, eval_str=False))
        != _initial_state_run_signature(expected_run)
    ):
        errors.append(
            "synthesis run signature exceeds the approved single input addition"
        )
    active_exports = _SYNTH_ACTIVE_EXPORTS
    if (
        tuple(synth.__all__) != active_exports
        or tuple(synthesis.__all__) != active_exports
    ):
        errors.append("synthesis namespace exports differ from admission")
    if any(
        getattr(synth, name, None) is not getattr(synthesis, name, None)
        for name in active_exports
    ):
        errors.append("synthesis facade must reuse the workflow symbols")
    cutover = json.loads(NAMESPACE_CUTOVER.read_text())
    current_owner = expected["type_owner"]
    if cutover["implementation_authorized"] is True:
        current_owner = cutover["published_type_locator_changes"][current_owner]
    if describe(synth.Program)["qualified_name"] != current_owner or hasattr(
        synth.Program, "to_ir"
    ):
        errors.append("synthesis Program owner/coercion differs from admission")
    from flagquantum.core.operators.observable import X as OBSERVABLE_X

    if (
        set(active_exports).intersection(fq.__all__) != {"X"}
        or fq.X is not OBSERVABLE_X
    ):
        errors.append("synthesis feature symbols must not enter stable root exports")
    for key, value in (
        ("probabilities_signature", synth.Program.probabilities),
        ("synthesize_signature", synth.synthesize),
    ):
        if contract.get(key) != (
            _synthesis_pre_classical_signature(value)
            if key == "synthesize_signature"
            else str(inspect.signature(value, eval_str=False))
        ):
            errors.append(f"synthesis {key} differs from its candidate contract")
    source_contract = json.loads(
        (ROOT / "contracts/synthesis-qmod-v1-candidate.json").read_text()
    )
    errors.extend(_validate_authorized_synthesis_qmod(source_contract))
    phase_contract = json.loads(
        (ROOT / "contracts/synthesis-phase-v1-candidate.json").read_text()
    )
    errors.extend(_validate_authorized_synthesis_phase(phase_contract))
    if contract.get("synthesize_signature") != phase_contract.get(
        "synthesize_signature"
    ):
        errors.append("synthesis signature differs from its reviewed phase admission")
    return errors


def _validate_authorized_synthesis_qmod(contract: Any) -> list[str]:
    """Guard the reviewed source addition without changing historical proposals."""
    import flagquantum as fq
    from flagquantum import synth

    path = ROOT / "contracts/synthesis-qmod-admission-proposal.json"
    reviewed_hash = "52200d453dc39f215c52c2f391b160e409a594fd832834e23c44a2d1b2455229"
    if hashlib.sha256(path.read_bytes()).hexdigest() != reviewed_hash:
        return ["reviewed Qmod source proposal changed"]
    proposal = json.loads(path.read_text())
    expected = {
        "schema": "flagquantum.synthesis_qmod_admission",
        "version": "1.0",
        "status": "implemented_candidate_pending_trials",
        "proposal": "docs/api-changes/FQ-SYNTH-QMOD-ADMISSION-20261031.md",
        "authorization_record": "docs/api-changes/FQ-SYNTH-QMOD-IMPLEMENTATION-20261031.md",
        "authorization_source": {
            "kind": "explicit_human_user_instruction",
            "request": "Merge PR #969 and proceed to the next step",
            "proposal_merge": "c994934998eb3a6dbe983e008c8ad7fe8875bfca",
        },
        "proposal_contract_sha256": reviewed_hash,
        "implementation_authorized": True,
        "production_implemented": True,
        "release_authorized": False,
        "human_trial_records": [],
        "synthesize_signature": proposal["proposed_synthesize_signature"],
        "namespace_exports": proposal["namespace_exports"],
        "common_report_fields": proposal["report"]["common_fields"],
        "native_public_excludes": proposal["report"]["native_public_excludes"],
        "source_memory_default": proposal["memory"]["source_none"],
        "source_version": proposal["default_source_version"],
        "source_error_type": proposal["source_error"]["type"],
        "new_public_types": [],
        "serialization_change": False,
        "new_executor": False,
    }
    errors = []
    if not isinstance(contract, dict) or contract != expected:
        errors.append("Qmod source admission differs from reviewed scope")
    if not isinstance(contract, dict):
        return errors
    if any(
        type(contract.get(key)) is not bool
        for key, value in expected.items()
        if type(value) is bool
    ):
        errors.append("Qmod admission flags must be explicit booleans")
    if not (ROOT / expected["authorization_record"]).is_file():
        errors.append("Qmod source implementation authorization is missing")
    phase_contract = json.loads(
        (ROOT / "contracts/synthesis-phase-v1-candidate.json").read_text()
    )
    errors.extend(_validate_authorized_synthesis_phase(phase_contract))
    phase_proposal = json.loads(
        (ROOT / "contracts/synthesis-phase-admission-proposal.json").read_text()
    )
    if (
        expected["synthesize_signature"]
        != phase_proposal["current_synthesize_signature"]
    ):
        errors.append("Qmod source predecessor differs from reviewed phase baseline")
    if (
        str(inspect.signature(fq.run))
        != _initial_state_run_signature(proposal["unchanged_run_signature"])
        or str(inspect.signature(synth.Program.probabilities))
        != proposal["unchanged_probabilities_signature"]
    ):
        errors.append("Qmod admission must preserve run/read signatures")
    return errors


def _validate_authorized_synthesis_phase(contract: Any) -> list[str]:
    """Protect only the explicit logical-CPU phase addition and its approval."""
    import flagquantum as fq
    from flagquantum import synth

    path = ROOT / "contracts/synthesis-phase-admission-proposal.json"
    reviewed_hash = "de672c8424ef52d1e8bcd3ad5e399c8644c5400726562281c1aac647c6f884c2"
    if hashlib.sha256(path.read_bytes()).hexdigest() != reviewed_hash:
        return ["reviewed predicate phase proposal changed"]
    proposal = json.loads(path.read_text())
    expected = {
        "schema": "flagquantum.synthesis_phase_admission",
        "version": "1.0",
        "status": "implemented_candidate_pending_trials",
        "proposal": "docs/api-changes/FQ-SYNTH-PREDICATE-PHASE-20261031.md",
        "authorization_record": "docs/api-changes/FQ-SYNTH-PHASE-IMPLEMENTATION-20261031.md",
        "authorization_source": {
            "kind": "explicit_human_user_instruction",
            "request": "do",
            "context": "Implement the proposed output_mode public phase workflow after PR #974 merged",
            "proposal_merge": "1afca2cbc9128f070b6637f75b2818e0f6b2ae61",
        },
        "proposal_contract_sha256": "de672c8424ef52d1e8bcd3ad5e399c8644c5400726562281c1aac647c6f884c2",
        "implementation_authorized": True,
        "production_implemented": True,
        "release_authorized": False,
        "human_trial_records": [],
        "synthesize_signature": proposal["proposed_synthesize_signature"],
        "namespace_exports": proposal["namespace_exports"],
        "phase_scope": proposal["phase_scope"],
        "native_source_modes": proposal["native_source_modes"],
        "report_addition": proposal["report_addition"],
        "value_scope": proposal["value_scope"],
        "phase_report_scope": proposal["phase_report_scope"],
        "phase_report_excludes": proposal["phase_report_excludes"],
        "memory_behavior": proposal["memory_behavior"],
        "new_public_types": [],
        "new_executor": False,
        "serialization_change": False,
    }
    errors = []
    if not isinstance(contract, dict) or contract != expected:
        errors.append("predicate phase admission differs from reviewed scope")
    if not isinstance(contract, dict):
        return errors
    if any(
        type(contract.get(key)) is not bool
        for key, value in expected.items()
        if type(value) is bool
    ):
        errors.append("phase admission flags must be explicit booleans")
    scope = contract.get("phase_scope")
    if (
        not isinstance(scope, dict)
        or type(scope.get("visible_flag")) is not bool
        or type(scope.get("return_width")) is not int
    ):
        errors.append("phase scope requires a Boolean flag and integer return width")
    if not (ROOT / expected["authorization_record"]).is_file():
        errors.append("predicate phase implementation authorization is missing")
    if (
        _synthesis_pre_classical_signature(synth.synthesize)
        != expected["synthesize_signature"]
    ):
        errors.append("predicate phase signature exceeds approved admission")
    if tuple(synth.__all__) != _SYNTH_ACTIVE_EXPORTS:
        errors.append("phase namespace differs from the authorized program successor")
    program_contract = json.loads(
        (ROOT / "contracts/synthesis-python-program-v1-candidate.json").read_text()
    )
    errors.extend(_validate_authorized_synthesis_python_program(program_contract))
    if (
        str(inspect.signature(fq.run))
        != _initial_state_run_signature(proposal["unchanged_run_signature"])
        or str(inspect.signature(synth.Program.probabilities))
        != proposal["unchanged_probabilities_signature"]
    ):
        errors.append("predicate phase must preserve run/read signatures")
    return errors


def _synthesis_pre_classical_signature(function: Any) -> str:
    """Protect historical parameters independently of the classical successor."""
    signature = inspect.signature(function, eval_str=False)
    return str(
        signature.replace(
            parameters=[
                p
                for name, p in signature.parameters.items()
                if name != "classical_inputs"
            ]
        )
    )


def _validate_authorized_synthesis_classical(contract: Any) -> list[str]:
    from flagquantum import synth

    previous = json.loads(
        (ROOT / "contracts/synthesis-python-program-v1-candidate.json").read_text()
    )["synthesize_signature"]
    expected_signature = previous.replace(
        "memory_limit_bytes: 'int | None' = None",
        "classical_inputs: 'Mapping[str, float | Sequence[float]] | None' = None, memory_limit_bytes: 'int | None' = None",
    )
    expected = {
        "schema": "flagquantum.synthesis_native_classical_admission",
        "version": "1.1",
        "namespace": "flagquantum.synth",
        "added_exports": ["RX"],
        "signatures": {"RX": "(angle: 'float', target: 'QBit', /) -> 'None'"},
        "synthesize_signature": expected_signature,
        "previous_synthesize_signature": previous,
        "annotations": ["float", "list[float]", "int", "list[int]"],
        "binding": "synthesis_time",
        "real_input_bound": 2**53,
        "max_classical_elements": 16384,
        "max_helper_classical_elements": 4096,
        "capacity_authorization_record": "docs/api-changes/FQ-SYNTH-NATIVE-PREPARATION-CAPACITY-20261121.md",
        "helper_roles": ["classical", "inout"],
        "new_ir": False,
        "new_executor": False,
        "authorization_record": "docs/api-changes/FQ-SYNTH-NATIVE-CLASSICAL-20261107.md",
        "implementation_authorized": True,
        "release_authorized": False,
        "integer_input_bound": 2**53,
        "integer_index_bound": 4096,
        "classical_conditionals": {
            "binding": "synthesis_time",
            "numeric_comparisons": ["==", "!=", "<", "<=", ">", ">="],
            "logical_operators": ["and", "or", "not"],
            "boolean_literals": True,
            "numeric_truthiness": False,
            "quantum_conditions": "refuse; use coherent control",
            "max_condition_depth": 32,
            "max_branch_nesting": 32,
            "unselected_branch": "not captured; no branch return/break/continue anywhere",
            "shared_capture_and_resource_budgets": True,
        },
        "extension_authorization_record": "docs/api-changes/FQ-SYNTH-NATIVE-INTEGER-CONTROL-20261109.md",
    }
    errors = []
    if contract != expected or any(
        type(contract.get(name)) is not type(value) for name, value in expected.items()
    ):
        errors.append("native classical admission differs from its authorized scope")
    if str(inspect.signature(synth.synthesize)) != expected_signature:
        errors.append("native classical synthesis signature differs from approval")
    if str(inspect.signature(synth.RX)) != expected["signatures"]["RX"]:
        errors.append("native RX signature differs from approval")
    if not (ROOT / str(expected["authorization_record"])).is_file():
        errors.append("native classical authorization is missing")
    if not (ROOT / str(expected["extension_authorization_record"])).is_file():
        errors.append("native integer/control authorization is missing")
    return errors


_SYNTH_JOINT_SIGNATURES: dict[str, str] = {
    "unitary": "(matrix: 'Sequence[Sequence[complex | float | int]]', target: 'QNum | QArray[QBit] | Sequence[QNum | QArray[QBit]]', /) -> 'None'",
    "inplace_prepare_amplitudes": "(amplitudes: 'Sequence[float]', bound: 'float', target: 'QNum | QArray[QBit] | Sequence[QNum | QArray[QBit]]', /) -> 'None'",
    "inplace_prepare_state": "(probabilities: 'Sequence[float]', bound: 'float', target: 'QNum | QArray[QBit] | Sequence[QNum | QArray[QBit]]', /) -> 'None'",
}


def _validate_synthesis_phase_and_cleanup() -> list[str]:
    from flagquantum import synth

    errors: list[str] = []
    phase_contract = json.loads(
        (ROOT / "contracts/synthesis-python-phase-up02-candidate.json").read_text()
    )
    if (
        phase_contract.get("namespace") != "flagquantum.synth"
        or phase_contract.get("added_exports") != ["phase"]
        or phase_contract.get("phase_signature")
        != "(expression: 'QNum | float', coefficient: 'float', /) -> 'None'"
        or str(inspect.signature(synth.phase)) != phase_contract.get("phase_signature")
        or phase_contract.get("implementation_authorized") is not True
        or phase_contract.get("release_authorized") is not False
        or phase_contract.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-PYTHON-PHASE-UP02-20261103.md"
        or not (ROOT / phase_contract["authorization_record"]).is_file()
    ):
        errors.append("native program phase differs from its UP-02 authorization")
    cleanup = json.loads(
        (ROOT / "contracts/synthesis-python-cleanup-up03-candidate.json").read_text()
    )
    cleanup_record = "docs/api-changes/FQ-SYNTH-PYTHON-CLEANUP-UP03-20261103.md"
    marker_signature = "() -> 'AbstractContextManager[None]'"
    if (
        cleanup.get("schema") != "flagquantum.synthesis_python_cleanup_up03_admission"
        or cleanup.get("version") != "1.0"
        or cleanup.get("namespace") != "flagquantum.synth"
        or cleanup.get("added_exports") != list(_SYNTH_CLEANUP_EXPORTS)
        or cleanup.get("marker_signature") != marker_signature
        or cleanup.get("implementation_authorized") is not True
        or cleanup.get("release_authorized") is not False
        or cleanup.get("authorization_record") != cleanup_record
        or not (ROOT / cleanup_record).is_file()
        or any(
            str(inspect.signature(getattr(synth, name))) != marker_signature
            for name in _SYNTH_CLEANUP_EXPORTS
        )
    ):
        errors.append("native program cleanup differs from its UP-03 authorization")
    return errors


def _validate_synthesis_quantization_and_reset() -> list[str]:
    from flagquantum import synth

    errors: list[str] = []
    quantized_contract = json.loads(
        (
            ROOT / "contracts/synthesis-native-quantized-expressions-candidate.json"
        ).read_text()
    )
    quantized_record = (
        "docs/api-changes/FQ-SYNTH-EXPLICIT-QUANTIZED-EXPRESSIONS-20261111.md"
    )
    quantized_signature = "(expression: 'QNum | float', /, *, fractional_bits: 'int', literal_bits: 'int') -> 'QNum'"
    if (
        quantized_contract
        != {
            "schema": "flagquantum.synthesis_native_quantized_expressions_admission",
            "version": "1.0",
            "namespace": "flagquantum.synth",
            "added_exports": ["quantize"],
            "signature": quantized_signature,
            "authorization_record": quantized_record,
            "implementation_authorized": True,
            "release_authorized": False,
        }
        or not (ROOT / quantized_record).is_file()
        or not hasattr(synth, "quantize")
        or str(inspect.signature(synth.quantize)) != quantized_signature
    ):
        errors.append(
            "native quantize differs from its explicit bounded precision contract"
        )
    reset_contract = json.loads(
        (ROOT / "contracts/synthesis-native-reset-candidate.json").read_text()
    )
    reset_record = "docs/api-changes/FQ-SYNTH-NATIVE-RESET-20261111.md"
    reset_signature = "(target: 'QBit', /) -> 'None'"
    if (
        reset_contract
        != {
            "schema": "flagquantum.synthesis_native_reset_admission",
            "version": "1.0",
            "namespace": "flagquantum.synth",
            "added_exports": ["RESET"],
            "signature": reset_signature,
            "authorization_record": reset_record,
            "implementation_authorized": True,
            "release_authorized": False,
        }
        or not (ROOT / reset_record).is_file()
        or not hasattr(synth, "RESET")
        or str(inspect.signature(synth.RESET)) != reset_signature
    ):
        errors.append("native RESET differs from its authorized channel contract")
    return errors


def _validate_synthesis_gates_and_control() -> list[str]:
    from flagquantum import synth

    errors: list[str] = []
    pair_contract = json.loads(
        (ROOT / "contracts/synthesis-python-pair-gates-candidate.json").read_text()
    )
    if (
        str(inspect.signature(synth.U))
        != "(theta: 'float', phi: 'float', lam: 'float', gamma: 'float', target: 'QBit', /) -> 'None'"
        or not (ROOT / "docs/api-changes/FQ-SYNTH-PYTHON-U-UP06.md").is_file()
    ):
        errors.append("native U differs from its authorization")
    if (
        str(inspect.signature(synth.R))
        != "(theta: 'float', phi: 'float', target: 'QBit', /) -> 'None'"
        or not (ROOT / "docs/api-changes/FQ-SYNTH-PYTHON-R-20261104.md").is_file()
    ):
        errors.append("native R differs from its authorization")
    if (
        str(inspect.signature(synth.prepare_uniform_interval_state))
        != _SYNTH_ARRAY_SIGNATURES["prepare_uniform_interval_state"]
        or not (ROOT / "docs/api-changes/FQ-SYNTH-UNIFORM-INTERVAL.md").is_file()
    ):
        errors.append("native uniform interval differs from its authorization")
    control_signature = "(condition: 'QNum | QArray[QBit] | bool', body: 'Callable[[], None]', /) -> 'None'"
    control_admission = json.loads(
        (ROOT / "contracts/synthesis-native-array-control-candidate.json").read_text()
    )
    if control_admission != {
        "schema": "flagquantum.synthesis_native_array_control_admission",
        "version": "1.1",
        "namespace": "flagquantum.synth",
        "changed_signatures": {"control": control_signature},
        "authorization_record": "docs/api-changes/FQ-SYNTH-NATIVE-CONTROLLED-PREPARATION-20261110.md",
        "implementation_authorized": True,
        "release_authorized": False,
    } or (
        type(control_admission.get("implementation_authorized")) is not bool
        or type(control_admission.get("release_authorized")) is not bool
        or str(inspect.signature(synth.control)) != control_signature
        or not (ROOT / "docs/api-changes/FQ-SYNTH-SCALAR-CONTROL.md").is_file()
        or not (ROOT / control_admission["authorization_record"]).is_file()
    ):
        errors.append("native coherent control differs from its authorization")
    pair_signatures = {
        "CX": "(control: 'QBit', target: 'QBit', /) -> 'None'",
        "SWAP": "(first: 'QBit', second: 'QBit', /) -> 'None'",
        "CRX": "(angle: 'float', control: 'QBit', target: 'QBit', /) -> 'None'",
    }
    if (
        pair_contract.get("namespace") != "flagquantum.synth"
        or pair_contract.get("signatures") != pair_signatures
        or tuple(pair_signatures) != _SYNTH_PAIR_EXPORTS
        or pair_contract.get("implementation_authorized") is not True
        or pair_contract.get("release_authorized") is not False
        or pair_contract.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-PYTHON-PAIR-GATES-20261103.md"
        or not (ROOT / pair_contract["authorization_record"]).is_file()
        or any(
            str(inspect.signature(getattr(synth, name))) != signature
            for name, signature in pair_signatures.items()
        )
    ):
        errors.append("native pair gates differ from their authorization")
    return errors


def _validate_synthesis_transforms_and_preparation() -> list[str]:
    from flagquantum import synth

    errors: list[str] = []
    transform_contract = json.loads(
        (ROOT / "contracts/synthesis-python-transforms-up06-candidate.json").read_text()
    )
    transform_signatures = {
        "qct_type2": "(target: 'QNum | QArray[QBit]', /) -> 'None'",
        "qst_type2": "(target: 'QNum | QArray[QBit]', /) -> 'None'",
        "qct_qst_type2": "(target: 'QNum | QArray[QBit]', selector: 'QBit', /) -> 'None'",
        "qct_qst_type1": "(target: 'QNum | QArray[QBit]', /) -> 'None'",
    }
    if (
        transform_contract.get("schema")
        != "flagquantum.synthesis_python_transform_admission"
        or transform_contract.get("version") != "1.0"
        or transform_contract.get("namespace") != "flagquantum.synth"
        or transform_contract.get("signatures") != transform_signatures
        or transform_contract.get("implementation_authorized") is not True
        or transform_contract.get("release_authorized") is not False
        or transform_contract.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-PYTHON-TRANSFORMS-UP06.md"
        or not (ROOT / transform_contract["authorization_record"]).is_file()
        or any(
            str(inspect.signature(getattr(synth, name))) != signature
            for name, signature in transform_signatures.items()
        )
    ):
        errors.append("native trigonometric transforms differ from their authorization")
    catalog_contract = json.loads(
        (ROOT / "contracts/synthesis-native-catalog-candidate.json").read_text()
    )
    catalog_signatures = {
        "X": "(target: 'QBit', /) -> 'None'",
        "RZ": "(angle: 'float', target: 'QBit', /) -> 'None'",
        "PHASE": "(angle: 'float', target: 'QBit', /) -> 'None'",
        "RZZ": "(angle: 'float', target: 'QNum', /) -> 'None'",
        "prepare_bell_state": "(state: 'int', target: 'QNum', /) -> 'None'",
        "prepare_ghz_state": "(size: 'int', target: 'QNum', /) -> 'None'",
        "prepare_amplitudes": "(amplitudes: 'Sequence[float]', bound: 'float', target: 'QNum', /) -> 'None'",
        "prepare_state": "(probabilities: 'Sequence[float]', bound: 'float', target: 'QNum', /) -> 'None'",
    }
    if (
        catalog_contract.get("namespace") != "flagquantum.synth"
        or catalog_contract.get("signatures") != catalog_signatures
        or catalog_contract.get("implementation_authorized") is not True
        or catalog_contract.get("release_authorized") is not False
        or catalog_contract.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-NATIVE-CATALOG-20261107.md"
        or not (ROOT / "docs/api-changes/FQ-SYNTH-NATIVE-CATALOG-20261107.md").is_file()
        or any(
            str(inspect.signature(getattr(synth, name)))
            != _SYNTH_ARRAY_SIGNATURES.get(name, signature)
            for name, signature in catalog_signatures.items()
        )
    ):
        errors.append("native catalog operations differ from their authorized scope")
    return errors


def _validate_synthesis_storage() -> list[str]:
    from flagquantum import synth

    errors: list[str] = []
    joint_contract = json.loads(
        (ROOT / "contracts/synthesis-native-joint-storage-candidate.json").read_text()
    )
    if (
        joint_contract.get("expanded_signatures") != _SYNTH_JOINT_SIGNATURES
        or joint_contract.get("implementation_authorized") is not True
        or joint_contract.get("release_authorized") is not False
        or joint_contract.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-NATIVE-JOINT-STORAGE-20261110.md"
        or not (
            ROOT / "docs/api-changes/FQ-SYNTH-NATIVE-JOINT-STORAGE-20261110.md"
        ).is_file()
        or any(
            str(inspect.signature(getattr(synth, name))) != signature
            for name, signature in _SYNTH_JOINT_SIGNATURES.items()
        )
    ):
        errors.append("joint native storage differs from its authorized admission")
    inplace_contract = json.loads(
        (
            ROOT / "contracts/synthesis-native-inplace-preparation-candidate.json"
        ).read_text()
    )
    inplace_signatures = {
        "inplace_prepare_amplitudes": "(amplitudes: 'Sequence[float]', bound: 'float', target: 'QNum | QArray[QBit]', /) -> 'None'",
        "inplace_prepare_state": "(probabilities: 'Sequence[float]', bound: 'float', target: 'QNum | QArray[QBit]', /) -> 'None'",
    }
    if (
        inplace_contract.get("namespace") != "flagquantum.synth"
        or inplace_contract.get("added_exports") != list(inplace_signatures)
        or inplace_contract.get("signatures") != inplace_signatures
        or inplace_contract.get("implementation_authorized") is not True
        or inplace_contract.get("release_authorized") is not False
        or inplace_contract.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-NATIVE-INPLACE-PREPARATION-20261110.md"
        or not (
            ROOT / "docs/api-changes/FQ-SYNTH-NATIVE-INPLACE-PREPARATION-20261110.md"
        ).is_file()
        or any(
            not callable(function := getattr(synth, name, None))
            or str(inspect.signature(function)) != _SYNTH_JOINT_SIGNATURES[name]
            for name, signature in inplace_signatures.items()
        )
    ):
        errors.append("native in-place preparation differs from its authorized scope")
    hidden_contract = json.loads(
        (ROOT / "contracts/synthesis-native-hidden-storage-candidate.json").read_text()
    )
    if (
        hidden_contract.get("added_exports") != ["drop"]
        or hidden_contract.get("signatures")
        != {"drop": "(target: 'QNum | QArray[QBit]', /) -> 'None'"}
        or hidden_contract.get("implementation_authorized") is not True
        or hidden_contract.get("release_authorized") is not False
        or hidden_contract.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-NATIVE-HIDDEN-STORAGE-20261110.md"
        or not (ROOT / hidden_contract["authorization_record"]).is_file()
        or str(inspect.signature(synth.drop)) != hidden_contract["signatures"]["drop"]
    ):
        errors.append("native hidden storage differs from its authorized scope")
    return errors


def _validate_synthesis_qpe() -> list[str]:
    from flagquantum import synth

    errors: list[str] = []
    matrix_qpe_contract = json.loads(
        (ROOT / "contracts/synthesis-native-matrix-qpe-candidate.json").read_text()
    )
    if (
        matrix_qpe_contract.get("added_exports") != ["qpe"]
        or matrix_qpe_contract.get("signatures")
        != {
            "qpe": "(callback: 'Callable[[], None]', phase_result: 'QNum', /) -> 'None'"
        }
        or matrix_qpe_contract.get("implementation_authorized") is not True
        or matrix_qpe_contract.get("release_authorized") is not False
        or matrix_qpe_contract.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-NATIVE-MATRIX-QPE-20261110.md"
        or not (ROOT / matrix_qpe_contract["authorization_record"]).is_file()
    ):
        errors.append("native matrix qpe differs from its authorized scope")
    callback_qpe_contract = json.loads(
        (ROOT / "contracts/synthesis-native-qpe-callback-candidate.json").read_text()
    )
    if (
        callback_qpe_contract.get("signatures") != matrix_qpe_contract["signatures"]
        or callback_qpe_contract.get("callback_ownership_changes") is not False
        or callback_qpe_contract.get("conditional_global_phase_preserved") is not True
        or callback_qpe_contract.get("shared_control_lowering_owner") != "compiler"
        or callback_qpe_contract.get("native_effect_operations_max") != 4096
        or callback_qpe_contract.get("implementation_authorized") is not True
        or callback_qpe_contract.get("release_authorized") is not False
        or callback_qpe_contract.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-NATIVE-QPE-CALLBACK-20261110.md"
        or not (ROOT / callback_qpe_contract["authorization_record"]).is_file()
    ):
        errors.append("native qpe callbacks differ from their authorized scope")
    power_qpe_contract = json.loads(
        (ROOT / "contracts/synthesis-native-qpe-power-candidate.json").read_text()
    )
    if (
        power_qpe_contract.get("signatures")
        != {
            "qpe": "(callback: 'Callable[[], None] | Callable[[int], None]', phase_result: 'QNum', /) -> 'None'"
        }
        or power_qpe_contract.get("callback_ownership_changes") is not False
        or power_qpe_contract.get("conditional_global_phase_preserved") is not True
        or power_qpe_contract.get("phase_bits_max") != 8
        or power_qpe_contract.get("native_effect_operations_max") != 4096
        or power_qpe_contract.get("implementation_authorized") is not True
        or power_qpe_contract.get("release_authorized") is not False
        or power_qpe_contract.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-NATIVE-QPE-POWER-20261113.md"
        or not (ROOT / power_qpe_contract["authorization_record"]).is_file()
        or str(inspect.signature(synth.qpe)) != power_qpe_contract["signatures"]["qpe"]
    ):
        errors.append("native qpe power callbacks differ from their authorized scope")
    rotation_table_contract = json.loads(
        (ROOT / "contracts/synthesis-native-rotation-table-candidate.json").read_text()
    )
    if (
        rotation_table_contract.get("added_exports") != ["select_rotation"]
        or rotation_table_contract.get("implementation_authorized") is not True
        or rotation_table_contract.get("release_authorized") is not False
        or rotation_table_contract.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-NATIVE-ROTATION-TABLE-20261110.md"
        or not (ROOT / rotation_table_contract["authorization_record"]).is_file()
        or str(inspect.signature(synth.select_rotation))
        != rotation_table_contract["signatures"]["select_rotation"]
    ):
        errors.append("native rotation tables differ from their authorized scope")
    return errors


def _validate_synthesis_views_and_unitary() -> list[str]:
    from flagquantum import synth

    errors: list[str] = []
    views = json.loads(
        (ROOT / "contracts/synthesis-native-views-candidate.json").read_text()
    )
    if (
        views.get("namespace") != "flagquantum.synth"
        or views.get("added_exports") != ["QArray", "H", "S"]
        or views.get("expanded_signatures") != _SYNTH_ARRAY_SIGNATURES
        or views.get("signatures")
        != {"H": "(target: 'QBit', /) -> 'None'", "S": "(target: 'QBit', /) -> 'None'"}
        or views.get("implementation_authorized") is not True
        or views.get("release_authorized") is not False
        or views.get("authorization_record")
        != "docs/api-changes/FQ-SYNTH-NATIVE-VIEWS-20261107.md"
        or not (ROOT / "docs/api-changes/FQ-SYNTH-NATIVE-VIEWS-20261107.md").is_file()
        or any(
            str(inspect.signature(getattr(synth, name))) != signature
            for name, signature in {
                **_SYNTH_ARRAY_SIGNATURES,
                **views.get("signatures", {}),
            }.items()
        )
    ):
        errors.append("native bit-array operations differ from their authorized scope")
    fourier = json.loads(
        (ROOT / "contracts/synthesis-native-fourier-candidate.json").read_text()
    )
    fourier_signature = "(target: 'QNum | QArray[QBit]', /) -> 'None'"
    if fourier != {
        "schema": "flagquantum.synthesis_native_fourier_admission",
        "version": "1.0",
        "namespace": "flagquantum.synth",
        "added_exports": ["qft"],
        "signatures": {"qft": fourier_signature},
        "authorization_record": "docs/api-changes/FQ-SYNTH-NATIVE-FOURIER-20261109.md",
        "implementation_authorized": True,
        "release_authorized": False,
    } or (
        type(fourier.get("implementation_authorized")) is not bool
        or type(fourier.get("release_authorized")) is not bool
        or not (ROOT / fourier["authorization_record"]).is_file()
        or str(inspect.signature(synth.qft)) != fourier_signature
    ):
        errors.append("native Fourier operation differs from its authorized scope")
    matrix_admission = json.loads(
        (ROOT / "contracts/synthesis-native-unitary-candidate.json").read_text()
    )
    matrix_signature = "(matrix: 'Sequence[Sequence[complex | float | int]]', target: 'QNum | QArray[QBit] | Sequence[QBit]', /) -> 'None'"
    if matrix_admission != {
        "schema": "flagquantum.synthesis_native_unitary_admission",
        "version": "1.0",
        "namespace": "flagquantum.synth",
        "added_exports": ["unitary"],
        "signatures": {"unitary": matrix_signature},
        "authorization_record": "docs/api-changes/FQ-SYNTH-NATIVE-UNITARY-20261109.md",
        "implementation_authorized": True,
        "release_authorized": False,
    } or (
        type(matrix_admission.get("implementation_authorized")) is not bool
        or type(matrix_admission.get("release_authorized")) is not bool
        or not (ROOT / matrix_admission["authorization_record"]).is_file()
        or str(inspect.signature(synth.unitary)) != _SYNTH_JOINT_SIGNATURES["unitary"]
    ):
        errors.append("native unitary operation differs from its authorized scope")
    return errors


def _validate_synthesis_modular_exponentiation() -> list[str]:
    from flagquantum import synth

    errors: list[str] = []
    modular_admission = json.loads(
        (ROOT / "contracts/synthesis-native-modular-exp-candidate.json").read_text()
    )
    modular_signature = "(n: 'int', a: 'int', x: 'QNum', power: 'QNum', /) -> 'None'"
    if modular_admission != {
        "schema": "flagquantum.synthesis_native_modular_exp_admission",
        "version": "1.0",
        "namespace": "flagquantum.synth",
        "added_exports": ["modular_exp"],
        "signatures": {"modular_exp": modular_signature},
        "authorization_record": "docs/api-changes/FQ-SYNTH-NATIVE-MODULAR-EXP-20261109.md",
        "implementation_authorized": True,
        "release_authorized": False,
    } or (
        type(modular_admission.get("implementation_authorized")) is not bool
        or type(modular_admission.get("release_authorized")) is not bool
        or not (ROOT / modular_admission["authorization_record"]).is_file()
        or str(inspect.signature(synth.modular_exp)) != modular_signature
    ):
        errors.append("native modular exponentiation differs from its authorized scope")
    return errors


def _validate_synthesis_pauli_evolution() -> list[str]:
    from flagquantum import synth

    errors: list[str] = []
    evolution_admission = json.loads(
        (ROOT / "contracts/synthesis-native-evolution-candidate.json").read_text()
    )
    evolution_signature = "(operator: 'Observable', time: 'float', order: 'int', repetitions: 'int', target: 'QNum | QArray[QBit]', /) -> 'None'"
    if evolution_admission != {
        "schema": "flagquantum.synthesis_native_evolution_admission",
        "version": "1.0",
        "namespace": "flagquantum.synth",
        "added_exports": ["suzuki_trotter"],
        "signatures": {"suzuki_trotter": evolution_signature},
        "authorization_record": "docs/api-changes/FQ-SYNTH-NATIVE-EVOLUTION-20261109.md",
        "implementation_authorized": True,
        "release_authorized": False,
    } or (
        type(evolution_admission.get("implementation_authorized")) is not bool
        or type(evolution_admission.get("release_authorized")) is not bool
        or not (ROOT / evolution_admission["authorization_record"]).is_file()
        or str(inspect.signature(synth.suzuki_trotter))
        != evolution_signature.replace(
            "QNum | QArray[QBit]", "QNum | QArray[QBit] | Sequence[QBit]"
        )
    ):
        errors.append("native Pauli evolution differs from its authorized scope")
    sampled_admission = json.loads(
        (ROOT / "contracts/synthesis-native-qdrift-candidate.json").read_text()
    )
    sampled_signature = "(operator: 'Observable', time: 'float', samples: 'int', target: 'QNum | QArray[QBit]', seed: 'int' = 0, /) -> 'None'"
    if sampled_admission != {
        "schema": "flagquantum.synthesis_native_qdrift_admission",
        "version": "1.0",
        "namespace": "flagquantum.synth",
        "added_exports": ["qdrift"],
        "signatures": {"qdrift": sampled_signature},
        "authorization_record": "docs/api-changes/FQ-SYNTH-NATIVE-QDRIFT-20261110.md",
        "implementation_authorized": True,
        "release_authorized": False,
    } or (
        type(sampled_admission.get("implementation_authorized")) is not bool
        or type(sampled_admission.get("release_authorized")) is not bool
        or str(inspect.signature(synth.qdrift))
        != sampled_signature.replace(
            "QNum | QArray[QBit]", "QNum | QArray[QBit] | Sequence[QBit]"
        )
        or not (ROOT / sampled_admission["authorization_record"]).is_file()
    ):
        errors.append(
            "native sampled Pauli evolution differs from its authorized scope"
        )
    pauli_views = json.loads(
        (ROOT / "contracts/synthesis-native-pauli-views-candidate.json").read_text()
    )
    expanded_pauli_signatures = {
        "suzuki_trotter": evolution_signature.replace(
            "QNum | QArray[QBit]", "QNum | QArray[QBit] | Sequence[QBit]"
        ),
        "qdrift": sampled_signature.replace(
            "QNum | QArray[QBit]", "QNum | QArray[QBit] | Sequence[QBit]"
        ),
    }
    if pauli_views != {
        "schema": "flagquantum.synthesis_native_pauli_views_admission",
        "version": "1.0",
        "namespace": "flagquantum.synth",
        "expanded_signatures": expanded_pauli_signatures,
        "authorization_record": "docs/api-changes/FQ-SYNTH-NATIVE-PAULI-VIEWS-20261110.md",
        "implementation_authorized": True,
        "release_authorized": False,
    } or (
        not (ROOT / pauli_views["authorization_record"]).is_file()
        or any(
            type(pauli_views.get(key)) is not bool
            for key in ("implementation_authorized", "release_authorized")
        )
        or any(
            str(inspect.signature(getattr(synth, name))) != signature
            for name, signature in expanded_pauli_signatures.items()
        )
    ):
        errors.append("native Pauli views differ from their authorized scope")
    return errors


def _validate_synthesis_numeric_interpretation() -> list[str]:
    from flagquantum import synth

    errors: list[str] = []
    numeric_admission = json.loads(
        (ROOT / "contracts/synthesis-native-exact-numbers-candidate.json").read_text()
    )
    numeric_signature = "(self, result: 'ExecutionResult', *, registers: 'Sequence[str]' = ('result',), max_bits: 'int' = 16, max_keys: 'int' = 65536, max_amplitudes: 'int' = 4194304, threshold: 'float' = 1e-14) -> 'Mapping[tuple[Fraction, ...], float]'"
    if numeric_admission != {
        "schema": "flagquantum.synthesis_native_exact_numbers_admission",
        "version": "1.0",
        "namespace": "flagquantum.synth",
        "added_exports": ["min", "max"],
        "signatures": dict.fromkeys(
            ("min", "max"), "(left: 'QNum | float', right: 'QNum | float', /) -> 'QNum'"
        ),
        "added_program_methods": {"numeric_probabilities": numeric_signature},
        "annotations": [
            "QNum[width]",
            "QNum[width, signed, fractional_bits]",
            "Annotated[QNum, (width, signed, fractional_bits)]",
        ],
        "raw_probabilities_unchanged": True,
        "authorization_record": "docs/api-changes/FQ-SYNTH-NATIVE-EXACT-NUMBERS-20261110.md",
        "implementation_authorized": True,
        "release_authorized": False,
    } or (
        any(
            str(inspect.signature(getattr(synth, name)))
            != "(left: 'QNum | float', right: 'QNum | float', /) -> 'QNum'"
            for name in ("min", "max")
        )
        or str(inspect.signature(synth.Program.numeric_probabilities))
        != numeric_signature
        or not (ROOT / numeric_admission["authorization_record"]).is_file()
        or any(
            type(numeric_admission.get(key)) is not bool
            for key in (
                "raw_probabilities_unchanged",
                "implementation_authorized",
                "release_authorized",
            )
        )
    ):
        errors.append("native numeric interpretation differs from its authorized scope")
    return errors


def _validate_authorized_synthesis_python_program(contract: Any) -> list[str]:
    """Protect the user-authorized UP-01 successor without rewriting predecessors."""
    import flagquantum as fq
    from flagquantum import synth
    from flagquantum.synth import _workflow as synthesis

    path = ROOT / "contracts/synthesis-python-program-v1-candidate.json"
    reviewed_hash = "5f500166f026674faa66744ef33d17bc67edc6a16f695ff891769785e1cf6a5e"
    if hashlib.sha256(path.read_bytes()).hexdigest() != reviewed_hash:
        return ["reviewed Python program contract changed"]
    expected = json.loads(path.read_text())
    if not isinstance(contract, dict) or json.dumps(
        contract, sort_keys=True
    ) != json.dumps(expected, sort_keys=True):
        return ["Python program admission differs from its reviewed scope"]
    errors = []
    if (
        hashlib.sha256((ROOT / contract["proposal"]).read_bytes()).hexdigest()
        != contract["proposal_sha256"]
    ):
        errors.append("reviewed Python program proposal changed")
    for filename, digest in contract["historical_contracts_sha256"].items():
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            errors.append("Python program must preserve historical synthesis contracts")
    if tuple(contract["namespace_exports"]) != _SYNTH_PROGRAM_EXPORTS:
        errors.append("Python program export delta exceeds authorization")
    exports = _SYNTH_ACTIVE_EXPORTS
    if tuple(synth.__all__) != exports or tuple(synthesis.__all__) != exports:
        errors.append("Python program namespace differs from its reviewed scope")
    if any(
        getattr(synth, name, None) is not getattr(synthesis, name, None)
        for name in exports
    ):
        errors.append("Python program facade must reuse Services symbols")
    errors.extend(_validate_synthesis_phase_and_cleanup())
    errors.extend(_validate_synthesis_quantization_and_reset())
    errors.extend(_validate_synthesis_gates_and_control())
    errors.extend(_validate_synthesis_transforms_and_preparation())
    errors.extend(_validate_synthesis_storage())
    errors.extend(_validate_synthesis_qpe())
    errors.extend(_validate_synthesis_views_and_unitary())
    errors.extend(_validate_synthesis_modular_exponentiation())
    errors.extend(_validate_synthesis_pauli_evolution())
    errors.extend(_validate_synthesis_numeric_interpretation())
    for field, value in (
        ("synthesize_signature", synth.synthesize),
        ("run_signature", fq.run),
        ("probabilities_signature", synth.Program.probabilities),
    ):
        signature = (
            _initial_state_run_signature(contract[field])
            if field == "run_signature"
            else contract[field]
        )
        if (
            _synthesis_pre_classical_signature(value)
            if field == "synthesize_signature"
            else str(inspect.signature(value))
        ) != signature:
            errors.append("Python program must preserve run/read/synthesize signatures")
    for name, signature in contract["new_operation_signatures"].items():
        if str(inspect.signature(getattr(synth, name))) != _SYNTH_ARRAY_SIGNATURES.get(
            name, signature
        ):
            errors.append("Python program operation signature differs from approval")
    from flagquantum.core.operators.observable import X as OBSERVABLE_X

    if set(exports).intersection(fq.__all__) != {"X"} or fq.X is not OBSERVABLE_X:
        errors.append("Python program symbols must not enter Stable Core exports")
    errors.extend(
        _validate_authorized_synthesis_classical(
            json.loads(
                (
                    ROOT / "contracts/synthesis-native-classical-candidate.json"
                ).read_text()
            )
        )
    )
    return errors


def _validate_terminal_instrument_admission(admission: Any) -> list[str]:
    """Protect the approved Runtime-only entry without exposing a pending stub."""

    import flagquantum as fq
    import flagquantum.runtime as runtime

    fields = {
        "proposal",
        "approval_record",
        "namespace",
        "entry",
        "signature",
        "implementation_required",
        "namespace_prefix",
        "result",
        "result_metadata",
    }
    if not isinstance(admission, dict) or set(admission) != fields:
        return ["terminal instrument admission fields differ from proposal 083"]
    errors: list[str] = []
    if (
        admission["namespace"] != "flagquantum.runtime"
        or admission["entry"] != "sample_terminal"
        or admission["proposal"]
        != "docs/development/API_CHANGE_PROPOSAL_083_TERMINAL_INSTRUMENT_SAMPLING.md"
        or admission["approval_record"]
        != "docs/api-changes/FQ-TERMINAL-INSTRUMENT-SAMPLING-20261023.md"
    ):
        errors.append(
            "terminal instrument admission must retain its approved owner and decision"
        )
    required = admission["implementation_required"]
    if type(required) is not bool or not isinstance(admission["signature"], str):
        return [*errors, "terminal instrument activation/signature has an invalid type"]
    prefix = admission["namespace_prefix"]
    if not isinstance(prefix, list) or not all(isinstance(x, str) for x in prefix):
        return [*errors, "terminal instrument Runtime prefix must be a name list"]
    entry = "sample_terminal"
    cutover = json.loads(NAMESPACE_CUTOVER.read_text())
    relocated = (
        cutover["runtime_exports"]
        if cutover["implementation_authorized"] is True
        else {}
    )
    expected = tuple(prefix) + ((entry,) if required else ()) + tuple(relocated)
    for name, qualified_name in relocated.items():
        owner, _, symbol = qualified_name.rpartition(".")
        if getattr(runtime, name, None) is not getattr(import_module(owner), symbol):
            errors.append(f"Runtime namespace cutover binding differs for {name}")
    if entry in prefix or tuple(runtime.__all__) != expected:
        errors.append(
            "Runtime exports differ from the approved terminal instrument stage"
        )
    if entry in fq.__all__ or hasattr(fq, entry):
        errors.append("terminal instrument sampling must not enter the stable root")
    present = hasattr(runtime, entry)
    function = getattr(runtime, entry, None)
    if required:
        if not callable(function):
            errors.append("activated terminal instrument Runtime entry is missing")
        elif str(inspect.signature(function, eval_str=False)) != admission["signature"]:
            errors.append(
                "terminal instrument Runtime signature differs from proposal 083"
            )
    elif present:
        errors.append(
            "pending terminal instrument admission must not publish an API stub"
        )
    if admission["result"] != {
        "kind": "sample",
        "qubits": [],
        "value_dtype": "int64",
        "value_device": "cpu",
        "statistics": {},
    }:
        errors.append(
            "terminal instrument result must reuse the approved MeasurementResult shape"
        )
    metadata = admission["result_metadata"]
    expected_fields = {
        "fields": {
            "outcome_labels",
            "probabilities",
            "probability_correction",
            "terminal_instrument",
        },
        "instrument_fields": {
            "schema",
            "version",
            "dimension",
            "dtype",
            "branches",
            "requested_seed",
            "effective_seed",
            "torch_version",
        },
        "branch_fields": {"label", "kraus"},
    }
    if not isinstance(metadata, dict) or set(metadata) != {
        *expected_fields,
        "schema",
        "version",
    }:
        errors.append("terminal instrument metadata descriptor has unapproved fields")
        return errors
    if (
        metadata["schema"] != "flagquantum.terminal_instrument"
        or metadata["version"] != "1.0"
    ):
        errors.append("terminal instrument metadata identity differs from proposal 083")
    for name, approved in expected_fields.items():
        value = metadata[name]
        if (
            not isinstance(value, list)
            or not all(isinstance(x, str) for x in value)
            or len(value) != len(approved)
            or set(value) != approved
        ):
            errors.append(
                f"terminal instrument metadata {name} differs from proposal 083"
            )
    return errors


def _validate_authorized_module_training(contract: dict[str, Any]) -> list[str]:
    import flagquantum as fq
    import flagquantum.training as training

    errors: list[str] = []
    extension = contract["stable_extension"]
    additions = set(extension["additions"])
    if set(training.__all__) != additions:
        errors.append("flagquantum.training exports differ from Proposal 005")
    if hasattr(fq.Module, "run"):
        errors.append("Module must not expose a run method")
    for name in ("require_value", "diagnostics"):
        if not callable(getattr(fq.ExecutionResult, name, None)):
            errors.append(f"ExecutionResult stable accessor is missing: {name}")
    diagnostics = fq.ExecutionResult().diagnostics()
    result_contract = contract["result_semantics"]
    if diagnostics.get("schema") != result_contract["diagnostics_schema"]:
        errors.append("ExecutionResult diagnostics schema changed")
    if diagnostics.get("version") != result_contract["diagnostics_version"]:
        errors.append("ExecutionResult diagnostics version changed")
    fields = [field.name for field in dataclasses.fields(fq.TrainingResult)]
    if fields != contract["training_result"]["fields"]:
        errors.append("TrainingResult fields differ from Proposal 005")
    if not isinstance(getattr(fq.TrainingResult, "final_loss", None), property):
        errors.append("TrainingResult.final_loss property is missing")
    return errors


def _validate_authorized_errors_module(contract: dict[str, Any]) -> list[str]:
    import flagquantum as fq
    import flagquantum.errors as errors_module
    import flagquantum.training as training
    from flagquantum.runtime.execution_plan_contract import (
        ExecutionPlanContractError,
    )

    errors: list[str] = []
    extension = contract["stable_extension"]
    if set(errors_module.__all__) != set(extension["additions"]):
        errors.append("flagquantum.errors exports differ from Proposal 006")
    mappings = {
        fq.IRValidationError: errors_module.ValidationError,
        fq.IRSerializationError: errors_module.SerializationError,
        ExecutionPlanContractError: errors_module.PlanningError,
        training.TrainingStateError: errors_module.ExecutionError,
    }
    for specific, category in mappings.items():
        if not issubclass(specific, category):
            errors.append(f"{specific.__name__} is outside its approved error category")
    if "deployment_binding" in inspect.signature(fq.Module).parameters:
        errors.append("Module must not own deployment_binding")
    if (
        "deployment_binding"
        in fq.Module(lambda p: fq.Circuit(1).ry(0, p[0]), 1).get_extra_state()
    ):
        errors.append("Module extra state must not own deployment_binding")
    return errors


def _validate_authorized_extension_protocol(contract: dict[str, Any]) -> list[str]:
    import flagquantum as fq
    import flagquantum.ecosystem.extensions as extensions
    from flagquantum.errors import CapabilityError, ExecutionError, FlagQuantumError

    errors: list[str] = []
    declared = contract["stable_extensions"]
    expected = {
        str(name)
        for section in declared
        if section["namespace"] == "flagquantum.ecosystem.extensions"
        for name in section["additions"]
    }
    if set(extensions.__all__) != expected:
        errors.append(
            "flagquantum.ecosystem.extensions exports differ from its approved contract"
        )
    leaked = sorted(expected & set(fq.__all__))
    if leaked:
        errors.append(
            "extension protocol names must not enter the stable root: "
            + ", ".join(leaked)
        )
    if contract["protocol_semantics"]["sdk_api_version"] != extensions.SDK_API_VERSION:
        errors.append("extension SDK API version differs from its approved contract")
    mappings = {
        extensions.ExtensionError: FlagQuantumError,
        extensions.ExtensionCompatibilityError: CapabilityError,
        extensions.ExtensionLifecycleError: ExecutionError,
    }
    for specific, category in mappings.items():
        if not issubclass(specific, category):
            errors.append(f"{specific.__name__} is outside its approved error category")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="unsupported: retained API contracts must be reviewed manually",
    )
    args = parser.parse_args(argv)
    if args.write:
        parser.error("automatic API contract regeneration is disabled")
    errors = validate()
    if errors:
        print("\n".join(errors))
        return 1
    print("public API migration baseline passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
