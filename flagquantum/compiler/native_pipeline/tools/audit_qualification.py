"""Audit reproducibility reports for the native Level 2 candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, TypeAlias

_JsonObject: TypeAlias = dict[str, Any]
_CaseKey: TypeAlias = tuple[str, str]
_BasisCaseKey: TypeAlias = tuple[str, str, str]

_ROTATIONAL = ["rx", "rz", "cz"]
_DIRECTED = ["rz", "sx", "x", "cx"]
_OUTPUT_FIELDS = (
    "output_identity",
    "initial_layout",
    "final_layout",
    "total_gates",
    "two_qubit_gates",
    "depth",
)
_DYNAMIC_METRICS = ("two_qubit_gates", "depth", "physical_word_count")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _key(case: _JsonObject) -> tuple[str, str]:
    return case["circuit"], case["topology"]


def _feedback_key(row: _JsonObject) -> tuple[tuple[str, str], list[str], int, int]:
    return _key(row), row["basis"], row["width"]["logical"], row["width"]["physical"]


def _ratios(pairs: list[tuple[float, float]]) -> dict[str, int | float]:
    values = []
    for candidate, reference in pairs:
        _require(
            math.isfinite(candidate)
            and math.isfinite(reference)
            and candidate > 0
            and reference > 0,
            "benchmark timings must be positive and finite",
        )
        values.append(candidate / reference)
    return {
        "cases": len(values),
        "faster": sum(value < 1 for value in values),
        "median_ratio": median(values),
        "worst_ratio": max(values),
    }


def _static(
    report: _JsonObject, cases: list[_JsonObject], basis: list[str]
) -> tuple[_JsonObject, dict[tuple[str, str], str]]:
    _require(
        report["complete"] and report["sample_receipts"], "incomplete static report"
    )
    _require(report["target"] == basis, "static target basis mismatch")
    _require(
        [_key(case) for case in report["cases"]] == list(map(_key, cases)),
        "static fixture cases or order differ",
    )
    payloads = {}
    native_qiskit: dict[str, list[tuple[float, float]]] = {
        key: []
        for key in (
            "full_compile_ms",
            "verification_ms",
            "simulation_ms",
            "end_to_end_ms",
        )
    }
    native_main = []
    for row, fixture in zip(report["cases"], cases, strict=True):
        key = _key(row)
        _require(
            (row["qubits"], row["edges"]) == (fixture["qubits"], fixture["edges"]),
            f"static topology differs for {key}",
        )
        native, qiskit, main = row["b"], row["q"], row["a"]
        expected = qiskit["raw"][0]
        for arm in (native, qiskit):
            _require(len(arm["raw"]) == report["repeats"], f"missing repeats for {key}")
            _require(
                all(
                    sample[field] == expected[field]
                    for sample in arm["raw"]
                    for field in _OUTPUT_FIELDS
                ),
                f"static device output differs for {key}",
            )
            _require(
                all(
                    0 <= arm[field] < 1e-9
                    for field in ("max_replay_error", "max_simulation_error")
                ),
                f"static semantic check failed for {key}",
            )
        payloads[key] = expected["output_identity"]
        receipt = native["raw"][0]["receipt_identity"]
        _require(
            all(sample["receipt_identity"] == receipt for sample in native["raw"]),
            f"native receipt changes across repeats for {key}",
        )
        if row["circuit"] == "dnn_n8":
            baseline_max = {"line": 109, "ladder": 64}[row["topology"]]
            _require(
                expected["two_qubit_gates"] <= baseline_max, f"DNN regression for {key}"
            )
        candidate = native["median"]["end_to_end_ms"]
        for stage, pairs in native_qiskit.items():
            pairs.append((native["median"][stage], qiskit["median"][stage]))
        if "unsupported" not in main:
            native_main.append((candidate, main["median"]["end_to_end_ms"]))
    return {
        "versus_qiskit": {
            stage: _ratios(pairs) for stage, pairs in native_qiskit.items()
        },
        "versus_main_supported": _ratios(native_main) if native_main else None,
        "main_unsupported": len(cases) - len(native_main),
    }, payloads


def _feedback(report: _JsonObject, cases: list[_JsonObject]) -> _JsonObject:
    _require(
        report["complete"] and report["source_recompiled"], "incomplete feedback report"
    )
    ordered = [
        (_key(case), basis, case["qubits"], case["qubits"] + int(wider) * 2)
        for basis, group, wider in (
            (_ROTATIONAL, cases, False),
            (_DIRECTED, cases, False),
            (_DIRECTED, cases[::3], True),
        )
        for case in group
    ]
    actual = list(map(_feedback_key, report["cases"]))
    _require(actual == ordered, "feedback fixture cases, topology or basis differ")
    timings: dict[str, list[tuple[float, float]]] = {
        stage: []
        for stage in ("compile", "seal", "receipt_replay", "simulation", "total")
    }
    differences = []
    for row in report["cases"]:
        native, qiskit = row["native"], row["qiskit"]
        _require(
            all(
                native[field] == qiskit[field]
                for field in ("initial_layout", "final_layout")
            ),
            f"feedback placement differs for {_key(row)}",
        )
        _require(
            all(
                0 <= arm[field] < 1e-9
                for arm in (native, qiskit)
                for field in ("probability_error", "auxiliary_leakage")
            ),
            f"feedback semantic check failed for {_key(row)}",
        )
        _require(
            type(native["branch_trace_count"]) is int
            and native["branch_trace_count"] > 0,
            "missing native branch evidence",
        )
        if row["circuit"] == "dnn_n8":
            _require(
                native["two_qubit_gates"] <= qiskit["two_qubit_gates"],
                f"dynamic DNN regression for {_key(row)}",
            )
        deltas = {
            field: native[field] - qiskit[field]
            for field in _DYNAMIC_METRICS
            if native[field] != qiskit[field]
        }
        if deltas:
            differences.append(
                {
                    "circuit": row["circuit"],
                    "topology": row["topology"],
                    "basis": row["basis"],
                    "width": row["width"],
                    "native_minus_qiskit": deltas,
                }
            )
        for stage, pairs in timings.items():
            pairs.append((row["ms"]["native"][stage], row["ms"]["qiskit"][stage]))
    return {
        "timings": {stage: _ratios(pairs) for stage, pairs in timings.items()},
        "native_metric_differences": differences,
    }


def _feedback_main(
    report: _JsonObject, measured: _JsonObject, main_revision: str
) -> _JsonObject:
    _require(
        report["main"] == main_revision,
        "feedback main revision differs from static main",
    )
    _require(
        report["entry_point"] == "create_dynamic_deployment_package",
        "feedback main did not exercise the deployment entry point",
    )
    rows = report["cases"]
    _require(
        list(map(_feedback_key, rows)) == list(map(_feedback_key, measured["cases"])),
        "feedback main fixture cases, topology or basis differ",
    )
    for row in rows:
        reason = row.get("reason")
        _require(
            type(row["admitted"]) is bool
            and (row["admitted"] or isinstance(reason, str) and bool(reason.strip())),
            f"missing feedback deployment result for {_key(row)}",
        )
    admitted = sum(row["admitted"] for row in rows)
    return {"admitted": admitted, "unsupported": len(rows) - admitted}


def _static_operators(
    report: _JsonObject,
    layouts: dict[_BasisCaseKey, tuple[list[int], list[int]]],
    payloads: dict[_BasisCaseKey, str],
    receipts: dict[_BasisCaseKey, str],
    widths: dict[_CaseKey, int],
) -> _JsonObject:
    _require(
        report["complete"] is True and report["seed"] == 19,
        "incomplete static operator report",
    )
    rows = report["cases"]
    by_case = {(*_key(row), row["basis"]): row for row in rows}
    _require(
        len(rows) == len(by_case) and by_case.keys() == payloads.keys(),
        "static operator fixture cases differ",
    )
    for key, row in by_case.items():
        _require(
            (row["openqasm_sha256"], row["receipt"]) == (payloads[key], receipts[key]),
            f"static operator payload or receipt differs for {key}",
        )
        _require(
            (row["initial_layout"], row["final_layout"]) == layouts[key],
            f"static operator layout differs for {key}",
        )
        _require(
            row["basis_columns"] == 2 ** widths[_key(row)]
            and 0 <= row["max_amplitude_residual"] < 1e-9,
            f"static operator check failed for {key}",
        )
    return {
        "cases": len(rows),
        "max_amplitude_residual": max(row["max_amplitude_residual"] for row in rows),
    }


def _feedback_instruments(report: _JsonObject, measured: _JsonObject) -> _JsonObject:
    _require(
        report["complete"] is True and report["seed"] == measured["seed"],
        "incomplete feedback instrument report",
    )
    rows = report["cases"]
    _require(
        len(rows) == len(measured["cases"]), "feedback instrument case count differs"
    )
    metrics = (
        "max_amplitude_residual",
        "max_auxiliary_amplitude",
        "max_history_probability_error",
    )
    for row, evidence in zip(rows, measured["cases"], strict=True):
        key = _key(evidence)
        qualification = evidence["qualification"]["native"]
        label = "rotational" if evidence["basis"] == _ROTATIONAL else "ibm-rz-sx-cx"
        _require(
            _key(row) == key
            and row["basis"] == label
            and (row["logical_width"], row["physical_width"])
            == (evidence["width"]["logical"], evidence["width"]["physical"]),
            f"feedback instrument target differs for {key}",
        )
        _require(
            row["openqasm_sha256"] == qualification["openqasm_sha256"]
            and row["receipt"] == qualification["receipt_sha256"],
            f"feedback instrument payload or receipt differs for {key}",
        )
        _require(
            all(
                row[field] == evidence["native"][field]
                for field in ("initial_layout", "final_layout")
            ),
            f"feedback instrument layout differs for {key}",
        )
        _require(
            row["basis_columns"] == 2 ** row["logical_width"]
            and row["history_phases"] > 0
            and all(0 <= row[field] < 1e-9 for field in metrics),
            f"feedback instrument check failed for {key}",
        )
    return {
        "cases": len(rows),
        **{field: max(row[field] for row in rows) for field in metrics},
    }


def _projected_v3(
    report: _JsonObject,
    cases: list[_JsonObject],
    payloads: dict[_BasisCaseKey, str],
    receipts: dict[_BasisCaseKey, str],
) -> _JsonObject:
    _require(
        report["complete"] is True and report["seed"] == 19 and report["shots"] == 2048,
        "incomplete projected V3 rehearsal",
    )
    expected = [
        (_key(case), basis, case["qubits"], case["qubits"] + extra)
        for basis, group, extra in (
            ("rotational", cases, 0),
            ("ibm-rz-sx-cx", cases, 0),
            ("ibm-rz-sx-cx", cases[::3], 2),
        )
        for case in group
    ]
    rows = report["cases"]
    actual = [
        (_key(row), row["basis"], row["logical_width"], row["physical_width"])
        for row in rows
    ]
    _require(expected == actual, "projected V3 rehearsal coverage differs")
    for row in rows:
        key = (*_key(row), row["basis"])
        same_width = row["physical_width"] == row["logical_width"]
        if same_width:
            _require(
                (row["openqasm_sha256"], row["receipt"])
                == (payloads[key], receipts[key]),
                f"projected V3 payload or receipt differs for {key}",
            )
        _require(
            row["preflight"] == "accepted"
            and row["observed_shots"] == report["shots"]
            and 0
            <= row["maximum_marginal_sample_error"]
            <= row["familywise_hoeffding_bound"]
            and row["matched_prequalified_counts"] is same_width,
            f"projected V3 rehearsal did not verify samples for {key}",
        )
        _require(
            row["tampered_envelopes_rejected"] == 3
            and row["tampered_receipt_rejected"] is True
            and row["detached_source_rejected"] is True,
            f"projected V3 rehearsal did not reject all substitutions for {key}",
        )
        _require(
            row["deployment"]
            == "ProgramArtifactV3 deployment requires matching version 3 evidence",
            f"unexpected public V3 deployment result for {key}",
        )
    return {
        "cases": len(rows),
        "matched_timed_payloads": len(payloads),
        "public_deployment_admissions": 0,
    }


def _dynamic_provider_cohort(report: _JsonObject, measured: _JsonObject) -> _JsonObject:
    _require(
        report["complete"] is True
        and report["seed"] == measured["seed"]
        and report["native_compiler_import_blocked_in_replay"] is True,
        "incomplete offline provider cohort",
    )
    rows = report["cases"]
    _require(len(rows) == len(measured["cases"]), "offline provider case count differs")
    for row, evidence in zip(rows, measured["cases"], strict=True):
        key = _key(evidence)
        basis = "rotational" if evidence["basis"] == _ROTATIONAL else "ibm-rz-sx-cx"
        _require(
            _key(row) == key
            and row["basis"] == basis
            and (row["logical_width"], row["physical_width"])
            == (evidence["width"]["logical"], evidence["width"]["physical"]),
            f"offline provider target differs for {key}",
        )
        _require(
            row["full_payload_sha256"]
            == evidence["qualification"]["native"]["openqasm_sha256"],
            f"offline provider tested a different full payload for {key}",
        )
        _require(
            row["full_rejection"]
            == "projected_dynamic_provider_classical_assignments_unqualified",
            f"unexpected full-case provider admission for {key}",
        )
        _require(
            row["verified_shots"] == report["shots"]
            and 1 <= row["sample_pairs"] <= report["shots"]
            and 0 <= row["max_joint_cell_error"] <= row["familywise_hoeffding_bound"],
            f"offline provider variant did not verify paired samples for {key}",
        )
    return {
        "offline_variants_replayed": len(rows),
        "verified_shots": sum(row["verified_shots"] for row in rows),
        "full_measured_payloads_matched": len(rows),
        "full_cases_rejected_by_admission": len(rows),
    }


def audit(paths: dict[str, Path]) -> _JsonObject:
    data = {name: json.loads(path.read_text()) for name, path in paths.items()}
    fixture_hash = _digest(paths["fixtures"])
    cases = data.pop("fixtures")["cases"]
    _require(
        len(cases) == len(set(map(_key, cases))) == 15, "expected 15 distinct fixtures"
    )
    _require(
        all(report["fixture_sha256"] == fixture_hash for report in data.values()),
        "fixture SHA-256 mismatch",
    )
    rot, directed, feedback = (
        data[name] for name in ("rotational", "directed", "feedback")
    )
    _require(
        all(r["qiskit"] == "2.6.2" for r in (rot, directed, feedback)),
        "expected Qiskit 2.6.2",
    )
    for field in ("main", "configuration", "host", "python", "torch", "threads"):
        _require(
            rot[field] == directed[field], f"static {field} differs across reports"
        )
    rot_summary, rot_payloads = _static(rot, cases, _ROTATIONAL)
    dir_summary, dir_payloads = _static(directed, cases, _DIRECTED)
    expected = {}
    for basis, by_case in (
        ("rotational", rot_payloads),
        ("ibm-rz-sx-cx", dir_payloads),
    ):
        expected.update({(*key, basis): digest for key, digest in by_case.items()})
    receipts = {}
    for name in ("runtime", "handoff"):
        rows = data[name]["cases"]
        observed_payloads = {
            (*_key(row), row["basis"]): row["openqasm_sha256"] for row in rows
        }
        _require(
            len(rows) == len(observed_payloads) and observed_payloads == expected,
            f"{name} payloads differ from the measured native results",
        )
        receipts[name] = {(*_key(row), row["basis"]): row["receipt"] for row in rows}
        _require(data[name]["seed"] == feedback["seed"] == 19, f"{name} seed mismatch")
    _require(
        receipts["runtime"] == receipts["handoff"],
        "runtime and handoff receipts differ",
    )

    runtime = data["runtime"]
    widths = {_key(case): case["qubits"] for case in cases}
    for row in runtime["cases"]:
        counts = row["counts"]
        _require(
            runtime["shots"] == 2048
            and sum(counts.values()) == 2048
            and all(
                len(bits) == widths[_key(row)]
                and set(bits) <= {"0", "1"}
                and type(count) is int
                and count > 0
                for bits, count in counts.items()
            ),
            f"invalid sample counts for {_key(row)}",
        )
        _require(
            0
            <= row["maximum_marginal_sample_error"]
            <= row["familywise_hoeffding_bound"],
            f"sample marginal error for {_key(row)}",
        )
    handoffs = data["handoff"]["cases"]
    result = {
        "fixture_sha256": fixture_hash,
        "report_sha256": {
            name: _digest(path) for name, path in paths.items() if name != "fixtures"
        },
        "main_revision": rot["main"],
        "qiskit": "2.6.2",
        "static_rotational": rot_summary,
        "static_directed": dir_summary,
        "dynamic_feedback_versus_qiskit": _feedback(feedback, cases),
        "local_sample_replays": len(runtime["cases"]),
        "public_v2_restoration_preflights": sum(
            row["restored_v2_preflight"] == "accepted" for row in handoffs
        ),
        "public_v2_restoration_source_admissions": sum(
            row["restored_v2_compilation_result"] == "accepted" for row in handoffs
        ),
        "public_projected_entry": "not measured by these reports",
    }
    if "feedback_main" in data:
        result["dynamic_feedback_main_admission"] = _feedback_main(
            data["feedback_main"],
            feedback,
            rot["main"],
        )
    if "static_operators" in data:
        layouts = {
            (*_key(row), label): (sample["initial_layout"], sample["final_layout"])
            for label, report in (("rotational", rot), ("ibm-rz-sx-cx", directed))
            for row in report["cases"]
            for sample in row["b"]["raw"][:1]
        }
        result["static_operator_equivalence"] = _static_operators(
            data["static_operators"],
            layouts,
            expected,
            receipts["handoff"],
            widths,
        )
    if "feedback_instruments" in data:
        result["dynamic_feedback_instrument_equivalence"] = _feedback_instruments(
            data["feedback_instruments"],
            feedback,
        )
    if "projected_v3" in data:
        result["projected_v3_rehearsal"] = _projected_v3(
            data["projected_v3"],
            cases,
            expected,
            receipts["handoff"],
        )
    if "dynamic_provider" in data:
        result["dynamic_provider_rehearsal"] = _dynamic_provider_cohort(
            data["dynamic_provider"], feedback
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fixtures",
        "rotational",
        "directed",
        "feedback",
        "runtime",
        "handoff",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in (
        "feedback-main",
        "static-operators",
        "feedback-instruments",
        "projected-v3",
        "dynamic-provider",
    ):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    try:
        result = audit(
            {name: path for name, path in vars(args).items() if path is not None}
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Qualification audit failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
