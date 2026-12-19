"""A hardware lane must reject empty, skipped and fallback-only acceptance."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import tools.ci.run_ascend as run_ascend_module
from tools.ci.run_ascend import (
    DEFAULT_LOCK,
    TESTS,
    build_run_environment,
    load_environment_lock,
    locked_package_versions,
    resolve_accelerator_identity,
    validate_accelerator_identity,
    validate_environment,
    validate_report,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


def test_ascend_lock_pins_the_qualified_single_device_stack() -> None:
    lock = load_environment_lock()
    assert lock["schema"] == "flagquantum_ascend_environment_lock_v1"
    assert lock["hardware"]["family"] == "Ascend"
    assert lock["hardware"]["architecture"] == "aarch64"
    image = lock["container_image"]
    assert image["tag"] == "tk-flagos-train-env:cann901-flagtree-20261010"
    assert image["immutable_id"] == (
        "sha256:b27809be3dfba2dc79141ebc1912bff8c7c41c600cbf80c30445f4361333ad59"
    )
    assert lock["python"] == "3.11.17"
    assert lock["torch"]["package"] == "2.10.0+cpu"
    assert lock["torch"]["distribution_variant"] == "cpu_control"
    assert lock["torch_fl"]["repository"] == (
        "https://github.com/flagos-ai/Torch-FL.git"
    )
    assert lock["torch_fl"]["commit"] == ("1dbc538f1078e1cc911b722c136b750e15d04b34")
    assert lock["torch_fl"]["package"] == "2.10.1+cann9.0.0"
    assert lock["torch_fl"]["qualified_wheel"]["sha256"] == (
        "c9277a535ae540e6a2c09029af58167bb44a733482d44b8c05f67220fc3b137e"
    )
    assert lock["flagtree"]["package"] == "0.7.0+ascend3.5"
    assert lock["flag_gems"]["package"] == "5.4.0"
    assert lock["cann"] == "9.0.1"
    assert lock["flagcx"]["required"] is False
    assert lock["flagcx"]["qualified_environment_presence"] == "absent"
    contract = lock["runtime_contract"]
    assert contract["logical_device"] == "flagos:0"
    assert contract["visible_device_count"] == 1
    assert contract["simulation_engine"] == "triton_tle_statevector"
    assert contract["compiler_distribution"] == "flagtree"
    assert contract["compiler_target"] == "ascend"
    assert contract["qubit_counts"] == [2, 4, 8, 12, 16]
    assert lock["triton_cache"] == {
        "policy": "fresh_per_run",
        "relative_path": "triton-cache",
        "override_inherited": True,
    }


def test_ascend_lock_does_not_promote_development_evidence() -> None:
    lock = json.loads(DEFAULT_LOCK.read_text(encoding="utf-8"))
    assert lock["production_install_supported"] is False
    assert lock["claim_boundary"] == {
        "artifact_class": "development_reference",
        "hardware_certification": False,
        "production_readiness": False,
        "scalability_claim_allowed": False,
        "peak_performance_claim_allowed": False,
        "route_fallback_certification": False,
        "distributed_communication_certification": False,
    }


def test_ascend_environment_enforces_python_and_package_versions() -> None:
    lock = load_environment_lock()
    expected = locked_package_versions(lock)
    validate_environment(
        lock,
        python_version=lock["python"],
        package_versions=expected,
    )
    with pytest.raises(RuntimeError, match="environment lock mismatch.*python"):
        validate_environment(
            lock,
            python_version="3.11.16",
            package_versions=expected,
        )
    drifted = deepcopy(expected)
    drifted["torch-fl"] = "2.10.0+cann9.0.0"
    with pytest.raises(RuntimeError, match="torch-fl expected"):
        validate_environment(
            lock,
            python_version=lock["python"],
            package_versions=drifted,
        )
    missing = deepcopy(expected)
    missing.pop("flagtree")
    with pytest.raises(RuntimeError, match="flagtree expected"):
        validate_environment(
            lock,
            python_version=lock["python"],
            package_versions=missing,
        )


def test_ascend_run_environment_overrides_inherited_triton_cache(
    tmp_path: Path,
) -> None:
    output = tmp_path / "fresh-output"
    environment = build_run_environment(
        output,
        base={
            "TRITON_CACHE_DIR": "/root/.triton/cache",
            "FLAGOS_LOG": "fallback",
            "GEMS_VENDOR": "cuda",
            "PYTHONPATH": "/existing/python/path",
        },
    )
    assert environment["FLAGQUANTUM_TEST_ASCEND"] == "1"
    assert environment["GEMS_VENDOR"] == "ascend"
    assert environment["FQ_SV_RUNTIME_MODE"] == "portable"
    assert environment["ASCEND_RT_VISIBLE_DEVICES"] == "0"
    assert environment["FLAGOS_LOG"] == "dispatch,fallback"
    assert environment["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert environment["TRITON_CACHE_DIR"] == str((output / "triton-cache").resolve())
    assert environment["PYTHONPATH"].split(":", 1)[-1] == "/existing/python/path"


@pytest.mark.parametrize("tag", ("skipped", "failure", "error"))
def test_incomplete_hardware_cases_cannot_make_the_lane_green(
    tmp_path: Path, tag: str
) -> None:
    report = tmp_path / "native.xml"
    report.write_text(
        f'<testsuite><testcase name="native"><{tag}/></testcase></testsuite>'
    )
    with pytest.raises(RuntimeError, match="Incomplete Ascend regression"):
        validate_report(report, ())


def test_no_collected_hardware_cases_is_not_a_success(tmp_path: Path) -> None:
    report = tmp_path / "native.xml"
    report.write_text("<testsuites><testsuite/></testsuites>")
    with pytest.raises(RuntimeError, match="collected no test cases"):
        validate_report(report, ())


def test_a_case_outside_a_junit_suite_is_not_a_report(tmp_path: Path) -> None:
    report = tmp_path / "native.xml"
    report.write_text('<testcase name="unaccounted"/>')
    with pytest.raises(RuntimeError, match="did not produce a JUnit suite"):
        validate_report(report, ())


def test_native_cases_require_clean_logs_and_preserve_all_suites(
    tmp_path: Path,
) -> None:
    report, log = tmp_path / "native.xml", tmp_path / "native.log"
    report.write_text(
        '<testsuites><testsuite><testcase name="circuit"/></testsuite>'
        '<testsuite><testcase name="dynamics"/></testsuite></testsuites>'
    )
    log.write_text(
        "[flagos dispatch] view_as_real -> ascend\nnative gradient and replay passed\n"
    )
    assert validate_report(report, (log,)) == 2
    log.write_text("[flagos cpu_fallback] unexpected storage copy\n")
    with pytest.raises(RuntimeError, match="CPU fallback observed"):
        validate_report(report, (log,))


def test_hardware_lane_rejects_non_ascend_view_as_real_dispatch(
    tmp_path: Path,
) -> None:
    report, log = tmp_path / "native.xml", tmp_path / "native.log"
    report.write_text('<testsuite><testcase name="statevector"/></testsuite>')
    log.write_text(
        "[flagos dispatch] view_as_real -> cpu\n"
        "[flagos dispatch] view_as_real -> ascend\n"
    )
    with pytest.raises(RuntimeError, match="view_as_real dispatched to 'cpu'"):
        validate_report(report, (log,))


def test_hardware_lane_requires_view_as_real_ascend_dispatch(
    tmp_path: Path,
) -> None:
    report, log = tmp_path / "native.xml", tmp_path / "native.log"
    report.write_text('<testsuite><testcase name="statevector"/></testsuite>')
    log.write_text("all native tests completed\n")
    with pytest.raises(RuntimeError, match="No Ascend view_as_real dispatch"):
        validate_report(report, (log,))


def test_ascend_runner_includes_the_triton_tle_statevector_regression() -> None:
    assert "tests/integration/test_ascend_flagos_statevector.py" in TESTS


@pytest.mark.parametrize(
    ("observed", "expected"),
    [
        ("Ascend910B", "Ascend910B"),
        ("Ascend910C", "Ascend910C"),
        (" Huawei-Ascend910B ", "Huawei-Ascend910B"),
    ],
)
def test_ascend_hardware_identity_accepts_the_ascend_family(
    observed: str, expected: str
) -> None:
    lock = load_environment_lock()
    assert validate_accelerator_identity(lock, observed) == expected


@pytest.mark.parametrize("observed", (None, "", "NVIDIA A100", "CUDA A800"))
def test_ascend_hardware_identity_rejects_other_vendors(
    observed: str | None,
) -> None:
    lock = load_environment_lock()
    with pytest.raises(RuntimeError, match="must declare an Ascend model"):
        validate_accelerator_identity(lock, observed)


def test_explicit_ascend_model_override_takes_precedence() -> None:
    lock = load_environment_lock()
    assert (
        resolve_accelerator_identity(
            lock,
            object(),
            environment={"FLAGQUANTUM_ACCELERATOR_MODEL": "Ascend910C"},
        )
        == "Ascend910C"
    )


def test_explicit_empty_ascend_override_does_not_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = load_environment_lock()
    monkeypatch.setattr(run_ascend_module, "_ascend_triton_arch", lambda: "Ascend910B")
    with pytest.raises(RuntimeError, match="must declare an Ascend model"):
        resolve_accelerator_identity(
            lock,
            object(),
            environment={"FLAGQUANTUM_ACCELERATOR_MODEL": ""},
        )


@pytest.mark.parametrize("observed", ("Ascend910B", "Ascend910C", "Ascend910_9382"))
def test_ascend_model_is_detected_from_the_triton_driver(
    monkeypatch: pytest.MonkeyPatch, observed: str
) -> None:
    lock = load_environment_lock()
    monkeypatch.setattr(run_ascend_module, "_ascend_triton_arch", lambda: observed)
    assert resolve_accelerator_identity(lock, object(), environment={}) == observed


def test_ascend_model_falls_back_to_torch_flagos_device_properties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = load_environment_lock()
    monkeypatch.setattr(run_ascend_module, "_ascend_triton_arch", lambda: None)
    runtime = SimpleNamespace(
        flagos=SimpleNamespace(
            get_device_properties=lambda index: SimpleNamespace(name="Ascend910B")
        )
    )
    assert resolve_accelerator_identity(lock, runtime, environment={}) == "Ascend910B"


def test_ascend_model_falls_back_to_torch_flagos_device_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = load_environment_lock()
    monkeypatch.setattr(run_ascend_module, "_ascend_triton_arch", lambda: None)
    runtime = SimpleNamespace(
        flagos=SimpleNamespace(get_device_name=lambda index: "Ascend910B")
    )
    assert resolve_accelerator_identity(lock, runtime, environment={}) == "Ascend910B"


def test_missing_runtime_ascend_model_fails_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = load_environment_lock()
    monkeypatch.setattr(run_ascend_module, "_ascend_triton_arch", lambda: None)
    with pytest.raises(RuntimeError, match="must declare an Ascend model"):
        resolve_accelerator_identity(
            lock,
            SimpleNamespace(flagos=SimpleNamespace()),
            environment={},
        )


def test_ascend_dispatch_preserves_cuda_default_and_matches_scale_set() -> None:
    workflow = (ROOT / ".github/workflows/flagos-reference.yml").read_text()
    assert "910c" not in workflow.casefold()
    document = yaml.safe_load(workflow)
    events = document.get("on", document.get(True))
    assert set(events) == {"schedule", "workflow_dispatch"}
    assert len(events["schedule"]) == 1
    assert events["schedule"][0]["cron"].split()[-1] == "1"
    choice = events["workflow_dispatch"]["inputs"]["platform"]
    assert choice["default"] == "cuda"
    assert set(choice["options"]) == {"cuda", "ascend"}
    cuda = document["jobs"]["statevector-local-p0"]
    assert cuda["if"] == "${{ inputs.platform != 'ascend' }}"
    native = document["jobs"]["ascend-native"]
    assert native["needs"] == "prepare-ascend-source"
    scheduled_or_ascend = (
        "${{ github.event_name == 'schedule' || inputs.platform == 'ascend' }}"
    )
    assert native["if"] == scheduled_or_ascend
    assert document["jobs"][native["needs"]]["if"] == scheduled_or_ascend
    assert native["runs-on"] == "flagquantum-ascend"
    assert native["concurrency"]["group"] == "flagquantum-ascend"
    transfer = next(
        step
        for step in native["steps"]
        if "actions/download-artifact@" in step.get("uses", "")
    )
    assert transfer["with"]["digest-mismatch"] == "error"
    restore = next(
        step["run"]
        for step in native["steps"]
        if step.get("name", "").startswith("Restore and verify")
    )
    assert 'test "$sha" = "$GITHUB_SHA"' in restore
    assert 'test "$(git rev-parse HEAD)" = "$GITHUB_SHA"' in restore
    run_ascend = next(
        step["run"]
        for step in native["steps"]
        if "tools/ci/run_ascend.py" in step.get("run", "")
    )
    assert "--expected-devices 1" in run_ascend
    assert "--expected-devices 2" not in run_ascend
    assert '--output-dir "${RUNNER_TEMP}/ascend"' in run_ascend
