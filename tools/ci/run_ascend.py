#!/usr/bin/env python3
"""Run the Ascend Triton-TLE statevector regression on Torch-FL."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK = ROOT / "tools" / "ci" / "ascend_reference.lock.json"
LOCK_SCHEMA = "flagquantum_ascend_environment_lock_v1"
LOCKED_PACKAGE_COMPONENTS = ("torch", "torch_fl", "flagtree", "flag_gems")
TESTS = (
    "tests/integration/test_ascend_flagos_statevector.py",
    "tests/integration/test_ascend_circuit_workflows.py",
    "tests/integration/test_ascend_native_dynamics.py",
    "tests/test_ascend_910c_training.py",
)
PYTEST_LAUNCHER = (
    "import sys\n"
    "import torch_fl\n"
    "import pytest\n"
    "raise SystemExit(pytest.main(sys.argv[1:]))\n"
)


def load_environment_lock(path: Path = DEFAULT_LOCK) -> dict[str, Any]:
    """Load and validate the Ascend hardware regression environment lock."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != LOCK_SCHEMA:
        raise RuntimeError(f"Unsupported Ascend environment lock schema in {path}")
    return cast(dict[str, Any], payload)


def locked_package_versions(lock: Mapping[str, Any]) -> dict[str, str]:
    """Return metadata distribution names and versions pinned by the lock."""

    return {
        str(lock[component]["distribution"]): str(lock[component]["package"])
        for component in LOCKED_PACKAGE_COMPONENTS
    }


def validate_environment(
    lock: Mapping[str, Any],
    *,
    python_version: str,
    package_versions: Mapping[str, str | None],
) -> None:
    """Fail when the active interpreter or provider stack drifts from the lock."""

    mismatches: list[str] = []
    expected_python = str(lock["python"])
    if python_version != expected_python:
        mismatches.append(
            f"python expected {expected_python}, installed {python_version}"
        )
    for distribution, expected_version in locked_package_versions(lock).items():
        installed = package_versions.get(distribution)
        if installed != expected_version:
            mismatches.append(
                f"{distribution} expected {expected_version}, installed {installed}"
            )
    if mismatches:
        raise RuntimeError("Ascend environment lock mismatch: " + "; ".join(mismatches))


def validate_accelerator_identity(lock: Mapping[str, Any], observed: str | None) -> str:
    """Require a provisioned Huawei Ascend model without pinning one SKU."""

    family = str(lock["hardware"]["family"])
    normalized_family = "".join(
        character for character in family.casefold() if character.isalnum()
    )
    normalized_observed = "".join(
        character for character in (observed or "").casefold() if character.isalnum()
    )
    if not normalized_family or normalized_family not in normalized_observed:
        raise RuntimeError(
            "The hardware lane must declare an "
            f"{family} model via the runtime or FLAGQUANTUM_ACCELERATOR_MODEL, "
            f"observed {observed!r}"
        )
    return str(observed).strip()


def _ascend_triton_arch() -> str | None:
    """Return the SoC name reported by the Ascend Triton driver."""

    try:
        driver = importlib.import_module("triton.backends.ascend.driver")
    except (ImportError, OSError):
        return None
    npu_utils = getattr(driver, "NPUUtils", None)
    if not callable(npu_utils):
        return None
    try:
        observed = npu_utils().get_arch()
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return None
    if observed is None:
        return None
    model = str(observed).strip()
    return model or None


def _torch_flagos_model(torch_module: Any) -> str | None:
    flagos = getattr(torch_module, "flagos", None)
    if flagos is None:
        return None
    name_getter = getattr(flagos, "get_device_name", None)
    if callable(name_getter):
        try:
            observed = name_getter(0)
        except (AttributeError, OSError, RuntimeError, TypeError):
            observed = None
        if observed is not None:
            model = str(observed).strip()
            if model:
                return model
    properties_getter = getattr(flagos, "get_device_properties", None)
    if not callable(properties_getter):
        return None
    try:
        observed = getattr(properties_getter(0), "name", None)
    except (AttributeError, OSError, RuntimeError, TypeError):
        return None
    if observed is None:
        return None
    model = str(observed).strip()
    return model or None


def _runtime_accelerator_model(torch_module: Any) -> str | None:
    return _ascend_triton_arch() or _torch_flagos_model(torch_module)


def resolve_accelerator_identity(
    lock: Mapping[str, Any],
    torch_module: Any,
    *,
    environment: Mapping[str, str] | None = None,
) -> str:
    """Use an explicit model override, otherwise query the active runtime."""

    selected_environment = os.environ if environment is None else environment
    if "FLAGQUANTUM_ACCELERATOR_MODEL" in selected_environment:
        observed: str | None = selected_environment["FLAGQUANTUM_ACCELERATOR_MODEL"]
    else:
        observed = _runtime_accelerator_model(torch_module)
    return validate_accelerator_identity(lock, observed)


def _validate_container_identity(
    lock: Mapping[str, Any], observed: str | None
) -> str | None:
    if not observed:
        return None
    image = lock["container_image"]
    accepted = {str(image["tag"]), str(image["immutable_id"])}
    if observed not in accepted:
        raise RuntimeError(
            f"Container image {observed!r} does not match the Ascend environment lock"
        )
    return observed


def build_run_environment(
    output: Path,
    *,
    lock: Mapping[str, Any] | None = None,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the locked environment with a fresh per-run Triton cache."""

    selected = load_environment_lock() if lock is None else lock
    environment = dict(os.environ if base is None else base)
    environment.update(
        {
            str(name): str(value)
            for name, value in selected["runtime_environment"].items()
        }
    )
    relative_cache = Path(str(selected["triton_cache"]["relative_path"]))
    if relative_cache.is_absolute() or ".." in relative_cache.parts:
        raise RuntimeError(
            "The Ascend Triton cache must stay under the output directory"
        )
    environment["TRITON_CACHE_DIR"] = str((output / relative_cache).resolve())
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(ROOT), environment.get("PYTHONPATH", "")))
    )
    return environment


def _installed_package_versions(
    lock: Mapping[str, Any],
) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for distribution in locked_package_versions(lock):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def _verify_torch_fl_wheel_provenance(lock: Mapping[str, Any]) -> str | None:
    torch_fl_lock = lock["torch_fl"]
    expected = str(torch_fl_lock["qualified_wheel"]["sha256"])
    if not torch_fl_lock.get("direct_url_sha256_required"):
        return None
    distribution = importlib.metadata.distribution(str(torch_fl_lock["distribution"]))
    direct_url = distribution.read_text("direct_url.json")
    if direct_url is None:
        raise RuntimeError("Torch-FL installation has no direct_url.json provenance")
    payload = json.loads(direct_url)
    archive_info = payload.get("archive_info")
    if not isinstance(archive_info, Mapping):
        raise RuntimeError("Torch-FL must be installed from the locked wheel artifact")
    algorithm, separator, digest = str(archive_info.get("hash", "")).partition("=")
    if separator != "=" or algorithm != "sha256" or digest != expected:
        raise RuntimeError(
            "Torch-FL wheel SHA-256 does not match the Ascend environment lock"
        )
    return digest


def _view_as_real_dispatch_targets(log_text: str) -> list[str]:
    return [
        match.group(1).rstrip(".,;:")
        for match in re.finditer(
            r"\[flagos dispatch\]\s+view_as_real\s+->\s+(\S+)", log_text
        )
    ]


def validate_report(report: Path, logs: Sequence[Path]) -> int:
    """Refuse an empty, skipped, failed, fallback, or misrouted hardware run."""

    root = ET.parse(report).getroot()
    if root.tag not in ("testsuite", "testsuites"):
        raise RuntimeError("The Ascend regression did not produce a JUnit suite")
    cases = list(root.iter("testcase"))
    if not cases:
        raise RuntimeError("The Ascend regression collected no test cases")
    for case in cases:
        if any(case.find(tag) is not None for tag in ("skipped", "failure", "error")):
            raise RuntimeError(f"Incomplete Ascend regression: {case.get('name')}")
    ascend_dispatches = 0
    for log in logs:
        log_text = log.read_text(encoding="utf-8")
        if "[flagos cpu_fallback]" in log_text:
            raise RuntimeError(f"CPU fallback observed in {log.name}")
        for target in _view_as_real_dispatch_targets(log_text):
            if target != "ascend":
                raise RuntimeError(
                    f"view_as_real dispatched to {target!r} in {log.name}; "
                    "expected 'ascend'"
                )
            ascend_dispatches += 1
    if ascend_dispatches == 0:
        raise RuntimeError(
            "No Ascend view_as_real dispatch was recorded by the hardware regression"
        )
    return len(cases)


def _source_revision() -> str:
    def git(*arguments: str) -> str:
        return subprocess.check_output(
            ["git", *arguments], cwd=ROOT, text=True, timeout=30
        ).strip()

    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain"):
        raise RuntimeError("The Ascend regression requires a clean Git checkout")
    if os.environ.get("GITHUB_SHA", revision) != revision:
        raise RuntimeError("The checkout does not match this workflow's GITHUB_SHA")
    return revision


def _probe(expected_devices: int, output: Path) -> None:
    lock = load_environment_lock()
    expected_devices_in_lock = int(lock["runtime_contract"]["visible_device_count"])
    if expected_devices != expected_devices_in_lock:
        raise RuntimeError(
            f"This Ascend lane exposes {expected_devices_in_lock} logical device, "
            f"not {expected_devices}"
        )
    if platform.system() != "Linux" or platform.machine() not in ("aarch64", "arm64"):
        raise RuntimeError("This lane requires the provisioned Linux ARM64 Ascend host")
    container_image = _validate_container_identity(
        lock, os.environ.get("FLAGQUANTUM_FLAGOS_CONTAINER_IMAGE")
    )
    torch_fl = importlib.import_module("torch_fl")
    torch = importlib.import_module("torch")
    if torch_fl.__file__ is None or not Path(torch_fl.__file__).is_relative_to(
        sys.prefix
    ):
        raise RuntimeError("Install Torch-FL in the active Python environment")
    validate_environment(
        lock,
        python_version=platform.python_version(),
        package_versions=_installed_package_versions(lock),
    )
    if str(torch.__version__) != str(lock["torch"]["package"]):
        raise RuntimeError(
            f"torch runtime version {torch.__version__!s} does not match the lock"
        )
    torch_fl_wheel_sha256 = _verify_torch_fl_wheel_provenance(lock)
    if torch.version.cuda is not None:
        raise RuntimeError(
            "The qualified Ascend lane uses the CPU PyTorch distribution"
        )
    if torch.flagos.device_count() != expected_devices:
        raise RuntimeError(
            "The visible logical NPU count differs from the provisioned lane"
        )
    vendor = sys.modules.get("torch_npu")
    if vendor is not None and not getattr(vendor, "__torch_fl_shim__", False):
        raise RuntimeError(
            "A real torch_npu module was loaded in the pure Torch-FL lane"
        )
    if "libtorch_npu" in Path("/proc/self/maps").read_text(encoding="utf-8"):
        raise RuntimeError("A torch_npu extension was loaded in the pure Torch-FL lane")
    expected_cache = (
        output.resolve() / str(lock["triton_cache"]["relative_path"])
    ).resolve()
    configured_cache = os.environ.get("TRITON_CACHE_DIR")
    if not configured_cache or Path(configured_cache).resolve() != expected_cache:
        raise RuntimeError(
            "Each Ascend run must use a fresh TRITON_CACHE_DIR under its output"
        )
    if not expected_cache.is_dir():
        raise RuntimeError("The isolated Ascend Triton cache directory is missing")
    flagcx_specification = importlib.util.find_spec("flagcx")
    flagcx_state = (
        "absent"
        if flagcx_specification is None
        else importlib.metadata.version("flagcx")
    )
    fq = importlib.import_module("flagquantum")
    if fq.__file__ is None or not Path(fq.__file__).is_relative_to(ROOT):
        raise RuntimeError("FlagQuantum must be imported from this exact checkout")
    torch.flagos.set_device(0)
    hardware_model = resolve_accelerator_identity(lock, torch)
    print(f"accelerator_model={hardware_model}", flush=True)
    x = torch.tensor(
        [0.2 + 0.1j, -0.3 + 0.4j],
        dtype=torch.complex128,
        device="flagos:0",
        requires_grad=True,
    )
    value = (x.conj() * x).real.sum()
    value.backward()
    if (
        value.device.type != "flagos"
        or x.grad is None
        or x.grad.device.type != "flagos"
    ):
        raise RuntimeError(
            "The complex objective or its gradient left the native device"
        )
    torch.testing.assert_close(
        value.cpu(), torch.tensor(0.3, dtype=torch.float64), atol=1e-12, rtol=0
    )
    torch.testing.assert_close(x.grad.cpu(), 2 * x.detach().cpu(), atol=1e-12, rtol=0)
    print(f"python={platform.python_version()}", flush=True)
    print(
        f"container_image={container_image or 'unreported'}",
        flush=True,
    )
    manifest = Path(sys.prefix) / "wheels.sha256"
    if manifest.is_file():
        print(manifest.read_text(encoding="utf-8"), end="", flush=True)
    for package, version in _installed_package_versions(lock).items():
        print(f"{package}={version}", flush=True)
    if torch_fl_wheel_sha256 is not None:
        print(f"torch_fl_wheel_sha256={torch_fl_wheel_sha256}", flush=True)
    print(f"flagcx={flagcx_state}", flush=True)
    print(f"triton_cache_dir={configured_cache}", flush=True)
    print(f"logical_npu_count={expected_devices}", flush=True)
    print(f"native_device={x.device}", flush=True)
    print("native_complex128_gradient_probe=passed", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    lock = load_environment_lock()
    expected_devices_in_lock = int(lock["runtime_contract"]["visible_device_count"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--expected-devices", type=int, default=expected_devices_in_lock
    )
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.expected_devices < 1:
        parser.error("--expected-devices must be positive")
    if args.expected_devices != expected_devices_in_lock:
        parser.error(
            f"--expected-devices must match the Ascend environment lock "
            f"({expected_devices_in_lock})"
        )
    if args.probe:
        _probe(args.expected_devices, args.output_dir)
        return 0
    revision = _source_revision()
    output = args.output_dir.resolve()
    if output == ROOT or output.is_relative_to(ROOT):
        parser.error("Store raw CI artifacts outside the source checkout")
    output.mkdir(parents=True, exist_ok=False)
    (output / "source.sha").write_text(revision + "\n", encoding="utf-8")
    environment = build_run_environment(output, lock=lock)
    triton_cache = Path(environment["TRITON_CACHE_DIR"])
    triton_cache.mkdir(mode=0o700)
    probe_log = output / "environment.log"
    with probe_log.open("w", encoding="utf-8") as log:
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--probe",
                "--expected-devices",
                str(args.expected_devices),
                "--output-dir",
                str(output),
            ],
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=120,
        )
    report = output / "native.xml"
    command = [
        sys.executable,
        "tools/ci/run_with_watchdog.py",
        "--phase",
        "ascend-native-regression",
        "--stall-seconds",
        "240",
        "--timeout-seconds",
        "1800",
        "--diagnostics",
        str(output / "watchdog"),
        "--",
        sys.executable,
        "-c",
        PYTEST_LAUNCHER,
        *TESTS,
        "-v",
        "-s",
        f"--junitxml={report}",
    ]
    print(f"BEGIN Ascend native regression at {revision}", flush=True)
    native_log = output / "native.log"
    with native_log.open("w", encoding="utf-8") as log:
        subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1900,
        )
    count = validate_report(report, (probe_log, native_log))
    print(
        f"PASS {count} native regression cases; "
        "no skips, CPU fallback, or misrouted view_as_real",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
