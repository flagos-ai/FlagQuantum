import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import flagquantum as fq
import flagquantum.runtime.planner.deployment as fqd_deployment
from flagquantum.compute.remote import AzureQuantumProvider, azure_backend_profile

pytestmark = [pytest.mark.unit, pytest.mark.azure]
ROOT = Path(__file__).resolve().parents[1]


class FakeAzureJob:
    id = "azure-job-1"

    def __init__(self) -> None:
        self.details = SimpleNamespace(status="Succeeded", shots=5)
        self.cancelled = False

    def refresh(self) -> None:
        return None

    def get_results(self):
        return {"probabilities": {"[0, 0]": 0.6, "[1, 1]": 0.4}}

    def cancel(self):
        self.cancelled = True
        return True


class FakeAzureTarget:
    name = "quantinuum.qpu.h2-1"
    provider_id = "quantinuum"

    def __init__(self) -> None:
        self.submissions = []
        self.job = FakeAzureJob()

    def submit(self, program, name, *, shots):
        self.submissions.append((program, name, shots))
        return self.job


class FakeAzureWorkspace:
    def __init__(self, target) -> None:
        self.target = target
        self.requested_targets = []

    def get_targets(self, name):
        self.requested_targets.append(name)
        return self.target

    def get_job(self, job_id):
        assert job_id == self.target.job.id
        return self.target.job


def _provider():
    target = FakeAzureTarget()
    workspace = FakeAzureWorkspace(target)
    compiled = []

    def compile_qasm(source):
        compiled.append(source)
        return {"qir": source}

    provider = AzureQuantumProvider(
        workspace,
        target.name,
        n_qubits=32,
        basis_gates=("rz", "rzz"),
        program_factory=compile_qasm,
    )
    return provider, target, compiled


def _package(provider):
    circuit = fq.Circuit(2).h(0).cx(0, 1)
    return fqd_deployment.create_deployment_package(
        circuit,
        backend=provider.backend,
        shots=5,
        qasm_version=3.0,
    )


def test_azure_target_builds_explicit_fail_closed_profile() -> None:
    target = FakeAzureTarget()

    profile = azure_backend_profile(
        target,
        n_qubits=32,
        basis_gates=("RZ", "RZZ"),
    )

    assert profile.provider == "azure-quantum"
    assert profile.name == target.name
    assert profile.n_qubits == 32
    assert profile.basis_gates == ("rz", "rzz")
    assert profile.supports_dynamic_circuits is False
    assert profile.metadata["device_provider"] == "quantinuum"
    assert profile.metadata["submission_format"] == "qir"


def test_azure_dry_run_does_not_compile_or_submit() -> None:
    provider, target, compiled = _provider()
    package = _package(provider)

    preview = provider.dry_run(package)

    assert preview.compatible
    assert preview.program == package.qasm
    assert preview.summary()["submission_format"] == "qir"
    assert compiled == []
    assert target.submissions == []


def test_azure_provider_submits_qir_and_converts_probabilities_to_counts() -> None:
    provider, target, compiled = _provider()
    package = _package(provider)

    result = provider.run(package)

    assert compiled == [package.qasm]
    assert target.submissions == [({"qir": package.qasm}, package.name, 5)]
    assert result.handle.task_id == "azure-job-1"
    assert result.counts == {"00": 3, "11": 2}
    assert result.shots == 5
    assert result.metadata["submission_format"] == "qir"
    assert (
        result.metadata["deployment_artifact_sha256"]
        == package.metadata["deployment_artifact_sha256"]
    )


@pytest.mark.parametrize(
    "outcome", ["[0, 2, 1]", "01x", "0.1", "[0, 1", [0, 1.9], [0, "01"], []]
)
def test_azure_rejects_invalid_outcomes(monkeypatch, outcome: object) -> None:
    provider, target, _ = _provider()
    payload = (
        {"counts": {outcome: 5}}
        if isinstance(outcome, str)
        else {"results": [outcome] * 5}
    )
    monkeypatch.setattr(target.job, "get_results", lambda: payload)

    with pytest.raises(RuntimeError, match="Azure Quantum result contains invalid"):
        provider.run(_package(provider))


def test_azure_preserves_order_across_outcome_formats(monkeypatch) -> None:
    provider, target, _ = _provider()
    payload = {"results": ["01", "[0, 1]", [0, 1], ("1", "0"), "(1, 0)"]}
    monkeypatch.setattr(target.job, "get_results", lambda: payload)

    assert provider.run(_package(provider)).counts == {"01": 3, "10": 2}


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"counts": {"01": 2, "[0, 1]": 3}}, {"01": 5}),
        ({"probabilities": {"01": 0.4, "[0, 1]": 0.6}}, {"01": 5}),
        # The combined remainder is 0.6 and wins the last shot over 0.4.
        (
            {"probabilities": {"01": 0.06, "(0, 1)": 0.06, "10": 0.88}},
            {"01": 1, "10": 4},
        ),
    ],
)
def test_azure_combines_equivalent_outcomes_before_allocation(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, dict[str, float]],
    expected: dict[str, int],
) -> None:
    provider, target, _ = _provider()
    monkeypatch.setattr(target.job, "get_results", lambda: payload)

    result = provider.run(_package(provider))

    assert result.counts == expected
    assert result.shots == 5


def test_azure_rejects_negative_probability_before_combining_outcomes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider, target, _ = _provider()
    payload = {"probabilities": {"01": -0.1, "[0, 1]": 0.6, "10": 0.5}}
    monkeypatch.setattr(target.job, "get_results", lambda: payload)

    with pytest.raises(RuntimeError, match="invalid probability"):
        provider.run(_package(provider))


def test_azure_status_and_cancellation_use_job_lifecycle() -> None:
    provider, target, _compiled = _provider()
    handle = provider.submit(_package(provider))

    assert provider.query_status(handle) == "Finished"
    assert provider.cancel(handle) is True
    assert target.job.cancelled is True


def test_azure_preflight_rejects_openqasm_2_before_compilation() -> None:
    provider, target, compiled = _provider()
    package = fqd_deployment.create_deployment_package(
        fq.Circuit(2).h(0).cx(0, 1),
        backend=provider.backend,
        shots=5,
        qasm_version=2.0,
    )

    preview = provider.dry_run(package)

    assert not preview.compatible
    assert "azure_quantum_provider_requires_openqasm_3" in preview.blockers
    with pytest.raises(RuntimeError, match="requires_openqasm_3"):
        provider.submit(package)
    assert compiled == []
    assert target.submissions == []


# The optional-extra boundary. `qdk[azure]` is the only distribution that can
# reach a real Azure workspace, and it must stay out of the core install and the
# core import path. A lane that installs the extra therefore has to prove both
# halves: the extra is there, and FlagQuantum never imports it by accident.
QDK_ROOTS = ("azure", "azure_quantum", "qdk")


def _loaded_qdk_modules() -> list[str]:
    return sorted(
        name
        for name in sys.modules
        if any(name == root or name.startswith(root + ".") for root in QDK_ROOTS)
    )


def _hide_qdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `import qdk...` fail the way it fails without the extra installed.

    A bare module object standing in for `qdk` has no `azure` or `openqasm`
    submodule and no package path, so both optional imports below raise
    `ImportError` whether or not the extra is installed in this interpreter.
    """

    monkeypatch.setitem(sys.modules, "qdk", ModuleType("qdk"))


def test_core_import_does_not_load_the_azure_stack() -> None:
    code = f"""
import sys
import flagquantum
roots = {QDK_ROOTS!r}
loaded = sorted(
    name for name in sys.modules
    if any(name == root or name.startswith(root + '.') for root in roots)
)
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_fake_workspace_and_target_never_import_the_azure_stack() -> None:
    provider, _target, _compiled = _provider()
    package = _package(provider)

    provider.run(package)

    assert _loaded_qdk_modules() == []


def test_resource_id_workspace_requires_the_azure_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hide_qdk(monkeypatch)

    with pytest.raises(ImportError, match=r"qdk\[azure\]"):
        AzureQuantumProvider("resource-id", "quantinuum.qpu.h2-1", n_qubits=32)


def test_submission_without_a_compiler_fails_closed_before_the_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hide_qdk(monkeypatch)
    target = FakeAzureTarget()
    provider = AzureQuantumProvider(
        FakeAzureWorkspace(target),
        target.name,
        n_qubits=32,
        basis_gates=("rz", "rzz"),
    )

    with pytest.raises(ImportError, match="qdk with OpenQASM support"):
        provider.submit(_package(provider))

    assert target.submissions == []
