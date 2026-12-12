"""Frozen runtime input and operational optional dependency witnesses."""

import hashlib
import importlib
import importlib.metadata
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests._reference_dependencies import unavailable_reference
from tests.unit.test_development_tools import REFERENCE

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]

MODULES = (
    ("attrs", "attrs"),
    ("cachetools", "cachetools"),
    ("networkx", "networkx"),
    ("numpy", "numpy"),
    ("sympy", "sympy"),
    ("cirq-core", "cirq"),
    ("fxpmath", "fxpmath"),
    ("galois", "galois"),
    ("nbconvert", "nbconvert"),
    ("nbformat", "nbformat"),
    ("notebook", "notebook"),
    ("pydot", "pydot"),
    ("ipython", "IPython"),
    ("matplotlib", "matplotlib"),
    ("ipywidgets", "ipywidgets"),
    ("plotly", "plotly"),
    ("dash", "dash"),
    ("quimb", "quimb"),
    ("qsharp", "qsharp"),
    ("qsharp-widgets", "qsharp_widgets"),
    ("qref", "qref"),
    ("bartiq", "bartiq"),
    ("pyzx", "pyzx"),
    ("pennylane", "pennylane"),
    ("protobuf", "google.protobuf"),
    ("typing_extensions", "typing_extensions"),
    ("mpmath", "mpmath"),
)


@pytest.fixture
def runtime_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("cnot-pennylane", "qref-bartiq", "runtime-input-deps"):
        path = REFERENCE / name
        # Developer targets are optional when CI installs the declared profile.
        if path.is_dir():
            monkeypatch.syspath_prepend(str(path))


@pytest.mark.usefixtures("runtime_paths")
def test_complete_frozen_runtime_input() -> None:
    from packaging.requirements import Requirement

    raw = (REFERENCE / "dev_tools/requirements/deps/runtime.txt").read_bytes()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == (
        "fa08f464886079ffbc362afb0f1207c912c0a7c6"
    )
    requirements = [
        Requirement(line)
        for line in raw.decode().splitlines()
        if line and not line.startswith("#")
    ]
    assert [requirement.name for requirement in requirements] == [
        name for name, _ in MODULES
    ]
    for requirement, (_, module_name) in zip(requirements, MODULES, strict=True):
        distribution = importlib.metadata.distribution(requirement.name)
        assert distribution.version in requirement.specifier
        assert importlib.import_module(module_name).__name__ == module_name
    for name in ("notebook", "pyzx", "lark", "pyperclip"):
        distribution = importlib.metadata.distribution(name)
        assert any(
            "license" in str(path).lower() or "copying" in str(path).lower()
            for path in distribution.files or []
        ), name


def test_isolated_notebook_application(tmp_path: Path) -> None:
    target = REFERENCE / "runtime-notebook-deps"
    environment = dict(os.environ)
    if target.is_dir():
        environment["PYTHONPATH"] = str(target)
    else:
        environment.pop("PYTHONPATH", None)
    for arguments in (
        ("-m", "notebook", "--version"),
        (
            "-c",
            "import notebook.app, jupyter_server, jupyterlab; "
            "from importlib.metadata import version; "
            "assert notebook.__version__ == version('notebook')",
        ),
    ):
        result = subprocess.run(
            [sys.executable, *arguments],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.usefixtures("runtime_paths")
def test_pyzx_unitary_prefix_and_measured_export_boundary() -> None:
    try:
        import numpy as np
    except ModuleNotFoundError as error:
        unavailable_reference(error)

    import flagquantum as fq
    from flagquantum.compiler.openqasm import emit_openqasm

    zx = importlib.import_module("pyzx")
    circuit = fq.Circuit(2).h(0).cx(0, 1).t(1)
    exported = emit_openqasm(circuit, version=2.0)
    assert exported.count("measure ") == 2
    measured = zx.Circuit.from_qasm(exported)
    with pytest.raises(KeyError, match="0"):
        measured.to_graph()
    # This witness deliberately projects the unitary prefix of the emitted QASM.
    prefix = "\n".join(
        line
        for line in exported.splitlines()
        if not line.startswith(("measure ", "creg "))
    )
    original = zx.Circuit.from_qasm(prefix)
    graph = original.to_graph()
    zx.full_reduce(graph)
    extracted = zx.extract_circuit(graph)
    assert zx.compare_tensors(original, extracted, preserve_scalar=True)
    np.testing.assert_allclose(
        original.to_matrix()[:, 0],
        circuit.state().detach().numpy().reshape(-1),
        atol=1e-7,
    )
