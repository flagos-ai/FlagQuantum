"""Run reviewed local Python guide blocks and check their evidence links."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import torch

from tools.docs.check_docs_links import violations

pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[2]
_GUIDES = _ROOT / "docs/guides"
_PYTHON = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)

# Only explicitly reviewed, offline Python snippets. Never execute shell fences.
# A checkout with a guide or its example test must carry both.
_PAIRS = {
    "NATIVE_WORKFLOW_CHECKS": "native_workflow_guides",
    "ADJOINT_EXPECTATION": "adjoint_expectation",
    "BRANCH_SAMPLING": "branch_sampling",
    "CIRCUIT_TRANSFORMS": "circuit_transforms",
    "CLASSICAL_SHADOWS": "classical_shadows",
    "DYNAMIC_MEASUREMENTS": "dynamic_measurements",
    "GROUPED_SAMPLING": "grouped_sampling",
    "HESSIAN_VECTOR": "shift_hvp",
    "MEASUREMENT_STATISTICS": "measurement_statistics",
    "MITIGATION_TRANSFORMS": "mitigation_transforms",
    "QML_FEATURE_MAPS": "qml_feature_maps",
    "QML_TEMPLATES": "qml_templates",
    "SAMPLED_GRADIENT": "sampled_gradient",
    "VECTOR_PARAMETER_SHIFT": "vector_parameter_shift",
    "PYSCF_GRADIENTS": "pyscf_gradients",
    "FIRST_QUANTUM_MODEL": "first_quantum_model",
    "BACKEND_GRADIENT_CHECK": "backend_gradient_check",
}


def _blocks(guide: Path) -> list[str]:
    assert guide.is_file(), guide
    assert not violations(guide)
    return _PYTHON.findall(guide.read_text(encoding="utf-8"))


def test_local_workflows_guide_runs_on_cpu() -> None:
    guide = _GUIDES / "LOCAL_WORKFLOWS.md"
    setup, cuda, measure, feedback, train = _blocks(guide)
    compile(cuda, str(guide), "exec")
    namespace = {}
    for block in (setup, measure):
        exec(compile(block, str(guide), "exec"), namespace)
    assert sum(namespace["counts"].values()) == 1024
    assert namespace["correlation"].item() == pytest.approx(1.0)
    exec(compile(feedback, str(guide), "exec"), namespace)
    final = namespace["final"]
    assert final.shape == (100, 2)
    assert torch.equal(final[:, 0], final[:, 1])
    assert torch.equal(namespace["register"][:, 0], final[:, 0])
    exec(compile(train, str(guide), "exec"), namespace)
    assert namespace["training"].final_loss < 0.97


def test_reviewed_examples_have_focused_tests_and_runnable_guides() -> None:
    for name, suffix in _PAIRS.items():
        guide = _GUIDES / f"{name}.md"
        tier = "integration" if name == "PYSCF_GRADIENTS" else "unit"
        test = _ROOT / "tests" / tier / f"test_{suffix}.py"
        if not guide.exists() and not test.exists():
            continue
        assert test.is_file(), test
        blocks = _blocks(guide)
        if name in ("FIRST_QUANTUM_MODEL", "BACKEND_GRADIENT_CHECK"):
            # Their tests call the corresponding training scripts directly.
            assert f"python -m examples.training.{suffix}" in guide.read_text(
                encoding="utf-8"
            )
            continue
        assert blocks, guide
        namespace = {}
        for block in blocks:
            code = compile(block, str(guide), "exec")
            if (
                name != "PYSCF_GRADIENTS"
                or importlib.util.find_spec("pyscf") is not None
            ):
                exec(code, namespace)
