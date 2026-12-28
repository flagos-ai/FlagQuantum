"""Check positive and rejection call sites in the reviewed native workflow tests."""

import ast
import importlib
from pathlib import Path

import pytest
import torch

import flagquantum as fq

pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[2]
_MODULES = {
    "algorithms/adjoint": "adjoint_expectation",
    "algorithms/chemistry/molecular/geometry": "geometry_search",
    "algorithms/classical_shadows": "classical_shadows",
    "algorithms/dynamic_measurements": "dynamic_measurements feedback_gradients",
    "algorithms/grouped_sampling": "grouped_sampling",
    "algorithms/mitigation_transforms": "mitigation_transforms",
    "algorithms/parameter_shift": "vector_parameter_shift",
    "algorithms/quantum_ml/convolution": "qml_convolution",
    "algorithms/quantum_ml/feature_maps": "qml_feature_maps",
    "algorithms/quantum_ml/templates": "qml_templates",
    "algorithms/sampled_gradient": "sampled_gradient",
    "algorithms/statistics": "measurement_statistics",
    "algorithms/transforms": "circuit_transforms transform_equivalence",
    "simulation/statevector/branch_sampling": "branch_sampling",
}


def _feature(module):
    if not (_ROOT / "flagquantum" / f"{module}.py").exists():
        pytest.skip("feature module absent in this checkout")
    return importlib.import_module("flagquantum." + module.replace("/", "."))


def _calls(tree: ast.AST) -> set[str]:
    return {
        ast.unparse(node.func).split(".")[-1]
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }


def _classify(source: str) -> tuple[set[str], set[str]]:
    tree = ast.parse(source)
    rejected = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.With) and any(
            "raises" in _calls(item.context_expr) for item in node.items
        ):
            rejected.update(_calls(node) - {"raises"})
            node.body = []
    return _calls(tree) - {"raises"}, rejected


def test_calls_inside_raises_do_not_count_as_successes():
    regular, negative = _classify(
        "module.first()\nwith pytest.raises(ValueError):\n    second()"
    )
    assert regular == {"first"}
    assert negative == {"second"}


@pytest.mark.parametrize("module", sorted(_MODULES))
def test_workflow_entry_points_have_success_and_rejection_cases(module):
    source = _ROOT / "flagquantum" / f"{module}.py"
    if not source.exists():
        pytest.skip("feature module absent in this checkout")
    functions = {
        node.name
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    }
    success = set()
    rejected = set()
    for name in [*_MODULES[module].split(), "native_workflow_coverage"]:
        path = _ROOT / "tests/unit" / f"test_{name}.py"
        if not path.exists():
            continue
        regular, negative = _classify(path.read_text(encoding="utf-8"))
        success.update(regular)
        rejected.update(negative)
    assert (
        not functions - success
    ), f"missing success calls: {sorted(functions-success)}"
    assert (
        not functions - rejected
    ), f"missing rejection calls: {sorted(functions-rejected)}"


def test_template_contract_errors():
    templates = _feature("algorithms/quantum_ml/templates")
    with pytest.raises(ValueError, match="positive"):
        templates.entangling_shape(0, 2)
    with pytest.raises(TypeError, match="floating"):
        templates.initial_weights(1, 2, seed=1, dtype=torch.int64)


def test_shift_jobs_need_a_parameter():
    shifts = _feature("algorithms/parameter_shift")
    with pytest.raises(ValueError, match="named parameters"):
        list(shifts.shift_jobs(fq.Circuit(1), torch.zeros(1)))


def test_optimizer_preserves_measurement_boundary():
    transforms = _feature("algorithms/transforms")
    children, _ = transforms.optimize_gates(fq.Circuit(1).h(0).h(0))
    assert len(children) == 1 and len(children[0]) == 0
    with pytest.raises(TypeError, match="static"):
        transforms.optimize_gates(fq.Circuit(1).measure(0))


def test_numeric_nuclear_derivative_on_linear_energy():
    geometry = _feature("algorithms/chemistry/molecular/geometry")
    point = geometry.MolecularGeometry.from_bohr([("H", (0, 0, 1))])
    grad = geometry.nuclear_gradient(point, lambda g: g.in_bohr()[0][2])
    torch.testing.assert_close(
        grad, torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    )
