"""Historical public plans retain their concrete matrix-free values."""

import base64
import importlib
import io
import json
import pickle
from pathlib import Path
from typing import get_type_hints

import pytest
import torch

import flagquantum.runtime.evolution as fql
from flagquantum.simulation.numerics.matrix_free.hamiltonian import (
    PauliSum,
    PauliSumTerm,
)

pytestmark = pytest.mark.unit


def test_old_matrix_free_plan_executes_with_an_explicit_type_remap() -> None:
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures/structure/matrix_free_public_plan_pickle.json"
    )
    data = json.loads(fixture.read_text())
    raw = base64.b64decode(data["pickle_base64"])
    with pytest.raises(ModuleNotFoundError, match="flagquantum.lindblad"):
        pickle.loads(raw)

    class CapturedPlanReader(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if (module, name) == ("flagquantum.lindblad._plan", "LindbladPlan"):
                return fql.LindbladPlan
            if module == "flagquantum.simulation.matrix_free_hamiltonian":
                if name == "PauliSum":
                    return PauliSum
                if name == "PauliSumTerm":
                    return PauliSumTerm
            if (
                module == "flagquantum.simulation.lindblad_request"
                and name == "CollapseOperator"
            ):
                return fql.CollapseOperator
            return super().find_class(module, name)

    plan = CapturedPlanReader(io.BytesIO(raw)).load()
    assert type(plan) is fql.LindbladPlan
    assert pickle.loads(pickle.dumps(plan)).to_dict() == plan.to_dict()
    result = fql.run(plan).expectation()
    torch.testing.assert_close(
        result, torch.tensor(data["expected_expectation"], dtype=result.dtype)
    )
    current = pickle.dumps(plan, protocol=4)
    assert b"flagquantum.simulation.numerics.matrix_free.hamiltonian" in current
    assert get_type_hints(PauliSumTerm)["coefficient"] is complex


@pytest.mark.parametrize("name", ["autograd", "exponential", "linear_solve"])
def test_retired_numerical_imports_are_not_recreated(name: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("flagquantum.simulation.matrix_free_" + name)
