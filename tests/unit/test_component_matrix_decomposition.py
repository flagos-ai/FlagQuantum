"""Component captures follow finite SDK matrix recipes with absolute phase."""

import sys
from math import pi

import pytest
import torch

try:
    import numpy as np
except ModuleNotFoundError:
    pytest.skip("NumPy reference dependency is not installed", allow_module_level=True)

pytest.importorskip("cirq")

from flagquantum import Circuit
from flagquantum.algorithms.primitives._block_binding import _BoundBlockOperation
from flagquantum.ecosystem.cirq._feedback_import import import_cirq_feedback
from flagquantum.ecosystem.cirq._register_emitter import import_register_emitter
from tests.unit.test_multiplexed_source_binding import logical_operator

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("angle", (pi / 4, -pi / 2, pi / 8, -pi / 4, -pi / 8))
def test_component_matrix_recipe_matches_sdk_gates_and_phase(
    angle: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cirq
    from qualtran.cirq_interop import CirqGateAsBloq

    gate = cirq.MatrixGate(np.diag(np.exp(1j * np.array([angle, -angle]))))
    source = CirqGateAsBloq(gate)
    captured = import_register_emitter(source)
    q = cirq.LineQubit(0)
    for inverse, snapshot in enumerate(captured.snapshots):
        original = cirq.inverse(gate) if inverse else gate
        operations = cirq.decompose_once(original(q))
        expected = import_cirq_feedback(
            cirq.Circuit(operations, strategy=cirq.InsertStrategy.NEW),
            qubit_order=(q,),
        )
        assert snapshot.instructions == expected.ir.instructions
        assert all(op.name != "any" for op in snapshot.instructions)
        torch.testing.assert_close(
            logical_operator(snapshot, 1),
            torch.as_tensor(cirq.unitary(original), dtype=torch.complex128),
            atol=3e-15,
            rtol=0,
        )
    for module in ("qualtran", "cirq", "kickmix"):
        monkeypatch.setitem(sys.modules, module, None)
    circuit = Circuit(2)
    instructions = captured({"q": (1,)}, (), (), False)
    circuit.append(_BoundBlockOperation(instructions, 2))
    assert circuit.to_ir().instructions == instructions
