"""Exercise the distributed statevector entry points before executor launch."""

from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.errors import CapabilityError
from flagquantum.runtime import execution

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mode", ["distributed", "distributed_statevector"])
def test_distributed_native_lowers_once_and_preserves_output(mode):
    circuit = fq.Circuit(3, device="cpu").ry(0, 0.25).cx(0, 2)
    options = dict(device="cpu", distributed_profile="development", world_size=2)
    with patch.object(
        execution, "compile_program", wraps=execution.compile_program
    ) as lower:
        result = execution.run_native(circuit, mode=mode, **options)
        assert lower.call_count == 1
        assert lower.call_args.kwargs["optimize"] is False
        lower.reset_mock()
        direct = execution.run_distributed(circuit.to_ir(), optimize=False, **options)
        assert lower.call_count == 1
    torch.testing.assert_close(result.state, direct.state)


def test_distributed_native_checks_control_after_lowering():
    ir = CircuitIR(1, (Instruction("x", (0,), metadata={"classical_bit": 0}),))
    with (
        patch.object(execution, "compile_program", return_value=ir),
        pytest.raises(
            CapabilityError, match="dynamic_conditional_execution_unsupported"
        ),
    ):
        execution.run_native(
            fq.Circuit(1).x(0), mode="distributed_statevector", device="cpu"
        )


def test_distributed_native_uses_one_source_snapshot():
    ir = fq.Circuit(2, device="cpu").h(0).cx(0, 1).to_ir()

    class Source:
        calls = 0

        def to_ir(self):
            self.calls += 1
            return ir

    source = Source()
    execution.run_native(
        source, mode="distributed", device="cpu", distributed_profile="development"
    )
    assert source.calls == 1
