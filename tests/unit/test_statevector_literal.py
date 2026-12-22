"""Preparation checks and zero-state replay through the inference entry point."""

import math
from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir import IRValidationError
from flagquantum.runtime.executors.statevector.literal import (
    _eligible,
    prepare_literal_statevector,
)

pytestmark = pytest.mark.unit


def test_preparation_boundary():
    ir = fq.Circuit(24).rx(0, 0.125).cx(0, 23).ry(0, 0.2).to_ir()
    assert _eligible(ir)
    assert not _eligible(replace(ir, metadata={"batch_size": 2}))
    assert not _eligible(replace(ir, shape=(2, 1 << 24)))
    assert (
        prepare_literal_statevector(
            ir, device=torch.device("cuda"), dtype=torch.complex128
        )
        is None
    )
    assert (
        prepare_literal_statevector(
            ir, device=torch.device("cpu"), dtype=torch.complex128
        )
        is None
    )
    assert (
        prepare_literal_statevector(
            ir, device=torch.device("cuda"), dtype=torch.float64
        )
        is None
    )


@pytest.mark.parametrize(
    "angle, error",
    [
        (float("nan"), IRValidationError),
        (float("inf"), IRValidationError),
        (True, TypeError),
    ],
)
def test_ir_rejects_invalid_angles(angle, error):
    ir = fq.Circuit(24).rx(0, 0.125).cx(0, 23).to_ir()
    rotation, cx = ir.instructions
    with pytest.raises(error):
        replace(ir, instructions=(replace(rotation, params={"theta": angle}), cx))


@pytest.mark.parametrize("angle", [1e7, torch.tensor(0.1)])
def test_reject_nonliteral_angles(angle):
    ir = fq.Circuit(24).rx(0, 0.125).cx(0, 23).to_ir()
    rotation, cx = ir.instructions
    assert not _eligible(
        replace(ir, instructions=(replace(rotation, params={"theta": angle}), cx))
    )


def test_reject_unhandled_semantics():
    for circuit in (
        fq.Circuit(23).ry(0, 0.3).cx(0, 1),
        fq.Circuit(24).ry(0, 0.3),
        fq.Circuit(24).cx(0, 1).ry(0, 0.4),
        fq.Circuit(24).rx(0, 0.2).ry(0, 0.3).cx(0, 1),
        fq.Circuit(24).rz(0, 0.2).cx(0, 1),
    ):
        assert not _eligible(circuit.to_ir())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("matching", [True, False])
def test_fresh_canonical_amplitudes(dtype, matching):
    circuit = fq.Circuit(24, dtype=dtype).rx(0, math.pi / 2)
    if matching:
        for wire in range(12):
            circuit.cx(wire, wire + 12)
        circuit.ry(23, 0.0).cx(1, 2)
        target = 12
    else:
        circuit.cx(0, 23)
        target = 23
    run = prepare_literal_statevector(
        circuit.to_ir(), device=torch.device("cuda:0"), dtype=dtype
    )
    assert run is not None
    first = run()
    second = run()
    assert first.data_ptr() != second.data_ptr()
    assert first.shape == (1 << 24,) and first.dtype == dtype
    assert torch.equal(first, second)
    assert torch.count_nonzero(first) == 2
    idx = (1 << 23) | (1 << (23 - target))
    expected = torch.tensor([1, -1j], device=first.device, dtype=dtype) / math.sqrt(2)
    torch.testing.assert_close(first[[0, idx]], expected)
    with (
        torch.cuda.stream(torch.cuda.Stream(device=first.device)),
        pytest.raises(RuntimeError, match="preparation stream"),
    ):
        run()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_real_reconstruction(dtype):
    circuit = fq.Circuit(24, dtype=dtype).ry(0, math.pi / 2).cx(0, 23)
    run = prepare_literal_statevector(
        circuit.to_ir(), device=torch.device("cuda:0"), dtype=dtype
    )
    assert run is not None
    x = run()
    assert torch.count_nonzero(x) == 2
    expected = torch.ones(2, device=x.device, dtype=dtype) / math.sqrt(2)
    torch.testing.assert_close(x[[0, (1 << 23) | 1]], expected)
