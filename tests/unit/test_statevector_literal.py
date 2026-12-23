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
@pytest.mark.triton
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
@pytest.mark.triton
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


@pytest.mark.parametrize("width", range(23, 31))
def test_literal_width_limits(width):
    ir = fq.Circuit(width).ry(0, 0.25).cx(0, width - 1).to_ir()
    assert _eligible(ir) == (24 <= width <= 29)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("unpaired", [0, 13, 24])
def test_unpaired_wire_at_noncanonical_positions(unpaired):
    others = [w for w in range(25) if w != unpaired]
    c = fq.Circuit(25).rx(unpaired, math.pi / 2)
    for control, target in zip(others[:12], others[12:], strict=True):
        c.cx(control, target)
    c.ry(others[0], 0.0).cx(unpaired, others[0])
    run = prepare_literal_statevector(
        c.to_ir(), device=torch.device("cuda:0"), dtype=torch.complex64
    )
    assert run is not None
    x = run()
    idx = (1 << (24 - unpaired)) | (1 << (24 - others[0]))
    assert x.shape == (1 << 25,) and torch.count_nonzero(x) == 2
    expected = torch.tensor([1, -1j], device=x.device, dtype=x.dtype) / math.sqrt(2)
    torch.testing.assert_close(x[[0, idx]], expected)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("wire", [1, 22])
def test_permutation_before_partial_rotation_layer(wire):
    # Force a wide cut with a full matching. The next two CX blocks send
    # the high control into low bits before an optional low-tile rotation.
    circuit = fq.Circuit(24).rx(0, math.pi / 2)
    for control in range(12):
        circuit.cx(control, control + 12)
    circuit.ry(6, 0.0).cx(0, 23).rx(2, 0.0).cx(0, 21).ry(wire, math.pi)
    run = prepare_literal_statevector(
        circuit.to_ir(), device=torch.device("cuda:0"), dtype=torch.complex64
    )
    assert run is not None
    result = run()
    target = 1 << (23 - wire)
    control = (1 << 23) | (1 << 11) | 1 | 4
    expected = torch.tensor(
        [1, -1j], device=result.device, dtype=result.dtype
    ) / math.sqrt(2)
    torch.testing.assert_close(result[[target, control | target]], expected)
    assert float(result.norm()) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_real_window_reconstruction(dtype):
    from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
        select,
    )

    c = fq.Circuit(24, dtype=dtype).ry(0, math.pi / 2).ry(10, -math.pi / 2)
    for _ in range(5):
        c.cx(0, 23)
    ir = c.to_ir()
    plan = select(ir, wide=True)
    assert plan is not None and plan.tail > 0
    run = prepare_literal_statevector(ir, device=torch.device("cuda:0"), dtype=dtype)
    assert run is not None
    x = run()
    y = run()
    assert x.dtype == dtype and x.shape == (1 << 24,)
    assert x.data_ptr() != y.data_ptr() and torch.equal(x, y)
    assert x.imag.count_nonzero() == 0 and x.count_nonzero() == 4
    control = (1 << 23) | 1
    middle = 1 << 13
    want = torch.tensor([0.5, -0.5, 0.5, -0.5], device=x.device, dtype=dtype)
    torch.testing.assert_close(x[[0, middle, control, control | middle]], want)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("paired", [False, True])
def test_first_low_rotation_consumes_permuted_product(dtype, paired):
    from flagquantum.simulation.kernels.triton.statevector.literal import prepare_layers

    circuit = fq.Circuit(24, dtype=dtype).rx(0, math.pi / 2)
    high = 1 << 23
    if paired:
        for control in range(12):
            circuit.cx(control, control + 12)
        circuit.ry(6, 0.0)
        high |= 1 << 11
    circuit.cx(0, 23).ry(23, math.pi / 2)
    run = prepare_layers(circuit.to_ir(), dtype)
    state = run()
    assert state.dtype == dtype and state.shape == (1 << 24,)
    assert torch.count_nonzero(state) == 4
    expected = torch.tensor([1, 1, 1j, -1j], device=state.device, dtype=dtype) / 2
    torch.testing.assert_close(state[[0, 1, high, high + 1]], expected)
    other = run()
    assert state.data_ptr() != other.data_ptr() and torch.equal(state, other)
