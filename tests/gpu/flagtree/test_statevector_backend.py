"""Verify a planned FlagTree circuit against PyTorch on the same GPU."""

from contextlib import ExitStack
from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.core.operator_schema import OPERATOR_SCHEMAS
from flagquantum.simulation.kernels.provenance import triton_compiler_provenance

pytestmark = [pytest.mark.gpu, pytest.mark.triton]


@pytest.mark.parametrize("width,batch", [(2, 1), (11, 3)])
def test_flagtree_gate_execution(width, batch):
    if not torch.cuda.is_available() or triton_compiler_provenance()[0] != "flagtree":
        pytest.skip("requires a CUDA-interface GPU and the FlagTree compiler")
    from flagquantum.simulation.kernels.triton.statevector import initialization
    from flagquantum.simulation.kernels.triton.statevector.one_qubit import (
        single_target,
    )
    from flagquantum.simulation.kernels.triton.statevector.two_qubit import cx

    device = str(torch.device("cuda", torch.cuda.current_device()))
    circuit = fq.Circuit(width, bsz=batch).h(0).cx(0, width - 1)
    if width > 2:
        circuit.cx(width - 1, 1).h(width - 1)
    expected = fq.run(
        circuit, options=fq.ExecutionOptions(backend="pytorch", device=device)
    ).state
    plan = fq.plan(
        circuit, options=fq.ExecutionOptions(backend="flagtree", device=device)
    )
    with ExitStack() as stack:
        observed = [
            stack.enter_context(patch.object(module, name, wraps=getattr(module, name)))
            for module, name in (
                (initialization, "initialize_basis_state"),
                (single_target, "apply_h_inplace"),
                (cx, "apply_cx_inplace"),
            )
        ]
        result = fq.run(plan)
    torch.testing.assert_close(result.state, expected)
    assert result.runtime["execution_path"] == "flagtree_statevector"
    assert [call.call_count for call in observed] == (
        [1, 1, 1] if width == 2 else [1, 2, 2]
    )


def test_hadamard_on_complex_amplitudes():
    if not torch.cuda.is_available() or triton_compiler_provenance()[0] != "flagtree":
        pytest.skip("requires a CUDA-interface GPU and the FlagTree compiler")
    from flagquantum.simulation.kernels.triton.statevector.one_qubit.single_target import (
        apply_h_inplace,
    )

    samples = torch.randn(
        (3, 512), dtype=torch.complex64, generator=torch.Generator().manual_seed(47)
    )
    for bit in (0, 4, 8):
        blocks = samples.reshape(3, -1, 2, 1 << bit)
        a, b = blocks.unbind(dim=2)
        expected = torch.stack((a + b, a - b), dim=2).reshape_as(samples) / 2**0.5
        state = samples.cuda()
        assert apply_h_inplace(state, bit) is state
        torch.testing.assert_close(state.cpu(), expected)


@pytest.mark.parametrize(
    "gate", [name for name, schema in OPERATOR_SCHEMAS.items() if schema.unitary]
)
def test_flagtree_named_gate(gate):
    if not torch.cuda.is_available() or triton_compiler_provenance()[0] != "flagtree":
        pytest.skip("requires a CUDA-interface GPU and the FlagTree compiler")
    device = str(torch.device("cuda", torch.cuda.current_device()))
    circuit = (
        fq.Circuit(3, bsz=3)
        .ry(0, 0.41)
        .rx(1, -0.63)
        .ry(2, 1.12)
        .phase(2, 0.27)
        .cx(0, 2)
    )
    schema = OPERATOR_SCHEMAS[gate]
    wires = {1: (2,), 2: (2, 0), 3: (1, 2, 0)}[schema.arity]
    angles = {"theta": [0.37, -0.42, 1.23], "phi": 0.61, "lbd": [-0.7, 0.91, 0.19]}
    getattr(circuit, gate)(*wires, **{key: angles[key] for key in schema.parameters})
    expected = fq.run(
        circuit, options=fq.ExecutionOptions(backend="pytorch", device="cpu")
    ).state
    result = fq.run(
        circuit, options=fq.ExecutionOptions(backend="flagtree", device=device)
    )
    assert result.runtime["execution_path"] == "flagtree_statevector"
    torch.testing.assert_close(result.state.cpu(), expected)


@pytest.mark.parametrize(
    "gate", ["ch", "csx", "csxdg", "iswap", "iswapdg", "dcx", "ecr"]
)
def test_fixed_two_qubit_basis_columns(gate):
    if not torch.cuda.is_available() or triton_compiler_provenance()[0] != "flagtree":
        pytest.skip("requires a CUDA-interface GPU and the FlagTree compiler")
    from flagquantum.simulation.kernels.catalog.statevector_gates import GATE_KERNELS
    from flagquantum.simulation.matrices import GATE_MAT_DICT

    module = import_module(
        f"flagquantum.simulation.kernels.triton.statevector.{GATE_KERNELS[gate].module}"
    )
    apply_gate = getattr(module, f"apply_{gate}_inplace")
    matrix = GATE_MAT_DICT[gate].to(torch.complex64)
    for first, second in ((1, 0), (0, 1)):
        indices = [0, 1 << second, 1 << first, 3]
        state = torch.eye(4, dtype=torch.complex64, device="cuda")[indices]
        assert apply_gate(state, first, second) is state
        torch.testing.assert_close(state.cpu()[:, indices], matrix.T)


@pytest.mark.parametrize("wires", [(0, 1), (1, 9), (4, 8)])
def test_swap_across_tiles(wires):
    if not torch.cuda.is_available() or triton_compiler_provenance()[0] != "flagtree":
        pytest.skip("requires a CUDA-interface GPU and the FlagTree compiler")
    from flagquantum.simulation.kernels.triton.statevector.two_qubit.swap import (
        apply_swap_inplace,
    )

    samples = torch.randn(
        2, 1024, dtype=torch.complex64, generator=torch.Generator().manual_seed(47)
    )
    first, second = wires
    expected = (
        samples.reshape(2, *([2] * 10))
        .transpose(10 - first, 10 - second)
        .reshape_as(samples)
    )
    state = samples.cuda()
    assert apply_swap_inplace(state, first, second) is state
    torch.testing.assert_close(state.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("arity", [1, 2])
def test_basis_and_dense_matrix(arity):
    if not torch.cuda.is_available() or triton_compiler_provenance()[0] != "flagtree":
        pytest.skip("requires a CUDA-interface GPU and the FlagTree compiler")
    from flagquantum.simulation.kernels.triton.statevector.initialization import (
        initialize_basis_state,
    )
    from flagquantum.simulation.kernels.triton.statevector.one_qubit.matrix import (
        apply_matrix_1q,
    )
    from flagquantum.simulation.kernels.triton.statevector.two_qubit.matrix import (
        apply_matrix_2q,
    )

    width = 2**arity
    matrix = torch.randn(
        3,
        width,
        width,
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(19),
    )
    state = torch.empty(3, width, device="cuda", dtype=torch.complex64)
    for index in range(width):
        initialize_basis_state(state, index)
        if arity == 1:
            applied = apply_matrix_1q(state, matrix.cuda(), 0, out=state)
        else:
            applied = apply_matrix_2q(state, matrix.cuda(), 1, 0, out=state)
        assert applied is state
        torch.testing.assert_close(applied.cpu(), matrix[:, :, index])


def test_batch_chunks_preserve_angle_rows(monkeypatch):
    if not torch.cuda.is_available() or triton_compiler_provenance()[0] != "flagtree":
        pytest.skip("requires a CUDA-interface GPU and the FlagTree compiler")
    from flagquantum.runtime.executors.statevector import flagtree

    monkeypatch.setattr(flagtree, "MAX_GRID_BATCH", 2)
    circuit = fq.Circuit(2, bsz=5).rx(0, [-0.7, 0.2, 1.3, 0.9, -0.1]).cry(0, 1, [0.35])
    expected = fq.run(
        circuit, options=fq.ExecutionOptions(backend="pytorch", device="cpu")
    ).state
    device = str(torch.device("cuda", torch.cuda.current_device()))
    result = fq.run(
        circuit, options=fq.ExecutionOptions(backend="flagtree", device=device)
    )
    torch.testing.assert_close(result.state.cpu(), expected)
