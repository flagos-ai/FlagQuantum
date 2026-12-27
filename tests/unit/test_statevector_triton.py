"""CUDA numerical contracts for generic statevector Triton kernels."""

from unittest.mock import patch

import pytest
import torch

pytest.importorskip("triton")

import flagquantum as fq
from flagquantum.runtime.executors.statevector.layout import _local_bit_view
from flagquantum.simulation.kernels.provenance import triton_compiler_provenance
from flagquantum.simulation.kernels.triton.statevector.adjoint import (
    fused_complex64_local_1q_reversible_vjp,
    fused_complex64_local_1q_vjp_adjoint,
    fused_complex64_sharded_1q_vjp_adjoint,
)
from flagquantum.simulation.kernels.triton.statevector.sharding.local import (
    apply_complex64_local_1q,
    apply_complex64_transpose_1q_inplace,
)
from flagquantum.simulation.statevector.operations import (
    _apply_fixed_permutation,
    _apply_matrix,
    _apply_matrix_layout,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.triton,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def _reference_apply(
    state: torch.Tensor, matrix: torch.Tensor, bit: int
) -> torch.Tensor:
    batch, size = state.shape
    high = size >> (bit + 1)
    paired = state.reshape(batch, high, 2, 1 << bit)
    return torch.einsum("ij,bhjw->bhiw", matrix, paired).reshape_as(state)


@pytest.mark.parametrize("bit", [0, 2, 7])
def test_generic_local_1q_matches_pytorch(bit):
    generator = torch.Generator(device="cuda").manual_seed(1701 + bit)
    state = torch.randn(
        2, 1 << 10, dtype=torch.complex64, device="cuda", generator=generator
    )
    matrix = torch.randn(
        2, 2, dtype=torch.complex64, device="cuda", generator=generator
    )
    actual = apply_complex64_local_1q(state, matrix, bit_position=bit)
    expected = _reference_apply(state, matrix, bit)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize(("bit", "exchanged"), [(0, 0), (3, 1), (8, 0)])
def test_fused_transpose_1q_matches_unpack_then_gate(bit, exchanged):
    generator = torch.Generator(device="cuda").manual_seed(2203 + bit + exchanged)
    state = torch.randn(
        2, 1 << 10, dtype=torch.complex64, device="cuda", generator=generator
    )
    received = torch.randn(
        2, 1 << 9, dtype=torch.complex64, device="cuda", generator=generator
    )
    matrix = torch.randn(
        2, 2, dtype=torch.complex64, device="cuda", generator=generator
    )
    unpacked = state.clone()
    _local_bit_view(unpacked, bit_position=bit, bit_value=exchanged).copy_(
        received.reshape_as(
            _local_bit_view(unpacked, bit_position=bit, bit_value=exchanged)
        )
    )
    expected = _reference_apply(unpacked, matrix, bit)
    actual = state.clone()
    apply_complex64_transpose_1q_inplace(
        actual,
        received,
        matrix,
        bit_position=bit,
        exchanged_bit_value=exchanged,
    )
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("bit", [0, 3, 8])
def test_fused_vjp_and_adjoint_match_pytorch(bit):
    generator = torch.Generator(device="cuda").manual_seed(2903 + bit)
    before = torch.randn(
        2, 1 << 10, dtype=torch.complex64, device="cuda", generator=generator
    )
    adjoint = torch.randn_like(before)
    matrix = torch.randn(
        2, 2, dtype=torch.complex64, device="cuda", generator=generator
    )
    derivative = torch.randn(
        2, 2, dtype=torch.complex64, device="cuda", generator=generator
    )

    next_adjoint, gradient = fused_complex64_local_1q_vjp_adjoint(
        before, adjoint, matrix, derivative, bit_position=bit
    )
    expected_adjoint = _reference_apply(adjoint, matrix.mH, bit)
    derivative_state = _reference_apply(before, derivative, bit)
    expected_gradient = torch.real(torch.sum(torch.conj(adjoint) * derivative_state))

    torch.testing.assert_close(next_adjoint, expected_adjoint, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(gradient, expected_gradient, atol=3e-3, rtol=3e-5)


@pytest.mark.parametrize("bit", [0, 3, 8])
def test_fused_reversible_vjp_matches_pytorch(bit):
    generator = torch.Generator(device="cuda").manual_seed(3701 + bit)
    before = torch.randn(
        2, 1 << 10, dtype=torch.complex64, device="cuda", generator=generator
    )
    adjoint = torch.randn_like(before)
    angle = torch.tensor(0.37, device="cuda")
    cosine, sine = torch.cos(angle / 2), torch.sin(angle / 2)
    matrix = torch.stack(
        (
            torch.stack((cosine, -1j * sine)),
            torch.stack((-1j * sine, cosine)),
        )
    ).to(torch.complex64)
    derivative = torch.stack(
        (
            torch.stack((-0.5 * sine, -0.5j * cosine)),
            torch.stack((-0.5j * cosine, -0.5 * sine)),
        )
    ).to(torch.complex64)
    ket = _reference_apply(before, matrix, bit).contiguous()
    expected_adjoint = _reference_apply(adjoint, matrix.mH, bit)
    derivative_state = _reference_apply(before, derivative, bit)
    expected_gradient = torch.real(torch.sum(torch.conj(adjoint) * derivative_state))

    gradient = fused_complex64_local_1q_reversible_vjp(
        ket,
        adjoint,
        matrix,
        derivative,
        bit_position=bit,
    )

    torch.testing.assert_close(ket, before, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(adjoint, expected_adjoint, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(gradient, expected_gradient, atol=3e-3, rtol=3e-5)


@pytest.mark.parametrize("rank_basis", [0, 1])
def test_fused_sharded_vjp_and_adjoint_matches_global_pair(rank_basis):
    generator = torch.Generator(device="cuda").manual_seed(4709 + rank_basis)
    before = torch.randn(
        2, 2, 4096, dtype=torch.complex64, device="cuda", generator=generator
    )
    adjoint = torch.randn_like(before)
    matrix = torch.randn(
        2, 2, dtype=torch.complex64, device="cuda", generator=generator
    )
    derivative = torch.randn(
        2, 2, dtype=torch.complex64, device="cuda", generator=generator
    )

    next_adjoint, gradient = fused_complex64_sharded_1q_vjp_adjoint(
        before[:, rank_basis].contiguous(),
        before[:, 1 - rank_basis].contiguous(),
        adjoint[:, rank_basis].contiguous(),
        adjoint[:, 1 - rank_basis].contiguous(),
        matrix,
        derivative,
        rank_basis=rank_basis,
    )
    expected_adjoint = torch.einsum("ij,bjk->bik", matrix.mH, adjoint)
    derivative_state = torch.einsum("ij,bjk->bik", derivative, before)
    expected_gradient = torch.real(
        torch.sum(torch.conj(adjoint[:, rank_basis]) * derivative_state[:, rank_basis])
    )

    torch.testing.assert_close(
        next_adjoint, expected_adjoint[:, rank_basis], atol=3e-5, rtol=3e-5
    )
    torch.testing.assert_close(gradient, expected_gradient, atol=3e-3, rtol=3e-5)


_FLAT_LOCAL_LIMIT_RESERVE_BYTES = 4 << 30


def _require_flat_local_limit_fit(amplitudes: int) -> None:
    """Skip unless one device can hold ``amplitudes`` complex64 amplitudes."""

    free, _ = torch.cuda.mem_get_info()
    if free < amplitudes * 8 + _FLAT_LOCAL_LIMIT_RESERVE_BYTES:
        pytest.skip("the flat-local address limit does not fit on this device")


@pytest.mark.slow
def test_local_cx_reaches_the_flat_local_address_limit():
    """The published limit is the largest state the kernel permutes correctly.

    ``apply_complex64_local_cx_inplace`` turns an amplitude index into one
    linear element offset. The limit is measured on hardware rather than
    derived: this test fills a state at the limit, checks a sampled
    permutation, and confirms the launch wrapper refuses the next size up
    instead of faulting the CUDA context.
    """

    from flagquantum.simulation.kernels.triton import FLAT_LOCAL_MAX_AMPLITUDES
    from flagquantum.simulation.kernels.triton.statevector.sharding.control import (
        apply_complex64_local_cx_inplace,
    )

    amplitudes = FLAT_LOCAL_MAX_AMPLITUDES
    _require_flat_local_limit_fit(amplitudes)

    state = torch.empty(1, amplitudes, dtype=torch.complex64, device="cuda")
    chunk = 1 << 24
    flat = state.view(-1)
    for start in range(0, amplitudes, chunk):
        stop = min(start + chunk, amplitudes)
        values = torch.arange(start, stop, dtype=torch.float32, device="cuda")
        flat[start:stop].real.copy_(values)
        flat[start:stop].imag.copy_(values / 1e6)

    control_bit = amplitudes.bit_length() - 2
    torch.cuda.synchronize()

    sampled = torch.tensor(
        [amplitudes - 1, amplitudes - 3, (amplitudes >> 1) | 1, amplitudes >> 1],
        dtype=torch.long,
        device="cuda",
    )
    controlled = ((sampled >> control_bit) & 1) == 1
    sources = torch.where(controlled, sampled ^ 1, sampled)
    before = state[0, sources].clone()

    apply_complex64_local_cx_inplace(
        state, control_bit_position=control_bit, target_bit_position=0
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(state[0, sampled], before)
    del state, before
    torch.cuda.empty_cache()

    oversized = torch.zeros(1, dtype=torch.complex64).expand(1, amplitudes * 2)
    with pytest.raises(ValueError, match="at most"):
        apply_complex64_local_cx_inplace(
            oversized, control_bit_position=control_bit, target_bit_position=0
        )


@pytest.fixture
def flagtree_variants(monkeypatch):
    if not torch.cuda.is_available() or triton_compiler_provenance()[2:] != (
        "flagtree",
        "resolved",
    ):
        pytest.skip("requires a CUDA-interface GPU and the FlagTree compiler")
    monkeypatch.setenv("FQ_STATEVECTOR_FLAGTREE_VARIANTS", "1")


@pytest.mark.parametrize("wires", [(0,), (8,), (1, 8), (8, 1)])
def test_flagtree_variant_batched_matrix(flagtree_variants, wires):
    from flagquantum.simulation.kernels.triton.statevector import batched_matrix
    from flagquantum.simulation.kernels.triton.statevector.batched_matrix import _single

    generator = torch.Generator().manual_seed(19)
    state = torch.randn(3, 1024, dtype=torch.complex64, generator=generator).cuda()
    width = 1 << len(wires)
    matrix = torch.randn(3, width, width, dtype=torch.complex64, generator=generator)
    matrix = matrix.cuda()
    launcher = f"apply_{len(wires)}q"
    before = state.clone()
    expected = _apply_matrix_layout(state.cpu(), matrix.cpu(), wires, 10)
    with patch.object(_single, launcher, wraps=getattr(_single, launcher)) as call:
        result = _apply_matrix(state, matrix, wires, 10)
    call.assert_called_once()
    torch.testing.assert_close(result.cpu(), expected)
    bits = tuple(9 - wire for wire in wires)
    standalone = batched_matrix.apply(
        state, matrix, bit_positions=bits, compute_dtype=torch.float32
    )
    torch.testing.assert_close(standalone.cpu(), expected)
    with pytest.raises(ValueError, match="require FP32"):
        batched_matrix.apply(
            state, matrix, bit_positions=bits, compute_dtype=torch.float64
        )
    torch.testing.assert_close(state, before, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("gate", "wires"),
    [
        ("cx", (0, 8)),
        ("cx", (8, 0)),
        ("swap", (8, 9)),
        ("swap", (0, 8)),
        ("swap", (1, 5)),
    ],
)
def test_flagtree_variant_fixed_permutation(
    flagtree_variants, monkeypatch, gate, wires
):
    from flagquantum.simulation.kernels.triton.statevector import permutation

    generator = torch.Generator().manual_seed(47)
    state = torch.randn(2, 1024, dtype=torch.complex64, generator=generator).cuda()
    before = state.clone()
    expected = _apply_fixed_permutation(state.cpu(), gate, wires, 10)
    launcher = {"cx": "apply_cx_inplace", "swap": "apply_swap_inplace"}[gate]
    with patch.object(
        permutation, launcher, wraps=getattr(permutation, launcher)
    ) as call:
        result = _apply_fixed_permutation(state, gate, wires, 10)
        call.assert_called_once()
        monkeypatch.delenv("FQ_STATEVECTOR_FLAGTREE_VARIANTS")
        default = _apply_fixed_permutation(state, gate, wires, 10)
        call.assert_called_once()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(default.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(state, before, rtol=0, atol=0)


def test_flagtree_variant_public_batched_rotation(flagtree_variants):
    from flagquantum.simulation.kernels.triton.statevector.batched_matrix import _single

    angles = torch.tensor([0.2, -0.7, 1.1])
    circuit = fq.Circuit(3, bsz=3).rx(1, theta=angles)
    expected = fq.run(
        circuit, options=fq.ExecutionOptions(backend="pytorch", device="cpu")
    ).state
    with patch.object(
        _single,
        "apply_1q",
        wraps=_single.apply_1q,
    ) as call:
        result = fq.run(
            circuit, options=fq.ExecutionOptions(backend="pytorch", device="cuda")
        ).state
        call.assert_called_once()
    torch.testing.assert_close(result.cpu(), expected)


def _batched_matrix_reference(state, matrix, bits):
    n_qubits = state.shape[1].bit_length() - 1
    target = tuple(n_qubits - bit for bit in bits)
    axes = (
        0,
        *(axis for axis in range(1, n_qubits + 1) if axis not in target),
        *target,
    )
    inverse = tuple(axes.index(axis) for axis in range(len(axes)))
    batch = state.shape[0]
    width = 1 << len(bits)
    blocks = state.reshape((batch,) + (2,) * n_qubits).permute(axes)
    result = torch.einsum("bij,bkj->bki", matrix, blocks.reshape(batch, -1, width))
    return result.reshape(blocks.shape).permute(inverse).reshape_as(state)


@pytest.mark.parametrize("dtype", [torch.complex128, torch.complex64])
def test_fp64_accumulation_reuses_kernel_across_bit_positions(dtype):
    from flagquantum.simulation.kernels.triton.statevector.batched_matrix import apply

    if torch.version.cuda is None:
        pytest.skip("native FP64 on NVIDIA CUDA required")
    # Integer components keep the products and sums exact in both input types.
    generator = torch.Generator().manual_seed(419)

    def values(*shape):
        pairs = torch.randint(-8, 9, (*shape, 2), generator=generator)
        return torch.view_as_complex(pairs.float()).to(dtype)

    state = values(3, 1024)
    device_state = state.cuda()
    for width, placements in (
        (2, [(0,), (9,), (1,), (5,)]),
        (4, [(0, 9), (9, 0), (5, 1), (1, 5), (4, 3), (3, 4)]),
    ):
        matrix = values(3, width, width)
        device_matrix = matrix.cuda()
        for bits in placements:
            expected = _batched_matrix_reference(state, matrix, bits)
            actual = apply(
                device_state,
                device_matrix,
                bit_positions=bits,
                accumulation_dtype=torch.float64,
            )
            assert isinstance(actual, torch.Tensor)
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("bits", [(0,), (4,), (0, 4), (4, 0)])
def test_batched_matrix_native_double(bits):
    from flagquantum.simulation.kernels.triton.statevector.batched_matrix import apply

    if torch.version.cuda is None:
        pytest.skip("native FP64 on NVIDIA CUDA required")
    generator = torch.Generator().manual_seed(117)
    case = {"generator": generator, "dtype": torch.complex128}
    width = 1 << len(bits)
    state = torch.randn(2, 32, **case)
    matrix = torch.randn(2, width, width, **case)
    expected = _batched_matrix_reference(state, matrix, bits)
    actual = apply(state.cuda(), matrix.cuda(), bit_positions=bits)
    assert isinstance(actual, torch.Tensor)
    assert actual.dtype == torch.complex128
    torch.testing.assert_close(actual.cpu(), expected, rtol=3e-14, atol=3e-14)


@pytest.mark.parametrize("bits", [(0,), (1, 0)])
def test_batched_matrix_mixed_accumulation(bits):
    from flagquantum.simulation.kernels.triton.statevector.batched_matrix import apply

    if torch.version.cuda is None:
        pytest.skip("native FP64 on NVIDIA CUDA required")
    width = 1 << len(bits)
    state = torch.zeros(1, width, dtype=torch.complex64, device="cuda")
    state[0, 0] = 2**24 - 1j
    state[0, 1] = -(2**24)
    matrix = torch.eye(width, dtype=state.dtype, device=state.device).unsqueeze(0)
    matrix[0, 0, :2] = torch.tensor([1 + 1j, 1], dtype=state.dtype, device=state.device)
    actual = apply(state, matrix, bit_positions=bits, accumulation_dtype=torch.float64)
    assert isinstance(actual, torch.Tensor)
    assert actual.dtype == torch.complex64
    assert actual[0, 0].real.item() == 1.0
    expected = _batched_matrix_reference(
        state.cpu().cdouble(), matrix.cpu().cdouble(), bits
    )
    torch.testing.assert_close(actual.cpu(), expected.cfloat(), rtol=0, atol=0)


@pytest.mark.parametrize("bits", [(0,), (4,), (0, 4), (4, 0)])
def test_batched_matrix_double_single(bits):
    from flagquantum.simulation.kernels.triton.statevector.batched_matrix import apply

    generator = torch.Generator().manual_seed(127)
    case = {"generator": generator, "dtype": torch.complex128}
    width = 1 << len(bits)
    state = torch.randn(2, 32, **case)
    matrix = torch.randn(2, width, width, **case)
    sh, mh = state.cfloat(), matrix.cfloat()
    sl, ml = (state - sh).cfloat(), (matrix - mh).cfloat()

    result = apply((sh.cuda(), sl.cuda()), (mh.cuda(), ml.cuda()), bit_positions=bits)
    assert isinstance(result, tuple)
    high, low = result
    actual = high.cpu().cdouble() + low.cpu().cdouble()
    expected = _batched_matrix_reference(state, matrix, bits)
    assert high.dtype == low.dtype == torch.complex64
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)

    rounded = apply(
        sh.cuda(), mh.cuda(), bit_positions=bits, arithmetic="double_single"
    )
    assert isinstance(rounded, torch.Tensor)
    expected_rounded = _batched_matrix_reference(
        sh.cdouble(), mh.cdouble(), bits
    ).cfloat()
    torch.testing.assert_close(rounded.cpu(), expected_rounded, rtol=2e-7, atol=2e-7)
    with pytest.raises(ValueError, match="Double-Single requires FP32"):
        apply(
            sh.cuda(),
            mh.cuda(),
            bit_positions=bits,
            arithmetic="double_single",
            compute_dtype=torch.float64,
        )


@pytest.mark.parametrize("storage", ["single", "double", "double_single"])
@pytest.mark.parametrize(
    "operation,bits",
    [("cx", (4, 0)), ("swap", (0, 1)), ("swap", (0, 4)), ("swap", (3, 4))],
)
def test_permutation_preserves_raw_words(storage, operation, bits):
    from flagquantum.simulation.kernels.triton.statevector.permutation import (
        apply_cx_inplace,
        apply_swap_inplace,
    )

    words = 2 if storage == "double" else 1
    dtype = torch.complex128 if words == 2 else torch.complex64
    raw = torch.arange(2 * 32 * words, device="cuda", dtype=torch.int64)
    raw = raw.reshape(2, 32 * words) | 0x7FF8000000000000
    indices = torch.arange(32, device="cuda")
    first, second = bits
    if operation == "cx":
        selected = indices ^ (((indices >> first) & 1) << second)
        launcher = apply_cx_inplace
    else:
        changed = ((indices >> first) ^ (indices >> second)) & 1
        selected = indices ^ (changed << first) ^ (changed << second)
        launcher = apply_swap_inplace
    reference = raw.reshape(2, 32, words)[:, selected, :].reshape_as(raw)
    state = raw.view(dtype)
    if storage == "double_single":
        lower = raw.bitwise_not()
        operands = (state, lower.view(dtype))
        assert launcher(operands, *bits) is operands
        torch.testing.assert_close(lower, reference.bitwise_not(), rtol=0, atol=0)
    else:
        assert launcher(state, *bits) is state
    torch.testing.assert_close(raw, reference, rtol=0, atol=0)


def test_diagonal_order_keeps_noncommuting_dependencies() -> None:
    from flagquantum.simulation.statevector.triton.schedule import _diagonal_gate_order

    qubits = ((0, 1), (2,), (2, 3), (3, 4), (4, 5), (1, 6))
    names = ("rzz", "rx", "cz", "rzz", "cz", "rzz")
    # The last RZZ can cross the deferred chain but the middle three cannot.
    assert _diagonal_gate_order(qubits, names) == [0, 5, 1, 2, 3, 4]


def test_bounded_diagonal_search_preserves_greedy_or_reduces_scans() -> None:
    from flagquantum.compiler import compile as compile_program
    from flagquantum.compiler import schedule_layers
    from flagquantum.simulation.statevector.triton import schedule as triton_schedule

    circuit = fq.Circuit(24)
    for qubit in range(24):
        circuit.h(qubit)
    for layer in range(12):
        for stride in (1, 5):
            for qubit in range(24 - stride):
                circuit.rzz(qubit, qubit + stride, 0.18 + layer * 0.013)
        for qubit in range(24):
            circuit.rx(qubit, 0.47 + layer * 0.011)
    gates = tuple(
        item for layer in schedule_layers(compile_program(circuit)) for item in layer
    )

    names = triton_schedule.matrix_program_gate_names(gates)
    qubits = tuple(gate.wires for gate in gates)

    greedy = triton_schedule._select_matrix_schedule(
        qubits, names, n_qubits=24, cuda=True, gradients=False, search=False
    )
    searched = triton_schedule._select_matrix_schedule(
        qubits, names, n_qubits=24, cuda=True, gradients=False
    )
    assert searched.scans < greedy.scans
    assert sorted(searched.order) == list(range(len(gates)))
    training = triton_schedule._select_matrix_schedule(
        qubits, names, n_qubits=24, cuda=True, gradients=True
    )
    assert training.order == ()
    assert all(kind != "diagonal_region" for kind, _, _ in training.steps)


@pytest.mark.parametrize(
    "bits", [(0, 1), (10, 2), (11, 8, 0, 2), (3, 2, 1, 0), (7, 11, 6, 8)]
)
def test_fused_shard_rotations_use_disjoint_complex_pairs(bits):
    gen = torch.Generator(device="cuda").manual_seed(2802)
    state = torch.randn(1, 1 << 12, device="cuda", dtype=torch.complex64, generator=gen)
    expected = state.clone()
    gates = []
    for bit in bits:
        matrix = torch.randn(2, 2, device="cuda", dtype=torch.complex64, generator=gen)
        gates.append((bit, matrix))
        expected = _reference_apply(expected, matrix, bit)
    result = apply_complex64_local_1q(
        state,
        gates[0][1],
        bit_position=bits[0],
        following=tuple(gates[1:]),
        output=state,
    )
    assert result is state
    torch.testing.assert_close(result, expected, atol=3e-5, rtol=3e-5)
    with pytest.raises(ValueError, match="distinct"):
        apply_complex64_local_1q(
            state,
            gates[0][1],
            bit_position=bits[0],
            following=(gates[0],),
            output=state,
        )
