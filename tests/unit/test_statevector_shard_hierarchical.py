"""Verify the two-node rank exchange without initializing NCCL."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.statevector.forward import (
    StatevectorExchangeWorkspace,
)
from flagquantum.runtime.executors.statevector.layout import StatevectorLayoutSwap
from flagquantum.runtime.executors.statevector.sharding.communication import (
    hierarchical,
    topology,
)
from flagquantum.runtime.executors.statevector.sharding.communication import (
    hierarchical as hierarchical_module,
)
from flagquantum.runtime.executors.statevector.sharding.communication.hierarchical import (
    HierarchicalExchange,
    bind_hierarchical,
)
from flagquantum.runtime.executors.statevector.sharding.execution import replay
from flagquantum.runtime.executors.statevector.sharding.planning.cost import ShardCost

pytestmark = pytest.mark.unit


_N_QUBITS = 9
_LOCAL_BITS = 5
_RANK_BITS = 4
_Q_BY_BIT = (4, 1, 3, 0)
_BIT_ORDER = (1, 3, 0, 2)
_INSTRUCTION_INDEX = 7
_SHARD_ELEMENTS = 1 << _LOCAL_BITS
_SHARD_BYTES = _SHARD_ELEMENTS * torch.complex64.itemsize

_CODEC_N_QUBITS = 16
_CODEC_LOCAL_BITS = 12
_CODEC_RANK_BITS = 4
_CODEC_Q_BY_BIT = (8, 3, 10, 0)
_CODEC_BIT_ORDER = (1, 3, 0, 2)
_CODEC_INSTRUCTION_INDEX = 7
_CODEC_SHARD_ELEMENTS = 1 << _CODEC_LOCAL_BITS
_CODEC_SHARD_BYTES = _CODEC_SHARD_ELEMENTS * torch.complex64.itemsize
_CODEC_BLOCK_SIZE = 256


def _swaps(
    *,
    q_by_bit: tuple[int, int, int, int] = _Q_BY_BIT,
    bit_order: tuple[int, int, int, int] = _BIT_ORDER,
) -> tuple[StatevectorLayoutSwap, ...]:
    local_logical = (0, 2, 4, 6)
    sharded_logical = (8, 7, 5, 3)
    return tuple(
        StatevectorLayoutSwap(
            before_instruction=_INSTRUCTION_INDEX,
            local_logical_qubit=local_logical[bit],
            sharded_logical_qubit=sharded_logical[bit],
            local_physical_qubit=q_by_bit[bit],
            sharded_physical_qubit=_N_QUBITS - 1 - bit,
        )
        for bit in bit_order
    )


def _sweep(rank: int = 0, *, state: torch.Tensor | None = None) -> SimpleNamespace:
    if state is None:
        state = (
            torch.arange(
                rank * _SHARD_ELEMENTS,
                (rank + 1) * _SHARD_ELEMENTS,
                dtype=torch.float32,
            )
            .to(torch.complex64)
            .view(1, -1)
        )
    workspace = StatevectorExchangeWorkspace(
        local_world_size=8,
        rank=rank,
        node_count=2,
    )
    return SimpleNamespace(
        rank=rank,
        world_size=16,
        local_world_size=8,
        process_group=None,
        backend="nccl",
        ir=SimpleNamespace(n_wires=_N_QUBITS),
        plan=SimpleNamespace(rank_address_bits=_RANK_BITS),
        persistent_mapping=list(range(_N_QUBITS)),
        shard_state=SimpleNamespace(amplitudes=state),
        local_output_in_place=True,
        layout_send_buffer=state.new_empty((1, _SHARD_ELEMENTS // 2)),
        layout_receive_buffer=state.new_empty((1, _SHARD_ELEMENTS // 2)),
        hierarchical_send_buffer=state.new_empty(state.shape),
        hierarchical_receive_buffer=state.new_empty(state.shape),
        communication_count=0,
        communication_bytes=0,
        peak_scratch=0,
        exchange_workspace=workspace,
    )


def _bit_view(tensor: torch.Tensor, position: int, value: int) -> torch.Tensor:
    inner = 1 << position
    outer = tensor.shape[-1] // (inner << 1)
    return tensor.reshape(tensor.shape[0], outer, 2, inner)[:, :, value, :]


def _reference_shards(
    q_by_bit: tuple[int, int, int, int] = _Q_BY_BIT,
    full: torch.Tensor | None = None,
    dtype: torch.dtype = torch.complex64,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    if full is None:
        full = torch.arange(1 << _N_QUBITS, dtype=torch.float32).to(dtype)
    initial = list(full.view(16, _SHARD_ELEMENTS).unbind())
    indices = torch.arange(1 << _N_QUBITS)
    for bit in range(_RANK_BITS):
        local_position = _LOCAL_BITS - 1 - q_by_bit[bit]
        rank_position = _LOCAL_BITS + bit
        different = ((indices >> local_position) ^ (indices >> rank_position)) & 1
        indices ^= (different << local_position) | (different << rank_position)
    expected = torch.empty_like(full)
    expected[indices] = full
    return initial, list(expected.view(16, _SHARD_ELEMENTS).unbind())


def _hierarchical_layout(
    q_by_bit: tuple[int, int, int, int],
) -> tuple[int, tuple[int, ...]]:
    exchanged = q_by_bit[:3]
    rest = tuple(q for q in range(_LOCAL_BITS) if q not in exchanged)
    labels = (q_by_bit[2], q_by_bit[1], q_by_bit[0], *rest)
    cross_qubit = q_by_bit[3]
    cross_axis = 1 + labels.index(cross_qubit)
    remaining_labels = tuple(q for q in labels if q != cross_qubit)
    half_permute = (
        0,
        *(
            1 + remaining_labels.index(q)
            for q in range(_LOCAL_BITS)
            if q != cross_qubit
        ),
    )
    return cross_axis, half_permute


def _codec_swaps() -> tuple[StatevectorLayoutSwap, ...]:
    local_logical = (0, 2, 4, 6)
    sharded_logical = (15, 13, 11, 9)
    return tuple(
        StatevectorLayoutSwap(
            before_instruction=_CODEC_INSTRUCTION_INDEX,
            local_logical_qubit=local_logical[bit],
            sharded_logical_qubit=sharded_logical[bit],
            local_physical_qubit=_CODEC_Q_BY_BIT[bit],
            sharded_physical_qubit=_CODEC_N_QUBITS - 1 - bit,
        )
        for bit in _CODEC_BIT_ORDER
    )


def _codec_sweep(rank: int, state: torch.Tensor) -> SimpleNamespace:
    workspace = StatevectorExchangeWorkspace(
        local_world_size=8,
        rank=rank,
        node_count=2,
    )
    return SimpleNamespace(
        rank=rank,
        world_size=16,
        local_world_size=8,
        process_group=None,
        backend="nccl",
        ir=SimpleNamespace(n_wires=_CODEC_N_QUBITS),
        plan=SimpleNamespace(rank_address_bits=_CODEC_RANK_BITS),
        persistent_mapping=list(range(_CODEC_N_QUBITS)),
        shard_state=SimpleNamespace(amplitudes=state),
        local_output_in_place=True,
        layout_send_buffer=None,
        layout_receive_buffer=None,
        hierarchical_send_buffer=None,
        hierarchical_receive_buffer=None,
        communication_count=0,
        communication_bytes=0,
        peak_scratch=0,
        exchange_workspace=workspace,
    )


def _codec_reference_shards(
    q_by_bit: tuple[int, int, int, int], full: torch.Tensor
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    initial = list(full.view(16, _CODEC_SHARD_ELEMENTS).unbind())
    indices = torch.arange(1 << _CODEC_N_QUBITS)
    for bit in range(_CODEC_RANK_BITS):
        local_position = _CODEC_LOCAL_BITS - 1 - q_by_bit[bit]
        rank_position = _CODEC_LOCAL_BITS + bit
        different = ((indices >> local_position) ^ (indices >> rank_position)) & 1
        indices ^= (different << local_position) | (different << rank_position)
    expected = torch.empty_like(full)
    expected[indices] = full
    return initial, list(expected.view(16, _CODEC_SHARD_ELEMENTS).unbind())


def _codec_layout(
    q_by_bit: tuple[int, int, int, int],
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    exchanged_qubits = q_by_bit[:3]
    rest_qubits = tuple(
        q for q in range(_CODEC_LOCAL_BITS) if q not in exchanged_qubits
    )
    labels = (
        q_by_bit[2],
        q_by_bit[1],
        q_by_bit[0],
        *rest_qubits,
    )
    cross_qubit = q_by_bit[3]
    cross_axis = 1 + labels.index(cross_qubit)
    half_labels = tuple(q for q in labels if q != cross_qubit)
    half_permute = (
        0,
        *(
            1 + half_labels.index(q)
            for q in range(_CODEC_LOCAL_BITS)
            if q != cross_qubit
        ),
    )
    return cross_axis, half_labels, half_permute


def _payload_state_indices(
    labels: tuple[int, ...],
    *,
    local_bits: int,
    cross_flat_bit: int,
    cross_value: int,
) -> torch.Tensor:
    half_bits = len(labels)
    payload = torch.arange(1 << half_bits)
    state_index = torch.full_like(payload, cross_value << cross_flat_bit)
    for slot, label in enumerate(labels):
        state_bit = local_bits - 1 - label
        state_index |= ((payload >> (half_bits - 1 - slot)) & 1) << state_bit
    return state_index


def test_node_groups_are_created_in_one_order_and_cached(monkeypatch):
    world = object()
    first = object()
    second = object()
    calls = []

    def new_group(ranks):
        calls.append(ranks)
        return first if len(calls) == 1 else second

    previous = hierarchical._NODE_GROUP_STATE
    monkeypatch.setattr(
        hierarchical,
        "dist",
        SimpleNamespace(group=SimpleNamespace(WORLD=world), new_group=new_group),
    )
    try:
        hierarchical._NODE_GROUP_STATE = None
        assert hierarchical._node_group(9) is second
        assert hierarchical._node_group(2) is first
        assert hierarchical._node_group(15) is second
        assert calls == [list(range(8)), list(range(8, 16))]
    finally:
        hierarchical._NODE_GROUP_STATE = previous


@pytest.mark.parametrize(
    "name,dtype",
    [
        ("complex64", torch.complex64),
        ("complex128", torch.complex128),
        ("float16", torch.float16),
        ("bfloat16", torch.bfloat16),
        ("int8", torch.int8),
    ],
)
def test_allocate_hierarchical_transport_uses_compact_cross_buffers(name, dtype):
    state = torch.empty((1, _SHARD_ELEMENTS), dtype=torch.complex64)
    send, receive, full_send, full_receive = (
        hierarchical.allocate_hierarchical_transport(state, dtype)
    )
    expected_shape = (
        (1, _SHARD_ELEMENTS // 2) if dtype.is_complex else (1, _SHARD_ELEMENTS // 2, 2)
    )
    assert send.shape == receive.shape == expected_shape
    assert send.dtype == receive.dtype == dtype
    assert full_send.shape == full_receive.shape == state.shape
    assert full_send.dtype == full_receive.dtype == state.dtype
    bytes_per_complex = dtype.itemsize if dtype.is_complex else 2 * dtype.itemsize
    expected_cross_bytes = (_SHARD_ELEMENTS // 2) * bytes_per_complex
    assert send.numel() * send.element_size() == expected_cross_bytes


def test_cross_dtype_defaults_follow_state_precision(monkeypatch):
    monkeypatch.delenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", raising=False)
    assert hierarchical.configured_cross_dtype() == torch.complex64
    assert hierarchical.configured_cross_dtype(torch.complex128) == torch.complex128
    assert hierarchical.configured_cross_scale(torch.complex128) == 1.0

    sweep = _sweep(state=torch.zeros((1, _SHARD_ELEMENTS), dtype=torch.complex128))
    sweep.swaps_before = {_INSTRUCTION_INDEX: _swaps()}
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "1")
    assert hierarchical.hierarchical_dynamic_int8(sweep) is False
    assert hierarchical.hierarchical_cross_dtype(sweep) == torch.complex128

    # A complex64 state cannot silently widen to complex128 transport buffers.
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "0")
    wide = _sweep()
    wide.swaps_before = {_INSTRUCTION_INDEX: _swaps()}
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "complex128")
    with pytest.raises(ValueError, match="larger element size"):
        hierarchical.hierarchical_cross_dtype(wide)


def test_cross_configuration_rejects_invalid_dtype_and_scale(monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "float32")
    with pytest.raises(
        ValueError, match="complex64, complex128, float16, bfloat16, or int8"
    ):
        hierarchical.configured_cross_dtype()

    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "int8")
    for scale in ("0", "-1", "nan", "inf", "not-a-number"):
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", scale)
        with pytest.raises(ValueError, match="finite positive number"):
            hierarchical.configured_cross_scale(torch.int8)


def test_literal_matrices_preserve_complex128_precision():
    theta = math.pi + 1e-9
    circuit = fq.Circuit(2, dtype=torch.complex128)
    circuit.rx(0, theta).rx(1, theta + 1e-9).cx(0, 1)
    instructions = circuit.to_ir().instructions

    fp64 = replay.literal_matrices(
        instructions, torch.device("cpu"), dtype=torch.complex128
    )
    fp32 = replay.literal_matrices(
        instructions, torch.device("cpu"), dtype=torch.complex64
    )

    assert len(fp64) == len(fp32) == len(instructions)
    assert all(matrix.dtype == torch.complex128 for matrix in fp64)
    assert all(matrix.dtype == torch.complex64 for matrix in fp32)
    assert fp64[0][0, 0].item() == pytest.approx(math.cos(theta / 2), abs=1e-15)
    assert abs(fp64[0][0, 0].item() - fp32[0][0, 0].item()) > 1e-8


def test_dynamic_int8_configuration_defaults_and_rejects_invalid(monkeypatch):
    monkeypatch.delenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", raising=False)
    assert hierarchical.configured_dynamic_int8() is False
    assert hierarchical.configured_dynamic_int8_block_size() == 4096
    assert hierarchical.configured_intra_dtype() == torch.int8

    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", " 2048 ")
    assert hierarchical.configured_dynamic_int8_block_size() == 2048
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", " FLOAT16 ")
    assert hierarchical.configured_intra_dtype() == torch.float16
    for block_size in ("0", "-8", "not-an-integer"):
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", block_size)
        with pytest.raises(ValueError, match="positive integer"):
            hierarchical.configured_dynamic_int8_block_size()
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", "float32")
    with pytest.raises(ValueError, match="int8, complex64, float16, or bfloat16"):
        hierarchical.configured_intra_dtype()


@pytest.mark.parametrize("block_size", [1, 2])
def test_allocate_hierarchical_quant_buffers_sizes(block_size):
    state = torch.empty((1, _SHARD_ELEMENTS), dtype=torch.complex64)
    buffers = hierarchical.allocate_hierarchical_quant_buffers(state, block_size)
    num_blocks = _SHARD_ELEMENTS // 2 // block_size
    assert len(buffers) == 6
    assert all(
        buffer.shape == (num_blocks, 1)
        and buffer.dtype == torch.float32
        and buffer.device == state.device
        for buffer in buffers[:5]
    )
    assert buffers[5].shape == (_SHARD_ELEMENTS // 2, 2)
    assert buffers[5].dtype == torch.float32
    with pytest.raises(ValueError, match="geometry"):
        hierarchical.allocate_hierarchical_quant_buffers(state, 3)


@pytest.mark.parametrize("block_size", [1, 2])
def test_allocate_hierarchical_quant_buffers_full_sizes(block_size):
    state = torch.empty((1, _SHARD_ELEMENTS), dtype=torch.complex64)
    buffers = hierarchical.allocate_hierarchical_quant_buffers(
        state, block_size, full=True
    )
    num_blocks = _SHARD_ELEMENTS // block_size
    assert len(buffers) == 6
    assert all(
        buffer.shape == (num_blocks, 1)
        and buffer.dtype == torch.float32
        and buffer.device == state.device
        for buffer in buffers[:5]
    )
    assert buffers[5].shape == (_SHARD_ELEMENTS, 2)
    assert buffers[5].dtype == torch.float32


@pytest.mark.parametrize(
    "dtype,tolerance",
    [
        (torch.float16, 0.0001),
        (torch.bfloat16, 0.0015),
        (torch.int8, 0.0008),
    ],
)
def test_reduced_cross_codec_round_trip_preserves_small_amplitudes(dtype, tolerance):
    generator = torch.Generator().manual_seed(19)
    source = (
        torch.randn((1, _SHARD_ELEMENTS // 2), generator=generator)
        + 1j * torch.randn((1, _SHARD_ELEMENTS // 2), generator=generator)
    ).to(torch.complex64) * 0.02
    original = source.clone()
    packed = torch.empty((1, _SHARD_ELEMENTS // 2, 2), dtype=dtype)
    backing = torch.empty((1, _SHARD_ELEMENTS), dtype=torch.complex64)
    decoded = backing[:, ::2]
    hierarchical._encode_cross(source, packed, 1024.0)
    assert torch.equal(source, original)
    hierarchical._decode_cross(packed, decoded, 1024.0)
    torch.testing.assert_close(decoded, source, rtol=0, atol=tolerance)
    torch.testing.assert_close(source, original, rtol=0, atol=0)


def test_complex128_cross_codec_round_trip_is_exact():
    generator = torch.Generator().manual_seed(29)
    source = torch.complex(
        torch.randn(
            (1, _SHARD_ELEMENTS // 2), generator=generator, dtype=torch.float64
        ),
        torch.randn(
            (1, _SHARD_ELEMENTS // 2), generator=generator, dtype=torch.float64
        ),
    )
    original = source.clone()
    packed = torch.empty_like(source)
    decoded = torch.empty_like(source)

    hierarchical._encode_cross(source, packed, 1.0)
    hierarchical._decode_cross(packed, decoded, 1.0)

    assert packed.dtype == decoded.dtype == torch.complex128
    assert torch.equal(packed, original)
    assert torch.equal(decoded, original)
    assert torch.equal(source, original)

    mismatched = torch.empty((1, _SHARD_ELEMENTS // 4), dtype=torch.complex128)
    with pytest.raises(ValueError, match="encode buffer size mismatch"):
        hierarchical._encode_cross(source, mismatched, 1.0)
    with pytest.raises(ValueError, match="decode buffer size mismatch"):
        hierarchical._decode_cross(source, mismatched, 1.0)


def test_int8_cross_codec_rounds_and_saturates_symmetrically():
    source = torch.tensor(
        [[0.25 + 0.75j, -0.25 - 0.75j, 2.0 - 2.0j, 0.001 + 0.0j]],
        dtype=torch.complex64,
    )
    packed = torch.empty((1, 4, 2), dtype=torch.int8)
    decoded = torch.empty_like(source)

    hierarchical._encode_cross(source, packed, 100.0)
    assert packed.tolist() == [[[25, 75], [-25, -75], [127, -127], [0, 0]]]

    hierarchical._decode_cross(packed, decoded, 100.0)
    torch.testing.assert_close(
        decoded,
        torch.tensor(
            [[0.25 + 0.75j, -0.25 - 0.75j, 1.27 - 1.27j, 0.0 + 0.0j]],
            dtype=torch.complex64,
        ),
        rtol=0,
        atol=0,
    )


def test_reduced_cross_falls_back_when_any_boundary_is_not_hierarchical(
    monkeypatch,
):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "float16")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", "1024")
    sweep = _sweep()
    sweep.ir = SimpleNamespace(n_wires=_N_QUBITS)
    sweep.plan = SimpleNamespace(rank_address_bits=_RANK_BITS)
    sweep.swaps_before = {
        _INSTRUCTION_INDEX: _swaps(),
        _INSTRUCTION_INDEX + 1: _swaps()[:3],
    }
    assert hierarchical.hierarchical_cross_dtype(sweep) == torch.complex64
    assert hierarchical.hierarchical_cross_scale(sweep) == 1024.0

    sweep.swaps_before.pop(_INSTRUCTION_INDEX + 1)
    assert hierarchical.hierarchical_cross_dtype(sweep) == torch.float16
    assert hierarchical.hierarchical_cross_scale(sweep) == 1024.0


@pytest.mark.parametrize("cross_first", [False, True])
@pytest.mark.parametrize(
    "q_by_bit",
    [_Q_BY_BIT, (0, 1, 2, 3), (4, 1, 3, 2)],
    ids=("axis4", "axis4-shifted", "no-half-pipeline"),
)
@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize(
    "cross_dtype_name,scale",
    [
        ("complex64", 1.0),
        ("complex128", 1.0),
        ("float16", 1024.0),
        ("bfloat16", 1024.0),
        ("int8", 512.0),
    ],
)
def test_sixteen_rank_layout_exchange_matches_reference(
    monkeypatch,
    pipeline,
    q_by_bit,
    cross_first,
    cross_dtype_name,
    scale,
):
    cross_dtype = getattr(torch, cross_dtype_name)
    state_dtype = (
        torch.complex128 if cross_dtype == torch.complex128 else torch.complex64
    )
    reduced = not cross_dtype.is_complex
    shard_bytes = _SHARD_ELEMENTS * state_dtype.itemsize
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_PIPELINE", "1" if pipeline else "0")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "0")
    monkeypatch.setenv(
        "FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", "1" if cross_first else "0"
    )
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", cross_dtype_name)
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", str(scale))
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
    monkeypatch.setattr(hierarchical, "_is_cuda_state", lambda _: True)
    node_groups = (object(), object())
    monkeypatch.setattr(
        hierarchical, "_node_group", lambda rank: node_groups[rank // 8]
    )

    active_pipeline = pipeline and q_by_bit[3] == 0
    cross_axis, half_permute = _hierarchical_layout(q_by_bit)
    swaps = _swaps(q_by_bit=q_by_bit)
    if reduced:
        generator = torch.Generator().manual_seed(73)
        full = (
            torch.randn(1 << _N_QUBITS, generator=generator)
            + 1j * torch.randn(1 << _N_QUBITS, generator=generator)
        ).to(torch.complex64) / (1 << _N_QUBITS) ** 0.5
        initial, expected = _reference_shards(q_by_bit, full=full)
    else:
        initial, expected = _reference_shards(q_by_bit, dtype=state_dtype)
    sweeps = []
    for rank in range(16):
        sweep = _sweep(rank, state=initial[rank].clone().view(1, -1))
        sweep.swaps_before = {_INSTRUCTION_INDEX: swaps}
        (
            sweep.layout_send_buffer,
            sweep.layout_receive_buffer,
            sweep.hierarchical_send_buffer,
            sweep.hierarchical_receive_buffer,
        ) = hierarchical.allocate_hierarchical_transport(
            sweep.shard_state.amplitudes, cross_dtype
        )
        sweeps.append(sweep)
    exchanges = [bind_hierarchical(sweep, swaps) for sweep in sweeps]
    assert all(isinstance(exchange, HierarchicalExchange) for exchange in exchanges)
    assert all(
        exchange.q_by_bit == q_by_bit
        and exchange.cross_axis == cross_axis
        and exchange.half_permute == half_permute
        and exchange.parts == 8
        and exchange.consumed == 0
        and exchange.tag == _INSTRUCTION_INDEX * _RANK_BITS + 1
        and exchange.first_half == (((rank >> 3) & 1) if active_pipeline else None)
        and exchange.cross_first is cross_first
        and exchange.cross_dtype == cross_dtype
        and exchange.intra_dtype == state_dtype
        and exchange.cross_scale == scale
        for rank, exchange in enumerate(exchanges)
    )

    thread_state = threading.local()
    barrier = threading.Barrier(16, timeout=15)
    events: list[list[str]] = [[] for _ in range(16)]
    a2a_inputs: list[list[torch.Tensor]] = [[] for _ in range(16)]
    inter_inputs: list[torch.Tensor | None] = [None] * 16
    inter_calls: list[dict[str, object]] = []

    def all_to_all(output, source, group):
        rank = thread_state.rank
        assert group is node_groups[rank // 8]
        call = len(a2a_inputs[rank])
        send_real = torch.view_as_real(sweeps[rank].hierarchical_send_buffer)
        receive_real = torch.view_as_real(sweeps[rank].hierarchical_receive_buffer)
        if cross_first:
            assert call in (0, 1)
            half_real_elements = send_real.numel() // 2
            expected_shape = (8, half_real_elements // 8)
            offset_bytes = call * half_real_elements * send_real.element_size()
        else:
            assert call == 0
            expected_shape = (8, send_real.numel() // 8)
            offset_bytes = 0
        assert source.shape == expected_shape
        assert output.shape == source.shape
        assert source.data_ptr() == send_real.data_ptr() + offset_bytes
        assert output.data_ptr() == receive_real.data_ptr() + offset_bytes
        a2a_inputs[rank].append(source.clone())
        barrier.wait()
        base = (rank // 8) * 8
        local_destination = rank % 8
        for source_local in range(8):
            output[source_local].copy_(
                a2a_inputs[base + source_local][call][local_destination]
            )
        events[rank].append("a2a")

    class Pending:
        def __init__(
            self,
            rank: int,
            destination: torch.Tensor,
            incoming: torch.Tensor,
        ):
            self.rank = rank
            self.destination = destination
            self.incoming = incoming
            self.waited = False

        def wait(self):
            assert not self.waited
            self.waited = True
            events[self.rank].append("wait")
            self.destination.copy_(self.incoming)

    def post_cross_node(send, receive, *, rank, tag):
        assert rank == thread_state.rank
        assert tag == _INSTRUCTION_INDEX * _RANK_BITS + 1
        expected_shape = (
            (1, _SHARD_ELEMENTS // 2) if not reduced else (1, _SHARD_ELEMENTS // 2, 2)
        )
        assert send.shape == receive.shape == expected_shape
        assert send.dtype == receive.dtype == cross_dtype
        assert send.data_ptr() == sweeps[rank].layout_send_buffer.data_ptr()
        assert receive.data_ptr() == sweeps[rank].layout_receive_buffer.data_ptr()
        inter_calls.append({"rank": rank, "tag": tag})
        inter_inputs[rank] = send.clone()
        events[rank].append("post")
        barrier.wait()
        incoming = inter_inputs[rank ^ 8]
        assert incoming is not None
        works = [Pending(rank, receive, incoming.clone())]
        return works

    monkeypatch.setattr(dist, "all_to_all_single", all_to_all)
    monkeypatch.setattr(hierarchical, "_post_cross_node", post_cross_node)

    class FakeBatch:
        def __init__(self, rank: int):
            self.rank = rank
            self.calls: list[int] = []

        def submit_half(
            self,
            half: torch.Tensor,
            stream: int,
            destination: torch.Tensor | None = None,
        ):
            assert stream == 17
            assert destination is None
            rank = self.rank
            state_chunks = sweeps[rank].shard_state.amplitudes.chunk(2, dim=1)
            half_index = next(
                index
                for index, chunk in enumerate(state_chunks)
                if half.data_ptr() == chunk.data_ptr()
            )
            expected_half = expected[rank].view(1, -1).chunk(2, dim=1)[half_index]
            torch.testing.assert_close(
                half,
                expected_half,
                rtol=0,
                atol=0.002 if reduced else 0,
            )
            first = (rank >> 3) & 1
            if not self.calls:
                assert half_index == first
                events[rank].append("first")
                if not reduced:
                    half.add_(1)
            else:
                assert len(self.calls) == 1 and half_index == 1 - first
                events[rank].append("second")
                if not reduced:
                    half.add_(2)
            self.calls.append(half_index)

    batches = [FakeBatch(rank) for rank in range(16)] if active_pipeline else []
    errors: list[BaseException] = []

    def run(rank: int):
        thread_state.rank = rank
        try:
            batch = batches[rank] if active_pipeline else None
            assert exchanges[rank].submit(sweeps[rank], batch=batch, stream=17) is False
        except BaseException as error:
            errors.append(error)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
        assert not thread.is_alive()
    assert not errors, errors
    assert len(inter_calls) == 16

    expected_mapping = list(range(_N_QUBITS))
    for swap in swaps:
        a = swap.local_logical_qubit
        b = swap.sharded_logical_qubit
        expected_mapping[a], expected_mapping[b] = (
            expected_mapping[b],
            expected_mapping[a],
        )
    for rank, sweep in enumerate(sweeps):
        expected_rank = expected[rank].clone()
        if active_pipeline and not reduced:
            first = (rank >> 3) & 1
            expected_halves = expected_rank.view(1, -1).chunk(2, dim=1)
            expected_halves[first].add_(1)
            expected_halves[1 - first].add_(2)
            expected_rank = torch.cat(expected_halves, dim=1).flatten()
        if cross_first and active_pipeline:
            expected_events = [
                "post",
                "a2a",
                "first",
                "wait",
                "a2a",
                "second",
            ]
        elif cross_first:
            expected_events = ["post", "a2a", "wait", "a2a"]
        elif active_pipeline:
            expected_events = ["a2a", "post", "first", "wait", "second"]
        else:
            expected_events = ["a2a", "post", "wait"]
        assert events[rank] == expected_events
        torch.testing.assert_close(
            sweep.shard_state.amplitudes.flatten(),
            expected_rank,
            rtol=0,
            atol=0.002 if reduced else 0,
        )
        bytes_per_complex = (
            cross_dtype.itemsize if cross_dtype.is_complex else 2 * cross_dtype.itemsize
        )
        expected_inter_bytes = (_SHARD_ELEMENTS // 2) * bytes_per_complex
        assert sweep.communication_count == 8
        assert sweep.communication_bytes == 7 * shard_bytes // 8 + expected_inter_bytes
        assert sweep.peak_scratch >= 4 * shard_bytes
        assert sweep.persistent_mapping == expected_mapping
        workspace = sweep.exchange_workspace
        assert workspace.intra_node_message_count == 7
        assert workspace.intra_node_bytes == 7 * shard_bytes // 8
        assert workspace.inter_node_message_count == 1
        assert workspace.inter_node_bytes == expected_inter_bytes
        assert workspace.pipeline_prefetch_count == int(active_pipeline)
        assert workspace.pipelined_gate_count == int(active_pipeline)


@pytest.mark.parametrize(
    "intra_name,intra_dtype",
    [
        ("int8", torch.int8),
        ("complex64", torch.complex64),
        ("float16", torch.float16),
        ("bfloat16", torch.bfloat16),
    ],
)
@pytest.mark.parametrize("block_size", [1, 2])
@pytest.mark.parametrize("pipeline", [False, True])
def test_sixteen_rank_dynamic_int8_exchange_matches_reference(
    monkeypatch, intra_name, intra_dtype, block_size, pipeline
):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_PIPELINE", "1" if pipeline else "0")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "0")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", str(block_size))
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", intra_name)
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
    monkeypatch.setattr(hierarchical, "_is_cuda_state", lambda _: True)
    node_groups = (object(), object())
    monkeypatch.setattr(
        hierarchical, "_node_group", lambda rank: node_groups[rank // 8]
    )

    generator = torch.Generator().manual_seed(101)
    full = (
        torch.randn(1 << _N_QUBITS, generator=generator)
        + 1j * torch.randn(1 << _N_QUBITS, generator=generator)
    ).to(torch.complex64) / (1 << _N_QUBITS) ** 0.5
    initial, expected = _reference_shards(_Q_BY_BIT, full=full)
    swaps = _swaps()
    half_elements = _SHARD_ELEMENTS // 2
    q_bytes = 2 * half_elements
    num_blocks = half_elements // block_size
    scale_bytes = 4 * num_blocks
    sweeps = []
    for rank in range(16):
        sweep = _sweep(rank, state=initial[rank].clone().view(1, -1))
        sweep.swaps_before = {_INSTRUCTION_INDEX: swaps}
        (
            sweep.layout_send_buffer,
            sweep.layout_receive_buffer,
            sweep.hierarchical_send_buffer,
            sweep.hierarchical_receive_buffer,
        ) = hierarchical.allocate_hierarchical_transport(
            sweep.shard_state.amplitudes, torch.int8
        )
        sweep.hierarchical_quant_buffers = (
            hierarchical.allocate_hierarchical_quant_buffers(
                sweep.shard_state.amplitudes, block_size
            )
        )
        sweeps.append(sweep)
    exchanges = [bind_hierarchical(sweep, swaps) for sweep in sweeps]
    assert all(isinstance(exchange, HierarchicalExchange) for exchange in exchanges)
    assert all(
        exchange.dynamic_int8 is True
        and exchange.int8_block_size == block_size
        and exchange.cross_dtype == torch.int8
        and exchange.intra_dtype == intra_dtype
        and exchange.cross_first is True
        and exchange.first_half == (((rank >> 3) & 1) if pipeline else None)
        for rank, exchange in enumerate(exchanges)
    )

    thread_state = threading.local()
    barrier = threading.Barrier(16, timeout=15)
    events: list[list[str]] = [[] for _ in range(16)]
    a2a_inputs: list[list[torch.Tensor]] = [[] for _ in range(16)]
    inter_q: list[torch.Tensor | None] = [None] * 16
    inter_scale: list[torch.Tensor | None] = [None] * 16
    a2a_calls = 4 if intra_dtype == torch.int8 else 2
    required_intra_elements = half_elements * 2

    def all_to_all(output, source, group):
        rank = thread_state.rank
        assert group is node_groups[rank // 8]
        call = len(a2a_inputs[rank])
        send_bytes = sweeps[rank].hierarchical_send_buffer.view(torch.int8).view(-1)
        receive_bytes = (
            sweeps[rank].hierarchical_receive_buffer.view(torch.int8).view(-1)
        )
        quant_buffers = sweeps[rank].hierarchical_quant_buffers
        if intra_dtype == torch.int8:
            if call == 0:
                assert source.shape == output.shape == (8, q_bytes // 8)
                assert source.dtype == output.dtype == torch.int8
                assert source.data_ptr() == send_bytes.data_ptr()
                assert output.data_ptr() == receive_bytes.data_ptr()
            elif call == 1:
                assert source.shape == output.shape == (8, num_blocks // 8)
                assert source.dtype == output.dtype == torch.float32
                assert source.data_ptr() == quant_buffers[2].data_ptr()
                assert output.data_ptr() == quant_buffers[3].data_ptr()
            elif call == 2:
                assert source.shape == output.shape == (8, q_bytes // 8)
                assert source.dtype == output.dtype == torch.int8
                assert (
                    source.data_ptr() == sweeps[rank].layout_receive_buffer.data_ptr()
                )
                assert output.data_ptr() == receive_bytes.data_ptr() + _SHARD_BYTES // 2
            else:
                assert call == 3
                assert source.shape == output.shape == (8, num_blocks // 8)
                assert source.dtype == output.dtype == torch.float32
                assert source.data_ptr() == quant_buffers[1].data_ptr()
                assert output.data_ptr() == quant_buffers[4].data_ptr()
        elif intra_dtype == torch.complex64:
            offset = 0 if call == 0 else _SHARD_BYTES // 2
            assert (
                source.shape
                == output.shape
                == (
                    8,
                    required_intra_elements // 8,
                )
            )
            assert source.dtype == output.dtype == torch.float32
            assert (
                source.data_ptr()
                == sweeps[rank].hierarchical_send_buffer.data_ptr() + offset
            )
            assert (
                output.data_ptr()
                == sweeps[rank].hierarchical_receive_buffer.data_ptr() + offset
            )
        else:
            offset = 0 if call == 0 else _SHARD_BYTES // 2
            assert (
                source.shape
                == output.shape
                == (
                    8,
                    required_intra_elements // 8,
                )
            )
            assert source.dtype == output.dtype == intra_dtype
            assert (
                source.data_ptr()
                == sweeps[rank].hierarchical_send_buffer.data_ptr() + offset
            )
            assert (
                output.data_ptr()
                == sweeps[rank].hierarchical_receive_buffer.data_ptr() + offset
            )
        a2a_inputs[rank].append(source.clone())
        barrier.wait()
        base = (rank // 8) * 8
        local_destination = rank % 8
        for source_local in range(8):
            output[source_local].copy_(
                a2a_inputs[base + source_local][call][local_destination]
            )
        events[rank].append("a2a")

    class Pending:
        def __init__(
            self, rank: int, destination: torch.Tensor, incoming: torch.Tensor
        ):
            self.rank = rank
            self.destination = destination
            self.incoming = incoming
            self.waited = False

        def wait(self):
            assert not self.waited
            self.waited = True
            self.destination.copy_(self.incoming)
            events[self.rank].append("wait")

    def post_cross_node(
        send,
        receive,
        *,
        rank,
        tag,
        send_scale=None,
        receive_scale=None,
    ):
        assert rank == thread_state.rank
        assert tag == _INSTRUCTION_INDEX * _RANK_BITS + 1
        assert send.shape == receive.shape == (q_bytes,)
        assert send.dtype == receive.dtype == torch.int8
        assert send_scale is not None and receive_scale is not None
        assert send_scale.shape == receive_scale.shape == (num_blocks,)
        assert send_scale.dtype == receive_scale.dtype == torch.float32
        assert send.data_ptr() == sweeps[rank].layout_send_buffer.data_ptr()
        assert receive.data_ptr() == sweeps[rank].layout_receive_buffer.data_ptr()
        quant_buffers = sweeps[rank].hierarchical_quant_buffers
        assert send_scale.data_ptr() == quant_buffers[0].data_ptr()
        assert receive_scale.data_ptr() == quant_buffers[1].data_ptr()
        inter_q[rank] = send.clone()
        inter_scale[rank] = send_scale.clone()
        events[rank].append("post")
        barrier.wait()
        assert inter_q[rank ^ 8] is not None
        assert inter_scale[rank ^ 8] is not None
        return [
            Pending(rank, receive, inter_q[rank ^ 8].clone()),
            Pending(rank, receive_scale, inter_scale[rank ^ 8].clone()),
        ]

    monkeypatch.setattr(dist, "all_to_all_single", all_to_all)
    monkeypatch.setattr(hierarchical, "_post_cross_node", post_cross_node)

    class FakeBatch:
        def __init__(self, rank: int):
            self.rank = rank
            self.calls: list[int] = []

        def submit_half(
            self,
            half: torch.Tensor,
            stream: int,
            destination: torch.Tensor | None = None,
        ):
            assert stream == 17
            assert destination is None
            chunks = sweeps[self.rank].shard_state.amplitudes.chunk(2, dim=1)
            half_index = next(
                index
                for index, chunk in enumerate(chunks)
                if half.data_ptr() == chunk.data_ptr()
            )
            expected_half = expected[self.rank].view(1, -1).chunk(2, dim=1)[half_index]
            torch.testing.assert_close(half, expected_half, rtol=0, atol=0.002)
            first = (self.rank >> 3) & 1
            if not self.calls:
                assert half_index == first
                events[self.rank].append("first")
            else:
                assert len(self.calls) == 1
                assert half_index == 1 - first
                events[self.rank].append("second")
            self.calls.append(half_index)

    batches = [FakeBatch(rank) for rank in range(16)] if pipeline else []
    errors: list[BaseException] = []

    def run(rank: int):
        thread_state.rank = rank
        try:
            batch = batches[rank] if pipeline else None
            assert exchanges[rank].submit(sweeps[rank], batch=batch, stream=17) is False
        except BaseException as error:
            errors.append(error)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
        assert not thread.is_alive()
    assert not errors, errors

    expected_mapping = list(range(_N_QUBITS))
    for swap in swaps:
        a = swap.local_logical_qubit
        b = swap.sharded_logical_qubit
        expected_mapping[a], expected_mapping[b] = (
            expected_mapping[b],
            expected_mapping[a],
        )
    if intra_dtype == torch.int8:
        sent_per_intra = _SHARD_BYTES // 64 + scale_bytes // 8
    elif intra_dtype == torch.complex64:
        sent_per_intra = _SHARD_BYTES // 16
    else:
        sent_per_intra = _SHARD_BYTES // 32
    intra_bytes = 7 * sent_per_intra
    inter_bytes = _SHARD_BYTES // 8 + scale_bytes
    for rank, sweep in enumerate(sweeps):
        expected_events = ["post"] + ["a2a"] * (a2a_calls // 2)
        if pipeline:
            expected_events.append("first")
        expected_events.extend(("wait", "wait"))
        expected_events.extend(["a2a"] * (a2a_calls // 2))
        if pipeline:
            expected_events.append("second")
        assert events[rank] == expected_events
        torch.testing.assert_close(
            sweep.shard_state.amplitudes.flatten(),
            expected[rank],
            rtol=0,
            atol=0.002,
        )
        assert sweep.communication_count == 8
        assert sweep.communication_bytes == intra_bytes + inter_bytes
        assert sweep.peak_scratch >= 4 * _SHARD_BYTES + _SHARD_BYTES // 2
        assert sweep.persistent_mapping == expected_mapping
        workspace = sweep.exchange_workspace
        assert workspace.intra_node_message_count == 7
        assert workspace.intra_node_bytes == intra_bytes
        assert workspace.inter_node_message_count == 1
        assert workspace.inter_node_bytes == inter_bytes
        assert workspace.pipeline_prefetch_count == int(pipeline)
        assert workspace.pipelined_gate_count == int(pipeline)


@pytest.mark.parametrize(
    "intra_dtype_name,intra_dtype",
    [("float16", torch.float16), ("int8", torch.int8)],
)
@pytest.mark.parametrize(
    "fused_available",
    [False, True],
    ids=("pytorch-fallback", "triton-codec"),
)
@pytest.mark.parametrize(
    "fused_encode_available",
    [False, True],
    ids=("split-encode", "fused-encode"),
)
@pytest.mark.parametrize("pipeline", [False, True])
def test_sixteen_rank_fused_codec_exchange_matches_reference(
    monkeypatch,
    intra_dtype_name,
    intra_dtype,
    fused_available,
    fused_encode_available,
    pipeline,
):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_PIPELINE", "1" if pipeline else "0")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "0")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "1")
    monkeypatch.setenv(
        "FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE",
        str(_CODEC_BLOCK_SIZE),
    )
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", intra_dtype_name)
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
    monkeypatch.setattr(hierarchical, "_is_cuda_state", lambda _: True)
    node_groups = (object(), object())
    monkeypatch.setattr(
        hierarchical, "_node_group", lambda rank: node_groups[rank // 8]
    )

    generator = torch.Generator().manual_seed(211)
    full = (
        torch.randn(1 << _CODEC_N_QUBITS, generator=generator)
        + 1j * torch.randn(1 << _CODEC_N_QUBITS, generator=generator)
    ).to(torch.complex64)
    full /= full.norm()
    initial, expected = _codec_reference_shards(_CODEC_Q_BY_BIT, full)
    swaps = _codec_swaps()
    cross_axis, half_labels, half_permute = _codec_layout(_CODEC_Q_BY_BIT)
    sweeps = []
    for rank in range(16):
        state = initial[rank].clone().view(1, -1)
        sweep = _codec_sweep(rank, state)
        sweep.swaps_before = {_CODEC_INSTRUCTION_INDEX: swaps}
        (
            sweep.layout_send_buffer,
            sweep.layout_receive_buffer,
            sweep.hierarchical_send_buffer,
            sweep.hierarchical_receive_buffer,
        ) = hierarchical.allocate_hierarchical_transport(state, torch.int8)
        sweep.hierarchical_quant_buffers = (
            hierarchical.allocate_hierarchical_quant_buffers(state, _CODEC_BLOCK_SIZE)
        )
        sweeps.append(sweep)
    exchanges = [bind_hierarchical(sweep, swaps) for sweep in sweeps]
    assert all(isinstance(exchange, HierarchicalExchange) for exchange in exchanges)
    assert all(
        exchange.q_by_bit == _CODEC_Q_BY_BIT
        and exchange.cross_axis == cross_axis
        and exchange.half_labels == half_labels
        and exchange.half_permute == half_permute
        and exchange.dynamic_int8
        and exchange.intra_dtype == intra_dtype
        and exchange.int8_block_size == _CODEC_BLOCK_SIZE
        and exchange.first_half == (((rank >> 3) & 1) if pipeline else None)
        for rank, exchange in enumerate(exchanges)
    )

    thread_state = threading.local()
    barrier = threading.Barrier(16, timeout=15)
    events: list[list[str]] = [[] for _ in range(16)]
    available_calls: list[torch.device] = []
    a2a_inputs: list[list[torch.Tensor]] = [[] for _ in range(16)]
    inter_q: list[torch.Tensor | None] = [None] * 16
    inter_scales: list[torch.Tensor | None] = [None] * 16
    inter_combined: list[torch.Tensor | None] = [None] * 16
    inter_calls: list[int] = []
    half_elements = _CODEC_SHARD_ELEMENTS // 2
    num_blocks = half_elements // _CODEC_BLOCK_SIZE
    q_bytes = 2 * half_elements
    scale_bytes = 4 * num_blocks
    combined_bytes = q_bytes + scale_bytes
    combined_offset_bytes = 3 * _CODEC_SHARD_BYTES // 4
    required_elements = 2 * half_elements
    cross_flat_bit = _CODEC_LOCAL_BITS - 1 - _CODEC_Q_BY_BIT[3]
    payload_indices = {
        value: _payload_state_indices(
            half_labels,
            local_bits=_CODEC_LOCAL_BITS,
            cross_flat_bit=cross_flat_bit,
            cross_value=value,
        )
        for value in (0, 1)
    }

    def codec_available(device):
        available_calls.append(device)
        return fused_available

    def codec_int8_encode(
        state,
        q,
        scales,
        *,
        labels,
        local_bits,
        cross_flat_bit,
        cross_value,
    ):
        assert labels == half_labels
        assert local_bits == _CODEC_LOCAL_BITS
        values = state.flatten()[payload_indices[cross_value]]
        pairs = torch.view_as_real(values).reshape(-1, 2)
        blocks = pairs.view(num_blocks, _CODEC_BLOCK_SIZE, 2)
        local_scales = blocks.abs().amax(dim=(1, 2)) / 127.0
        local_scales.clamp_min_(1e-30)
        scales.copy_(local_scales)
        quantized = torch.round(blocks / local_scales[:, None, None]).clamp_(
            -127.0, 127.0
        )
        q.view(num_blocks, _CODEC_BLOCK_SIZE, 2).copy_(quantized.to(torch.int8))
        events[thread_state.rank].append("codec_int8_encode")
        return True

    def codec_int8_decode(
        q,
        scales,
        state,
        *,
        labels,
        local_bits,
        cross_flat_bit,
        cross_value,
    ):
        assert labels == half_labels
        assert local_bits == _CODEC_LOCAL_BITS
        assert q.dtype == torch.int8
        assert scales.dtype == torch.float32
        decoded = q.view(num_blocks, _CODEC_BLOCK_SIZE, 2).to(
            torch.float32
        ) * scales.view(num_blocks, 1, 1)
        state.flatten()[payload_indices[cross_value]] = torch.view_as_complex(
            decoded
        ).reshape(-1)
        events[thread_state.rank].append("codec_int8_decode")
        return True

    def codec_int8_to_fp16(q, scales, fp16):
        blocks = q.view(num_blocks, _CODEC_BLOCK_SIZE, 2).to(torch.float32)
        decoded = blocks * scales.view(num_blocks, 1, 1)
        fp16.view(num_blocks, _CODEC_BLOCK_SIZE, 2).copy_(
            (decoded * 1024.0).to(torch.float16)
        )
        events[thread_state.rank].append("codec_int8_to_fp16")
        return True

    def codec_fp16_encode(
        state,
        fp16,
        *,
        labels,
        local_bits,
        cross_flat_bit,
        cross_value,
    ):
        assert labels == half_labels
        values = state.flatten()[payload_indices[cross_value]]
        fp16.view(half_elements, 2).copy_(
            (torch.view_as_real(values) * 1024.0).to(torch.float16)
        )
        events[thread_state.rank].append("codec_fp16_encode")
        return True

    def codec_fp16_decode(
        fp16,
        state,
        *,
        labels,
        local_bits,
        cross_flat_bit,
        cross_value,
    ):
        assert labels == half_labels
        pairs = fp16.view(half_elements, 2).to(torch.float32)
        pairs.mul_(1.0 / 1024.0)
        decoded = torch.view_as_complex(pairs)
        state.flatten()[payload_indices[cross_value]] = decoded
        events[thread_state.rank].append("codec_fp16_decode")
        return True

    def codec_fused_encode(
        state,
        q,
        scales,
        fp16,
        *,
        labels,
        local_bits,
        cross_flat_bit,
        cross_value,
    ):
        assert labels == half_labels
        assert local_bits == _CODEC_LOCAL_BITS
        index = payload_indices[cross_value]
        values = state.flatten()[index]
        pairs = torch.view_as_real(values).reshape(-1, 2)
        blocks = pairs.view(num_blocks, _CODEC_BLOCK_SIZE, 2)
        local_scales = blocks.abs().amax(dim=(1, 2)) / 127.0
        local_scales.clamp_min_(1e-30)
        scales.copy_(local_scales)
        quantized = torch.round(blocks / local_scales[:, None, None]).clamp_(
            -127.0, 127.0
        )
        q.view(num_blocks, _CODEC_BLOCK_SIZE, 2).copy_(quantized.to(torch.int8))
        own_index = index ^ (1 << cross_flat_bit)
        own_values = state.flatten()[own_index]
        fp16.view(half_elements, 2).copy_(
            (torch.view_as_real(own_values) * 1024.0).to(torch.float16)
        )
        events[thread_state.rank].append("codec_fused_encode")
        return True

    monkeypatch.setattr(hierarchical, "_fused_codec_available", codec_available)
    if fused_available:
        monkeypatch.setattr(hierarchical, "_fused_codec_int8_encode", codec_int8_encode)

        def forbidden(*args, **kwargs):
            raise AssertionError("fused codec must not use PyTorch helper")

        if intra_dtype == torch.int8:
            monkeypatch.setattr(
                hierarchical, "_fused_codec_int8_decode", codec_int8_decode
            )
            for name in (
                "_fused_codec_fused_encode",
                "_fused_codec_int8_to_fp16",
                "_fused_codec_fp16_encode",
                "_fused_codec_fp16_decode",
            ):
                monkeypatch.setattr(
                    hierarchical,
                    name,
                    lambda *args, _name=name, **kwargs: (_ for _ in ()).throw(
                        AssertionError(f"int8 fused codec must not call {_name}")
                    ),
                )
        else:
            monkeypatch.setattr(
                hierarchical,
                "_fused_codec_fused_encode",
                (
                    codec_fused_encode
                    if fused_encode_available
                    else lambda *args, **kwargs: False
                ),
            )
            monkeypatch.setattr(
                hierarchical,
                "_fused_codec_int8_to_fp16",
                codec_int8_to_fp16,
            )
            monkeypatch.setattr(
                hierarchical, "_fused_codec_fp16_encode", codec_fp16_encode
            )
            monkeypatch.setattr(
                hierarchical, "_fused_codec_fp16_decode", codec_fp16_decode
            )
            monkeypatch.setattr(
                hierarchical,
                "_fused_codec_int8_decode",
                lambda *args, **kwargs: (_ for _ in ()).throw(
                    AssertionError("FP16 fused codec must not call int8 decode")
                ),
            )
        monkeypatch.setattr(hierarchical, "_encode_dynamic_int8", forbidden)
        monkeypatch.setattr(hierarchical, "_decode_dynamic_int8", forbidden)
        monkeypatch.setattr(hierarchical, "_encode_cross", forbidden)
        monkeypatch.setattr(hierarchical, "_decode_cross", forbidden)
    else:
        for name in (
            "_fused_codec_int8_encode",
            "_fused_codec_fused_encode",
            "_fused_codec_int8_decode",
            "_fused_codec_int8_to_fp16",
            "_fused_codec_fp16_encode",
            "_fused_codec_fp16_decode",
        ):
            monkeypatch.setattr(
                hierarchical,
                name,
                lambda *args, **kwargs: (_ for _ in ()).throw(
                    AssertionError("fallback must not call fused codec")
                ),
            )
        original_encode_int8 = hierarchical._encode_dynamic_int8
        original_decode_int8 = hierarchical._decode_dynamic_int8
        original_encode_cross = hierarchical._encode_cross
        original_decode_cross = hierarchical._decode_cross

        def record(name, function):
            def wrapped(*args, **kwargs):
                result = function(*args, **kwargs)
                events[thread_state.rank].append(name)
                return result

            return wrapped

        monkeypatch.setattr(
            hierarchical,
            "_encode_dynamic_int8",
            record("encode_dynamic_int8", original_encode_int8),
        )
        monkeypatch.setattr(
            hierarchical,
            "_decode_dynamic_int8",
            record("decode_dynamic_int8", original_decode_int8),
        )
        monkeypatch.setattr(
            hierarchical,
            "_encode_cross",
            record("encode_cross", original_encode_cross),
        )
        monkeypatch.setattr(
            hierarchical,
            "_decode_cross",
            record("decode_cross", original_decode_cross),
        )

    def all_to_all(output, source, group):
        rank = thread_state.rank
        assert group is node_groups[rank // 8]
        call = len(a2a_inputs[rank])
        sweep = sweeps[rank]
        send_bytes = sweep.hierarchical_send_buffer.view(torch.int8).view(-1)
        receive_bytes = sweep.hierarchical_receive_buffer.view(torch.int8).view(-1)
        quant_buffers = sweep.hierarchical_quant_buffers
        if intra_dtype == torch.int8:
            receive_mid = receive_bytes.numel() // 2
            if fused_available:
                assert call in range(4)
                combined_receive = receive_bytes[
                    combined_offset_bytes : combined_offset_bytes + combined_bytes
                ]
                if call == 0:
                    expected_source = send_bytes[:q_bytes]
                    expected_output = receive_bytes[:q_bytes]
                elif call == 1:
                    expected_source = quant_buffers[2].view(-1)
                    expected_output = quant_buffers[3].view(-1)
                elif call == 2:
                    expected_source = combined_receive[:q_bytes]
                    expected_output = receive_bytes[receive_mid : receive_mid + q_bytes]
                else:
                    expected_source = combined_receive[q_bytes:].view(torch.float32)
                    expected_output = quant_buffers[4].view(-1)
            else:
                assert call in range(4)
                if call == 0:
                    expected_source = send_bytes[:q_bytes]
                    expected_output = receive_bytes[:q_bytes]
                elif call == 1:
                    expected_source = quant_buffers[2].view(-1)
                    expected_output = quant_buffers[3].view(-1)
                elif call == 2:
                    expected_source = sweep.layout_receive_buffer.view(-1)
                    expected_output = receive_bytes[receive_mid : receive_mid + q_bytes]
                else:
                    expected_source = quant_buffers[1].view(-1)
                    expected_output = quant_buffers[4].view(-1)
        else:
            assert call in (0, 1)
            send_storage = sweep.hierarchical_send_buffer.view(torch.float16).view(-1)
            receive_storage = sweep.hierarchical_receive_buffer.view(
                torch.float16
            ).view(-1)
            send_mid = send_storage.numel() // 2
            receive_mid = receive_storage.numel() // 2
            offset = call * send_mid
            expected_source = send_storage[offset : offset + required_elements]
            expected_output = receive_storage[
                receive_mid * call : receive_mid * call + required_elements
            ]
            assert send_mid >= required_elements
            assert receive_mid >= required_elements
        expected_source = expected_source.view(8, -1)
        expected_output = expected_output.view(8, -1)
        assert source.shape == expected_source.shape
        assert output.shape == expected_output.shape
        assert source.dtype == output.dtype == expected_source.dtype
        assert output.dtype == expected_output.dtype
        assert source.data_ptr() == expected_source.data_ptr()
        assert output.data_ptr() == expected_output.data_ptr()
        a2a_inputs[rank].append(source.clone())
        barrier.wait()
        base = (rank // 8) * 8
        local_destination = rank % 8
        for source_local in range(8):
            output[source_local].copy_(
                a2a_inputs[base + source_local][call][local_destination]
            )
        events[rank].append("a2a")

    class Pending:
        def __init__(
            self,
            rank: int,
            destination: torch.Tensor,
            incoming: torch.Tensor,
            index: int,
        ):
            self.rank = rank
            self.destination = destination
            self.incoming = incoming
            self.index = index
            self.waited = False

        def wait(self):
            assert not self.waited
            self.waited = True
            self.destination.copy_(self.incoming)
            events[self.rank].append(f"wait_{self.index}")

    def post_cross_node(
        send,
        receive,
        *,
        rank,
        tag,
        send_scale=None,
        receive_scale=None,
    ):
        assert rank == thread_state.rank
        assert tag == (_CODEC_INSTRUCTION_INDEX * _CODEC_RANK_BITS + 1)
        assert send.dtype == receive.dtype == torch.int8
        if fused_available:
            assert send_scale is None and receive_scale is None
            assert send.shape == receive.shape == (combined_bytes,)
            send_ptr = sweeps[rank].hierarchical_send_buffer.data_ptr()
            receive_ptr = sweeps[rank].hierarchical_receive_buffer.data_ptr()
            assert send.data_ptr() == send_ptr + combined_offset_bytes
            assert receive.data_ptr() == receive_ptr + combined_offset_bytes
            q_send = send[:q_bytes]
            scales_send = send[q_bytes:].view(torch.float32)
            assert q_send.shape == (q_bytes,)
            assert scales_send.shape == (num_blocks,)
            assert q_send.data_ptr() % 16 == 0
            assert scales_send.data_ptr() % 16 == 0
            assert q_send.data_ptr() + q_bytes == scales_send.data_ptr()
            assert send.data_ptr() >= (send_ptr + _CODEC_SHARD_BYTES // 2)
            assert receive.data_ptr() >= (receive_ptr + _CODEC_SHARD_BYTES // 2)
            inter_q[rank] = q_send.clone()
            inter_scales[rank] = scales_send.clone()
            inter_combined[rank] = send.clone()
            inter_calls.append(rank)
            events[rank].append("post")
            barrier.wait()
            assert inter_q[rank ^ 8] is not None
            assert inter_scales[rank ^ 8] is not None
            assert inter_combined[rank ^ 8] is not None
            assert inter_q[rank ^ 8].shape == (q_bytes,)
            assert inter_scales[rank ^ 8].shape == (num_blocks,)
            return [
                Pending(
                    rank,
                    receive,
                    inter_combined[rank ^ 8].clone(),
                    0,
                )
            ]
        assert send.shape == receive.shape == (q_bytes,)
        assert send_scale is not None and receive_scale is not None
        assert send_scale.shape == receive_scale.shape == (num_blocks,)
        assert send_scale.dtype == receive_scale.dtype == torch.float32
        assert send.data_ptr() == sweeps[rank].layout_send_buffer.data_ptr()
        assert receive.data_ptr() == sweeps[rank].layout_receive_buffer.data_ptr()
        quant_buffers = sweeps[rank].hierarchical_quant_buffers
        assert send_scale.data_ptr() == quant_buffers[0].data_ptr()
        assert receive_scale.data_ptr() == quant_buffers[1].data_ptr()
        inter_q[rank] = send.clone()
        inter_scales[rank] = send_scale.clone()
        inter_calls.append(rank)
        events[rank].append("post")
        barrier.wait()
        assert inter_q[rank ^ 8] is not None
        assert inter_scales[rank ^ 8] is not None
        assert inter_q[rank ^ 8].shape == (q_bytes,)
        assert inter_scales[rank ^ 8].shape == (num_blocks,)
        return [
            Pending(rank, receive, inter_q[rank ^ 8].clone(), 0),
            Pending(
                rank,
                receive_scale,
                inter_scales[rank ^ 8].clone(),
                1,
            ),
        ]

    monkeypatch.setattr(dist, "all_to_all_single", all_to_all)
    monkeypatch.setattr(hierarchical, "_post_cross_node", post_cross_node)

    class FakeBatch:
        def __init__(self, rank: int):
            self.rank = rank
            self.calls: list[int] = []

        def submit_half(
            self,
            half: torch.Tensor,
            stream: int,
            destination: torch.Tensor | None = None,
        ):
            assert stream == 17
            assert destination is None
            chunks = sweeps[self.rank].shard_state.amplitudes.chunk(2, dim=1)
            half_index = next(
                index
                for index, chunk in enumerate(chunks)
                if half.data_ptr() == chunk.data_ptr()
            )
            expected_half = expected[self.rank].view(1, -1).chunk(2, dim=1)[half_index]
            torch.testing.assert_close(half, expected_half, rtol=0, atol=0.002)
            first = (self.rank >> 3) & 1
            if not self.calls:
                assert half_index == first
                events[self.rank].append("first")
            else:
                assert len(self.calls) == 1
                assert half_index == 1 - first
                events[self.rank].append("second")
            self.calls.append(half_index)

    batches = [FakeBatch(rank) for rank in range(16)] if pipeline else []
    errors: list[BaseException] = []

    def run(rank: int):
        thread_state.rank = rank
        try:
            batch = batches[rank] if pipeline else None
            assert exchanges[rank].submit(sweeps[rank], batch=batch, stream=17) is False
        except BaseException as error:
            errors.append(error)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
        assert not thread.is_alive()
    assert not errors, errors
    assert len(available_calls) == 16
    assert len(inter_calls) == 16

    expected_mapping = list(range(_CODEC_N_QUBITS))
    for swap in swaps:
        a = swap.local_logical_qubit
        b = swap.sharded_logical_qubit
        expected_mapping[a], expected_mapping[b] = (
            expected_mapping[b],
            expected_mapping[a],
        )
    if fused_available and intra_dtype == torch.int8:
        expected_events = [
            "codec_int8_encode",
            "post",
            "codec_int8_encode",
            "a2a",
            "a2a",
            "codec_int8_decode",
        ]
        suffix = [
            "wait_0",
            "a2a",
            "a2a",
            "codec_int8_decode",
        ]
    elif fused_available and intra_dtype == torch.float16 and fused_encode_available:
        expected_events = [
            "codec_fused_encode",
            "post",
            "a2a",
            "codec_fp16_decode",
        ]
        suffix = [
            "wait_0",
            "codec_int8_to_fp16",
            "a2a",
            "codec_fp16_decode",
        ]
    elif fused_available:
        expected_events = [
            "codec_int8_encode",
            "post",
            "codec_fp16_encode",
            "a2a",
            "codec_fp16_decode",
        ]
        suffix = [
            "wait_0",
            "codec_int8_to_fp16",
            "a2a",
            "codec_fp16_decode",
        ]
    elif intra_dtype == torch.int8:
        expected_events = [
            "encode_dynamic_int8",
            "post",
            "encode_dynamic_int8",
            "a2a",
            "a2a",
            "decode_dynamic_int8",
        ]
        suffix = [
            "wait_0",
            "wait_1",
            "a2a",
            "a2a",
            "decode_dynamic_int8",
        ]
    else:
        expected_events = [
            "encode_dynamic_int8",
            "post",
            "encode_cross",
            "a2a",
            "decode_cross",
        ]
        suffix = [
            "wait_0",
            "wait_1",
            "decode_dynamic_int8",
            "encode_cross",
            "a2a",
            "decode_cross",
        ]
    if pipeline:
        expected_events.append("first")
    expected_events.extend(suffix)
    if pipeline:
        expected_events.append("second")

    if intra_dtype == torch.int8:
        intra_bytes = 7 * (_CODEC_SHARD_BYTES // 64 + scale_bytes // 8)
    else:
        intra_bytes = 7 * (_CODEC_SHARD_BYTES // 32)
    inter_bytes = _CODEC_SHARD_BYTES // 8 + scale_bytes
    quant_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in sweeps[0].hierarchical_quant_buffers
    )
    for rank, sweep in enumerate(sweeps):
        assert events[rank] == expected_events
        torch.testing.assert_close(
            sweep.shard_state.amplitudes.flatten(),
            expected[rank],
            rtol=0,
            atol=0.002,
        )
        assert len(a2a_inputs[rank]) == (4 if intra_dtype == torch.int8 else 2)
        assert sweep.communication_count == 8
        assert sweep.communication_bytes == intra_bytes + inter_bytes
        assert sweep.peak_scratch >= 4 * _CODEC_SHARD_BYTES + quant_bytes
        assert sweep.persistent_mapping == expected_mapping
        workspace = sweep.exchange_workspace
        assert workspace.intra_node_message_count == 7
        assert workspace.intra_node_bytes == intra_bytes
        assert workspace.inter_node_message_count == 1
        assert workspace.inter_node_bytes == inter_bytes
        assert workspace.pipeline_prefetch_count == int(pipeline)
        assert workspace.pipelined_gate_count == int(pipeline)


def test_sixteen_rank_direct_dynamic_int8_exchange_matches_reference(monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", "2")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", "float16")
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
    monkeypatch.setattr(hierarchical, "_is_cuda_state", lambda _: True)
    monkeypatch.setattr(
        hierarchical,
        "_node_group",
        lambda _: (_ for _ in ()).throw(
            AssertionError("direct exchange must not create node subgroups")
        ),
    )

    generator = torch.Generator().manual_seed(43)
    full = torch.complex(
        torch.randn(1 << _N_QUBITS, generator=generator),
        torch.randn(1 << _N_QUBITS, generator=generator),
    )
    full /= full.norm()
    initial, expected = _reference_shards(full=full)
    swaps = _swaps()
    block_size = 2
    q_bytes = 2 * _SHARD_ELEMENTS
    num_blocks = _SHARD_ELEMENTS // block_size
    sweeps = []
    for rank in range(16):
        sweep = _sweep(rank, state=initial[rank].clone().view(1, -1))
        sweep.swaps_before = {_INSTRUCTION_INDEX: swaps}
        (
            sweep.layout_send_buffer,
            sweep.layout_receive_buffer,
            sweep.hierarchical_send_buffer,
            sweep.hierarchical_receive_buffer,
        ) = hierarchical.allocate_hierarchical_transport(
            sweep.shard_state.amplitudes, torch.int8
        )
        sweep.hierarchical_quant_buffers = (
            hierarchical.allocate_hierarchical_quant_buffers(
                sweep.shard_state.amplitudes, block_size, full=True
            )
        )
        sweeps.append(sweep)
    exchanges = [bind_hierarchical(sweep, swaps) for sweep in sweeps]
    assert all(isinstance(exchange, HierarchicalExchange) for exchange in exchanges)
    assert all(
        exchange.direct
        and exchange.dynamic_int8
        and exchange.cross_dtype == torch.int8
        and exchange.int8_block_size == block_size
        and exchange.parts == 15
        and exchange.consumed == 0
        for exchange in exchanges
    )

    thread_state = threading.local()
    barrier = threading.Barrier(16, timeout=15)
    a2a_inputs: list[list[torch.Tensor]] = [[] for _ in range(16)]
    world_group = object()

    def all_to_all(output, source, group):
        rank = thread_state.rank
        assert group is world_group
        call = len(a2a_inputs[rank])
        assert call in (0, 1)
        quant_buffers = sweeps[rank].hierarchical_quant_buffers
        if call == 0:
            assert source.shape == output.shape == (16, q_bytes // 16)
            assert source.dtype == output.dtype == torch.int8
            assert source.data_ptr() == sweeps[rank].hierarchical_send_buffer.data_ptr()
            assert (
                output.data_ptr() == sweeps[rank].hierarchical_receive_buffer.data_ptr()
            )
        else:
            assert source.shape == output.shape == (16, num_blocks // 16)
            assert source.dtype == output.dtype == torch.float32
            assert source.data_ptr() == quant_buffers[0].data_ptr()
            assert output.data_ptr() == quant_buffers[1].data_ptr()
        a2a_inputs[rank].append(source.clone())
        barrier.wait()
        for source_rank in range(16):
            output[source_rank].copy_(a2a_inputs[source_rank][call][rank])

    monkeypatch.setattr(
        hierarchical.dist,
        "group",
        SimpleNamespace(WORLD=world_group),
    )
    monkeypatch.setattr(hierarchical.dist, "all_to_all_single", all_to_all)
    monkeypatch.setattr(
        hierarchical,
        "_post_cross_node",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("direct exchange must not issue a cross-node swap")
        ),
    )

    errors: list[BaseException] = []

    def run(rank: int):
        thread_state.rank = rank
        try:
            assert exchanges[rank].submit(sweeps[rank]) is False
        except BaseException as error:
            errors.append(error)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
        assert not thread.is_alive()
    assert not errors, errors

    expected_mapping = list(range(_N_QUBITS))
    for swap in swaps:
        a = swap.local_logical_qubit
        b = swap.sharded_logical_qubit
        expected_mapping[a], expected_mapping[b] = (
            expected_mapping[b],
            expected_mapping[a],
        )
    sent_per_peer = _SHARD_BYTES // 64 + (4 * num_blocks) // 16
    for rank, sweep in enumerate(sweeps):
        torch.testing.assert_close(
            sweep.shard_state.amplitudes.flatten(),
            expected[rank],
            rtol=0,
            atol=0.002,
        )
        assert sweep.communication_count == 15
        assert sweep.communication_bytes == 15 * sent_per_peer
        quant_bytes = sum(
            buffer.numel() * buffer.element_size()
            for buffer in sweep.hierarchical_quant_buffers
        )
        assert sweep.peak_scratch >= 4 * _SHARD_BYTES + quant_bytes
        assert sweep.persistent_mapping == expected_mapping
        workspace = sweep.exchange_workspace
        assert workspace.intra_node_message_count == 7
        assert workspace.intra_node_bytes == 7 * sent_per_peer
        assert workspace.inter_node_message_count == 8
        assert workspace.inter_node_bytes == 8 * sent_per_peer


@pytest.mark.parametrize(
    "direct,pipeline,q_by_bit,expected_first_half",
    [
        (False, True, _Q_BY_BIT, 1),
        (False, True, (4, 1, 3, 2), None),
        (False, False, _Q_BY_BIT, None),
        (True, True, _Q_BY_BIT, None),
    ],
)
def test_hierarchical_bind_sets_first_half_only_for_ready_half(
    monkeypatch, direct, pipeline, q_by_bit, expected_first_half
):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_PIPELINE", "1" if pipeline else "0")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "1" if direct else "0")
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
    monkeypatch.setattr(hierarchical, "_is_cuda_state", lambda _: True)

    exchange = bind_hierarchical(_sweep(rank=9), _swaps(q_by_bit=q_by_bit))
    assert isinstance(exchange, HierarchicalExchange)
    assert exchange.first_half == expected_first_half


def test_post_cross_node_uses_peer_xor_eight(monkeypatch):
    send = torch.empty(1)
    receive = torch.empty(1)
    operations = []
    work = object()
    calls = []

    class Op:
        def __init__(self, kind, tensor, peer, group=None, tag=0):
            self.kind = kind
            self.tensor = tensor
            self.peer = peer
            self.group = group
            self.tag = tag

    def batch(ops):
        operations.extend(ops)
        calls.append(len(ops))
        return (work,)

    monkeypatch.setattr(
        hierarchical,
        "dist",
        SimpleNamespace(
            isend="isend",
            irecv="irecv",
            P2POp=Op,
            batch_isend_irecv=batch,
        ),
    )
    works = hierarchical._post_cross_node(send, receive, rank=3, tag=77)
    assert works == [work]
    assert calls == [2]
    assert [(op.kind, op.tensor, op.peer, op.group, op.tag) for op in operations] == [
        ("isend", send, 11, None, 77),
        ("irecv", receive, 11, None, 77),
    ]

    operations.clear()
    calls.clear()
    send_scale = torch.empty(2)
    receive_scale = torch.empty(2)
    works = hierarchical._post_cross_node(
        send,
        receive,
        rank=3,
        tag=77,
        send_scale=send_scale,
        receive_scale=receive_scale,
    )
    assert works == [work]
    assert calls == [4]
    assert [(op.kind, op.tensor, op.peer, op.group, op.tag) for op in operations] == [
        ("isend", send, 11, None, 77),
        ("irecv", receive, 11, None, 77),
        ("isend", send_scale, 11, None, 10077),
        ("irecv", receive_scale, 11, None, 10077),
    ]


def test_post_cross_node_sends_complex128_as_real_float64(monkeypatch):
    send = torch.complex(
        torch.arange(6, dtype=torch.float64),
        torch.arange(6, dtype=torch.float64) + 0.5,
    ).view(1, 6)
    receive = torch.empty_like(send)
    operations = []
    work = object()

    class Op:
        def __init__(self, kind, tensor, peer, group=None, tag=0):
            self.kind = kind
            self.tensor = tensor
            self.peer = peer
            self.group = group
            self.tag = tag

    def batch(ops):
        operations.extend(ops)
        return (work,)

    monkeypatch.setattr(
        hierarchical,
        "dist",
        SimpleNamespace(
            isend="isend",
            irecv="irecv",
            P2POp=Op,
            batch_isend_irecv=batch,
        ),
    )
    works = hierarchical._post_cross_node(send, receive, rank=5, tag=91)
    assert works == [work]
    assert len(operations) == 2
    for op, original in zip(operations, (send, receive), strict=True):
        assert op.tensor.dtype == torch.float64
        assert op.tensor.ndim == 1
        assert op.tensor.numel() == 2 * original.numel()
        assert op.tensor.data_ptr() == original.data_ptr()
        assert op.peer == 13
        assert op.tag == 91
    assert (
        operations[0].tensor.tolist() == torch.view_as_real(send).reshape(-1).tolist()
    )
    assert send.dtype == receive.dtype == torch.complex128


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_preparation_cache_keys_fp32_and_fp64_state(monkeypatch, dtype):
    from flagquantum.runtime.executors.statevector.sharding.execution import cache

    monkeypatch.setattr(cache, "cuda_stream_is_capturing", lambda _: False)
    monkeypatch.setattr(cache, "cuda_current_stream", lambda _: 17)

    with torch.no_grad():
        key = cache.preparation_key(
            None,  # type: ignore[arg-type]
            torch.device("cuda"),
            dtype,
            world_size=16,
            local_world_size=8,
            persistent=True,
            qubit_layout="canonical",
            checked_program=("literal-program",),
        )
    assert key is not None
    assert key[1] is dtype


@pytest.mark.parametrize(
    "cross_dtype_name,scale,atol",
    [
        ("complex64", 1.0, 0.0),
        ("complex128", 1.0, 0.0),
        ("float16", 4096.0, 1.0e-3),
        ("bfloat16", 4096.0, 2.0e-3),
    ],
)
def test_sixteen_rank_direct_exchange_matches_reference(
    monkeypatch, cross_dtype_name, scale, atol
):
    cross_dtype = getattr(torch, cross_dtype_name)
    state_dtype = (
        torch.complex128 if cross_dtype == torch.complex128 else torch.complex64
    )
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", cross_dtype_name)
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", str(scale))
    monkeypatch.setattr(hierarchical, "_is_cuda_state", lambda _: True)
    monkeypatch.setattr(
        hierarchical,
        "_node_group",
        lambda _: (_ for _ in ()).throw(
            AssertionError("direct exchange must not create node subgroups")
        ),
    )

    generator = torch.Generator().manual_seed(41)
    full = torch.complex(
        torch.randn(1 << _N_QUBITS, generator=generator),
        torch.randn(1 << _N_QUBITS, generator=generator),
    ).to(state_dtype)
    full /= full.norm()
    initial, expected = _reference_shards(full=full)
    swaps = _swaps()
    sweeps = []
    layout_shape = (
        (1, _SHARD_ELEMENTS // 2)
        if cross_dtype.is_complex
        else (1, _SHARD_ELEMENTS // 2, 2)
    )
    for rank in range(16):
        sweep = _sweep(rank, state=initial[rank].clone().view(1, -1))
        sweep.swaps_before = {"direct": swaps}
        sweep.layout_send_buffer = torch.empty(layout_shape, dtype=cross_dtype)
        sweep.layout_receive_buffer = torch.empty_like(sweep.layout_send_buffer)
        sweeps.append(sweep)
    exchanges = [bind_hierarchical(sweep, swaps) for sweep in sweeps]
    assert all(isinstance(exchange, HierarchicalExchange) for exchange in exchanges)
    assert all(
        exchange.direct
        and exchange.cross_dtype == cross_dtype
        and exchange.intra_dtype == state_dtype
        and exchange.cross_scale == scale
        and exchange.q_by_bit == _Q_BY_BIT
        and exchange.parts == 15
        and exchange.consumed == 0
        and exchange.send_permute == (0, 1, 4, 2, 5, 3)
        and exchange.receive_permute == (0, 1, 3, 5, 2, 4)
        and exchange.tag == _INSTRUCTION_INDEX * _RANK_BITS + 1
        for exchange in exchanges
    )

    thread_state = threading.local()
    barrier = threading.Barrier(16, timeout=15)
    a2a_inputs: list[torch.Tensor | None] = [None] * 16
    world_group = object()

    def all_to_all(output, source, group):
        rank = thread_state.rank
        assert group is world_group
        expected_dtype = (
            torch.float64
            if cross_dtype == torch.complex128
            else torch.float32 if cross_dtype == torch.complex64 else cross_dtype
        )
        assert source.shape == (16, _SHARD_ELEMENTS // 8)
        assert output.shape == source.shape
        assert source.dtype == output.dtype == expected_dtype
        assert source.data_ptr() == sweeps[rank].hierarchical_send_buffer.data_ptr()
        assert output.data_ptr() == sweeps[rank].hierarchical_receive_buffer.data_ptr()
        a2a_inputs[rank] = source.clone()
        barrier.wait()
        for source_rank in range(16):
            output[source_rank].copy_(a2a_inputs[source_rank][rank])

    monkeypatch.setattr(
        hierarchical.dist,
        "group",
        SimpleNamespace(WORLD=world_group),
    )
    monkeypatch.setattr(hierarchical.dist, "all_to_all_single", all_to_all)
    monkeypatch.setattr(
        hierarchical,
        "_post_cross_node",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("direct exchange must not issue a cross-node swap")
        ),
    )

    errors: list[BaseException] = []

    def run(rank: int):
        thread_state.rank = rank
        try:
            assert exchanges[rank].submit(sweeps[rank]) is False
        except BaseException as error:
            errors.append(error)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
        assert not thread.is_alive()
    assert not errors, errors

    expected_mapping = list(range(_N_QUBITS))
    for swap in swaps:
        a = swap.local_logical_qubit
        b = swap.sharded_logical_qubit
        expected_mapping[a], expected_mapping[b] = (
            expected_mapping[b],
            expected_mapping[a],
        )
    bytes_per_complex = (
        cross_dtype.itemsize if cross_dtype.is_complex else 2 * cross_dtype.itemsize
    )
    per_peer_bytes = (_SHARD_ELEMENTS // 16) * bytes_per_complex
    for rank, sweep in enumerate(sweeps):
        torch.testing.assert_close(
            sweep.shard_state.amplitudes.flatten(),
            expected[rank],
            rtol=0,
            atol=atol,
        )
        assert sweep.communication_count == 15
        assert sweep.communication_bytes == 15 * per_peer_bytes
        assert sweep.peak_scratch >= 4 * _SHARD_BYTES
        assert sweep.persistent_mapping == expected_mapping
        workspace = sweep.exchange_workspace
        assert workspace.intra_node_message_count == 7
        assert workspace.intra_node_bytes == 7 * per_peer_bytes
        assert workspace.inter_node_message_count == 8
        assert workspace.inter_node_bytes == 8 * per_peer_bytes


def test_direct4_topology_transport_scales_with_cross_precision(monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "0")
    swaps = _swaps()
    model = ShardCost(5, cross_node_rank_bits=frozenset({3}))

    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "complex64")
    full = topology.boundary_transport(model, 4, swaps)
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "float16")
    reduced = topology.boundary_transport(model, 4, swaps)

    assert full.path == reduced.path == "hierarchical-direct4"
    assert full.sent_bytes == 15 * model.shard_bytes // 16
    assert reduced.sent_bytes == full.sent_bytes // 2
    assert reduced.intra_node_bytes == full.intra_node_bytes // 2
    assert reduced.inter_node_bytes == full.inter_node_bytes // 2
    assert reduced.messages == full.messages == 15
    assert reduced.cost < full.cost


def test_fp64_topology_transport_uses_state_without_dynamic_int8(monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "0")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", "2")
    monkeypatch.delenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", raising=False)
    swaps = _swaps()
    fp32 = ShardCost(5, cross_node_rank_bits=frozenset({3}))
    fp64 = ShardCost(
        5,
        cross_node_rank_bits=frozenset({3}),
        state_dtype=torch.complex128,
    )

    transport = topology.boundary_transport(fp64, 4, swaps)
    fp32_transport = topology.boundary_transport(fp32, 4, swaps)

    assert fp64.shard_bytes == 2 * fp32.shard_bytes
    assert fp32_transport.path == "hierarchical-int8"
    assert transport.path == "hierarchical"
    assert transport.intra_node_bytes == 7 * fp64.shard_bytes // 8
    assert transport.inter_node_bytes == fp64.shard_bytes // 2
    assert transport.sent_bytes == (
        transport.intra_node_bytes + transport.inter_node_bytes
    )
    assert transport.messages == 8


def test_direct4_topology_transport_dynamic_int8(monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", "0")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", "2")
    swaps = _swaps()
    model = ShardCost(5, cross_node_rank_bits=frozenset({3}))
    num_blocks = (model.shard_bytes // 8) // 2
    sent_per_peer = model.shard_bytes // 64 + (4 * num_blocks) // 16

    transport = topology.boundary_transport(model, 4, swaps)

    assert transport.path == "hierarchical-direct4-int8"
    assert transport.sent_bytes == 15 * sent_per_peer
    assert transport.intra_node_bytes == 7 * sent_per_peer
    assert transport.inter_node_bytes == 8 * sent_per_peer
    assert transport.messages == 15


@pytest.mark.parametrize(
    "cross_dtype_name,bytes_per_complex",
    [
        ("complex64", 8),
        ("float16", 4),
        ("bfloat16", 4),
        ("int8", 2),
    ],
)
def test_hierarchical_topology_transport_scales_with_cross_precision(
    monkeypatch, cross_dtype_name, bytes_per_complex
):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "0")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", "0")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", cross_dtype_name)
    swaps = _swaps()
    model = ShardCost(5, cross_node_rank_bits=frozenset({3}))

    transport = topology.boundary_transport(model, 4, swaps)

    expected_intra = 7 * model.shard_bytes // 8
    expected_inter = model.shard_bytes // 16 * bytes_per_complex
    assert transport.path == "hierarchical"
    assert transport.intra_node_bytes == expected_intra
    assert transport.inter_node_bytes == expected_inter
    assert transport.sent_bytes == expected_intra + expected_inter
    assert transport.messages == 8


@pytest.mark.parametrize(
    "intra_name,expected_intra",
    [
        ("int8", "compressed"),
        ("complex64", 7 * _SHARD_BYTES // 16),
        ("float16", 7 * _SHARD_BYTES // 32),
        ("bfloat16", 7 * _SHARD_BYTES // 32),
    ],
)
def test_hierarchical_topology_dynamic_int8_tracks_intra_dtype(
    monkeypatch, intra_name, expected_intra
):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "0")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", "2")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", intra_name)
    swaps = _swaps()
    model = ShardCost(5, cross_node_rank_bits=frozenset({3}))
    half_elements = model.shard_bytes // 16
    scale_bytes = 4 * (half_elements // 2)
    if expected_intra == "compressed":
        expected_intra = 7 * (model.shard_bytes // 64 + scale_bytes // 8)

    transport = topology.boundary_transport(model, 4, swaps)

    expected_inter = model.shard_bytes // 8 + scale_bytes
    assert transport.path == "hierarchical-int8"
    assert transport.intra_node_bytes == expected_intra
    assert transport.inter_node_bytes == expected_inter
    assert transport.sent_bytes == expected_intra + expected_inter
    assert transport.messages == 8


@pytest.mark.parametrize(
    "case",
    [
        "env_disabled",
        "world_size",
        "local_world_size",
        "subgroup",
        "backend",
        "swaps_three",
        "swaps_five",
        "checkpoint_all",
        "batch",
        "non_contiguous",
        "not_complex64",
        "wrong_shape",
        "rank_bits",
        "duplicate_local_physical",
        "duplicate_rank_physical",
        "sharded_in_local_range",
        "local_out_of_range",
        "mixed_instruction",
        "missing_send",
        "missing_receive",
        "buffer_shape",
        "buffer_dtype",
        "buffer_device",
        "buffer_non_contiguous",
        "send_receive_alias",
        "state_send_alias",
        "state_receive_alias",
        "missing_full_send",
        "missing_full_receive",
        "full_shape",
        "full_dtype",
        "full_device",
        "full_non_contiguous",
        "full_send_receive_alias",
        "full_state_send_alias",
        "full_state_receive_alias",
        "full_send_half_send_overlap",
        "full_receive_half_receive_overlap",
    ],
)
def test_hierarchical_bind_falls_back_for_unsafe_inputs(case, monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
    monkeypatch.setattr(hierarchical, "_is_cuda_state", lambda _: True)
    sweep = _sweep()
    swaps = list(_swaps())

    if case == "env_disabled":
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "0")
    elif case == "world_size":
        sweep.world_size = 8
    elif case == "local_world_size":
        sweep.local_world_size = 4
    elif case == "subgroup":
        sweep.process_group = object()
    elif case == "backend":
        sweep.backend = "gloo"
    elif case == "swaps_three":
        swaps = swaps[:3]
    elif case == "swaps_five":
        swaps.append(swaps[0])
    elif case == "checkpoint_all":
        monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "all")
    elif case == "batch":
        state = torch.zeros((2, _SHARD_ELEMENTS), dtype=torch.complex64)
        sweep.shard_state.amplitudes = state
    elif case == "non_contiguous":
        state = torch.zeros((1, _SHARD_ELEMENTS * 2), dtype=torch.complex64)[:, ::2]
        sweep.shard_state.amplitudes = state
    elif case == "not_complex64":
        state = torch.zeros((1, _SHARD_ELEMENTS), dtype=torch.float32)
        sweep.shard_state.amplitudes = state
        sweep.layout_send_buffer = state.new_empty((1, _SHARD_ELEMENTS // 2))
        sweep.layout_receive_buffer = state.new_empty((1, _SHARD_ELEMENTS // 2))
    elif case == "wrong_shape":
        state = torch.zeros((1, _SHARD_ELEMENTS // 2), dtype=torch.complex64)
        sweep.shard_state.amplitudes = state
        sweep.layout_send_buffer = state.new_empty((1, _SHARD_ELEMENTS // 4))
        sweep.layout_receive_buffer = state.new_empty((1, _SHARD_ELEMENTS // 4))
    elif case == "rank_bits":
        sweep.plan.rank_address_bits = 3
    elif case == "duplicate_local_physical":
        swaps[1] = replace(swaps[1], local_physical_qubit=swaps[0].local_physical_qubit)
    elif case == "duplicate_rank_physical":
        swaps[1] = replace(
            swaps[1],
            sharded_physical_qubit=swaps[0].sharded_physical_qubit,
        )
    elif case == "sharded_in_local_range":
        swaps[1] = replace(swaps[1], sharded_physical_qubit=1)
    elif case == "local_out_of_range":
        swaps[1] = replace(swaps[1], local_physical_qubit=_LOCAL_BITS)
    elif case == "mixed_instruction":
        swaps[1] = replace(swaps[1], before_instruction=_INSTRUCTION_INDEX + 1)
    elif case == "missing_send":
        sweep.layout_send_buffer = None
    elif case == "missing_receive":
        sweep.layout_receive_buffer = None
    elif case == "buffer_shape":
        sweep.layout_send_buffer = torch.empty(
            (1, _SHARD_ELEMENTS // 2 - 1), dtype=torch.complex64
        )
    elif case == "buffer_dtype":
        sweep.layout_send_buffer = torch.empty(
            (1, _SHARD_ELEMENTS // 2), dtype=torch.float32
        )
    elif case == "buffer_device":
        sweep.layout_send_buffer = torch.empty(
            (1, _SHARD_ELEMENTS // 2), dtype=torch.complex64, device="meta"
        )
    elif case == "buffer_non_contiguous":
        sweep.layout_send_buffer = torch.empty(
            (1, _SHARD_ELEMENTS), dtype=torch.complex64
        )[:, ::2]
    elif case == "send_receive_alias":
        sweep.layout_receive_buffer = sweep.layout_send_buffer
    elif case == "state_send_alias":
        sweep.layout_send_buffer = sweep.shard_state.amplitudes[
            :, : _SHARD_ELEMENTS // 2
        ]
    elif case == "state_receive_alias":
        sweep.layout_receive_buffer = sweep.shard_state.amplitudes[
            :, : _SHARD_ELEMENTS // 2
        ]
    elif case == "missing_full_send":
        sweep.hierarchical_send_buffer = None
    elif case == "missing_full_receive":
        sweep.hierarchical_receive_buffer = None
    elif case == "full_shape":
        sweep.hierarchical_send_buffer = torch.empty(
            (1, _SHARD_ELEMENTS - 1), dtype=torch.complex64
        )
    elif case == "full_dtype":
        sweep.hierarchical_send_buffer = torch.empty(
            (1, _SHARD_ELEMENTS), dtype=torch.float32
        )
    elif case == "full_device":
        sweep.hierarchical_send_buffer = torch.empty(
            (1, _SHARD_ELEMENTS), dtype=torch.complex64, device="meta"
        )
    elif case == "full_non_contiguous":
        sweep.hierarchical_send_buffer = torch.empty(
            (1, _SHARD_ELEMENTS * 2), dtype=torch.complex64
        )[:, ::2]
    elif case == "full_send_receive_alias":
        sweep.hierarchical_receive_buffer = sweep.hierarchical_send_buffer
    elif case == "full_state_send_alias":
        sweep.hierarchical_send_buffer = sweep.shard_state.amplitudes
    elif case == "full_state_receive_alias":
        sweep.hierarchical_receive_buffer = sweep.shard_state.amplitudes
    elif case == "full_send_half_send_overlap":
        storage = torch.empty((1, _SHARD_ELEMENTS * 2), dtype=torch.complex64)
        sweep.hierarchical_send_buffer = storage[:, :_SHARD_ELEMENTS]
        sweep.layout_send_buffer = storage[:, _SHARD_ELEMENTS // 2 :]
    elif case == "full_receive_half_receive_overlap":
        storage = torch.empty((1, _SHARD_ELEMENTS * 2), dtype=torch.complex64)
        sweep.hierarchical_receive_buffer = storage[:, :_SHARD_ELEMENTS]
        sweep.layout_receive_buffer = storage[:, _SHARD_ELEMENTS // 2 :]
    else:
        raise AssertionError(case)

    assert bind_hierarchical(sweep, tuple(swaps)) is None


def test_hierarchical_bind_requires_cuda_state(monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setattr(hierarchical, "_is_cuda_state", lambda _: False)
    assert bind_hierarchical(_sweep(), _swaps()) is None


@pytest.mark.parametrize(
    "case",
    [
        "valid_full",
        "half_sizes",
        "missing",
        "scale_dtype",
        "work_shape",
        "scale_alias",
        "scale_overlaps_full_send",
    ],
)
def test_hierarchical_bind_validates_direct_dynamic_quant_buffers(monkeypatch, case):
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", "2")
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
    monkeypatch.setattr(hierarchical, "_is_cuda_state", lambda _: True)
    sweep = _sweep()
    swaps = _swaps()
    sweep.swaps_before = {_INSTRUCTION_INDEX: swaps}
    (
        sweep.layout_send_buffer,
        sweep.layout_receive_buffer,
        sweep.hierarchical_send_buffer,
        sweep.hierarchical_receive_buffer,
    ) = hierarchical.allocate_hierarchical_transport(
        sweep.shard_state.amplitudes, torch.int8
    )
    quant_buffers = list(
        hierarchical.allocate_hierarchical_quant_buffers(
            sweep.shard_state.amplitudes, 2, full=True
        )
    )

    full = case == "valid_full"
    if case == "half_sizes":
        quant_buffers = list(
            hierarchical.allocate_hierarchical_quant_buffers(
                sweep.shard_state.amplitudes, 2
            )
        )
    elif case == "missing":
        quant_buffers = None
    elif case == "scale_dtype":
        quant_buffers[2] = quant_buffers[2].to(torch.float16)
    elif case == "work_shape":
        quant_buffers[5] = torch.empty((_SHARD_ELEMENTS, 1), dtype=torch.float32)
    elif case == "scale_alias":
        quant_buffers[1] = quant_buffers[0]
    elif case == "scale_overlaps_full_send":
        storage = torch.empty(_SHARD_ELEMENTS * 2, dtype=torch.float32)
        sweep.hierarchical_send_buffer = torch.view_as_complex(
            storage.view(-1, 2)
        ).view(1, _SHARD_ELEMENTS)
        quant_buffers[0] = storage[: _SHARD_ELEMENTS // 2].view(_SHARD_ELEMENTS // 2, 1)
    else:
        assert full
    sweep.hierarchical_quant_buffers = quant_buffers

    exchange = bind_hierarchical(sweep, swaps)
    if full:
        assert isinstance(exchange, HierarchicalExchange)
    else:
        assert exchange is None


def test_replay_key_tracks_hierarchical_setting(monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        replay,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.cache import (
        recent,
    )

    layers = object()
    sweep = SimpleNamespace(
        partition_width=4,
        world_size=16,
        local_world_size=8,
        layers=layers,
        rank=3,
        layer_options=(),
        _local_1q="one",
        _local_cx="cx",
        cx_segment_decision="segment",
        auto_cx_segment=True,
        exchange_buffer_bytes=512 << 20,
        layout_slots=None,
        process_group=None,
        shard_state=SimpleNamespace(amplitudes=torch.empty(1, dtype=torch.complex64)),
    )
    prior_entry = recent.entry
    recent.entry = (object(), SimpleNamespace(layers=layers))
    monkeypatch.setattr(
        "flagquantum.compute.local.pytorch.cuda_current_stream",
        lambda _: 17,
    )
    monkeypatch.setattr(
        "flagquantum.simulation.statevector.triton.sharding.replay_identity",
        lambda _: ("directory", "context"),
    )
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.sharding.communication.topology.joint_mode",
        lambda: "auto",
    )
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
    monkeypatch.setattr(replay, "recent", recent)
    try:
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "0")
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_PIPELINE", "0")
        monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "0")
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", "0")
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "complex64")
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", "1.0")
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "0")
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", "4096")
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", "int8")
        monkeypatch.delenv("FQ_STATEVECTOR_JOINT_PIPELINE", raising=False)
        disabled = replay._key(sweep)
        sweep.world_size, sweep.local_world_size = 8, 4
        automatic = replay._key(sweep)
        monkeypatch.setenv("FQ_STATEVECTOR_JOINT_PIPELINE", "1")
        assert replay._key(sweep) != automatic
        monkeypatch.delenv("FQ_STATEVECTOR_JOINT_PIPELINE")
        sweep.world_size, sweep.local_world_size = 4, 2
        single_wave = replay._key(sweep)
        monkeypatch.setenv("FQ_STATEVECTOR_JOINT_PIPELINE", "1")
        assert replay._key(sweep) != single_wave
        monkeypatch.delenv("FQ_STATEVECTOR_JOINT_PIPELINE")
        sweep.world_size, sweep.local_world_size = 16, 8
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", "1")
        enabled = replay._key(sweep)
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_PIPELINE", "1")
        pipelined = replay._key(sweep)
        monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "1")
        direct = replay._key(sweep)
        monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "0")
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", "1")
        cross_first = replay._key(sweep)
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "float16")
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", "1024.0")
        reduced = replay._key(sweep)
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", "256.0")
        rescaled = replay._key(sweep)
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", "1")
        dynamic_enabled = replay._key(sweep)
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", "2048")
        dynamic_resized = replay._key(sweep)
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", "float16")
        dynamic_float16 = replay._key(sweep)
        sweep.shard_state = SimpleNamespace(
            amplitudes=torch.empty(1, dtype=torch.complex128)
        )
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "complex64")
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", "1.0")
        explicit_complex64 = replay._key(sweep)
        monkeypatch.delenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE")
        monkeypatch.delenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE")
        fp64_default = replay._key(sweep)
    finally:
        recent.entry = prior_entry
    assert (
        disabled is not None
        and enabled is not None
        and pipelined is not None
        and direct is not None
        and cross_first is not None
        and reduced is not None
        and rescaled is not None
        and dynamic_enabled is not None
        and dynamic_resized is not None
        and dynamic_float16 is not None
        and explicit_complex64 is not None
        and fp64_default is not None
        and fp64_default != explicit_complex64
    )
    assert (
        disabled[:-9]
        == enabled[:-9]
        == pipelined[:-9]
        == direct[:-9]
        == cross_first[:-9]
    )
    assert disabled[-9:] == (
        False,
        False,
        False,
        False,
        "complex64",
        "1.0",
        False,
        "4096",
        "int8",
    )
    assert enabled[-9:] == (
        True,
        False,
        False,
        False,
        "complex64",
        "1.0",
        False,
        "4096",
        "int8",
    )
    assert pipelined[-9:] == (
        True,
        True,
        False,
        False,
        "complex64",
        "1.0",
        False,
        "4096",
        "int8",
    )
    assert direct[-9:] == (
        True,
        True,
        True,
        False,
        "complex64",
        "1.0",
        False,
        "4096",
        "int8",
    )
    assert cross_first[-9:] == (
        True,
        True,
        False,
        True,
        "complex64",
        "1.0",
        False,
        "4096",
        "int8",
    )
    assert reduced[-5:] == ("float16", "1024.0", False, "4096", "int8")
    assert rescaled[-5:] == ("float16", "256.0", False, "4096", "int8")
    assert reduced[:-5] == cross_first[:-5] == rescaled[:-5]
    assert dynamic_enabled[-3:] == (True, "4096", "int8")
    assert dynamic_resized[-3:] == (True, "2048", "int8")
    assert dynamic_float16[-3:] == (True, "2048", "float16")
    assert (
        dynamic_enabled[:-3]
        == rescaled[:-3]
        == dynamic_resized[:-3]
        == dynamic_float16[:-3]
    )


def test_hierarchical_exchange_is_graph_eligible_but_disables_regions(monkeypatch):
    from flagquantum.runtime.executors.statevector.kernel_dispatch import (
        KernelDispatchEvidence,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        regions,
        replay,
    )

    exchange = HierarchicalExchange(
        swaps=_swaps(),
        inter=_swaps()[1],
        q_by_bit=_Q_BY_BIT,
        view_shape=(1, 2, 2, 2, 2, 2),
        send_permute=(0, 4, 2, 5, 1, 3),
        receive_permute=(0, 4, 2, 5, 1, 3),
        shard_bytes=_SHARD_BYTES,
        tag=_INSTRUCTION_INDEX * _RANK_BITS + 1,
    )
    sweep = SimpleNamespace(
        ir=SimpleNamespace(instructions=(SimpleNamespace(params={}),)),
        index=0,
        local_count=0,
        swaps_before={0: _swaps()},
        layout_slots=torch.empty(1),
        kernel_dispatch_evidence=KernelDispatchEvidence(),
        _apply_swaps=lambda _: 0,
        last_exchange=exchange,
        after_swap=lambda index: index + 1,
        step=lambda index: (_ for _ in ()).throw(
            AssertionError(f"unexpected step at {index}")
        ),
    )
    plan = replay.Replay(())
    plan.graph_eligible = True
    replay._record(sweep, plan)
    assert plan.exchanges[0] is exchange
    assert plan.graph_eligible is True
    plan.steps = {0: SimpleNamespace(batch=SimpleNamespace())}
    plan.complete = True
    assert regions.try_regions(sweep, plan) is False


def _shard_state(state: torch.Tensor):
    from flagquantum.runtime.executors.statevector.models import (
        StatevectorShard,
        StatevectorShardState,
    )

    return StatevectorShardState(
        rank=0,
        shard=StatevectorShard(
            rank=0,
            world_size=16,
            amplitude_start=0,
            amplitude_end=state.numel(),
            local_amplitudes=state.numel(),
            local_state_bytes=state.numel() * state.element_size(),
        ),
        amplitudes=state,
        global_indices=torch.empty(0, dtype=torch.int64),
    )


def _hierarchical_exchange(
    *,
    first_half: int | None = None,
    direct: bool = False,
    dynamic_int8: bool = False,
    int8_block_size: int = 0,
    intra_dtype: torch.dtype = torch.int8,
) -> HierarchicalExchange:
    return HierarchicalExchange(
        swaps=_swaps(),
        inter=_swaps()[1],
        q_by_bit=_Q_BY_BIT,
        view_shape=(1, 2, 2, 2, 2, 2),
        send_permute=(0, 4, 2, 5, 1, 3),
        receive_permute=(0, 4, 2, 5, 1, 3),
        shard_bytes=_SHARD_BYTES,
        tag=_INSTRUCTION_INDEX * _RANK_BITS + 1,
        first_half=first_half,
        direct=direct,
        cross_dtype=torch.int8 if dynamic_int8 else torch.complex64,
        dynamic_int8=dynamic_int8,
        int8_block_size=int8_block_size,
        intra_dtype=intra_dtype,
    )


@pytest.mark.parametrize(
    "first_half,half_prefix,pipelined",
    [(1, 2, True), (None, 2, False), (1, 0, False)],
)
def test_hierarchical_replay_overlaps_ready_half(
    monkeypatch, first_half, half_prefix, pipelined
):
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        replay,
    )

    events: list[tuple[object, ...]] = []

    class FakeBatch:
        def __init__(self):
            self.half_prefix = half_prefix
            self.out_of_place = False

        def submit(self, state, destination, stream, **kwargs):
            events.append(("submit", state, destination, stream, kwargs))

    batch = FakeBatch()
    state = torch.zeros(1, 16, dtype=torch.complex64)
    sweep = SimpleNamespace(
        ir=SimpleNamespace(instructions=(object(),)),
        shard_state=SimpleNamespace(amplitudes=state),
        index=0,
        local_count=0,
        cx_segment_scratch=None,
        peak_scratch=0,
        kernel_dispatch_evidence=SimpleNamespace(record=lambda *args, **kwargs: None),
    )
    exchange = _hierarchical_exchange(first_half=first_half)
    plan = replay.Replay(())
    plan.exchanges = {0: exchange}
    plan.tails = {
        0: replay.Step(1, batch, ()),
    }

    def submit(instance, target, *args, **kwargs):
        events.append(("exchange", instance, target, args, kwargs))
        return False

    monkeypatch.setattr(HierarchicalExchange, "submit", submit)
    replay._execute(sweep, plan, 17)
    if pipelined:
        assert events == [
            ("exchange", exchange, sweep, (), {"batch": batch, "stream": 17}),
            ("submit", state, None, 17, {"skip_prefix": True}),
        ]
    else:
        assert events == [
            ("exchange", exchange, sweep, (), {}),
            ("submit", state, None, 17, {}),
        ]
    assert sweep.index == 1
    assert sweep.local_count == 1


def test_hierarchical_replay_pipelines_out_of_place_half(monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        replay,
    )

    events: list[tuple[object, ...]] = []

    class FakeBatch:
        half_prefix = 1
        out_of_place = True

        def submit_half(self, half, stream, destination=None):
            assert destination is not None
            events.append(
                (
                    "half",
                    half.data_ptr(),
                    destination.data_ptr(),
                    stream,
                )
            )

        def submit(self, state, destination, stream, **kwargs):
            events.append(
                (
                    "submit",
                    state.data_ptr(),
                    destination.data_ptr(),
                    stream,
                    kwargs,
                )
            )

    @dataclass
    class FakeShardState:
        amplitudes: torch.Tensor

    batch = FakeBatch()
    state = torch.zeros(1, 16, dtype=torch.complex64)
    scratch = torch.empty_like(state)
    sweep = SimpleNamespace(
        ir=SimpleNamespace(instructions=(object(),)),
        shard_state=FakeShardState(state),
        index=0,
        local_count=0,
        cx_segment_scratch=scratch,
        peak_scratch=0,
        kernel_dispatch_evidence=SimpleNamespace(record=lambda *args, **kwargs: None),
    )
    exchange = _hierarchical_exchange(first_half=1)
    plan = replay.Replay(())
    plan.exchanges = {0: exchange}
    plan.tails = {0: replay.Step(1, batch, ())}

    def submit(instance, target, *, batch=None, stream=0):
        assert target.cx_segment_scratch is not None
        events.append(("exchange", batch, stream))
        instance._submit_half(target, batch, 1, stream)
        events.append(("wait",))
        instance._submit_half(target, batch, 0, stream)
        events.append(("resume",))
        return False

    monkeypatch.setattr(HierarchicalExchange, "submit", submit)
    replay._execute(sweep, plan, 17)
    state_halves = state.chunk(2, dim=1)
    scratch_halves = scratch.chunk(2, dim=1)
    assert events == [
        ("exchange", batch, 17),
        (
            "half",
            state_halves[1].data_ptr(),
            scratch_halves[1].data_ptr(),
            17,
        ),
        ("wait",),
        (
            "half",
            state_halves[0].data_ptr(),
            scratch_halves[0].data_ptr(),
            17,
        ),
        ("resume",),
        (
            "submit",
            state.data_ptr(),
            scratch.data_ptr(),
            17,
            {"skip_prefix": True},
        ),
    ]
    assert sweep.shard_state.amplitudes.data_ptr() == scratch.data_ptr()
    assert sweep.cx_segment_scratch.data_ptr() == state.data_ptr()
    assert sweep.index == sweep.local_count == 1


def test_pipelined_out_of_place_oom_falls_back_before_exchange(monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        replay,
    )

    events: list[tuple[object, ...]] = []

    class FakeBatch:
        half_prefix = 1
        out_of_place = True

        def submit_half(self, *args, **kwargs):
            events.append(("half",))

        def submit(self, *args, **kwargs):
            events.append(("submit",))

    batch = FakeBatch()
    state = torch.zeros(1, 16, dtype=torch.complex64)
    sweep = SimpleNamespace(
        ir=SimpleNamespace(instructions=(object(),)),
        shard_state=SimpleNamespace(amplitudes=state),
        index=0,
        local_count=0,
        cx_segment_scratch=None,
        auto_cx_segment=True,
        peak_scratch=0,
        kernel_dispatch_evidence=SimpleNamespace(record=lambda *args, **kwargs: None),
        step=lambda index: (events.append(("step", index)) or 1),
        after_swap=lambda index: (events.append(("after_swap", index)) or 1),
    )
    exchange = _hierarchical_exchange(first_half=1)
    plan = replay.Replay(())
    plan.exchanges = {0: exchange}
    plan.tails = {0: replay.Step(1, batch, ())}

    def empty_like(_):
        raise torch.OutOfMemoryError("scratch exhausted")

    monkeypatch.setattr(replay.torch, "empty_like", empty_like)
    monkeypatch.setattr(
        HierarchicalExchange,
        "submit",
        lambda *args, **kwargs: events.append(("exchange",)) or False,
    )
    replay._execute(sweep, plan, 17)
    assert events == [("step", 0)]
    assert sweep.auto_cx_segment is False
    assert sweep.cx_segment_scratch is None
    assert sweep.index == 1


def _graph_fixture(
    *,
    hierarchical: bool = True,
    world_size: int = 16,
    local_world_size: int = 8,
    direct: bool = False,
    cross_dtype: torch.dtype = torch.complex64,
    dynamic_int8: bool = False,
    int8_block_size: int = 2,
    intra_dtype: torch.dtype = torch.int8,
):
    from flagquantum.runtime.executors.statevector.kernel_dispatch import (
        KernelDispatchEvidence,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        replay,
    )

    state = (
        torch.arange(_SHARD_ELEMENTS, dtype=torch.float32)
        .to(torch.complex64)
        .view(1, -1)
    )
    if dynamic_int8:
        cross_dtype = torch.int8
    half_shape = (
        (1, _SHARD_ELEMENTS // 2)
        if cross_dtype == torch.complex64
        else (1, _SHARD_ELEMENTS // 2, 2)
    )
    quant_buffers = (
        hierarchical_module.allocate_hierarchical_quant_buffers(
            state, int8_block_size, full=direct
        )
        if dynamic_int8
        else None
    )
    sweep = SimpleNamespace(
        rank=0,
        world_size=world_size,
        local_world_size=local_world_size,
        process_group=None,
        backend="nccl",
        ir=SimpleNamespace(n_wires=_N_QUBITS, instructions=(object(),)),
        plan=SimpleNamespace(rank_address_bits=_RANK_BITS),
        persistent_mapping=list(range(_N_QUBITS)),
        shard_state=_shard_state(state),
        local_output_in_place=True,
        layout_send_buffer=torch.empty(half_shape, dtype=cross_dtype),
        layout_receive_buffer=torch.empty(half_shape, dtype=cross_dtype),
        layout_slots=None,
        hierarchical_send_buffer=state.new_empty(state.shape),
        hierarchical_receive_buffer=state.new_empty(state.shape),
        hierarchical_quant_buffers=quant_buffers,
        matrices=(torch.empty(2, 2, dtype=torch.complex64),),
        cx_segment_scratch=None,
        kernel_dispatch_evidence=KernelDispatchEvidence(),
        communication_count=3,
        communication_bytes=101,
        peak_scratch=103,
        exchange_workspace=StatevectorExchangeWorkspace(
            local_world_size=local_world_size,
            rank=0,
            node_count=world_size // local_world_size,
        ),
        index=0,
        local_count=0,
        swaps_before={0: _swaps()},
    )
    plan = replay.Replay(
        (),
        steps={
            0: SimpleNamespace(batch=SimpleNamespace(out_of_place=False, constants=()))
        },
    )
    plan.complete = True
    plan.exchanges = (
        {
            0: _hierarchical_exchange(
                direct=direct,
                dynamic_int8=dynamic_int8,
                int8_block_size=int8_block_size if dynamic_int8 else 0,
                intra_dtype=intra_dtype,
            )
        }
        if hierarchical
        else {}
    )
    if not hierarchical:
        sweep.swaps_before = {}
    return sweep, plan


def _fake_runner(state: torch.Tensor):
    class FakeGraph:
        def reset(self):
            return None

    class Runner:
        def __init__(self, output: torch.Tensor):
            self.stream = object()
            self.graph = FakeGraph()
            self.output = output
            self.replays = 0

        def replay(self):
            self.replays += 1
            return self.output

    return Runner(state)


@pytest.mark.parametrize(
    "mode,intra_name,direct",
    [
        ("complex64", None, False),
        ("int8", None, False),
        ("dynamic_int8", "int8", False),
        ("dynamic_int8", "complex64", False),
        ("dynamic_int8", "float16", False),
        ("dynamic_int8", "bfloat16", False),
        ("dynamic_int8", "int8", True),
        ("dynamic_int8", "float16", True),
    ],
)
def test_hierarchical_exchange_captures_and_replays(
    monkeypatch, mode, intra_name, direct
):
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        graph as graph_module,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        regions,
    )

    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
    dynamic_int8 = mode == "dynamic_int8"
    cross_dtype_name = "int8" if dynamic_int8 else mode
    cross_dtype = getattr(torch, cross_dtype_name)
    block_size = 2
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", cross_dtype_name)
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", "1024.0")
    monkeypatch.setenv(
        "FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8",
        "1" if dynamic_int8 else "0",
    )
    monkeypatch.setenv("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", "1" if direct else "0")
    monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", str(block_size))
    intra_dtype = getattr(torch, intra_name) if intra_name is not None else torch.int8
    if intra_name is not None:
        monkeypatch.setenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", intra_name)
    sweep, plan = _graph_fixture(
        hierarchical=True,
        direct=direct,
        cross_dtype=cross_dtype,
        dynamic_int8=dynamic_int8,
        int8_block_size=block_size,
        intra_dtype=intra_dtype,
    )
    assert regions.try_regions(sweep, plan) is False

    group = object()
    events = []
    captured = {}
    output = sweep.shard_state.amplitudes.clone()
    runner = _fake_runner(output)

    monkeypatch.setattr(
        graph_module,
        "dist",
        SimpleNamespace(group=SimpleNamespace(WORLD=group)),
    )
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.sharding.communication.hierarchical.prepare_node_groups",
        lambda: events.append("prepare"),
    )

    def capture_cuda_graph(device, inputs, execute, *, warmed):
        events.append("capture")
        captured["device"] = device
        captured["inputs"] = tuple(inputs)
        captured["execute"] = execute
        captured["warmed"] = warmed
        return runner

    monkeypatch.setattr(graph_module, "capture_cuda_graph", capture_cuda_graph)

    calls = []

    class Scope:
        owner = None
        reuse_output = False

        def agree(self, action, device, group):
            calls.append(("agree", action))
            return action

        def release(self):
            calls.append(("release", None))

    scope = Scope()
    monkeypatch.setattr(graph_module, "_scope", SimpleNamespace(get=lambda: scope))

    captured_state = sweep.shard_state.amplitudes
    assert graph_module.try_graph(sweep, plan) is True
    assert events == (["capture"] if direct else ["prepare", "capture"])
    assert captured["device"] == captured_state.device
    assert captured["warmed"] is True
    expected_inputs = (
        captured_state,
        sweep.layout_send_buffer,
        sweep.layout_receive_buffer,
        sweep.hierarchical_send_buffer,
        sweep.hierarchical_receive_buffer,
        *(sweep.hierarchical_quant_buffers or ()),
        *sweep.matrices,
    )
    missing_inputs = [
        index
        for index, expected in enumerate(expected_inputs)
        if not any(candidate is expected for candidate in captured["inputs"])
    ]
    assert not missing_inputs, (missing_inputs, len(captured["inputs"]))
    assert plan.graph is not None
    assert plan.graph.hierarchical_transport == (
        sweep.hierarchical_send_buffer,
        sweep.hierarchical_receive_buffer,
    )
    assert plan.graph.transport == (
        sweep.layout_send_buffer,
        sweep.layout_receive_buffer,
    )
    if dynamic_int8:
        assert plan.graph.hierarchical_quant_buffers == tuple(
            sweep.hierarchical_quant_buffers
        )
        assert all(
            any(candidate is expected for candidate in captured["inputs"])
            for expected in sweep.hierarchical_quant_buffers
        )
        if direct:
            assert sweep.hierarchical_quant_buffers[0].shape == (
                _SHARD_ELEMENTS // block_size,
                1,
            )
            assert sweep.hierarchical_quant_buffers[5].shape == (
                _SHARD_ELEMENTS,
                2,
            )
    else:
        assert plan.graph.hierarchical_quant_buffers is None
    assert sweep.layout_send_buffer.dtype == cross_dtype
    assert sweep.layout_receive_buffer.dtype == cross_dtype
    assert plan.graph_replays == 1
    assert scope.owner is plan

    assert graph_module.try_graph(sweep, plan) is True
    assert events == (["capture"] if direct else ["prepare", "capture"])
    assert plan.graph_replays == 2
    assert runner.replays == 2
    assert calls == [("release", None), ("agree", 1), ("agree", 2)]


@pytest.mark.parametrize(
    "hierarchical,world_size,local_world_size",
    [
        (False, 16, 8),
        (True, 16, 16),
        (True, 8, 8),
    ],
)
def test_prepare_node_groups_only_runs_for_two_node_hierarchical_capture(
    monkeypatch,
    hierarchical,
    world_size,
    local_world_size,
):
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        graph as graph_module,
    )

    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
    sweep, plan = _graph_fixture(
        hierarchical=hierarchical,
        world_size=world_size,
        local_world_size=local_world_size,
    )
    group = object()
    output = sweep.shard_state.amplitudes.clone()
    runner = _fake_runner(output)
    graph = graph_module.ShardGraph(
        runner,
        group,
        (sweep.shard_state.amplitudes,),
        None,
        tuple(sweep.persistent_mapping),
        {},
        sweep.communication_count,
        sweep.communication_bytes,
        sweep.peak_scratch,
        0,
        0,
        0,
        0,
        0,
        0,
        None,
        (),
        None,
    )
    calls = []

    class Scope:
        owner = None
        reuse_output = False

        def agree(self, action, device, group):
            return action

        def release(self):
            return None

    monkeypatch.setattr(
        graph_module,
        "dist",
        SimpleNamespace(group=SimpleNamespace(WORLD=group)),
    )
    monkeypatch.setattr(graph_module, "_scope", SimpleNamespace(get=lambda: Scope()))
    monkeypatch.setattr(
        graph_module,
        "_capture",
        lambda *args: (calls.append("capture"), graph)[1],
    )
    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.sharding.communication.hierarchical.prepare_node_groups",
        lambda: (_ for _ in ()).throw(
            AssertionError("unexpected node subgroup creation")
        ),
    )

    assert graph_module.try_graph(sweep, plan) is True
    assert calls == ["capture"]
