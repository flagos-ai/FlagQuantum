"""Structural proofs and optional AOT dispatch for controlled shards."""

from __future__ import annotations

import ctypes
import struct
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.runtime.executors.statevector.forward_sweep import _ShardedForwardSweep
from flagquantum.runtime.executors.statevector.layout import StatevectorLayoutSwap
from flagquantum.runtime.executors.statevector.sharding.communication.split import (
    _match,
    _rotation,
)
from flagquantum.runtime.executors.statevector.sharding.planning.partition import (
    _controlled_factor,
)
from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot
from flagquantum.simulation.kernels.triton.statevector.sharding import aot
from flagquantum.simulation.kernels.triton.statevector.sharding.tile import launch_tile

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["cx", "cz", "cry", "crx", "crz"])
def test_controlled_target_block(name: str) -> None:
    params = {} if name in ("cx", "cz") else {"theta": 0.4}
    gates = (Instruction(name, (0, 1), params), Instruction("x", (1,)))
    assert _controlled_factor((5, 3), [0, 1], ((5, 3), (3,)), gates)
    assert not _controlled_factor((5, 3), [0, 1], ((5, 3), (5,)), gates)
    assert not _controlled_factor((5, 3), [0, 1], ((3, 5), (3,)), gates)
    assert not _controlled_factor(
        (5, 3), [0], ((5, 3),), (Instruction("swap", (0, 1)),)
    )


@pytest.mark.parametrize("count", [4, 6])
@pytest.mark.parametrize(
    "available,arch,controlled",
    [(True, 80, True), (False, 80, True), (True, 90, True), (True, 80, False)],
)
def test_optional_tile(
    monkeypatch: pytest.MonkeyPatch,
    count: int,
    available: bool,
    arch: int,
    controlled: bool,
) -> None:
    state = torch.empty((1, 1 << 24), device="meta", dtype=torch.complex64)
    matrices = tuple(
        torch.eye(4, dtype=state.dtype, device=state.device) for _ in range(count)
    )
    calls: list[tuple[str, int]] = []

    def capture(
        kind: str,
        tensors: tuple[torch.Tensor, ...],
        scalars: tuple[int, ...],
        grid: int,
        cache: object,
    ) -> bool:
        assert tensors[0] is state and len(scalars) == 4
        calls.append((kind, grid))
        return True

    monkeypatch.setattr(aot, "launch", capture)
    monkeypatch.setattr(
        aot, "function", lambda *_: ctypes.c_void_p(1) if available else None
    )
    monkeypatch.setattr(runtime_tile_aot, "_device_arch", lambda _: arch)
    launch_tile(state, tuple(range(4, 12)), matrices, controlled=controlled)
    expected = "factor-bridge" if count == 6 else "shard-tile8"
    if available and arch == 80 and controlled:
        expected = "shard-bridge-controlled" if count == 6 else "shard-tile8-controlled"
    assert calls == [(expected, 1 << 13)]


def test_split_requires_uninterrupted_literal_target() -> None:
    swaps = tuple(StatevectorLayoutSwap(0, a, b, a, b) for a, b in ((3, 14), (4, 15)))
    gates = (
        Instruction("cry", (2, 14), {"theta": 0.5}),
        Instruction("cz", (2, 14)),
        Instruction("rx", (14,), {"theta": -1.0}),
    )
    ir = SimpleNamespace(n_wires=16, instructions=gates)
    boundaries: dict[int, tuple[StatevectorLayoutSwap, ...]] = {0: swaps}
    sweep = cast(
        _ShardedForwardSweep,
        SimpleNamespace(
            ir=ir,
            swaps_before=boundaries,
            plan=SimpleNamespace(rank_address_bits=2),
            persistent_mapping=list(range(16)),
        ),
    )
    assert _match(sweep, swaps) == (10, 11, 0.5, -1.0)
    boundaries[1] = swaps
    assert _match(sweep, swaps) is None
    del boundaries[1]
    for gate in (
        Instruction("rx", (2,), {"theta": 1.0}),
        Instruction("rx", (14,), {"theta": torch.tensor(0.1)}),
        Instruction("rx", (14,), {"theta": 8.0}),
    ):
        ir.instructions = (*gates[:2], gate)
        assert _match(sweep, swaps) is None
    c, s = struct.unpack("ff", struct.pack("ii", *_rotation(-1.0)))
    torch.testing.assert_close(
        torch.tensor([c, s]), torch.tensor([0.87758256, -0.47942554])
    )


@pytest.mark.parametrize("width", [2, 3])
def test_split_binds_complete_waves_only(
    monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    from flagquantum.runtime.executors.statevector.sharding.communication import joint
    from flagquantum.simulation.statevector.triton import sharding

    local = 14
    n = local + width
    swaps = tuple(
        StatevectorLayoutSwap(0, j + 3, j + local, j + 3, j + local)
        for j in range(width)
    )
    gates = (
        Instruction("cry", (2, local), {"theta": 0.5}),
        Instruction("cz", (2, local)),
        Instruction("rx", (local,), {"theta": -1.0}),
    )
    state = SimpleNamespace(
        shape=(1, 1 << local),
        numel=lambda: 1 << local,
        element_size=lambda: 8,
        device=torch.device("cpu"),
        dtype=torch.complex64,
        is_cuda=True,
        is_contiguous=lambda: True,
        data_ptr=lambda: 16,
    )
    buffer = torch.empty(1 << (local - 1), dtype=torch.complex64)
    monkeypatch.setattr(joint, "_MIN_PIPELINE_ELEMENTS", 1)
    monkeypatch.setattr(joint, "joint_pipeline", lambda **_: True)
    monkeypatch.setenv("FQ_STATEVECTOR_SECTOR_COPY", "1")
    fn = ctypes.c_void_p(1)
    for rank in range(1 << width):
        context = SimpleNamespace(
            rank=rank,
            local_world_size=2,
            forward_only=True,
            auto_layout=True,
            ir=SimpleNamespace(n_wires=n, instructions=gates),
            swaps_before={0: swaps},
            plan=SimpleNamespace(rank_address_bits=width),
            persistent_mapping=list(range(n)),
            shard_state=SimpleNamespace(amplitudes=state),
            layout_send_buffer=buffer,
            layout_receive_buffer=buffer,
            shard_functions={},
        )
        sweep = cast(_ShardedForwardSweep, context)
        with torch.no_grad():
            monkeypatch.setattr(sharding, "resolve_shard_kernel", lambda *_: None)
            plain = joint.bind_joint(sweep, swaps, fuse=True)
            assert plain is not None and plain.consumed == 0
            monkeypatch.setattr(sharding, "resolve_shard_kernel", lambda *_: fn)
            fused = joint.bind_joint(sweep, swaps, fuse=True)
            assert fused is not None and fused.split is not None and fused.consumed == 3
            assert fused.sectors == plain.sectors and fused.sent == plain.sent
            inverse = fused.split.scalars[0]
            count = (1 << width) - 1
            for j in range(count + 1):
                pattern = (
                    ((fused.sector_patterns >> (3 * j)) & 7)
                    if j < count
                    else fused.retained_pattern
                )
                assert ((inverse >> (3 * pattern)) & 7) == j
            context.layout_receive_buffer = buffer[: buffer.numel() // 2]
            compact = joint.bind_joint(sweep, swaps, fuse=True)
            assert compact is not None and compact.consumed == 0


@pytest.mark.parametrize("prefix", [None, 0, 1])
def test_split_replay_only_prefetches_independent_tail(
    monkeypatch: pytest.MonkeyPatch, prefix: int | None
) -> None:
    """A receive can consume the entire local interval before a rank gate."""
    from unittest.mock import Mock

    from flagquantum.runtime.executors.statevector.sharding.communication.joint import (
        JointExchange,
    )
    from flagquantum.runtime.executors.statevector.sharding.communication.split import (
        SplitReceive,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.replay import (
        Replay,
        Step,
        _execute,
    )
    from flagquantum.simulation.statevector.triton.sharding import Batch

    state = torch.zeros(1, 16, dtype=torch.complex64)
    sweep = cast(
        _ShardedForwardSweep,
        SimpleNamespace(
            ir=SimpleNamespace(instructions=(None,) * 4),
            index=0,
            local_count=0,
            peak_scratch=0,
            shard_state=SimpleNamespace(amplitudes=state),
            cx_segment_scratch=None,
        ),
    )
    plan = Replay(())
    plan.exchanges[0] = JointExchange(
        (),
        (),
        (),
        0,
        False,
        first_half=0,
        split=SplitReceive(ctypes.c_void_p(1), ()),
    )
    receive = Mock(return_value=True)
    monkeypatch.setattr(JointExchange, "submit", receive)
    batch = Batch()
    submit = Mock()
    monkeypatch.setattr(batch, "submit", submit)
    if prefix is None:
        # The next gate needs its own communication boundary.
        next_exchange = Mock(return_value=False)
        plan.exchanges[3] = cast(JointExchange, SimpleNamespace(submit=next_exchange))
        plan.tails[3] = Step(4, batch, ())
    else:
        batch.half_prefix = prefix
        plan.steps[3] = Step(4, batch, ())
    _execute(sweep, plan, 17)
    assert sweep.index == sweep.local_count == 4
    if prefix:
        receive.assert_called_once_with(sweep, batch=batch, stream=17)
        submit.assert_called_once_with(state, None, 17, skip_prefix=True)
    else:
        receive.assert_called_once_with(sweep)
        submit.assert_called_once_with(state, None, 17)
    if prefix is None:
        next_exchange.assert_called_once_with(sweep)


@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "bridge,mask", [(False, None), (True, None), *((True, i) for i in range(16))]
)
def test_controlled_product_matches_dense_tile(bridge: bool, mask: int | None) -> None:
    from flagquantum.simulation.kernels.triton.statevector.aot.catalog import (
        artifact_kind,
    )
    from flagquantum.simulation.kernels.triton.statevector.aot.launch import (
        pack_quad_bits,
    )

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(585)
    state = torch.randn(
        (1, 1 << 14), dtype=torch.complex64, device=device, generator=gen
    )
    kind = artifact_kind(
        "shard-bridge-controlled" if bridge else "shard-tile8-controlled"
    )
    if mask is not None:
        kind = artifact_kind(f"shard-bridge-oriented{mask}")
    if aot.function(device, kind) is None:
        pytest.skip("requires controlled shard artifacts")
    bits = (9, 1, 4, 2, 7, 10, 6, 3)

    def matrix(size: int) -> torch.Tensor:
        return (
            torch.randn((size, size), dtype=state.dtype, device=device, generator=gen)
            / 2
        )

    factors = tuple(
        (
            matrix(4)
            if bridge and i < 4 and mask is None
            else torch.block_diag(matrix(2), matrix(2))
        )
        for i in range(6 if bridge else 4)
    )
    if mask is not None:
        factors = tuple(
            (
                m.view(2, 2, 2, 2).permute(1, 0, 3, 2).reshape(4, 4).contiguous()
                if mask & (1 << i)
                else m
            )
            for i, m in enumerate(factors)
        )
    expected = state.clone()
    launch_tile(expected, bits, factors)
    args = (state, *factors, state) if bridge else (state, *factors)
    assert aot.launch(kind, args, pack_quad_bits(bits), state.numel() // 2048)
    torch.testing.assert_close(state, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [2, 3])
def test_split_receive_matches_unpacked_pairs(width: int) -> None:
    from flagquantum.simulation.statevector.triton.sharding import (
        receive_split,
        resolve_shard_kernel,
    )

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(618)
    state = torch.randn(1 << 13, dtype=torch.complex64, device=device, generator=gen)
    fn = resolve_shard_kernel(device, "shard-split2" if width == 2 else "shard-split3")
    if fn is None:
        pytest.skip("requires split receive artifacts on SM80")
    # Sector bit zero is the target. Reversing the sector order retains
    # sector zero, so one input to the first pair lives in the output.
    count = 1 << width
    log = 13 - width
    recv = torch.randn(
        (count - 1, 1 << log), dtype=state.dtype, device=device, generator=gen
    )
    full = torch.cat((state[: 1 << log].view(1, -1), recv.flip(0)))
    inverse = sum((count - 1 - i) << (3 * i) for i in range(count))
    c, s, rc, rs = struct.unpack(
        "ffff", struct.pack("iiii", *_rotation(0.25), *_rotation(-0.5))
    )
    # The first position is the high address bit and the low pattern bit.
    address_order = [0, 2, 1, 3] if width == 2 else [0, 4, 2, 6, 1, 5, 3, 7]
    lo, hi = full[address_order].chunk(2)
    control = torch.arange(1 << log, device=device) % 2 == 1
    u = torch.where(control, c * lo - s * hi, lo)
    v = torch.where(control, -s * lo - c * hi, hi)
    expected = torch.cat((rc * u - 1j * rs * v, rc * v - 1j * rs * u)).flatten()
    positions = (12, 11, 10 if width == 3 else 0)
    receive_split(
        fn,
        recv,
        state,
        (inverse, *positions, 0, 0, *_rotation(0.25), *_rotation(-0.5), log),
    )
    torch.testing.assert_close(state, expected, atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("mask", range(16))
def test_bridge_parent_orientation(mask: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.statevector.sharding.planning.partition import (
        _mark_controlled,
        _tile,
    )

    group = tuple(range(6))
    bits: list[tuple[int, ...]] = [(0, 1), (2, 3), (4, 5), (6, 7), (1, 2), (5, 6)]
    for i in range(4):
        if mask & (1 << i):
            bits[i] = bits[i][::-1]
    state = torch.empty((1, 1 << 29), device="meta", dtype=torch.complex64)
    factors = [torch.eye(4, device=state.device, dtype=state.dtype) for _ in group]
    tile = _tile(group, bits, factors)
    marked = _mark_controlled(tile, group, bits, set(group))
    assert marked.controlled and marked.parent_mask == mask
    dense = _mark_controlled(tile, group, bits, set(group) - {0})
    assert dense.controlled and dense.parent_mask is None
    assert not _mark_controlled(tile, group, bits, set(group) - {5}).controlled

    launch = Mock(return_value=True)
    monkeypatch.setattr(aot, "launch", launch)
    monkeypatch.setattr(runtime_tile_aot, "_device_arch", lambda _: 80)
    monkeypatch.setattr(aot, "function", lambda *_: ctypes.c_void_p(1))
    launch_tile(state, tile.bits, tile.matrices, controlled=True, parent_mask=mask)
    # The low address bits force a swap of the two four-qubit groups.
    swapped = (mask >> 2) | ((mask & 3) << 2)
    assert launch.call_args.args[0] == f"shard-bridge-oriented{swapped}"

    def older_bundle(
        device: torch.device, kind: str, cache: object
    ) -> ctypes.c_void_p | None:
        return None if "oriented" in kind else ctypes.c_void_p(1)

    monkeypatch.setattr(aot, "function", older_bundle)
    launch_tile(state, tile.bits, tile.matrices, controlled=True, parent_mask=mask)
    assert launch.call_args.args[0] == "shard-bridge-controlled"
