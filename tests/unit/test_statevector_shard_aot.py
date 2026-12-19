"""Offline shard compatibility and numerical contract."""

import hashlib
import json

import pytest
import torch

from flagquantum.runtime.executors.statevector.sharding.execution.layers import (
    dense_word,
)
from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot as aot
from flagquantum.simulation.kernels.triton.statevector.aot import catalog, validation
from flagquantum.simulation.kernels.triton.statevector.sharding import aot as shard_aot

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "word", [((2,), (0, 2)), ((2, 1), (0, 2)), ((3,), (1, 3), (0, 2), (2, 1))]
)
def test_dense_order_and_spectators(word):
    gen = torch.Generator().manual_seed(104)
    matrices = tuple(
        torch.randn((2 ** len(w),) * 2, dtype=torch.complex64, generator=gen)
        for w in word
    )
    bits, actual = dense_word(word, matrices, 4)
    assert sorted(bits) == list(range(4))
    expected = torch.eye(16, dtype=torch.complex64)
    for wires, matrix in zip(word, matrices, strict=True):
        masks = [8 >> bits.index(w) for w in wires]
        full = torch.zeros_like(expected)
        for row in range(16):
            for col in range(16):
                if (row ^ col) & ~sum(masks):
                    continue
                i, j = (
                    sum((1 << k) for k, m in enumerate(reversed(masks)) if v & m)
                    for v in (row, col)
                )
                full[row, col] = matrix[i, j]
        expected = full @ expected
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("kind", tuple(catalog.SHARD_ABI))
def test_manifest_and_binary_must_match(tmp_path, kind):
    name = validation._artifact_name(kind, 80)
    digest = validation._source_digest(kind)
    assert digest
    manifest = validation._identity(digest, arch=80, kind=kind, source_file=True)
    manifest["sha256"] = hashlib.sha256(b"good").hexdigest()
    (tmp_path / f"{name}.json").write_text(json.dumps(manifest))
    (tmp_path / f"{name}.cubin").write_bytes(b"corrupt")
    assert validation._source_binary(tmp_path, kind, 80) is None


def test_next_sweep_rechecks_policy(monkeypatch):
    device = torch.device("cuda:0")
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_AOT", "off")
    monkeypatch.setattr(aot, "_device_arch", lambda _: 80)
    assert shard_aot.function(device, "shard-single", {}) is None
    assert shard_aot.missing_variants(device) == frozenset(range(1, 10))


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_offline_word_rebinds_state():
    device = torch.device("cuda:0")
    # The offline loader only binds to an already active context.
    product = torch.eye(16, device=device, dtype=torch.complex64).flip(0)
    cache = {}
    if shard_aot.function(device, "shard-word", cache) is None:
        pytest.skip("requires compatible shard artifacts")
    states = [
        torch.randn(1, 4096, device=device, dtype=torch.complex64) for _ in range(2)
    ]
    expected = [s.view(-1, 16).flip(1).reshape_as(s) for s in states]
    for state in states:
        assert shard_aot.launch_word(state, (3, 2, 1, 0), product, cache)
    for state, ref in zip(states, expected, strict=True):
        torch.testing.assert_close(state, ref)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("positions", [(8, 3), (9, 5, 2)])
def test_joint_sector_pack_and_unpack(positions):
    local = 11
    width = len(positions)
    count = (1 << width) - 1
    device = torch.device("cuda:0")
    state = (
        torch.arange(1 << local, dtype=torch.int64, device=device)
        .to(torch.complex64)
        .view(1, -1)
    )
    if shard_aot.function(device, f"shard-sector-pack{width}") is None:
        pytest.skip("joint sector cubin unavailable")
    patterns = sum(sector << (3 * (sector - 1)) for sector in range(1, count + 1))
    staging = torch.empty(
        count,
        (1 << local) >> width,
        dtype=state.dtype,
        device=device,
    )
    assert shard_aot.move_joint_sectors(
        state,
        staging.view(-1),
        count=count,
        patterns=patterns,
        positions=positions,
        pack=True,
    )
    expected = torch.empty_like(staging)
    indices = torch.arange(1 << local, device=device)
    mask = torch.zeros_like(indices)
    for i, bit in enumerate(positions):
        mask |= ((indices >> bit) & 1) << i
    for slot in range(count):
        expected[slot].copy_(state.flatten()[mask == slot + 1])
    torch.testing.assert_close(staging, expected)

    result = torch.zeros_like(state)
    assert shard_aot.move_joint_sectors(
        result,
        staging.view(-1),
        count=count,
        patterns=patterns,
        positions=positions,
        pack=False,
    )
    for slot in range(count):
        torch.testing.assert_close(result.flatten()[mask == slot + 1], staging[slot])


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mask", catalog.BRIDGE_MASKS)
def test_partial_bridge_matches_unpadded_product(mask):
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        launch_tile,
    )

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(240 + mask)
    state = torch.randn(
        (1, 1 << 14), dtype=torch.complex64, device=device, generator=gen
    )
    cache = {}
    if shard_aot.function(device, f"shard-bridge{mask}", cache) is None:
        pytest.skip("requires partial bridge bundle")
    bits = (9, 1, 4, 2, 7, 10, 6, 3)
    neutral = torch.eye(4, dtype=state.dtype, device=device)
    matrices = tuple(
        (
            neutral
            if mask & (1 << i)
            else torch.randn((4, 4), dtype=state.dtype, device=device, generator=gen)
            / 2
        )
        for i in range(6)
    )
    reference = state.clone()
    launch_tile(reference, bits, matrices, cache)
    launch_tile(state, bits, matrices, cache, omitted=mask)
    torch.testing.assert_close(state, reference, atol=2e-5, rtol=2e-5)
