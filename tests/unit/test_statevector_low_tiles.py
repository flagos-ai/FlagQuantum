"""Launch geometry and replay for eight-wire SM80 tiles and bridges."""

import hashlib
import json

import pytest
import torch

from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot as aot
from flagquantum.simulation.kernels.triton.statevector.aot import catalog, validation
from flagquantum.simulation.kernels.triton.statevector.sharding import aot as shard_aot

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "local,low,available,arch,expected",
    [
        (22, 4, True, 80, False),
        (23, 3, True, 80, True),
        (23, 2, True, 80, False),
        (27, 4, True, 80, True),
        (28, 4, True, 80, False),
        (24, 4, False, 80, False),
        (24, 4, True, 90, False),
    ],
)
def test_low_tile_selection(monkeypatch, local, low, available, arch, expected):
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        launch_tile,
    )

    monkeypatch.setattr(aot, "_device_arch", lambda device: arch)
    state = torch.empty(1, dtype=torch.complex64).expand(1, 1 << local)
    bits = tuple(range(low)) + tuple(range(5, 13 - low))
    matrices = (torch.eye(4, dtype=state.dtype),) * 4
    launches = []
    monkeypatch.setattr(
        shard_aot, "launch", lambda *args: launches.append(args) is None
    )
    cache = {"shard-tile8-low": object() if available else None}
    launch_tile(state, bits, matrices, cache)
    (call,) = launches
    assert call[0] == ("shard-tile8-low" if expected else "shard-tile8")
    assert call[3] == 1 << (local - (9 if expected else 11))


@pytest.mark.parametrize("zero_start", [False, True])
def test_low_tile_preserves_geometry_on_replay(monkeypatch, zero_start):
    import ctypes

    from flagquantum.simulation.kernels.triton.statevector.sharding import batch
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        launch_tile,
    )

    state = torch.empty((1, 1 << 23), dtype=torch.complex64)
    matrices = (torch.eye(4, dtype=state.dtype),) * 4
    cache = {"shard-tile8-low": ctypes.c_void_p(1), "shard-tile8": ctypes.c_void_p(2)}
    seen = []

    def capture(fn, tensors, scalars, grid, threads, *, shared_bytes):
        seen.append((fn.value, grid, threads, shared_bytes))

    def replay(fn, grid, threads, shared, stream, params):
        seen.append((fn.value, grid, threads, shared))

    monkeypatch.setattr(shard_aot, "_launch", capture)
    monkeypatch.setattr(batch.launch, "_submit", replay)
    monkeypatch.setattr(aot, "_device_arch", lambda device: 80)
    recorded = batch.Batch(zero_start=zero_start)
    token = batch.recording.set(recorded)
    try:
        launch_tile(state, tuple(range(8)), matrices, cache)
        launch_tile(state, tuple(range(4, 12)), matrices, cache)
    finally:
        batch.recording.reset(token)
    expected = [(1, 1 if zero_start else 16384, 32, 2048), (2, 4096, 128, 8192)]
    assert seen == expected
    seen.clear()
    recorded.submit(state, None, 0)
    assert seen == expected
    seen.clear()
    recorded.submit_half(state[:, : 1 << 22], 0)
    assert seen == ([] if zero_start else [(1, 8192, 32, 2048), (2, 2048, 128, 8192)])


def test_low_tile_rejected_launch_retains_jit_grid(monkeypatch):
    import sys
    from types import SimpleNamespace

    from flagquantum.simulation.kernels.triton.statevector.sharding import tile

    state = torch.empty(1, dtype=torch.complex64).expand(1, 1 << 23)
    matrices = (torch.eye(4, dtype=state.dtype),) * 4
    attempts = []

    def fallback(*args, num_warps):
        attempts.append((args[-2], args[-1], num_warps))

    monkeypatch.setattr(aot, "_device_arch", lambda device: 80)
    monkeypatch.setattr(shard_aot, "launch", lambda *args: False)
    monkeypatch.setitem(
        sys.modules,
        tile.__package__ + ".jit",
        SimpleNamespace(_tile={(4096,): fallback}),
    )
    tile.launch_tile(state, tuple(range(8)), matrices, {"shard-tile8-low": object()})
    assert attempts == [(8, 8, 4)]


@pytest.mark.parametrize(
    "field,wrong", [("threads", 128), ("block", 8), ("shared_bytes", 8192)]
)
def test_low_tile_rejects_regular_geometry(tmp_path, field, wrong):
    kind = "shard-tile8-low"
    name = validation._artifact_name(kind, 80)
    digest = validation._source_digest(kind)
    assert digest
    manifest = validation._identity(digest, arch=80, kind=kind, source_file=True)
    manifest["sha256"] = hashlib.sha256(b"test").hexdigest()
    for folder in ("valid", "stale"):
        directory = tmp_path / folder
        directory.mkdir()
        if folder == "stale":
            manifest[field] = wrong
        (directory / f"{name}.json").write_text(json.dumps(manifest))
        (directory / f"{name}.cubin").write_bytes(b"test")
        assert validation._source_binary(directory, kind, 80) == (
            b"test" if folder == "valid" else None
        )


def test_source_reads_shared_across_tile_and_bridge_variants(monkeypatch):
    from pathlib import Path

    reads = []
    original = Path.read_bytes

    def track(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", track)
    validation._source_files_digest.cache_clear()
    try:
        tile = validation._source_digest("shard-tile8")
        bridge = validation._source_digest("factor-bridge")
        assert tile and bridge and tile != bridge
        first = list(reads)
        assert first
        assert validation._source_digest("shard-tile8-low") == tile
        assert validation._source_digest("shard-bridge46") == bridge
        assert reads == first
    finally:
        validation._source_files_digest.cache_clear()


@pytest.mark.parametrize("mask", [*catalog.LOW_BRIDGE_MASKS, 42])
@pytest.mark.parametrize("available", [True, False])
def test_low_bridge_keeps_mask_and_falls_back_to_regular_binary(
    monkeypatch, mask, available
):
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        launch_tile,
    )

    monkeypatch.setattr(aot, "_device_arch", lambda device: 80)
    state = torch.empty(1, dtype=torch.complex64).expand(1, 1 << 23)
    matrices = (torch.eye(4, dtype=state.dtype),) * 6
    attempts = []
    monkeypatch.setattr(
        shard_aot, "launch", lambda *args: attempts.append(args) is None
    )
    regular = f"shard-bridge{mask}" if mask else "factor-bridge"
    low = f"shard-bridge{mask}-low"
    cache = {regular: object(), low: object() if available else None}
    launch_tile(state, tuple(range(8)), matrices, cache, omitted=mask)
    (call,) = attempts
    selected = available and mask != 42
    assert call[0] == (low if selected else regular)
    assert call[3] == (16384 if selected else 4096)
    assert catalog._ARTIFACTS[call[0]][2] == (32 if selected else 128)
    assert validation._source_digest(call[0]) == validation._source_digest(regular)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mask", [None, *catalog.LOW_BRIDGE_MASKS])
def test_low_tile_full_and_half_replay_match_regular_binary(mask):
    from flagquantum.simulation.kernels.triton.statevector.sharding import batch
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        launch_tile,
    )

    device = torch.device("cuda:0")
    if aot._device_arch(device) != 80:
        pytest.skip("requires a supported SM80 device")
    low = "shard-tile8-low" if mask is None else f"shard-bridge{mask}-low"
    regular = (
        "shard-tile8"
        if mask is None
        else (f"shard-bridge{mask}" if mask else "factor-bridge")
    )
    gen = torch.Generator(device=device).manual_seed(153)
    source = torch.randn(
        (1, 1 << 23), device=device, dtype=torch.complex64, generator=gen
    )
    if any(shard_aot.function(device, k) is None for k in (low, regular)):
        pytest.skip("requires the corresponding precompiled tile pair")
    bits = (4, 8, 18, 9, 0, 1, 2, 11)
    matrices = tuple(
        (
            torch.eye(4, device=device, dtype=source.dtype)
            if mask and mask & (1 << i)
            else torch.randn((4, 4), device=device, dtype=source.dtype, generator=gen)
        )
        for i in range(4 if mask is None else 6)
    )
    expected = source.clone()
    launch_tile(expected, bits, matrices, {low: None}, omitted=mask or 0)
    actual = source.clone()
    recorded = batch.Batch()
    token = batch.recording.set(recorded)
    try:
        launch_tile(actual, bits, matrices, omitted=mask or 0)
    finally:
        batch.recording.reset(token)
    assert recorded.half_prefix == 1
    assert recorded.commands[0][2] == 32
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    stream = torch.cuda.current_stream(device).cuda_stream
    actual.copy_(source)
    recorded.submit(actual, None, stream)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    actual.copy_(source)
    for half in actual.chunk(2, dim=1):
        recorded.submit_half(half, stream)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
