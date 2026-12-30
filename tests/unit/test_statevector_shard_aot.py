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
from flagquantum.simulation.kernels.triton.statevector.aot.launch import pack_quad_bits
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


@pytest.mark.parametrize("mask", [44, 45, 46])
@pytest.mark.parametrize("arch", [80, 90])
def test_single_path_bridge_rejects_zero_shared_memory(tmp_path, mask, arch):
    kind = catalog.artifact_kind(f"shard-bridge{mask}")
    name = validation._artifact_name(kind, arch)
    digest = validation._source_digest(kind)
    assert digest
    manifest = validation._identity(digest, arch=arch, kind=kind, source_file=True)
    assert manifest["shared_bytes"] == 8192
    manifest["sha256"] = hashlib.sha256(b"binary").hexdigest()
    for shared in (0, 8192):
        directory = tmp_path / str(shared)
        directory.mkdir()
        manifest["shared_bytes"] = shared
        (directory / f"{name}.json").write_text(json.dumps(manifest))
        (directory / f"{name}.cubin").write_bytes(b"binary")
        expected = b"binary" if shared else None
        assert validation._source_binary(directory, kind, arch) == expected


def test_next_sweep_rechecks_policy(monkeypatch):
    device = torch.device("cuda:0")
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_AOT", "off")
    monkeypatch.setattr(aot, "_device_arch", lambda _: 80)
    assert shard_aot.function(device, "shard-single", {}) is None
    assert shard_aot.missing_variants(device) == frozenset(range(1, 10))


def test_pack_codec_labels_round_trips_six_labels_per_word():
    labels = (0, 2, 4, 1, 3, 5, 7, 6)
    words = shard_aot.pack_codec_labels(labels, 8)
    assert len(words) == 5
    for slot, label in enumerate(labels):
        assert ((words[slot // 6] >> (5 * (slot % 6))) & 31) == label
    assert words[2:] == (0, 0, 0)


@pytest.mark.parametrize(
    "labels,local_bits",
    [
        ((0, 0), 4),
        ((0, 4), 4),
        ((0, -1), 4),
        ((0, True), 4),
        (tuple(range(31)), 32),
        ((), 0),
    ],
)
def test_pack_codec_labels_rejects_invalid_inputs(labels, local_bits):
    with pytest.raises(ValueError, match="invalid shard codec labels"):
        shard_aot.pack_codec_labels(labels, local_bits)


def test_payload_index_maps_to_the_cross_value_slice():
    labels = (2, 4, 0, 3)
    local_bits = 5
    cross_flat_bit = 3
    target_bits = (2, 0, 4, 1)
    for cross_value in (0, 1):
        mapped = {
            shard_aot.payload_index_to_state_index(
                index,
                labels=labels,
                local_bits=local_bits,
                cross_flat_bit=cross_flat_bit,
                cross_value=cross_value,
            )
            for index in range(16)
        }
        assert len(mapped) == 16
        expected = set()
        for index in range(16):
            state_index = cross_value << cross_flat_bit
            for slot, target_bit in enumerate(target_bits):
                state_index |= ((index >> (len(labels) - 1 - slot)) & 1) << target_bit
            expected.add(state_index)
        assert mapped == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "index": -1,
            "labels": (2, 4, 0, 3),
            "local_bits": 5,
            "cross_flat_bit": 3,
            "cross_value": 0,
        },
        {
            "index": 16,
            "labels": (2, 4, 0, 3),
            "local_bits": 5,
            "cross_flat_bit": 3,
            "cross_value": 0,
        },
        {
            "index": 0,
            "labels": (2, 4, 0),
            "local_bits": 5,
            "cross_flat_bit": 3,
            "cross_value": 0,
        },
        {
            "index": 0,
            "labels": (2, 4, 1, 3),
            "local_bits": 5,
            "cross_flat_bit": 3,
            "cross_value": 0,
        },
        {
            "index": 0,
            "labels": (2, 4, 0, 3),
            "local_bits": 5,
            "cross_flat_bit": 5,
            "cross_value": 0,
        },
        {
            "index": 0,
            "labels": (2, 4, 0, 3),
            "local_bits": 5,
            "cross_flat_bit": 3,
            "cross_value": 2,
        },
    ],
)
def test_payload_index_rejects_invalid_mapping(kwargs):
    with pytest.raises(ValueError):
        shard_aot.payload_index_to_state_index(**kwargs)


def test_codec_wrappers_reject_cpu_and_invalid_geometry():
    local_bits = 12
    labels = tuple(range(local_bits - 1))
    cross_flat_bit = 0
    state = torch.zeros((1, 1 << local_bits), dtype=torch.complex64)
    q = torch.empty((1, 1 << (local_bits - 1), 2), dtype=torch.int8)
    scales = torch.empty((1 << (local_bits - 1)) // 256, dtype=torch.float32)
    fp16 = torch.empty((1, 1 << (local_bits - 1), 2), dtype=torch.float16)
    assert shard_aot.codec_available(torch.device("cpu")) is False
    assert (
        shard_aot.codec_int8_encode(
            state,
            q,
            scales,
            labels=labels,
            local_bits=local_bits,
            cross_flat_bit=cross_flat_bit,
            cross_value=0,
        )
        is False
    )
    assert shard_aot.codec_int8_to_fp16(q, scales, fp16) is False
    assert (
        shard_aot.codec_fused_encode(
            state,
            q,
            scales,
            fp16,
            labels=labels,
            local_bits=local_bits,
            cross_flat_bit=cross_flat_bit,
            cross_value=0,
        )
        is False
    )
    assert (
        shard_aot.codec_int8_decode(
            q,
            scales,
            state,
            labels=labels,
            local_bits=local_bits,
            cross_flat_bit=cross_flat_bit,
            cross_value=0,
        )
        is False
    )
    assert (
        shard_aot.codec_fp16_encode(
            state,
            fp16,
            labels=labels,
            local_bits=local_bits,
            cross_flat_bit=cross_flat_bit,
            cross_value=0,
        )
        is False
    )
    assert (
        shard_aot.codec_fp16_decode(
            fp16,
            state,
            labels=labels,
            local_bits=local_bits,
            cross_flat_bit=cross_flat_bit,
            cross_value=0,
        )
        is False
    )
    assert (
        shard_aot.codec_fp16_encode(
            state,
            fp16,
            labels=labels[:-1],
            local_bits=local_bits,
            cross_flat_bit=cross_flat_bit,
            cross_value=0,
        )
        is False
    )
    assert shard_aot.codec_int8_to_fp16(q[:, :, :1], scales, fp16) is False


def test_codec_24_23_selects_specialized_kind_and_falls_back(monkeypatch):
    state = torch.zeros((1, 4096), dtype=torch.complex64)
    q = torch.empty((1, 2048, 2), dtype=torch.int8)
    scales = torch.empty(8, dtype=torch.float32)
    fp16 = torch.empty((1, 2048, 2), dtype=torch.float16)
    labels = tuple(range(23))
    selected = []

    monkeypatch.setattr(shard_aot, "_codec_tensors_valid", lambda *a, **k: True)
    monkeypatch.setattr(shard_aot, "_launch", lambda *a, **k: None)

    def present(device, kind, cache=None):
        selected.append(kind)
        return 1

    monkeypatch.setattr(shard_aot, "function", present)
    common = {
        "labels": labels,
        "local_bits": 24,
        "cross_flat_bit": 0,
        "cross_value": 0,
    }
    assert shard_aot.codec_int8_encode(state, q, scales, **common)
    assert shard_aot.codec_fused_encode(state, q, scales, fp16, **common)
    assert shard_aot.codec_int8_decode(q, scales, state, **common)
    assert shard_aot.codec_fp16_encode(state, fp16, **common)
    assert shard_aot.codec_fp16_decode(fp16, state, **common)

    class CudaTensor:
        def __init__(self, dtype, numel):
            self.dtype = dtype
            self._numel = numel
            self.device = torch.device("cuda")

        def numel(self):
            return self._numel

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return 16

    assert shard_aot.codec_int8_to_fp16(
        CudaTensor(torch.int8, 4096),
        CudaTensor(torch.float32, 8),
        CudaTensor(torch.float16, 4096),
    )
    assert selected == [
        "shard-codec-int8-encode-24-23",
        "shard-codec-fused-encode-24-23",
        "shard-codec-int8-decode-24-23",
        "shard-codec-fp16-encode-24-23",
        "shard-codec-fp16-decode-24-23",
        "shard-codec-int8-to-fp16",
    ]

    selected.clear()

    def generic_only(device, kind, cache=None):
        selected.append(kind)
        return None if kind.endswith("-24-23") else 1

    monkeypatch.setattr(shard_aot, "function", generic_only)
    assert shard_aot.codec_int8_encode(state, q, scales, **common)
    assert shard_aot.codec_fused_encode(state, q, scales, fp16, **common)
    assert shard_aot.codec_int8_decode(q, scales, state, **common)
    assert shard_aot.codec_fp16_encode(state, fp16, **common)
    assert shard_aot.codec_fp16_decode(fp16, state, **common)
    assert selected == [
        "shard-codec-int8-encode-24-23",
        "shard-codec-int8-encode",
        "shard-codec-fused-encode-24-23",
        "shard-codec-fused-encode",
        "shard-codec-int8-decode-24-23",
        "shard-codec-int8-decode",
        "shard-codec-fp16-encode-24-23",
        "shard-codec-fp16-encode",
        "shard-codec-fp16-decode-24-23",
        "shard-codec-fp16-decode",
    ]


def test_codec_non_24_23_geometry_keeps_generic_kind(monkeypatch):
    state = torch.zeros((1, 4096), dtype=torch.complex64)
    q = torch.empty((1, 2048, 2), dtype=torch.int8)
    scales = torch.empty(8, dtype=torch.float32)
    selected = []

    monkeypatch.setattr(shard_aot, "_codec_tensors_valid", lambda *a, **k: True)
    monkeypatch.setattr(shard_aot, "_launch", lambda *a, **k: None)

    def present(device, kind, cache=None):
        selected.append(kind)
        return 1

    monkeypatch.setattr(shard_aot, "function", present)
    assert shard_aot.codec_int8_encode(
        state,
        q,
        scales,
        labels=tuple(range(24)),
        local_bits=25,
        cross_flat_bit=0,
        cross_value=0,
    )
    assert selected == ["shard-codec-int8-encode"]


def test_codec_available_only_checks_generic_bundle(monkeypatch):
    selected = []

    def present(device, kind, cache=None):
        selected.append(kind)
        return 1

    monkeypatch.setattr(shard_aot, "function", present)
    assert shard_aot.codec_available(torch.device("cuda"))
    assert selected == list(shard_aot._CODEC_KINDS)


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
@pytest.mark.parametrize("keep", [False, True])
def test_joint_sector_pack_and_unpack(positions, keep):
    local = 11
    width = len(positions)
    sectors = list(range(1, 1 << width)) + ([0] if keep else [])
    count = len(sectors)
    device = torch.device("cuda:0")
    state = (
        torch.arange(1 << local, dtype=torch.int64, device=device)
        .to(torch.complex64)
        .view(1, -1)
    )
    if shard_aot.function(device, f"shard-sector-pack{width}") is None:
        pytest.skip("joint sector cubin unavailable")
    patterns = sum(sector << (3 * i) for i, sector in enumerate(sectors))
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
        expected[slot].copy_(state.flatten()[mask == sectors[slot]])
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
        torch.testing.assert_close(
            result.flatten()[mask == sectors[slot]], staging[slot]
        )


@pytest.mark.parametrize("count", [4, 6])
@pytest.mark.parametrize("bits", [(0, 1, 2, 3, 4, 5, 6, 7), (4, 1, 0, 7, 3, 2, 5, 6)])
def test_wide_factor_order_preserves_full_product(count, bits):
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        _order_wide_factors,
    )

    gen = torch.Generator().manual_seed(240 + count)
    state = torch.randn(256, generator=gen, dtype=torch.complex128)
    matrices = tuple(
        torch.randn(4, 4, generator=gen, dtype=state.dtype) / 2 for _ in range(count)
    )

    def apply(axes, ops):
        # Evaluate all amplitudes directly using each factor's ordered qubit pair.
        out = state
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (1, 2), (5, 6)]
        for matrix, (i, j) in zip(ops, pairs[:count], strict=True):
            dims = (7 - axes[i], 7 - axes[j])
            source = out.reshape((2,) * 8).movedim(dims, (0, 1))
            out = (matrix @ source.reshape(4, -1)).reshape(source.shape)
            out = out.movedim((0, 1), dims).contiguous()
        return out.flatten()

    ordered, factors = _order_wide_factors(bits, matrices)
    assert min(ordered[:4]) >= 2
    assert min(ordered[4:]) == 0
    torch.testing.assert_close(
        apply(ordered, factors), apply(bits, matrices), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    "bits",
    [(2, 3, 4, 5, 6, 7, 8, 9), (0, 3, 4, 5, 1, 7, 8, 9), (2, 3, 4, 5, 1, 7, 8, 9)],
)
def test_wide_factor_order_skips_split_or_absent_low_bits(bits):
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        _order_wide_factors,
    )

    matrices = (torch.eye(4),) * 4
    assert _order_wide_factors(bits, matrices) == (bits, matrices)


@pytest.mark.parametrize(
    "local,bits,rotate",
    [
        (22, (1, 0, 3, 2, 5, 4), False),
        (23, (1, 0, 3, 2, 5, 4), True),
        (27, (0, 26, 2, 1, 4, 3), True),
        (25, (0, 24, 2, 3, 1, 5), False),
        (25, (3, 4, 2, 1, 6, 5), False),
    ],
)
def test_six_bit_tile_keeps_each_matrix_with_its_ordered_pair(
    monkeypatch, local, bits, rotate
):
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        launch_tile,
    )

    state = torch.empty((1, 1 << local), dtype=torch.complex64, device="meta")
    matrices = tuple(
        torch.empty((4, 4), dtype=state.dtype, device=state.device) for _ in range(3)
    )
    calls = []
    monkeypatch.setattr(shard_aot, "launch", lambda *args: calls.append(args) is None)
    launch_tile(state, bits, matrices)
    (call,) = calls
    pairs = list(zip(zip(bits[::2], bits[1::2], strict=True), matrices, strict=True))
    if rotate:
        pairs = pairs[-1:] + pairs[:-1]
    assert call[2] == pack_quad_bits(tuple(i for pair, _ in pairs for i in pair))
    assert all(actual is m for actual, (_, m) in zip(call[1][1:], pairs, strict=True))


@pytest.mark.parametrize("width,omitted", [(22, 0), (23, 32)])
def test_small_or_partial_bridge_retains_argument_order(monkeypatch, width, omitted):
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        launch_tile,
    )

    state = torch.empty((1, 1 << width), dtype=torch.complex64)
    matrices = tuple(torch.eye(4, dtype=state.dtype) for _ in range(6))
    bits = tuple(range(8))
    launches = []
    monkeypatch.setattr(shard_aot, "function", lambda *args: 1)
    monkeypatch.setattr(
        shard_aot, "launch", lambda *args: launches.append(args) is None
    )
    launch_tile(state, bits, matrices, omitted=omitted)
    (call,) = launches
    assert call[2] == pack_quad_bits(bits)
    assert all(x is y for x, y in zip(call[1][1:-1], matrices, strict=True))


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


@pytest.mark.parametrize("local", [10, 11, 13])
def test_control_sector_order(local):
    from flagquantum.simulation.kernels.triton.statevector.sharding.control import (
        _control_sectors,
    )

    size = 1 << local
    for bit in range(local):
        indices = [i for i in range(size) if i & (1 << bit)]
        for count in (size // 2, size // 4, size // 8):
            if count < 256:
                continue
            for start in range(0, size // 2, count):
                positions, slots, patterns = _control_sectors(size, bit, start, count)
                assert positions == tuple(sorted(set(positions), reverse=True))
                assert count == slots * (size >> len(positions))
                actual = []
                for slot in range(slots):
                    pattern = (patterns >> (3 * slot)) & 7
                    mask = sum(1 << pos for pos in positions)
                    value = sum(
                        ((pattern >> i) & 1) << pos for i, pos in enumerate(positions)
                    )
                    actual.extend(i for i in range(size) if i & mask == value)
                assert actual == indices[start : start + count]


@pytest.mark.parametrize(
    "size,bit,start,count",
    [
        (512, 0, 0, 256),
        (3072, 1, 0, 1024),
        (4096, 12, 0, 1024),
        (4096, 0, 3, 512),
        (4096, 3, 2048, 512),
        (4096, 2, 0, 256),
        (4096, 2, 0, 768),
    ],
)
def test_control_sector_fallback(size, bit, start, count):
    from flagquantum.simulation.kernels.triton.statevector.sharding.control import (
        _control_sectors,
    )

    assert _control_sectors(size, bit, start, count) is None


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_control_sector_roundtrip(monkeypatch):
    from flagquantum.simulation.kernels.triton.statevector.sharding import control

    device = torch.device("cuda:0")
    for action in ("pack", "unpack"):
        for width in (2, 3):
            if shard_aot.function(device, f"shard-sector-{action}{width}") is None:
                pytest.skip("requires sector copy bundle")
    state = torch.randn((1, 4096), device=device, dtype=torch.complex64)
    indices = torch.arange(4096, device=device)
    original = control._copy_control

    def required(*args, **kwargs):
        assert original(*args, **kwargs)
        return True

    monkeypatch.setattr(control, "_copy_control", required)
    for bit in (0, 4, 10, 11):
        active = indices[indices & (1 << bit) != 0]
        for count in (2048, 1024, 512):
            for start in range(0, 2048, count):
                selected = active[start : start + count]
                packed = control.pack_complex64_control_one(
                    state,
                    bit_position=bit,
                    compressed_start=start,
                    compressed_end=start + count,
                )
                assert torch.equal(packed, state[:, selected])
                out = torch.zeros_like(state)
                control.unpack_complex64_control_one(
                    packed, out, bit_position=bit, compressed_start=start
                )
                expected = torch.zeros_like(state)
                expected[:, selected] = packed
                assert torch.equal(out, expected)


@pytest.mark.parametrize("factors", [4, 6])
def test_tile_reuses_only_ordered_bits_across_launches(monkeypatch, factors):
    import sys
    from types import SimpleNamespace

    from flagquantum.simulation.kernels.triton.statevector.sharding import tile

    state = torch.zeros((1, 4096), dtype=torch.complex64)
    bits = tuple(range(8))
    attempts = []
    fallback = []

    def launch(kind, args, scalars, grid, cache):
        attempts.append((args[1], scalars, grid))
        return len(attempts) == 1

    def jit(*args, **kwargs):
        start = 8 if factors == 6 else 2
        first = args[1] if factors == 6 else args[1][0]
        fallback.append((first.data_ptr(), args[start : start + 4]))

    monkeypatch.setattr(shard_aot, "launch", launch)
    if factors == 6:
        module = tile.__package__.rsplit(".", 1)[0] + ".factors.bridge"
        kernel = SimpleNamespace(_apply_factor_bridge={(2,): jit})
    else:
        module = tile.__package__ + ".jit"
        kernel = SimpleNamespace(_tile={(2,): jit})
    monkeypatch.setitem(sys.modules, module, kernel)
    for order in (bits, bits, bits[::-1]):
        matrices = tuple(torch.eye(4, dtype=state.dtype) for _ in range(factors))
        tile.launch_tile(state, order, matrices)
        first, words, grid = attempts[-1]
        assert first is matrices[0]
        assert words == pack_quad_bits(order)
        assert grid == 2
    assert attempts[0][1] is attempts[1][1]
    assert fallback == [(m.data_ptr(), words) for m, words, _ in attempts[1:]]


@pytest.mark.parametrize("count,grid", [(256, 1), (512, 1), (2048, 4), (8192, 16)])
def test_pair_grid_matches_compiled_block(monkeypatch, count, grid):
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        launch_tile,
    )

    state = torch.empty((1, count), dtype=torch.complex64)
    matrix = torch.eye(4, dtype=state.dtype)
    launches = []
    monkeypatch.setattr(
        shard_aot, "launch", lambda *args: launches.append(args) is None
    )
    launch_tile(state, (2, 0), (matrix,))
    (call,) = launches
    assert call[0] == "shard-tile2"
    assert call[3] == grid
    assert catalog.SHARD_ABI["shard-tile2"][2:4] == (128, 0)


@pytest.mark.parametrize("arch", [80, 90])
def test_pair_rejects_previous_launch_geometry(tmp_path, arch):
    kind = "shard-tile2"
    name = validation._artifact_name(kind, arch)
    digest = validation._source_digest(kind)
    assert digest
    manifest = validation._identity(digest, arch=arch, kind=kind, source_file=True)
    manifest.update(
        block=64, shared_bytes=1024, sha256=hashlib.sha256(b"old").hexdigest()
    )
    (tmp_path / f"{name}.json").write_text(json.dumps(manifest))
    (tmp_path / f"{name}.cubin").write_bytes(b"old")
    assert validation._source_binary(tmp_path, kind, arch) is None


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [8, 9, 10, 11, 14])
@pytest.mark.parametrize("reverse", [False, True])
def test_pair_tile_covers_every_amplitude(width, reverse):
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        launch_tile,
    )

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(85)
    state = torch.randn(
        (1, 1 << width), device=device, dtype=torch.complex64, generator=gen
    )
    matrix = torch.randn((4, 4), device=device, dtype=state.dtype, generator=gen)
    bits = (0, width - 1) if reverse else (width - 1, 0)
    axes = tuple(width - 1 - bit for bit in bits)
    groups = state.view([2] * width).movedim(axes, (0, 1))
    expected = (matrix[:, :, None] * groups.reshape(1, 4, -1)).sum(1)
    expected = expected.reshape_as(groups).movedim((0, 1), axes)
    launch_tile(state, bits, (matrix,))
    torch.testing.assert_close(state, expected.reshape_as(state), atol=2e-6, rtol=2e-6)
