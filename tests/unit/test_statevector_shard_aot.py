"""Offline shard compatibility and numerical contract."""

import hashlib
import json

import pytest
import torch

from flagquantum.runtime.executors.statevector.shard_layers import dense_word
from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot as aot
from flagquantum.simulation.kernels.triton.statevector import shard_aot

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


@pytest.mark.parametrize("kind", tuple(aot.SHARD_ABI))
def test_manifest_and_binary_must_match(tmp_path, kind):
    name = aot._artifact_name(kind, 80)
    digest = aot._source_digest(kind)
    assert digest
    manifest = aot._identity(digest, arch=80, kind=kind, source_file=True)
    manifest["sha256"] = hashlib.sha256(b"good").hexdigest()
    (tmp_path / f"{name}.json").write_text(json.dumps(manifest))
    (tmp_path / f"{name}.cubin").write_bytes(b"corrupt")
    assert aot._source_binary(tmp_path, kind, 80) is None


def test_next_sweep_rechecks_policy(monkeypatch):
    device = torch.device("cuda:0")
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_AOT", "off")
    monkeypatch.setattr(aot, "_device_arch", lambda _: 80)
    assert shard_aot.function(device, "shard-single", {}) is None
    assert shard_aot.missing_variants(device) == frozenset(range(1, 10))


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
