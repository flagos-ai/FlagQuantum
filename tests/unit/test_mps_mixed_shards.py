"""Rectangular shard splits must stay independent and preserve strict results."""

from __future__ import annotations

import pytest
import torch

from benchmarks.mps_forward_parity import Case
from benchmarks.mps_sharded_forward import make_circuit
from flagquantum.runtime.executors.mps import forward_pairs as pairs
from flagquantum.runtime.executors.mps.state import RankOwnedMPSState
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit


def _layer(device, rows=32, cols=64):
    generator = torch.Generator(device=device).manual_seed(302)
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    gates = [
        (w, cx) for w in ((0, 1), (2, 3), (4, 5), (7, 6), (8, 9), (5, 6), (10, 11))
    ]
    instructions = (
        make_circuit(Case("brickwork", 12, 1, 64), gates, device, native_cx=True)
        .to_ir()
        .instructions
    )
    sites = {}
    for i, m, n in (
        (0, rows, cols),
        (2, 64, 64),
        (4, 64, 64),
        (6, 32, 64),
        (8, 16, 64),
        (10, 32, 64),
    ):
        sites[i] = torch.randn(
            1, m, 2, 64, device=device, generator=generator, dtype=torch.complex64
        )
        sites[i + 1] = torch.randn(
            1, 64, 2, n, device=device, generator=generator, dtype=torch.complex64
        )
    del sites[9]
    state = RankOwnedMPSState(
        12, 1, 0, 2, MPSConfig(max_bond=64), sites, (tuple(sites), (9,))
    )
    return instructions, state


def test_edge_requires_one_disjoint_local_forward_pair():
    gates, state = _layer(torch.device("cpu"))
    # Skip reversed, cross-rank and dependent gates as well as cached results.
    assert pairs._edge_pair(gates, 0, state, {}) == 0
    assert pairs._edge_pair(gates, 0, state, {0: (state.local_tensors[0],)}) is None
    state.local_tensors[9] = state.local_tensors[1]
    assert pairs._edge_pair(gates, 0, state, {}) is None
    del state.local_tensors[9]
    state.local_tensors[0].requires_grad_(True)
    assert pairs._edge_pair(gates, 0, state, {}) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA streams required")
@pytest.mark.parametrize("shape", [(32, 64), (64, 32), (16, 64), (64, 16)])
@pytest.mark.parametrize("projection", [False, True])
@torch.no_grad()
def test_mixed_matches_serial(monkeypatch, shape, projection):
    monkeypatch.setenv("FQ_MPS_WIDE_PROJECTION", "1" if projection else "0")
    gates, state = _layer(torch.device("cuda"), *shape)
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setenv("FQ_TRITON_MPS_SHARDED", "1")
    monkeypatch.setenv("FQ_MPS_SHARD_SVD_STATS", "1")
    cache = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        pairs.prepare_local_buckets(gates, 0, state, cache)
        assert set(cache) == {0, 1, 2}
        pair = state.local_tensors[0], state.local_tensors[1]
        expected, info = pairs.apply_rank_local_mps_instruction(
            gates[0],
            pair,
            state.split_config(*pair),
            bsz=1,
            device=pair[0].device,
            dtype=pair[0].dtype,
            balanced=True,
        )
        assert cache[0][2] == info
        for i in range(2):
            torch.testing.assert_close(cache[0][i], expected[i], atol=0, rtol=0)
        if projection:
            # Disable overlap only. Disabling streams would also switch the
            # numerical algorithm from projection to gesvd.
            monkeypatch.setattr(pairs, "_edge_pair", lambda *args: None)
        else:
            monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "0")
        control = {}
        pairs.prepare_local_buckets(gates, 0, state, control)
        assert set(control) == {1, 2}
        for p in control:
            for i in range(2):
                torch.testing.assert_close(cache[p][i], control[p][i], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA streams required")
@pytest.mark.parametrize("failure", ["edge", "bucket"])
@torch.no_grad()
def test_mixed_failure_drains_and_does_not_commit(monkeypatch, failure):
    gates, state = _layer(torch.device("cuda"))
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    finished = []
    solve = pairs._solve_edge

    def edge(*args):
        try:
            if failure == "edge":
                raise RuntimeError("edge")
            return solve(*args)
        finally:
            finished.append(True)

    def bucket(*args, **kwargs):
        if failure == "bucket":
            raise RuntimeError("bucket")
        return ()

    monkeypatch.setattr(pairs, "_solve_edge", edge)
    monkeypatch.setattr(pairs, "_apply_rank_bucket", bucket)
    cache = {}
    with pytest.raises(RuntimeError, match=failure):
        pairs.prepare_local_buckets(gates, 0, state, cache)
    assert finished == [True] and cache == {}


def test_edge_stream_reused_per_device_and_caller(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(pairs, "_edge_streams", pairs._EdgeStreams())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: object())
    device = torch.device("cuda:0")
    first = pairs._edge_stream(device)
    assert pairs._edge_stream(device) is first
    assert pairs._edge_stream(torch.device("cuda:1")) is not first
    with ThreadPoolExecutor(max_workers=1) as worker:
        other = worker.submit(pairs._edge_stream, device).result()
        assert other is not first
        assert worker.submit(pairs._edge_stream, device).result() is other
