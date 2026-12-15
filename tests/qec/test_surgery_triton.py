"""Optional Triton matching, tie detection, overflow and frame propagation."""

import os

import numpy as np
import pytest
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.accelerator import _block_size, _tables, _TritonReplay
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

pytestmark = pytest.mark.unit


def _square() -> DecodingGraph:
    return DecodingGraph(
        8,
        1,
        tuple(
            DecodingGraphEdge(pair, 0.1, (0,) if pair == (0, 1) else ())
            for pair in ((0, 1), (1, 2), (2, 3), (0, 3))
        ),
    )


def test_no_implicit_device_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(CapabilityError, match="CUDA or ROCm"):
        _TritonReplay(_square(), (8,), 2, 1)


def test_interpreter_is_not_device_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    with pytest.raises(CapabilityError, match="TRITON_INTERPRET"):
        _TritonReplay(_square(), (8,), 2, 1)


def test_triton_block_includes_boundary() -> None:
    assert _block_size(np.array([1, 1, 1, 0, 8, 8, 0], dtype=np.int32)) == 128
    assert (
        _block_size(
            np.array([40, 1, 2, 0, 64, 256, 0, 64, 320, 320, 66049], dtype=np.int32)
        )
        == 512
    )


def _check_device(device: torch.device) -> None:
    pytest.importorskip("triton")
    from flagquantum.qec._surgery.triton_match import _launch, _patterns

    patterns = _patterns(device)
    assert len(set(map(tuple, patterns.T.cpu().tolist()))) == 105

    def run(graph, widths, data):
        pairs, plan = _tables(graph, widths, 2, 1)
        bits = torch.tensor(data, dtype=torch.uint8, device=device)
        return (
            _launch(
                bits,
                torch.from_numpy(pairs).to(device),
                torch.from_numpy(plan).to(device),
                patterns,
                _block_size(plan),
            )
            .cpu()
            .tolist()
        )

    # Direct match, conflicting shortest paths, conflicting pairings,
    # disconnected odd syndrome and the empty input.
    assert run(_square(), (8,), [[3], [5], [15], [1], [0]]) == [1, -1, -1, -1, 0]
    graph = DecodingGraph(
        48,
        1,
        (
            DecodingGraphEdge((0, 47), 0.1, (0,)),
            DecodingGraphEdge((47, 48), 0.01, (0,)),
        ),
    )
    assert run(graph, (8, 40), [[1, 0, 0, 0, 0, 128], [1, 0, 0, 0, 0, 0]]) == [1, 0]
    chain = DecodingGraph(
        16,
        1,
        tuple(
            DecodingGraphEdge((i, i + 1), 0.01, (0,) if i == 0 else ())
            for i in range(16)
        ),
    )
    assert run(chain, (16,), [[255, 0], [255, 1], [1, 0]]) == [1, -1, 1]
    separated = DecodingGraph(
        40,
        1,
        tuple(
            DecodingGraphEdge((i, 40), 0.01, (0,) if i == 0 else ()) for i in range(40)
        ),
    )
    assert run(separated, (40,), [[255, 1, 0, 0, 0], [255] * 5]) == [1, -1]


@pytest.mark.triton
def test_triton_interpreter() -> None:
    if os.getenv("TRITON_INTERPRET") != "1":
        pytest.skip("run in a fresh process with TRITON_INTERPRET=1")
    _check_device(torch.device("cpu"))


@pytest.mark.gpu
@pytest.mark.triton
def test_triton_device() -> None:
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm without interpreter mode")
    _check_device(torch.device("cuda"))
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.qec._surgery.stream import _Stream

    graph = _square()
    events = np.array([[3], [5], [15], [0]], dtype=np.uint8)
    reference = _Stream(graph, len(events), 2, 1, backend="native")
    actual, fallback = _TritonReplay(graph, (8,), 2, 1).decode(events)
    assert fallback == 2
    np.testing.assert_array_equal(actual, reference.decode_packed_record(events, (8,)))


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("pipeline", [False, True])
def test_triton_estimator_matches_cpu(pipeline: bool) -> None:
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm without interpreter mode")
    pytest.importorskip("triton")
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.experimental import qec
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(distance=7, gates=2)
    opts = dict(
        expected="0",
        noise=1e-6,
        matching_backend="native",
        shots_by_order=(1, 32, 32, 64, 513),
        certify_triples=True,
        batch_shots=127,
    )
    run = qec.estimate_surgery_stratified
    result = run(
        plan,
        decoder_device="cuda",
        decoder_workers=2,
        decoder_pipeline=pipeline,
        **opts,
    )
    assert result.pop("decoder_device") == "cuda"
    assert result.pop("decoder_pipeline", False) is pipeline
    assert result.pop("decoder_workers") == 2
    assert result.pop("decoder_records") == result["total_shots"]
    assert result.pop("decoder_fallback_records") < result["total_shots"]
    assert result == run(plan, **opts)


@pytest.mark.triton
def test_resident_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the production launch and retry routing on an interpreted kernel."""
    if os.getenv("TRITON_INTERPRET") != "1":
        pytest.skip("requires Triton interpreter")
    from flagquantum.qec._surgery.effect_lookup import _device_lookup
    from flagquantum.qec._surgery.triton_match import _patterns

    class Interpreted(_TritonReplay):
        def _prepare(self, pairs: np.ndarray, plan: np.ndarray) -> None:
            self.pairs = torch.from_numpy(pairs)
            self.plan = torch.from_numpy(plan)
            self.patterns = _patterns(torch.device("cpu"))
            self.block = _block_size(plan)

        def _retry(self, events: np.ndarray) -> np.ndarray:
            np.testing.assert_array_equal(events, [[5], [15]])
            return np.array([[1], [0]], dtype=np.uint8)

    replay = Interpreted(_square(), (8,), 2, 1)
    effects = torch.tensor([[3, 1], [5, 0], [15, 1], [0, 0]], dtype=torch.uint8)
    packed = _device_lookup(effects, np.arange(4)[:, None])
    original = torch.Tensor.cpu
    downloads = []

    def track(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dtype == torch.uint8:
            downloads.append(tuple(tensor.shape))
        return original(tensor)

    monkeypatch.setattr(torch.Tensor, "cpu", track)
    predicted, retries = replay.decode(packed[:, :1])
    assert downloads == [(2, 1)]
    assert (replay.resident, replay.resident_retries, retries) == (4, 2, 2)
    np.testing.assert_array_equal(predicted, [[1], [1], [0], [0]])
    assert torch.equal(packed, effects)
