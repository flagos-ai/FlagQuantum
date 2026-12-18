"""Optional Triton matching, tie detection, overflow and frame propagation."""

import os
from collections.abc import Callable

import pytest

pytest.importorskip("numpy")

import numpy as np
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.accelerators.matching import (
    _block_size,
    _TableLimitError,
    _tables,
    _TritonReplay,
)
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


def _fork(branches: tuple[int, ...], *, conflict: bool = False) -> DecodingGraph:
    """Equal paths cross the first commit and meet again at detector 11."""
    return DecodingGraph(
        80,
        1,
        tuple(
            edge
            for i, via in enumerate(branches)
            for edge in (
                DecodingGraphEdge((0, via), 0.1, (0,) if i == 0 else ()),
                DecodingGraphEdge(
                    tuple(sorted((via, 11))),
                    0.1,
                    (0,) if i == 0 and not conflict else (),
                ),
            )
        )
        + (DecodingGraphEdge((79, 80), 0.1, ()),),
    )


def test_path_delta_encoding() -> None:
    # Two alternatives, overflow, and a difference using bit 63.
    for branches, expected in (
        ((8, 9), 7),
        ((8, 9, 10, 12), -1),
        ((8, 70), (1 << 63) | 3),
    ):
        pairs, plan = _tables(_fork(branches), (8, 64, 8), 2, 1)
        tag = int(pairs[11, 3])
        if tag < -1:
            assert 73**2 <= -tag < plan[10]
            words = pairs[-tag].view(np.uint32)
            tag = int(words[0]) | (int(words[1]) << 32)
        assert tag == expected

    # The extension row holds both alternatives, even when one is wide.
    for last in (10, 70):
        pairs, plan = _tables(_fork((8, 9, last)), (8, 64, 8), 2, 1)
        index = -int(pairs[11, 3])
        assert 73**2 <= index < plan[10]
        assert set(pairs[index].view("<u8").tolist()) == {7, 3 | (1 << (last - 7))}


def _check_device(device: torch.device) -> None:
    pytest.importorskip("triton")
    from flagquantum.qec._surgery.accelerators.triton_match import (
        _launch,
        _patterns,
        _project,
    )

    patterns = _patterns(device)
    assert len(set(map(tuple, patterns.T.cpu().tolist()))) == 105
    sources = torch.tensor(
        [7, 0, 9, -1, 3, 15, 11, 5, 4, -1, 1, 14, 6, 12, 2, 10],
        dtype=torch.int32,
        device=device,
    )
    detector_bytes = np.array(
        [[0x5A, 0xC3], [0x00, 0xFF], [0x12, 0x34], [0xA5, 0x81]],
        dtype=np.uint8,
    )
    projected = _project(torch.from_numpy(detector_bytes).to(device), sources)
    bits = np.unpackbits(detector_bytes, axis=1, bitorder="little")
    selected = np.zeros((len(bits), sources.numel()), dtype=np.uint8)
    valid = sources.cpu().numpy() >= 0
    selected[:, valid] = bits[:, sources.cpu().numpy()[valid]]
    expected = np.packbits(selected, axis=1, bitorder="little")
    np.testing.assert_array_equal(projected.cpu().numpy(), expected)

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

    # Cross the 256-slot boundary. Exercise a unique path, a boundary
    # endpoint, an empty record and an overflow on the wide launch.
    wide = DecodingGraph(
        264,
        1,
        (
            DecodingGraphEdge((0, 1), 0.1, (0,)),
            DecodingGraphEdge((263, 264), 0.1, (0,)),
        ),
    )
    records = [[3] + [0] * 32, [0] * 32 + [128], [0] * 33, [255] * 33]
    assert run(wide, (264,), records) == [1, 1, 0, -1]

    # Earlier label changes cancel only after replaying both carries.
    # Include an ordinary row to check that replay leaves it alone.
    rows = [[1, 8] + [0] * 8, [0] * 10]
    for branches in ((8, 9), (8, 70)):
        assert run(_fork(branches), (8, 64, 8), rows) == [0, 0]
        assert run(_fork(branches, conflict=True), (8, 64, 8), rows) == [-1, 0]
    # The third path may agree, or be the only one to disagree.
    for last in (10, 70):
        assert run(_fork((8, 9, last)), (8, 64, 8), rows) == [0, 0]
        conflict = _fork((last, 8, 9), conflict=True)
        assert run(conflict, (8, 64, 8), rows) == [-1, 0]
    assert run(_fork((8, 9, 10, 12)), (8, 64, 8), rows) == [-1, 0]

    # Three equal-cost pairings, each with unique shortest paths. The
    # first commit consumes one partner and leaves a different pair for
    # each incoming branch. Only the last pairing can change the answer.
    for conflict in (False, True):
        labels = {(0, 10), (8, 9)} if not conflict else {(0, 10)}
        graph = DecodingGraph(
            24,
            1,
            tuple(
                DecodingGraphEdge(pair, 0.1, (0,) if pair in labels else ())
                for pair in ((0, 8), (0, 9), (0, 10), (8, 9), (8, 10), (9, 10))
            )
            + (DecodingGraphEdge((23, 24), 0.1),),
        )
        assert run(graph, (8, 8, 8), [[1, 7, 0]]) == [-1 if conflict else 0]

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
    # Odd counts include a boundary endpoint. Fifteen still overflow.
    assert run(
        chain,
        (16,),
        [
            [255, 0],
            [255, 1],
            [255, 3],
            [255, 7],
            [255, 15],
            [255, 31],
            [255, 63],
            [255, 127],
            [1, 0],
        ],
    ) == [1, 1, 1, 1, 1, 1, 1, -1, 1]
    # A large first component forces replay of the whole row. The smaller
    # second component must use only its own slots, including odd counts.
    mixed = DecodingGraph(
        24,
        2,
        tuple(
            DecodingGraphEdge((i, i + 1), 0.01, (label,) if i == start else ())
            for label, start in enumerate((0, 12))
            for i in range(start, start + 11)
        )
        + (DecodingGraphEdge((11, 24), 0.01), DecodingGraphEdge((23, 24), 0.01)),
    )
    records = [
        list((((1 << n) - 1) << 12 | 511).to_bytes(3, "little")) for n in range(3, 13)
    ]
    assert run(mixed, (24,), records) == [3] * len(records)
    # Mix resolved, oversized and replayable records in one launch.
    # A late large component must replay from the start, retaining the
    # observable parity contributed by the earlier window.
    repeated = DecodingGraph(
        48,
        1,
        tuple(
            DecodingGraphEdge((i, 48), 0.1, (0,) if i == 0 else ()) for i in range(16)
        )
        + tuple(DecodingGraphEdge((i, i + 1), 0.1, ()) for i in range(32, 47)),
    )
    assert run(
        repeated,
        (16, 16, 16),
        [
            [1, 0, 0, 0, 255, 3],
            [0, 0, 0, 0, 255, 3],
            [1, 0, 0, 0, 255, 7],
            [1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 255, 1],
        ],
    ) == [1, 0, -1, 1, -1]
    # A ten-cycle has two equally cheap alternating matchings with
    # different observable parity, even across different final partners.
    cycle = DecodingGraph(
        16,
        1,
        tuple(
            DecodingGraphEdge((i, i + 1), 0.1, (0,) if i == 0 else ()) for i in range(9)
        )
        + (DecodingGraphEdge((0, 9), 0.1, ()),),
    )
    assert run(cycle, (16,), [[255, 3], [255, 1]]) == [-1, -1]
    # The two optimal twelve-cycle matchings have different partners
    # for slot 11 and disagree on parity. Neither one may be preferred.
    ring = DecodingGraph(
        16,
        1,
        tuple(
            DecodingGraphEdge((i, i + 1), 0.1, (0,) if i == 0 else ())
            for i in range(11)
        )
        + (DecodingGraphEdge((0, 11), 0.1),),
    )
    assert run(ring, (16,), [[255, 15], [255, 7]]) == [-1, -1]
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
    from flagquantum.qec._surgery.decoding.stream import _Stream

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
    from flagquantum.qec._surgery.accelerators.effect_lookup import _device_lookup
    from flagquantum.qec._surgery.accelerators.triton_match import _patterns

    class Interpreted(_TritonReplay):
        def _prepare(self) -> torch.device:
            self.patterns = _patterns(torch.device("cpu"))
            return torch.device("cpu")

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


@pytest.mark.parametrize("interpreter", [False, True])
def test_count_transfers_only_summary_and_retries(
    monkeypatch: pytest.MonkeyPatch, interpreter: bool
) -> None:
    if interpreter and os.getenv("TRITON_INTERPRET") != "1":
        pytest.skip("requires Triton interpreter")

    class CountReplay(_TritonReplay):
        def _prepare(self) -> torch.device:
            if interpreter:
                from flagquantum.qec._surgery.accelerators.triton_match import _patterns

                self.patterns = _patterns(torch.device("cpu"))
            return torch.device("cpu")

        def _match(self, data: torch.Tensor) -> torch.Tensor:
            if interpreter:
                return super()._match(data)
            return torch.tensor([0, 2, -1, 0], dtype=torch.int32)[: len(data)]

        def _retry(self, events: np.ndarray) -> np.ndarray:
            np.testing.assert_array_equal(events, [[5], [5]])
            return np.array([[0, 1], [0, 1]], dtype=np.uint8)

    graph = DecodingGraph(
        8,
        2,
        tuple(
            DecodingGraphEdge(edge.detectors, 0.1, (1,) if edge.observables else ())
            for edge in _square().edges
        ),
    )
    replay = CountReplay(graph, (8,), 2, 1)
    packed = torch.tensor([[0, 1], [3, 3], [5, 0], [0, 0]], dtype=torch.uint8)
    original = torch.Tensor.cpu
    downloads = []

    def track(tensor: torch.Tensor) -> torch.Tensor:
        downloads.append((tensor.dtype, tuple(tensor.shape)))
        return original(tensor)

    monkeypatch.setattr(torch.Tensor, "cpu", track)
    for size, baseline, expected in ((2, 0, 0), (4, 0, 1), (4, 1, 3)):
        downloads.clear()
        finish = replay.submit_count(
            packed[:size], baseline, pool=None, workers=1, defer=False
        )
        assert finish() == expected
        assert downloads == [(torch.int32, (2,))] + (
            [(torch.uint8, (1, 2))] if size == 4 else []
        )
    assert replay.device_counted == 8
    assert replay.resident_retries == 2


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize(("slots", "expected"), [(10, 945), (12, 10395)])
def test_each_pairing_can_win(slots: int, expected: int) -> None:
    """Force each matching to be the unique optimum on the active nodes."""
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    from flagquantum.qec._surgery.accelerators.triton_match import (
        _launch,
        _pairings,
        _patterns,
    )

    matches = list(_pairings(tuple(range(slots))))
    assert len(matches) == expected
    # All other edges carry a conflict flag so omitting a winner forces
    # an observable retry. Diagonal slots store the common component ID.
    tables = np.zeros((len(matches), 17, 17, 4), dtype=np.int32)
    tables[:, :, :, 0] = 2
    tables[:, :, :, 3] = 1
    diagonal = np.arange(17)
    tables[:, diagonal, diagonal, 3] = 0
    for table, match in zip(tables, matches, strict=True):
        for i, j in zip(match[::2], match[1::2], strict=True):
            table[i, j] = table[j, i] = (1, int(i == 0), 0, 0)
    device = torch.device("cuda")
    data = torch.tensor(
        [[255, (1 << (slots - 8)) - 1]], device=device, dtype=torch.uint8
    )
    plan = torch.tensor([2, 1, 1, 0, 16, 16, 0], device=device, dtype=torch.int32)
    patterns = _patterns(device)
    uploaded = torch.from_numpy(tables).to(device)
    results = torch.cat(
        [_launch(data, table, plan, patterns, 128) for table in uploaded]
    )
    assert results.tolist() == [1] * len(matches)


def _two_squares() -> DecodingGraph:
    return DecodingGraph(
        8,
        2,
        tuple(
            DecodingGraphEdge(
                (a + offset, b + offset), 0.1, (label,) if a == 0 and b == 1 else ()
            )
            for label, offset in enumerate((0, 4))
            for a, b in ((0, 1), (1, 2), (2, 3), (0, 3))
        )
        + tuple(DecodingGraphEdge((a, 8), 0.001) for a in (3, 7)),
    )


def _many_two_squares(rounds: int) -> DecodingGraph:
    """Repeat two independent four-detector squares in every detector round."""
    n = rounds * 8
    return DecodingGraph(
        n,
        2,
        tuple(
            DecodingGraphEdge(
                (base + a + offset, base + b + offset),
                0.1,
                (label,) if a == 0 and b == 1 else (),
            )
            for base in range(0, n, 8)
            for label, offset in enumerate((0, 4))
            for a, b in ((0, 1), (1, 2), (2, 3), (0, 3))
        )
        + tuple(
            DecodingGraphEdge((base + offset + 3, n), 0.001)
            for base in range(0, n, 8)
            for offset in (0, 4)
        ),
    )


def test_projection_aligns_and_remaps_component_rounds() -> None:
    from flagquantum.qec._surgery.accelerators.projection import _Projection

    keep = np.zeros(16, dtype=bool)
    keep[[0, 2, 9]] = True
    view = _Projection.build(keep, (8, 8))
    assert view.targets == {0: 0, 2: 1, 9: 8}
    assert view.window(0, 8, 16) == (0, 8, 16)
    assert view.sources.tolist() == [
        0,
        2,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        9,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
    ]
    with pytest.raises(ValueError, match="empty projected detector round"):
        _Projection.build(keep[:8], (8, 8))


def test_components_follow_physical_edges_and_requested_nodes() -> None:
    from flagquantum.qec._surgery.accelerators.projection import _components

    graph = _two_squares()
    np.testing.assert_array_equal(
        _components(graph, []),
        [False, False, False, False, True, True, True, True],
    )
    np.testing.assert_array_equal(_components(graph, [0]), [True] * 8)


def test_projected_tables_cover_disjoint_rounds() -> None:
    from flagquantum.qec._surgery.accelerators.projection import _Projection

    graph = _two_squares()
    keep = np.array([False] * 4 + [True] * 4)
    selected = _Projection.build(keep, (8,))
    other = _Projection.build(~keep, (8,))
    pairs, plan = _tables(graph, (8,), 2, 1, selected)
    assert pairs.shape == (45, 4)
    assert plan.tolist() == [1, 2, 1, 0, 8, 8, -1]
    with pytest.raises(_TableLimitError, match="memory limit"):
        _tables(graph, (8,), 2, 1, selected, limit=44)
    assert selected.sources.tolist() == [4, 5, 6, 7, -1, -1, -1, -1]
    covered = np.concatenate(
        (selected.sources[selected.sources >= 0], other.sources[other.sources >= 0])
    )
    np.testing.assert_array_equal(np.sort(covered), np.arange(8))


def test_table_limits_distinguish_budget_and_carry_span() -> None:
    graph = _two_squares()
    with pytest.raises(_TableLimitError, match="memory limit"):
        _tables(graph, (8,), 2, 1, limit=80)
    carry = DecodingGraph(
        80,
        1,
        (
            DecodingGraphEdge((0, 71), 0.1, (0,)),
            DecodingGraphEdge((71, 72), 0.1),
        ),
    )
    with pytest.raises(_TableLimitError, match="unsupported carry span"):
        _tables(carry, (8, 64, 8), 2, 1)


def test_table_errors_only_fall_back_for_two_observables_on_cuda() -> None:
    class HostReplay(_TritonReplay):
        def _prepare(self) -> torch.device:
            return torch.device("cpu")

    def too_large() -> tuple[np.ndarray, np.ndarray]:
        raise _TableLimitError("forced")

    with pytest.raises(_TableLimitError, match="forced"):
        HostReplay(_two_squares(), (8,), 2, 1)._upload(too_large)
    one_observable = HostReplay(_square(), (8,), 2, 1)
    one_observable.device = torch.device("cuda")
    with pytest.raises(_TableLimitError, match="forced"):
        one_observable._upload(too_large)


def test_split_tables_share_budget_and_reject_unreachable_other_view() -> None:
    class HostReplay(_TritonReplay):
        def _prepare(self) -> torch.device:
            return torch.device("cpu")

    graph = _two_squares()
    replay = HostReplay(graph, (8,), 2, 1)
    tables = replay._split_tables()
    assert tables.other is not None
    assert tables.count_mask is not None
    assert tables.retry_mask == bytes([240])
    assert tables.sources is not None and tables.other.sources is not None
    np.testing.assert_array_equal(
        tables.sources[tables.sources >= 0].cpu().numpy(), np.arange(4, 8)
    )
    np.testing.assert_array_equal(
        tables.other.sources[tables.other.sources >= 0].cpu().numpy(), np.arange(4)
    )
    covered = np.concatenate(
        (
            tables.sources[tables.sources >= 0].cpu().numpy(),
            tables.other.sources[tables.other.sources >= 0].cpu().numpy(),
        )
    )
    np.testing.assert_array_equal(np.sort(covered), np.arange(8))

    limits: list[int] = []
    original = _tables
    from flagquantum.qec._surgery.accelerators.projection import _Projection

    def tracked(
        graph: DecodingGraph,
        widths: tuple[int, ...],
        window: int,
        commit: int,
        view: _Projection | None = None,
        *,
        limit: int = 4_000_000,
    ) -> tuple[np.ndarray, np.ndarray]:
        limits.append(limit)
        return original(graph, widths, window, commit, view, limit=limit)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            "flagquantum.qec._surgery.accelerators.matching._tables", tracked
        )
        replay._split_tables()
    assert len(limits) == 2
    assert limits[0] == 4_000_000
    assert 0 < limits[1] == 4_000_000 - tables.other.pairs.numel() // 4

    closed = DecodingGraph(
        8, 2, tuple(edge for edge in graph.edges if edge.detectors != (3, 8))
    )
    with pytest.raises(ValueError, match="unreachable projected detector"):
        HostReplay(closed, (8,), 2, 1)._split_tables()


def test_count_mask_tracks_components_across_windows() -> None:
    from flagquantum.qec._surgery.accelerators.matching import _count_mask

    graph = _two_squares()
    np.testing.assert_array_equal(
        _count_mask(graph, *_tables(graph, (8,), 2, 1)), [240]
    )
    # A detector that cannot reach the boundary cannot be discarded.
    closed = DecodingGraph(8, 2, tuple(e for e in graph.edges if e.detectors != (3, 8)))
    assert _count_mask(closed, *_tables(closed, (8,), 2, 1)) is None

    # Follow the carry chain back from a label in the final window.
    chain = DecodingGraph(
        24,
        2,
        tuple(
            DecodingGraphEdge((i, 24), 0.01, (1,) if i == 16 else ()) for i in range(24)
        )
        + (DecodingGraphEdge((0, 8), 0.1), DecodingGraphEdge((8, 16), 0.1)),
    )
    np.testing.assert_array_equal(
        _count_mask(chain, *_tables(chain, (8, 8, 8), 2, 1)), [1, 1, 1]
    )


@pytest.mark.gpu
@pytest.mark.triton
def test_count_projection_preserves_native_retries_and_full_decode() -> None:
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    graph = _two_squares()
    replay = _TritonReplay(graph, (8,), 2, 1)
    other = _TritonReplay(graph, (8,), 2, 1)
    assert replay.count_mask is other.count_mask
    assert replay.retry_mask.tolist() == [240]
    assert not replay.retry_mask.flags.writeable
    assert replay.count_mask is not None and replay.count_mask.tolist() == [240]
    events = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    expected = replay._retry(events)
    full, retries = replay.decode(events)
    np.testing.assert_array_equal(full, expected)

    seen = []

    class Checked(_TritonReplay):
        def _retry(self, rows: np.ndarray, *, count_only: bool = False) -> np.ndarray:
            assert count_only
            seen.extend(rows[:, 0].tolist())
            return super()._retry(rows, count_only=count_only)

    counter = Checked(graph, (8,), 2, 1)
    packed = torch.from_numpy(np.column_stack((events, events))).cuda()
    for baseline in (0, 1):
        finish = counter.submit_count(
            packed, baseline, pool=None, workers=1, defer=False
        )
        assert finish() == np.count_nonzero(
            expected[:, 1] ^ ((events[:, 0] >> 1) & 1) ^ baseline
        )
    assert 0 < counter.fallback < 2 * retries
    assert 5 not in seen and 85 in seen
    np.testing.assert_array_equal(
        packed.cpu().numpy(), np.column_stack((events, events))
    )


@pytest.mark.gpu
@pytest.mark.triton
def test_split_tables_match_native_full_decode_and_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.qec._surgery.accelerators import matching as accelerator
    from flagquantum.qec._surgery.cache.pair_cache import _PairCache

    monkeypatch.setattr(accelerator, "_pair_tables", _PairCache())

    def too_large() -> tuple[np.ndarray, np.ndarray]:
        raise accelerator._TableLimitError("forced split")

    graph = _two_squares()
    replay = _TritonReplay(graph, (8,), 2, 1, host_tables=too_large)
    assert replay._views is not None and replay._views.other is not None
    events = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    expected = replay._retry(events)
    actual, _ = replay.decode(events)
    np.testing.assert_array_equal(actual, expected)
    packed = torch.from_numpy(
        np.column_stack((events, ((np.arange(len(events)) & 1) << 1).astype(np.uint8)))
    ).cuda()
    for baseline in (0, 1):
        count = replay.submit_count(
            packed, baseline, pool=None, workers=1, defer=False
        )()
        assert count == np.count_nonzero(
            expected[:, 1] ^ ((np.arange(len(events)) & 1) ^ baseline)
        )
    assert replay._decisions is None


@pytest.mark.gpu
@pytest.mark.triton
def test_split_count_reuses_512_byte_decision_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FQ_SURGERY_CACHE_DIR", raising=False)
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.qec._surgery.accelerators import matching as accelerator
    from flagquantum.qec._surgery.cache.pair_cache import _decision_tables, _PairCache

    _decision_tables.clear()
    monkeypatch.setattr(accelerator, "_pair_tables", _PairCache())

    def too_large() -> tuple[np.ndarray, np.ndarray]:
        raise accelerator._TableLimitError("forced split")

    widths = (8,) * 512
    graph = _many_two_squares(len(widths))
    replay = _TritonReplay(graph, widths, 2, 1, host_tables=too_large)
    assert replay._views is not None
    packed = torch.full((4096, 513), 80, dtype=torch.uint8, device="cuda")
    packed[:, -1] = 0
    reference = replay._retry(np.full((2, 512), 80, dtype=np.uint8), count_only=True)[
        0, 1
    ]

    finish = replay.submit_count(packed, 0, pool=None, workers=1, defer=False)
    assert finish() == 4096 * int(reference)
    assert replay.fallback == 4096

    def reused_tables() -> tuple[np.ndarray, np.ndarray]:
        raise AssertionError("shared tables were not reused")

    fresh = _TritonReplay(graph, widths, 2, 1, host_tables=reused_tables)
    finish = fresh.submit_count(packed, 0, pool=None, workers=1, defer=False)
    assert finish() == 4096 * int(reference)
    assert fresh.fallback == 0
    assert fresh._decisions is replay._decisions
    assert replay._decisions is not None
    assert replay._decisions.width == 512
    finish = replay.submit_count(packed, 0, pool=None, workers=1, defer=False)
    assert finish() == 4096 * int(reference)
    assert replay.fallback == 4096


def test_native_count_retries_preserve_target_and_single_shot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    monkeypatch.setattr(_TritonReplay, "_prepare", lambda self: torch.device("cpu"))
    replay = _TritonReplay(_two_squares(), (8,), 2, 1)
    replay.retry_mask = np.array([240], dtype=np.uint8)
    events = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    original = events.copy()
    expected = replay._retry(events)
    assert expected[3, 0] == 1
    with ThreadPoolExecutor(max_workers=3) as pool:
        for defer in (False, True):
            counts = replay._schedule_retry(
                events, 256, pool, 3, defer, count_only=True
            )()
            np.testing.assert_array_equal(counts[:, 1], expected[:, 1])
            assert not counts[:, 0].any()
            full = replay._schedule_retry(events, 256, pool, 3, defer)()
            np.testing.assert_array_equal(full, expected)
    # A real single shot keeps both components. A singleton retry from a
    # larger batch uses two copies to retain native multi-shot semantics.
    one = events[3:4]
    single = replay._schedule_retry(one, 1, None, 1, False, count_only=True)()
    np.testing.assert_array_equal(single, replay._retry(one))
    padded = replay._schedule_retry(one, 2, None, 1, False, count_only=True)()
    np.testing.assert_array_equal(padded, np.zeros((2, 2), dtype=np.uint8))
    np.testing.assert_array_equal(events, original)


@pytest.mark.gpu
@pytest.mark.triton
def test_decision_table_compares_full_rows_and_isolates_streams() -> None:
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    from flagquantum.qec._surgery.accelerators.triton_decisions import _Decisions

    # Force every key to collide. The last writer must publish a whole
    # entry, including the last byte of a non-power-of-two detector row.
    keys = torch.tensor(
        [[0, 0, 0], [1, 2, 3], [1, 2, 4], [1, 2, 4]], device="cuda", dtype=torch.uint8
    )
    table = _Decisions(keys, slots=1)
    raw = torch.tensor([-1, -1, -1, 0], device="cuda", dtype=torch.int32)
    table.lookup(keys, raw)
    assert raw.tolist() == [-1, -1, -1, 0]
    rows = np.array([[1, 2, 3, 3], [1, 2, 132, 0]], dtype=np.uint8)
    mask = np.array([255, 255, 127], dtype=np.uint8)
    table.remember(rows, mask, np.array([0, 1], dtype=np.uint8))
    table.lookup(keys, raw)
    assert raw.tolist() == [-1, -1, 2, 0]
    with torch.cuda.stream(torch.cuda.Stream()):
        other = torch.full_like(raw, -1)
        table.lookup(keys, other)
        assert other.tolist() == [-1] * 4
        table.remember(rows[:1], mask, np.array([0], dtype=np.uint8))
    raw.fill_(-1)
    table.lookup(keys, raw)
    assert raw.tolist() == [-1, -1, 2, 2]
    table.remember(rows[:1], mask, np.array([0], dtype=np.uint8))
    raw.fill_(-1)
    table.lookup(keys, raw)
    assert raw.tolist() == [-1, 0, -1, -1]


@pytest.mark.gpu
@pytest.mark.triton
def test_count_reuses_native_bit_without_reusing_actual_or_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.experimental import qec
    from flagquantum.qec._surgery.cache.pair_cache import _decision_tables

    monkeypatch.delenv("FQ_SURGERY_CACHE_DIR", raising=False)
    _decision_tables.clear()
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    replay = _TritonReplay(_two_squares(), (8,), 2, 1)
    packed = torch.zeros((4096, 2), dtype=torch.uint8, device="cuda")
    packed[:, 0] = 85
    expected = int(replay._retry(np.array([[85], [85]], dtype=np.uint8))[0, 1])

    def count(baseline: int) -> int:
        return replay.submit_count(
            packed, baseline, pool=None, workers=1, defer=False
        )()

    assert count(0) == 4096 * expected
    assert replay.fallback == 4096
    packed[:, 0] = 80
    packed[:, 1] = 2
    assert count(0) == 4096 * (1 - expected)
    assert count(1) == 4096 * expected
    assert replay.fallback == 4096 and replay.device_counted == 8192
    # A fresh matcher attaches the shared table lazily.
    fresh = _TritonReplay(_two_squares(), (8,), 2, 1)
    assert fresh._decisions is None
    assert fresh.pairs is replay.pairs
    assert fresh.submit_count(
        packed, 0, pool=None, workers=1, defer=False
    )() == 4096 * (1 - expected)
    assert fresh.fallback == 0 and fresh._decisions is replay._decisions
    info = qec.surgery_cache_info()
    assert info["decision_tables"]["bytes"] == 32768 * 6
    data = packed[:, :1].contiguous()
    changed = _TritonReplay(_square(), (8,), 2, 1)
    assert changed._decision_table(data, create=False) is None
    with torch.cuda.stream(torch.cuda.Stream()):
        other = _TritonReplay(_two_squares(), (8,), 2, 1)
        assert other._decision_table(data, create=False) is None
    qec.invalidate_surgery_cache(version=info["version"])
    assert qec.surgery_cache_info()["decision_tables"]["entries"] == 0
    cold = _TritonReplay(_two_squares(), (8,), 2, 1)
    assert cold.submit_count(packed, 0, pool=None, workers=1, defer=False)() == 4096 * (
        1 - expected
    )
    assert cold.fallback == 4096
    assert cold._decisions is not replay._decisions
    single = replay.submit_count(packed[:1], 0, pool=None, workers=1, defer=False)
    single()
    assert replay.fallback == 4097


@pytest.mark.triton
def test_single_cut_skips_tie_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("triton")
    from flagquantum.qec._surgery.accelerators import triton_match

    calls: list[str] = []

    class Kernel:
        def __init__(self, name: str) -> None:
            self.name = name

        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            return lambda *args, **kwargs: calls.append(self.name)

    monkeypatch.setattr(triton_match, "_match_rows", Kernel("match"))
    monkeypatch.setattr(triton_match, "_replay_ties", Kernel("ties"))
    data = torch.zeros((1, 1), dtype=torch.uint8)
    for cuts in (1, 2):
        calls.clear()
        plan = torch.empty(3 + 4 * cuts, dtype=torch.int32)
        triton_match._launch(data, data, plan, data, 128)
        assert calls == ["match", "match"] + (["ties"] if cuts > 1 else [])


def test_triangle_retains_components_and_relocates_wide_ties() -> None:
    from flagquantum.qec._surgery.accelerators.matching import _triangle

    square = np.arange(18 * 4, dtype=np.int32).reshape(18, 4)
    square[1, 3], square[2, 3], square[3, 3] = -16, -17, -1
    packed = _triangle(square, 4)
    assert packed.shape == (12, 4)
    for j in range(4):
        for i in range(j + 1):
            row = packed[j * (j + 1) // 2 + i]
            source = square[i * 4 + j]
            np.testing.assert_array_equal(row[:3], source[:3])
            if source[3] < -1:
                np.testing.assert_array_equal(packed[-row[3]], square[-source[3]])
            else:
                assert row[3] == source[3]


@pytest.mark.gpu
@pytest.mark.triton
def test_fourteen_slot_outer_partners_and_conflicting_optima() -> None:
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    from flagquantum.qec._surgery.accelerators.triton_match import _launch, _patterns

    device = torch.device("cuda")
    patterns = _patterns(device)
    data = torch.tensor([[255, 63]], dtype=torch.uint8, device=device)
    plan = torch.tensor([2, 1, 1, 0, 16, 16, 0], dtype=torch.int32, device=device)
    for partner in range(13):
        table = np.zeros((17, 17, 4), dtype=np.int32)
        table[:, :, 0] = 8
        remaining = [i for i in range(13) if i != partner]
        for a, b in zip(remaining[:6], remaining[6:], strict=True):
            table[a, b] = table[b, a] = (1, 0, 0, 0)
        table[partner, 13] = table[13, partner] = (1, 1, 0, 0)
        assert (
            _launch(
                data, torch.from_numpy(table).to(device), plan, patterns, 128
            ).item()
            == 1
        )
    # Two alternating minimum matchings on a cycle disagree on the frame.
    table[:, :, 0] = 8
    table[:, :, 1] = 0
    for i in range(14):
        j = (i + 1) % 14
        table[i, j] = table[j, i] = (1, int(i == 0), 0, 0)
    assert (
        _launch(data, torch.from_numpy(table).to(device), plan, patterns, 128).item()
        == -1
    )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("defects", [11, 12, 13])
def test_streaming_cycle_tie_replay(defects: int) -> None:
    """Follow both optimal frames through a second cut, within the replay limit."""
    if not torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires CUDA or ROCm")
    pytest.importorskip("triton")
    from flagquantum.qec._surgery.accelerators.triton_match import _launch, _patterns

    device = torch.device("cuda")
    patterns = _patterns(device)
    data = torch.tensor(
        [[255, (1 << (defects - 8)) - 1, 0]], dtype=torch.uint8, device=device
    )
    plan = torch.tensor(
        [3, 1, 2, 0, 16, 16, 0, 16, 24, 24, 17 * 17],
        dtype=torch.int32,
        device=device,
    )
    first = np.zeros((17, 17, 4), dtype=np.int32)
    first[:, :, 0] = 8
    nodes = list(range(defects))
    if defects % 2:
        nodes.append(16)
    # The two alternating cycle matchings differ by a detector toggle.
    for i, j in zip(nodes, nodes[1:] + nodes[:1], strict=True):
        first[i, j] = first[j, i] = (1, 2 if i == 0 else 0, 0, 0)
    second = np.zeros((9, 9, 4), dtype=np.int32)
    for flip in (0, 1):
        second[0, 8] = second[8, 0] = (1, flip, 0, 0)
        pairs = np.vstack((first.reshape(-1, 4), second.reshape(-1, 4)))
        result = _launch(data, torch.from_numpy(pairs).to(device), plan, patterns, 128)
        assert result.item() == (0 if defects <= 12 and not flip else -1)
