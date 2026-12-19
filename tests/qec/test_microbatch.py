"""Ordered triangular substitution, nonblocking completion and request isolation."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.decoders import _microbatch as mb
from flagquantum.qec.decoders import _osd_cuda as gpu
from flagquantum.qec.dem import DemError, DetectorErrorModel

pytestmark = pytest.mark.unit
cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not Path(gpu.__file__).with_name("_osd_kernels.so").exists(),
    reason="requires CUDA OSD extension",
)


def test_configuration() -> None:
    plan = bp.prepare_bp(DetectorErrorModel(1, 0))
    for capacities in ((), (0,), (2, -1)):
        with pytest.raises(ValueError):
            mb.MicroBatcher(plan, capacities=capacities)
    for delay in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mb.MicroBatcher(plan, max_wait_ms=delay)
    with pytest.raises(ValueError, match="largest"):
        mb.MicroBatcher(plan, max_rows=1)
    with pytest.raises(CapabilityError, match="CUDA"):
        mb.MicroBatcher(plan)


class _FakeTicket:
    def __init__(self, rows: torch.Tensor) -> None:
        self.rows = rows.clone()
        self.done = False

    def ready(self) -> bool:
        return self.done

    def _collect(self) -> tuple[mb.HostBatch, torch.Tensor]:
        n = len(self.rows)
        ok = torch.ones(n, dtype=torch.bool)
        return mb.HostBatch(self.rows, ok, ok.int(), ~ok, ok), torch.zeros(
            n, dtype=torch.uint8
        )


class _FakePipe:
    def __init__(self, plan: bp.BPPlan, n: int, depth: int) -> None:
        self.jobs: list[_FakeTicket] = []

    def submit(self, rows: torch.Tensor) -> _FakeTicket:
        job = _FakeTicket(rows)
        self.jobs.append(job)
        return job

    def close(self) -> None:
        pass


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> bp.BPPlan:
    monkeypatch.setattr(mb, "_validate", lambda *args: None)
    monkeypatch.setattr(mb, "CudaPipeline", _FakePipe)
    return bp.prepare_bp(DetectorErrorModel(2, 0))


def test_slow_lane_does_not_block_fast_lane(host: bp.BPPlan) -> None:
    q = mb.MicroBatcher(host, capacities=(2, 4), max_rows=8, max_wait_ms=0)
    rows = torch.ones(4, 2, dtype=torch.bool)
    assert q.submit(rows) == 0
    assert q.submit(rows[:2]) == 1
    rows.zero_()
    assert not q.poll()
    large, small = q._lanes
    assert isinstance(small.ticket, _FakeTicket) and isinstance(
        large.ticket, _FakeTicket
    )
    small.ticket.done = True
    done = q.poll()
    assert (
        len(done) == 1 and done[0].request_id == 1 and done[0].batch.predictions.all()
    )
    assert q.outstanding_rows == 4
    assert q.submit(rows) == 2
    with pytest.raises(BufferError):
        q.submit(rows[:1])
    assert not q.poll()
    large.ticket.done = True
    assert q.poll()[0].request_id == 0
    assert isinstance(large.ticket, _FakeTicket)
    large.ticket.done = True
    assert not q.drain()[0].batch.predictions.any()
    assert q.outstanding_rows == 0
    q.close()
    with pytest.raises(RuntimeError, match="closed"):
        q.submit(rows)


def test_deadline_fill_and_padding(host: bp.BPPlan) -> None:
    with patch.object(mb, "time") as timer:
        timer.monotonic.return_value = 1.0
        q = mb.MicroBatcher(host, capacities=(2, 4), max_wait_ms=10)
        row = torch.ones(1, 2, dtype=torch.bool)
        for bad in (row.float(), row[:0], row.expand(5, 2), row[:, 0]):
            with pytest.raises(ValueError):
                q.submit(bad)
        q.submit(row)
        assert not q.poll() and all(lane.ticket is None for lane in q._lanes)
        timer.monotonic.return_value = 1.011
        q.poll()
        ticket = q._lanes[1].ticket
        assert isinstance(ticket, _FakeTicket)
        assert not ticket.rows[1:].any()
        ticket.done = True
        result = q.poll()[0]
        assert (
            result.wait_ms == pytest.approx(11)
            and result.used == 1
            and result.capacity == 2
        )
        assert result.batch.predictions.shape == (1, 2)
        q.submit(row)
        q.submit(~row)
        q.poll()
        ticket = q._lanes[1].ticket
        assert isinstance(ticket, _FakeTicket)
        ticket.done = True
        a, b = q.drain()
        assert a.batch.predictions.all() and not b.batch.predictions.any()
        assert a.wait_ms == b.wait_ms == 0
        q.close()


@cuda
@pytest.mark.parametrize("d,rank", [(512, 512), (513, 513), (529, 517), (1025, 1021)])
def test_panel_against_scalar(d: int, rank: int) -> None:
    # Non-diagonal pivots force dependencies within and across 16-row panels.
    errors = [DemError(0.1, (i,)) for i in range(rank)]
    errors.extend(DemError(0.2, (i, i + 1)) for i in range(rank - 1))
    errors.extend(DemError(0.3, tuple(range(i, i + 7))) for i in range(0, rank - 7, 13))
    p = bp.prepare_bp(
        DetectorErrorModel(d, 0, tuple(errors)), device="cuda", kernel="native"
    )
    rng = torch.Generator().manual_seed(rank)
    b = torch.randint(2, (6, d), dtype=torch.bool, generator=rng)
    b[:, rank:] = False
    post = torch.randint(-2, 3, (6, len(errors)), generator=rng).double()
    post[0].fill_(1)
    post[1] = torch.tensor([len(c) for c in p._graph.columns])
    expected = []
    for bits, values in zip(b, post, strict=True):
        syndrome = sum(1 << k for k in bits.nonzero().flatten().tolist())
        chosen = bp._column_osd(p._graph, syndrome, values.tolist())
        expected.append([bool(chosen & (1 << k)) for k in range(len(errors))])
    for _ in range(3):
        mask, status = gpu.solve(p, b.cuda(), post.cuda())
        assert not status.any() and mask.tolist() == expected


@cuda
def test_per_request_error_isolation() -> None:
    model = DetectorErrorModel(2, 0, (DemError(0.1, (0, 1)),))
    p = bp.prepare_bp(
        model, device="cuda", kernel="native", fuse_checks=True, max_iterations=1
    )
    valid = torch.zeros((1, 2), dtype=torch.bool)
    with mb.MicroBatcher(p, capacities=(4,)) as q:
        q.submit(valid)
        q.submit(torch.tensor([[True, False]]))
        q.submit(valid)
        a, b, c = q.drain()
        assert a.batch.valid.all() and c.batch.valid.all()
        assert b.status.tolist() == [2] and not b.batch.valid.any()
        assert all(v.used == 3 for v in (a, b, c))
        q.submit(valid)
        assert q.drain()[0].batch.valid.all()


def test_collect_before_refill_avoids_partial_replay(host: bp.BPPlan) -> None:
    q = mb.MicroBatcher(host, capacities=(4,), max_rows=5, max_wait_ms=0)
    row = torch.ones((1, 2), dtype=torch.bool)
    for _ in range(5):
        q.submit(row)
    q.dispatch()
    first = q._lanes[0].ticket
    assert isinstance(first, _FakeTicket)
    first.done = True
    assert len(q.collect_ready()) == 4
    assert q.outstanding_rows == 1
    q.submit(row.expand(3, 2))
    q.dispatch()
    second = q._lanes[0].ticket
    assert isinstance(second, _FakeTicket) and second.rows.all()
    second.done = True
    assert [r.used for r in q.drain()] == [4, 4]
    q.close()


def test_feedback_per_replay_and_recovery(host: bp.BPPlan) -> None:
    for bad in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="latency"):
            mb.MicroBatcher(host, target_ms=bad)
    with patch.object(mb, "time") as timer:
        timer.monotonic.return_value = 1.0
        q = mb.MicroBatcher(host, capacities=(2,), max_rows=6, target_ms=10)
        row = torch.zeros(1, 2, dtype=torch.bool)
        for _ in range(6):
            q.submit(row)
        q.dispatch()

        def finish(now: float) -> None:
            ticket = q._lanes[0].ticket
            assert isinstance(ticket, _FakeTicket)
            ticket.done = True
            timer.monotonic.return_value = now
            assert len(q.collect_ready()) == 2

        finish(1.02)
        assert q.admission_limit == q.outstanding_rows == 4
        with pytest.raises(BufferError):
            q.submit(row)
        q.dispatch()
        finish(1.03)
        assert q.admission_limit == 2
        q.dispatch()
        finish(1.04)
        assert q.outstanding_rows == 0 and q.admission_limit == 2
        for i in range(40):
            q.submit(row)
            q.submit(row)
            q.dispatch()
            finish(1.04 + (i + 1) * 0.001)
            assert q.admission_limit == min(6, 2 + (i + 1) // 8)
        q.close()


@cuda
def test_wide_descriptor_preserves_high_bit_after_first_panel() -> None:
    # Detector 65536 aliases zero when truncated. The two columns are
    # independent and the last pivot needs the wide reconstruction path.
    cols = [DemError(0.1, (0,))] * 8192
    cols.append(DemError(0.1, (1, 2, 65535, 65536)))
    plan = bp.prepare_bp(
        DetectorErrorModel(65537, 0, tuple(cols)), kernel="native", device="cuda"
    )
    rows = torch.zeros((1, 65537), dtype=torch.bool, device="cuda")
    rows[0, [1, 2, 65535, 65536]] = True
    beliefs = torch.ones((1, len(cols)), device="cuda")
    mask, status = gpu.solve(plan, rows, beliefs)
    assert not status.any()
    assert mask[0].nonzero().flatten().tolist() == [8192]


@cuda
@pytest.mark.parametrize("force_retry", [False, True])
def test_hybrid_chain_and_isolated_retry(force_retry: bool) -> None:
    # Consecutive detectors in this chain live in separate packed words.
    # Row zero must XOR 17 published pivots before its final singleton.
    ids = [i * 32 for i in range(17)] + [65536]
    cols = [DemError(0.1, (a, b)) for a, b in zip(ids[:-1], ids[1:], strict=True)]
    cols.append(DemError(0.1, (ids[-1],)))
    cols.extend([cols[-1]] * (8193 - len(cols)))
    plan = bp.prepare_bp(
        DetectorErrorModel(65537, 0, tuple(cols)),
        kernel="native",
        fuse_checks=True,
        device="cuda",
    )
    rows = torch.zeros((2, 65537), dtype=torch.bool, device="cuda")
    rows[0, 0] = True
    rows[1, 65536] = True
    beliefs = torch.ones((2, len(cols)), device="cuda")
    # Reversing the order leaves no initial conflicts on shot one.
    beliefs[1, :18] = torch.arange(2, 20, device="cuda")
    original = gpu._hybrid
    counters = []

    def observe(
        p: bp.BPPlan,
        rhs: torch.Tensor,
        hard: torch.Tensor,
        rank: torch.Tensor,
        order: torch.Tensor,
        packed: torch.Tensor,
        owners: torch.Tensor,
        leads: torch.Tensor,
        capacity: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result = original(
            p,
            rhs,
            hard,
            rank,
            order,
            packed,
            owners,
            leads,
            0 if force_retry else capacity,
        )
        counters.append(result)
        return result

    with patch.object(gpu, "_hybrid", observe):
        mask, status = gpu.solve(plan, rows, beliefs)
    assert not status.any()
    assert mask[0].nonzero().flatten().tolist() == list(range(18))
    assert mask[1].nonzero().flatten().tolist() == [17]
    [(contested, dense)] = counters
    assert contested.tolist() == [1, 0]
    assert dense.tolist() == [1, 0]


@cuda
@pytest.mark.parametrize("d", [35904, 50616, 68880, 226920])
def test_paged_chain_sparse_search_and_exact_capacity(d: int) -> None:
    # Exactly 18 nonempty pages, with holes and a partial final page.
    ids = [i * 1024 for i in range(17)] + [d - 1]
    cols = [DemError(0.1, (a, b)) for a, b in zip(ids[:-1], ids[1:], strict=True)]
    cols.extend([DemError(0.1, (d - 1,))] * (8193 - len(cols)))
    plan = bp.prepare_bp(
        DetectorErrorModel(d, 0, tuple(cols)),
        kernel="native",
        fuse_checks=True,
        device="cuda",
    )
    rows = torch.zeros((2, d), dtype=torch.bool, device="cuda")
    rows[0, 0] = True
    rows[1, -1] = True
    beliefs = torch.ones((2, len(cols)), device="cuda")
    beliefs[1, :18] = torch.arange(2, 20, device="cuda")
    with patch.object(gpu, "_page_capacity", return_value=18):
        mask, status = gpu.solve_paged(plan, rows, beliefs)
    assert status.tolist() == [0, 0]
    assert mask[0].nonzero().flatten().tolist() == list(range(18))
    assert mask[1].nonzero().flatten().tolist() == [17]
    with patch.object(gpu, "_page_capacity", return_value=17):
        _, status = gpu.solve_paged(plan, rows, beliefs)
    assert status.tolist() == [gpu.PAGE_OVERFLOW, 0]


def test_pack_keeps_oldest_and_avoids_fragmentation(host: bp.BPPlan) -> None:
    q = mb.MicroBatcher(host, capacities=(4,), max_rows=8)
    row = torch.zeros((1, 2), dtype=torch.bool)
    for n in (1, 1, 3, 3):
        q.submit(row.expand(n, 2))
    for ids in ([0, 2], [1, 3]):
        q.dispatch()
        ticket = q._lanes[0].ticket
        assert isinstance(ticket, _FakeTicket)
        ticket.done = True
        assert [v.request_id for v in q.collect_ready()] == ids
    q.close()
