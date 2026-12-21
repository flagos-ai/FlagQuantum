from __future__ import annotations

import json

import pytest
import torch

from flagquantum.runtime.executors.mps import metadata_transport

pytestmark = pytest.mark.unit


def test_all_gather_json_uses_variable_length_tensor_payloads(monkeypatch):
    local = {"rank": 0, "records": []}
    remote = {"rank": 1, "records": [{"bond": 2, "discarded_weight": 0.125}]}
    local_bytes = json.dumps(local, separators=(",", ":"), sort_keys=True).encode()
    remote_bytes = json.dumps(remote, separators=(",", ":"), sort_keys=True).encode()

    monkeypatch.setattr(metadata_transport.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(metadata_transport.dist, "get_world_size", lambda: 2)

    def fake_all_gather(outputs, value):
        if value.dtype == torch.int64:
            outputs[0].fill_(len(local_bytes))
            outputs[1].fill_(len(remote_bytes))
            return
        outputs[0].copy_(value)
        outputs[1].zero_()
        outputs[1][: len(remote_bytes)] = torch.tensor(
            list(remote_bytes), dtype=torch.uint8
        )

    monkeypatch.setattr(metadata_transport.dist, "all_gather", fake_all_gather)

    assert metadata_transport.all_gather_json(local) == (local, remote)


def test_collective_device_resolves_nccl_device_through_platform(monkeypatch):
    monkeypatch.setattr(metadata_transport.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(
        metadata_transport,
        "resolve_platform_device",
        lambda device: torch.device("cuda:3"),
    )

    assert metadata_transport._collective_device() == torch.device("cuda", 3)


@pytest.mark.parametrize("inference", [True, False])
def test_json_padding_and_unicode(monkeypatch, inference):
    payload = ["量子", "a" * 16384, "\x00"]
    monkeypatch.setattr(metadata_transport.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(metadata_transport.dist, "get_world_size", lambda: 2)

    def gather(outputs, value):
        outputs[0].copy_(value)
        if value.dtype == torch.int64:
            outputs[1].fill_(4)
        else:
            outputs[1].fill_(255)
            outputs[1][:4].copy_(
                torch.frombuffer(bytearray(b"null"), dtype=torch.uint8)
            )

    monkeypatch.setattr(metadata_transport.dist, "all_gather", gather)
    with torch.inference_mode(inference):
        assert metadata_transport.all_gather_json(payload) == (payload, None)


@pytest.mark.parametrize("modern", [False, True])
@pytest.mark.parametrize("inference", [False, True])
def test_contiguous_reports_match_list_gather(
    monkeypatch: pytest.MonkeyPatch, inference: bool, modern: bool
) -> None:
    peers = [{"rank": 0, "records": []}, {"rank": 1, "label": "λ" * 5000}, None]
    encoded = [
        bytearray(json.dumps(peer, separators=(",", ":"), sort_keys=True).encode())
        for peer in peers
    ]
    calls = []
    monkeypatch.setattr(metadata_transport.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(metadata_transport.dist, "get_world_size", lambda: len(peers))

    def gather(output: torch.Tensor, value: torch.Tensor) -> None:
        assert output.ndim == value.ndim == 1
        assert output.is_contiguous() and value.is_contiguous()
        assert output.dtype == value.dtype
        assert output.numel() == value.numel() * len(peers)
        calls.append(value.dtype)
        for row, payload in zip(output.view(len(peers), -1), encoded, strict=True):
            if value.dtype == torch.int64:
                row.fill_(len(payload))
            else:
                row.fill_(255)
                row[: len(payload)].copy_(torch.frombuffer(payload, dtype=torch.uint8))

    monkeypatch.setattr(
        metadata_transport.dist,
        "all_gather_single",
        gather if modern else None,
        raising=False,
    )
    if not modern:
        monkeypatch.setattr(
            metadata_transport.dist, "all_gather_into_tensor", gather, raising=False
        )
    with torch.inference_mode(inference):
        assert metadata_transport.all_gather_json(peers[0], contiguous=True) == tuple(
            peers
        )
    assert calls == [torch.int64, torch.uint8]


@pytest.mark.parametrize("contiguous", [False, True])
def test_packed_metric_bits_survive_transport(
    monkeypatch: pytest.MonkeyPatch, contiguous: bool
) -> None:
    packed = torch.cat(
        (
            torch.tensor([2**54 + 3, 19, 31], dtype=torch.int64),
            torch.tensor([1e-18, 0.875, 1.25], dtype=torch.float64).view(torch.int64),
        )
    )
    table = packed.new_empty((2, packed.numel()))

    def flat(output: torch.Tensor, value: torch.Tensor) -> None:
        output.copy_(value.repeat(2))

    def rows(outputs: list[torch.Tensor], value: torch.Tensor) -> None:
        for row in outputs:
            row.copy_(value)

    monkeypatch.setattr(
        metadata_transport.dist, "all_gather_single", flat, raising=False
    )
    monkeypatch.setattr(metadata_transport.dist, "all_gather", rows)
    metadata_transport._gather_metadata_rows(table, packed, contiguous=contiguous)
    assert torch.equal(table, packed.expand(2, -1))


@pytest.mark.parametrize("contiguous", [True, False])
@pytest.mark.parametrize("capacity", [8, 16, 512])
@pytest.mark.parametrize("local_rank", [0, 1, 2])
def test_fused_report_partial_and_exact_prefix(
    monkeypatch, capacity, local_rank, contiguous
):
    import struct

    peers = ["123456", None, {"records": ["λ" * 19, "\x00", 0.0, 1e-16]}]
    payloads = [
        json.dumps(v, sort_keys=True, separators=(",", ":")).encode() for v in peers
    ]
    metrics = torch.tensor([[i, 2**55 + i, 7] for i in range(3)], dtype=torch.int64)
    metrics = torch.cat(
        (
            metrics,
            torch.tensor(
                [[1e-18, 1.25], [-0.0, -2.0], [0.0, 0.0]], dtype=torch.float64
            ).view(torch.int64),
        ),
        dim=1,
    )
    monkeypatch.setattr(metadata_transport.dist, "get_world_size", lambda: 3)
    counts = []

    def gather(table, value, *, contiguous):
        assert contiguous == flat
        for i, raw in enumerate(payloads):
            row = table[i]
            row.zero_()
            if not counts:
                row[:40].view(torch.int64).copy_(metrics[i])
                row[40:48].copy_(
                    torch.frombuffer(
                        bytearray(struct.pack("=q", len(raw))), dtype=torch.uint8
                    )
                )
                body = raw[:capacity]
                first = 48
            else:
                first = 0
                body = raw[capacity:]
            if body:
                row[first : first + len(body)].copy_(
                    torch.frombuffer(bytearray(body), dtype=torch.uint8)
                )
        assert torch.equal(table[local_rank], value)
        counts.append(value.numel())

    flat = contiguous
    monkeypatch.setattr(metadata_transport, "_gather_metadata_rows", gather)
    result, reports = metadata_transport._gather_forward_report(
        metrics[local_rank], peers[local_rank], capacity=capacity, contiguous=contiguous
    )
    assert reports == tuple(peers)
    assert torch.equal(result, metrics)
    extra = max(map(len, payloads)) - capacity
    assert counts == [48 + capacity] + ([extra] if extra > 0 else [])


@pytest.mark.parametrize("capacity", [-8, 0, 3])
def test_fused_report_invalid_capacity(capacity):
    with pytest.raises(ValueError, match="aligned"):
        metadata_transport._gather_forward_report(
            torch.ones(2, dtype=torch.int64), [], capacity=capacity, contiguous=False
        )


def test_fused_decoder_is_scoped_and_copies_mutable_fields():
    payload = bytearray(b'[[4,7],96,[{"bond":0,"discarded_weight":1e-20},{}]]')
    with metadata_transport._reuse_forward_reports() as outer:
        first = outer.decode(0, payload)
        first[0][0] = 99
        first[2][0]["bond"] = 4
        first[2].pop()
        with metadata_transport._reuse_forward_reports() as nested:
            assert nested.decode(0, payload) == json.loads(payload)
            assert nested.hits == 0
            assert metadata_transport._REPORT_DECODER.get() is nested
        assert metadata_transport._REPORT_DECODER.get() is outer
        second = outer.decode(0, payload)
        second[2][1]["source"] = "new"
        assert outer.decode(0, payload) == json.loads(payload)
        assert outer.decode(1, payload) == json.loads(payload)
        assert (outer.calls, outer.hits) == (4, 2)
        payload[2] = ord("5")
        assert outer.decode(0, payload)[0][0] == 5
        assert outer.hits == 2
    assert metadata_transport._REPORT_DECODER.get() is None
    assert not outer._slots


@pytest.mark.parametrize(
    "rank,record",
    [(32, {}), (0, {"key": []}), (0, {"key": {}}), (0, {"key": "x" * 65536})],
)
def test_fused_decoder_bypasses_nested_and_large_payloads(rank, record):
    raw = bytearray(json.dumps([[1], 8, [record]]).encode())
    with metadata_transport._reuse_forward_reports() as decoder:
        for _ in range(2):
            assert decoder.decode(rank, raw) == json.loads(raw)
        assert decoder.hits == 0 and not decoder._slots


def test_fused_decoder_does_not_hide_invalid_json_or_leak_scope():
    with (
        pytest.raises(json.JSONDecodeError),
        metadata_transport._reuse_forward_reports() as decoder,
    ):
        decoder.decode(0, bytearray(b"[[1],8,[]]"))
        decoder.decode(0, bytearray(b"[[1],8,[]!"))
    assert metadata_transport._REPORT_DECODER.get() is None
    assert not decoder._slots


@pytest.mark.parametrize("capacity", [8, 512])
def test_report_reuse_always_gathers_current_metric_bits_and_tail(
    monkeypatch, capacity
):
    monkeypatch.setattr(metadata_transport.dist, "get_world_size", lambda: 1)
    transfers = []

    def gather(table, packet, *, contiguous):
        assert contiguous
        transfers.append(packet.numel())
        table[0].copy_(packet)

    monkeypatch.setattr(metadata_transport, "_gather_metadata_rows", gather)
    with metadata_transport._reuse_forward_reports() as decoder:
        for i, weight in enumerate((0.0, 0.0, -0.0, 1e-32, 1e-32)):
            metrics = torch.tensor([i, 2**56 + i], dtype=torch.int64)
            payload = [[2, 3], 64, [{"bond": 1, "discarded_weight": weight}]]
            bits, records = metadata_transport._gather_forward_report(
                metrics, payload, capacity=capacity, contiguous=True
            )
            assert torch.equal(bits[0], metrics)
            assert json.dumps(records[0], sort_keys=True) == json.dumps(
                payload, sort_keys=True
            )
            records[0][2][0].clear()
        assert (decoder.calls, decoder.hits) == (5, 2)
    assert len(transfers) == (10 if capacity == 8 else 5)


@pytest.mark.parametrize("capacity", [8, 512])
def test_packed_decoder_compares_overflow_and_preserves_live_metrics(
    monkeypatch, capacity
):
    monkeypatch.setattr(metadata_transport.dist, "get_world_size", lambda: 1)
    transfers = []

    def gather(table, packet, *, contiguous):
        transfers.append(packet.numel())
        table[0].copy_(packet)

    monkeypatch.setattr(metadata_transport, "_gather_metadata_rows", gather)
    with (
        metadata_transport._reuse_forward_reports() as decoder,
        metadata_transport._forward_report_stats(packed=True) as stats,
    ):
        for i, weight in enumerate([0.0, 0.0, -0.0, 1e-32, 1e-32, None, None, 1e-32]):
            record = dict(
                method="controlled_expansion",
                source="rank_local_gate",
                rank=8,
                original_rank=8,
                bond=3,
                discarded_weight=weight,
            )
            value = [[4, 8], 256, [record]]
            bits = torch.tensor([i, 2**60 + i], dtype=torch.int64)
            metrics, reports = metadata_transport._gather_forward_report(
                bits, value, capacity=capacity, contiguous=True
            )
            assert torch.equal(metrics[0], bits)
            assert json.dumps(reports[0], sort_keys=True) == json.dumps(
                value, sort_keys=True
            )
            reports[0][0].clear()
            reports[0][2][0].clear()
        assert (stats.encoded, stats.decoded, stats.json_rows) == (6, 6, 2)
        assert (decoder.calls, decoder.hits) == (8, 3)
    assert len(transfers) == (16 if capacity == 8 else 8)
    assert not decoder._slots


def test_packed_decoder_validates_bad_packets_and_uncached_sources():
    from flagquantum.runtime.executors.mps.packed_report import _pack_report

    value = [[1, 2], 16, []]
    payload = bytearray(_pack_report(value))
    with metadata_transport._reuse_forward_reports() as decoder:
        for rank in (0, 32, 32):
            assert decoder.decode(rank, payload) == value
        with pytest.raises(ValueError, match="report"):
            decoder.decode(0, payload[:-1])
        assert decoder.hits == 0
        assert decoder.decode(0, payload) == value
        assert decoder.hits == 1
