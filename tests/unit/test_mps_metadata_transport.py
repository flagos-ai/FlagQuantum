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
