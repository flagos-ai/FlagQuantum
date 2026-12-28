from __future__ import annotations

import json

import pytest
import torch

from flagquantum.runtime.executors.mps import metadata_transport

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "local, remote, widths",
    [
        (
            {"rank": 0, "records": []},
            {"rank": 1, "records": [{"bond": 2, "discarded_weight": 0.125}]},
            [256],
        ),
        ("a" * 246, "b" * 245, [256]),
        ("a" * 247, None, [256, 1]),
        ([], "b" * 513, [256, 267]),
        ("a" * 1024, "\u2603" * 100, [256, 778]),
    ],
)
@pytest.mark.parametrize("modern", [True, False])
def test_all_gather_json_uses_variable_length_tensor_payloads(
    monkeypatch: pytest.MonkeyPatch,
    local: object,
    remote: object,
    widths: list[int],
    modern: bool,
) -> None:
    group = object()
    messages = [
        json.dumps(item, separators=(",", ":"), sort_keys=True).encode()
        for item in (local, remote)
    ]
    monkeypatch.setattr(metadata_transport.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(metadata_transport.dist, "get_backend", lambda *a, **k: "gloo")
    monkeypatch.setattr(metadata_transport.dist, "get_world_size", lambda *a, **k: 2)
    calls: list[int] = []

    def fake_all_gather(
        output: torch.Tensor, value: torch.Tensor, **kwargs: object
    ) -> None:
        assert kwargs["group"] is group
        assert value.dtype == torch.uint8
        width = value.numel()
        calls.append(width)
        outputs = output.view(2, width)
        for rank, raw in enumerate(messages):
            packet = (
                len(raw).to_bytes(8, "little") + raw[:248]
                if len(calls) == 1
                else raw[248:]
            )
            row = torch.frombuffer(
                bytearray(packet.ljust(width, b"\x00")), dtype=torch.uint8
            )
            if rank == 0:
                torch.testing.assert_close(value, row)
            outputs[rank].copy_(row)

    if modern:
        monkeypatch.setattr(
            metadata_transport.dist, "all_gather_single", fake_all_gather, raising=False
        )
    else:
        monkeypatch.delattr(metadata_transport.dist, "all_gather_single", raising=False)
        monkeypatch.setattr(
            metadata_transport.dist, "all_gather_into_tensor", fake_all_gather
        )
    assert metadata_transport.all_gather_json(local, process_group=group) == (
        local,
        remote,
    )
    assert calls == widths


def test_single_rank_normalizes_json_without_communication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(metadata_transport.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(
        metadata_transport,
        "_gather_byte_rows",
        lambda *args, **kwargs: pytest.fail("unexpected gather"),
    )
    assert metadata_transport.all_gather_json({1: ("a", True)}) == ({"1": ["a", True]},)


def test_collective_device_resolves_nccl_device_through_platform(monkeypatch):
    monkeypatch.setattr(metadata_transport.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(metadata_transport.dist, "get_backend", lambda *a, **k: "nccl")
    monkeypatch.setattr(
        metadata_transport,
        "resolve_platform_device",
        lambda device: torch.device("cuda:3"),
    )

    assert metadata_transport._collective_device() == torch.device("cuda", 3)
