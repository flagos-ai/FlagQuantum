from __future__ import annotations

import json
from collections.abc import Callable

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


@pytest.mark.parametrize(
    "world,width,backend,direct",
    [
        (3, 33, "gloo", False),
        (4, 33, "gloo", True),
        (5, 256, "gloo", True),
        (8, 65536, "gloo", True),
        (8, 65537, "gloo", False),
        (9, 256, "gloo", False),
        (4, 256, "flagos", False),
    ],
)
def test_bounded_cpu_byte_exchange(
    monkeypatch: pytest.MonkeyPatch, world: int, width: int, backend: str, direct: bool
) -> None:
    group = torch.distributed.ProcessGroup(1, world)
    local = bytearray(i % 256 for i in range(width))
    expected = b"".join(bytes([r]) * width for r in range(world))
    calls: list[bool] = []

    def exchange(is_direct: bool) -> Callable[..., None]:
        def run(output: torch.Tensor, value: torch.Tensor, **kwargs: object) -> None:
            calls.append(is_direct)
            assert kwargs == {"group": group}
            assert output.dtype == value.dtype == torch.uint8
            assert value.is_contiguous()
            assert bytes(value.tolist()) == local * (world if is_direct else 1)
            output.copy_(torch.frombuffer(bytearray(expected), dtype=torch.uint8))

        return run

    monkeypatch.setattr(metadata_transport.dist, "get_backend", lambda g: backend)
    monkeypatch.setattr(metadata_transport.dist, "all_to_all_single", exchange(True))
    monkeypatch.setattr(
        metadata_transport.dist, "all_gather_single", exchange(False), raising=False
    )
    rows = metadata_transport._gather_byte_rows(
        local, device=torch.device("cpu"), group=group, world_size=world
    )
    assert rows == expected
    assert calls == [direct]
