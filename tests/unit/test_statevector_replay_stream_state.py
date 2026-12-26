"""Single-query CUDA replay state checks and their fallback behavior."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.compute.local import pytorch as platform

pytestmark = pytest.mark.unit


def _fake_torch(*, capturing=None, handle=None):
    core = SimpleNamespace()
    if capturing is not None:
        core._cuda_isCurrentStreamCapturing = capturing
    if handle is not None:
        core._cuda_getCurrentRawStream = handle

    def fallback_capture():
        raise AssertionError("raw capture query should have been used")

    return SimpleNamespace(
        _C=core,
        cuda=SimpleNamespace(is_current_stream_capturing=fallback_capture),
    )


def test_replay_stream_state_skips_unneeded_queries_on_device_mismatch(monkeypatch):
    calls = []
    monkeypatch.setattr(platform, "torch", _fake_torch())
    monkeypatch.setattr(platform, "cuda_current_device", lambda: 3)

    def unexpected(*args):
        calls.append(args)
        raise AssertionError("mismatched device must not query capture or stream")

    monkeypatch.setattr(platform, "cuda_current_stream", unexpected)
    monkeypatch.setattr(platform, "cuda_stream_handle", unexpected)
    assert platform.cuda_replay_stream_state(torch.device("cuda", 2)) == (3, False, 0)
    assert calls == []


def test_replay_stream_state_returns_capture_result_without_handle_query(monkeypatch):
    monkeypatch.setattr(
        platform,
        "torch",
        _fake_torch(capturing=lambda: 1, handle=lambda index: 0x99),
    )
    monkeypatch.setattr(platform, "cuda_current_device", lambda: 2)
    monkeypatch.setattr(
        platform,
        "cuda_current_stream",
        lambda device: pytest.fail("capture must return before stream lookup"),
    )
    assert platform.cuda_replay_stream_state(torch.device("cuda", 2)) == (2, True, 0)


def test_replay_stream_state_uses_current_device_for_indexless_device(monkeypatch):
    handles = []

    def raw_handle(index):
        handles.append(index)
        return 0x42

    monkeypatch.setattr(
        platform,
        "torch",
        _fake_torch(capturing=lambda: False, handle=raw_handle),
    )
    monkeypatch.setattr(platform, "cuda_current_device", lambda: 2)
    assert platform.cuda_replay_stream_state(torch.device("cuda")) == (2, False, 0x42)
    assert handles == [2]


@pytest.mark.parametrize(
    "capturing",
    [
        None,
        lambda: (_ for _ in ()).throw(RuntimeError("capture query failed")),
        lambda: (_ for _ in ()).throw(TypeError("capture query failed")),
        lambda: (_ for _ in ()).throw(AttributeError("capture query failed")),
    ],
)
def test_replay_stream_state_falls_back_when_raw_capture_query_is_unavailable(
    monkeypatch, capturing
):
    queries = []
    fake = _fake_torch(
        capturing=capturing,
        handle=lambda index: 0x55 if index == 2 else 0,
    )
    fake.cuda.is_current_stream_capturing = lambda: queries.append("capture") or False
    monkeypatch.setattr(platform, "torch", fake)
    monkeypatch.setattr(platform, "cuda_current_device", lambda: 2)
    assert platform.cuda_replay_stream_state(torch.device("cuda", 2)) == (
        2,
        False,
        0x55,
    )
    assert queries == ["capture"]


def test_replay_stream_state_propagates_unexpected_capture_errors(monkeypatch):
    monkeypatch.setattr(
        platform,
        "torch",
        _fake_torch(
            capturing=lambda: (_ for _ in ()).throw(ValueError("bad capture state")),
            handle=lambda index: 0x55,
        ),
    )
    monkeypatch.setattr(platform, "cuda_current_device", lambda: 2)
    with pytest.raises(ValueError, match="bad capture state"):
        platform.cuda_replay_stream_state(torch.device("cuda", 2))


@pytest.mark.parametrize(
    "handle",
    [
        None,
        lambda index: (_ for _ in ()).throw(RuntimeError("handle query failed")),
        lambda index: (_ for _ in ()).throw(TypeError("handle query failed")),
        lambda index: (_ for _ in ()).throw(AttributeError("handle query failed")),
    ],
)
def test_replay_stream_state_falls_back_to_torch_stream_handle(monkeypatch, handle):
    stream = object()
    fake = _fake_torch(capturing=lambda: False, handle=handle)
    monkeypatch.setattr(platform, "torch", fake)
    monkeypatch.setattr(platform, "cuda_current_device", lambda: 2)
    calls = []
    monkeypatch.setattr(
        platform,
        "cuda_current_stream",
        lambda device: calls.append(("stream", device)) or stream,
    )
    monkeypatch.setattr(
        platform,
        "cuda_stream_handle",
        lambda value: calls.append(("handle", value)) or 0x77,
    )
    device = torch.device("cuda", 2)
    assert platform.cuda_replay_stream_state(device) == (2, False, 0x77)
    assert calls == [("stream", device), ("handle", stream)]


def test_replay_stream_state_propagates_fallback_capture_errors(monkeypatch):
    fake = _fake_torch(capturing=lambda: (_ for _ in ()).throw(RuntimeError("raw")))
    fake.cuda.is_current_stream_capturing = lambda: (_ for _ in ()).throw(
        RuntimeError("fallback")
    )
    monkeypatch.setattr(platform, "torch", fake)
    monkeypatch.setattr(platform, "cuda_current_device", lambda: 2)
    with pytest.raises(RuntimeError, match="fallback"):
        platform.cuda_replay_stream_state(torch.device("cuda", 2))
