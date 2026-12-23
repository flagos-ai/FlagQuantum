"""Host-side guards for the PyTorch CUDA adapter."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from flagquantum.compute.local import pytorch

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clear_driver_cache():
    loader = pytorch._cuda_stream_write_value64
    loader.cache_clear()
    yield
    loader.cache_clear()


def test_current_device_prefers_raw_query(monkeypatch):
    monkeypatch.setattr(torch._C, "_cuda_getDevice", lambda: 3, raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        lambda: pytest.fail("raw query should win"),
    )
    assert pytorch.cuda_current_device() == 3


def test_current_device_falls_back_when_raw_query_fails(monkeypatch):
    def unavailable():
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(torch._C, "_cuda_getDevice", unavailable, raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    assert pytorch.cuda_current_device() == 2


def test_current_stream_handle_prefers_raw_query(monkeypatch):
    monkeypatch.setattr(
        torch._C,
        "_cuda_getCurrentRawStream",
        lambda index: 0x70 + index,
        raising=False,
    )
    monkeypatch.setattr(
        pytorch,
        "cuda_current_stream",
        lambda device: pytest.fail("raw query should win"),
    )
    assert pytorch.cuda_current_stream_handle(torch.device("cuda", 1)) == 0x71


def test_current_stream_handle_falls_back(monkeypatch):
    def unavailable(index):
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(
        torch._C, "_cuda_getCurrentRawStream", unavailable, raising=False
    )
    stream = SimpleNamespace(cuda_stream=0x55)
    monkeypatch.setattr(pytorch, "cuda_current_stream", lambda device: stream)
    assert pytorch.cuda_current_stream_handle(torch.device("cuda", 0)) == 0x55


def test_capture_query_uses_raw_query_on_current_device(monkeypatch):
    calls = []

    @contextmanager
    def device_context(device):
        calls.append(device)
        yield

    monkeypatch.setattr(torch._C, "_cuda_isCurrentStreamCapturing", lambda: True)
    monkeypatch.setattr(pytorch, "cuda_current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", device_context)
    assert pytorch.cuda_stream_is_capturing(torch.device("cuda", 1))
    assert calls == []


def test_capture_query_keeps_device_context_for_other_device(monkeypatch):
    calls = []
    target = torch.device("cuda", 2)

    @contextmanager
    def device_context(device):
        calls.append(device)
        yield

    monkeypatch.setattr(pytorch, "cuda_current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert pytorch.cuda_stream_is_capturing(target)
    assert calls == [target]


class _Writer:
    def __init__(self, result=0):
        self.result = result
        self.argtypes = None
        self.restype = None
        self.calls = []

    def __call__(self, *args):
        self.calls.append(tuple(getattr(arg, "value", arg) for arg in args))
        return self.result


class _Slot:
    def __init__(
        self,
        pointer=0x1000,
        *,
        dtype=torch.int64,
        cuda=True,
        elements=1,
        contiguous=True,
    ):
        self._pointer = pointer
        self.dtype = dtype
        self.is_cuda = cuda
        self.device = torch.device("cuda", 0)
        self._elements = elements
        self._contiguous = contiguous

    def data_ptr(self):
        return self._pointer

    def numel(self):
        return self._elements

    def is_contiguous(self):
        return self._contiguous


def test_driver_write_prefers_v2_and_configures_abi(monkeypatch):
    modern, legacy = _Writer(), _Writer()
    driver = SimpleNamespace(
        cuStreamWriteValue64_v2=modern, cuStreamWriteValue64=legacy
    )
    monkeypatch.setattr(pytorch.ctypes, "CDLL", lambda name: driver)
    monkeypatch.setattr(pytorch, "_cuda_stream_write_failed", False)
    monkeypatch.setattr(pytorch, "cuda_current_device", lambda: 0)
    slot = _Slot()
    assert pytorch.cuda_write_pointer_async(slot, 0x1234, 0x55)
    assert modern.calls == [(0x55, 0x1000, 0x1234, 0)]
    assert legacy.calls == []
    assert modern.argtypes is not None and modern.restype is not None


def test_driver_write_uses_legacy_symbol_when_v2_absent(monkeypatch):
    legacy = _Writer()
    driver = SimpleNamespace(cuStreamWriteValue64=legacy)
    monkeypatch.setattr(pytorch.ctypes, "CDLL", lambda name: driver)
    monkeypatch.setattr(pytorch, "_cuda_stream_write_failed", False)
    monkeypatch.setattr(pytorch, "cuda_current_device", lambda: 0)
    assert pytorch.cuda_write_pointer_async(_Slot(), 0x42, 0x55)
    assert legacy.calls == [(0x55, 0x1000, 0x42, 0)]


def test_driver_write_falls_back_once_on_driver_error(monkeypatch):
    writer = _Writer(result=801)
    monkeypatch.setattr(pytorch, "_cuda_stream_write_value64", lambda: writer)
    monkeypatch.setattr(pytorch, "_cuda_stream_write_failed", False)
    monkeypatch.setattr(pytorch, "cuda_current_device", lambda: 0)
    slot = _Slot()
    assert not pytorch.cuda_write_pointer_async(slot, 0x42, 0x55)
    assert not pytorch.cuda_write_pointer_async(slot, 0x42, 0x55)
    assert len(writer.calls) == 1


@pytest.mark.parametrize(
    "slot",
    [
        _Slot(pointer=0x1004),
        _Slot(dtype=torch.int32),
        _Slot(cuda=False),
        _Slot(elements=2),
        _Slot(contiguous=False),
    ],
)
def test_driver_write_rejects_unsupported_slots(monkeypatch, slot):
    monkeypatch.setattr(
        pytorch,
        "_cuda_stream_write_value64",
        lambda: pytest.fail("unsupported slot must not reach the driver"),
    )
    monkeypatch.setattr(pytorch, "_cuda_stream_write_failed", False)
    assert not pytorch.cuda_write_pointer_async(slot, 0x42, 0x55)


def test_driver_write_requires_matching_current_device(monkeypatch):
    monkeypatch.setattr(pytorch, "_cuda_stream_write_failed", False)
    monkeypatch.setattr(pytorch, "cuda_current_device", lambda: 1)
    monkeypatch.setattr(pytorch, "_cuda_stream_write_value64", lambda: None)
    assert not pytorch.cuda_write_pointer_async(_Slot(), 0x42, 0x55)


def test_driver_loader_returns_none_without_cuda_library(monkeypatch):
    def missing(name):
        raise OSError(name)

    monkeypatch.setattr(pytorch.ctypes, "CDLL", missing)
    assert pytorch._cuda_stream_write_value64() is None
