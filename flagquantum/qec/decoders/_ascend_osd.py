"""Optional Ascend C OSD-0 kernel for small FP32 detector models."""

from __future__ import annotations

import ctypes
import importlib
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders.belief_propagation import (
    BeliefPropagationDecoder,
    _OSDOrder,
)


def _layout(d: int, m: int, o: int) -> tuple[int, int]:
    w = (d + 31) // 32
    graph = (m * (w + 1) + 7) & ~7
    stride = (m + d + 7) & ~7
    words = graph + stride + 2 * m + 256 + d + d * 2 * w + 5 * w
    if not (1 <= o <= 31 and 1 <= d <= 192 and 1 <= m <= 8192 and words <= 32768):
        raise CapabilityError("model exceeds the Ascend OSD on-chip workspace")
    return graph, stride


class AscendOSD:
    """Reuse graph, staging and result buffers across synchronous batches."""

    def __init__(
        self,
        decoder: BeliefPropagationDecoder,
        device: torch.device,
        capacity: int,
        *,
        osd_order: _OSDOrder = "most_reliable_first",
    ):
        if device.type != "npu" or not 1 <= capacity <= 256:
            raise CapabilityError("expected an NPU and a capacity from 1 to 256")
        if osd_order not in ("most_reliable_first", "least_reliable_first"):
            raise ValueError("unknown OSD pivot order")
        graph = decoder.factor_graph
        self.d = graph.num_detectors
        self.m = graph.num_mechanisms
        self.o = decoder.model.num_observables
        size, self.stride = _layout(self.d, self.m, self.o)
        self._npu = importlib.import_module("torch_npu").npu
        self._device = device
        self._ascending = osd_order == "least_reliable_first"
        try:
            self._library = ctypes.CDLL(
                str(Path(__file__).with_name("_ascend_osd_kernel.so"))
            )
        except OSError as exc:
            raise CapabilityError(
                "build the Ascend OSD kernel with csrc/build_ascend_osd.py"
            ) from exc
        self._launch = self._library.launch
        self._launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 4
        self._launch.restype = ctypes.c_int
        packed = np.zeros(size, dtype=np.uint32)
        width = (self.d + 31) // 32 + 1
        for i, col in enumerate(graph.columns):
            for k in col:
                packed[i * width + k // 32] ^= np.uint32(1 << (k % 32))
            for k in decoder.model.errors[i].observables:
                packed[(i + 1) * width - 1] ^= np.uint32(1 << k)
        self._graph = torch.from_numpy(packed.view(np.int32)).to(device)
        self._input = torch.empty(
            (capacity, self.stride), device=device, dtype=torch.float32
        )
        self._result = torch.empty((capacity, 8), device=device, dtype=torch.int32)
        self._bits = np.arange(self.o, dtype=np.int32)
        self._lock = Lock()

    def solve(
        self, beliefs: Tensor, rows: Tensor
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        """Return logical predictions and the mask needing CPU refinement."""
        if (
            beliefs.ndim != 2
            or beliefs.size(1) != self.m
            or beliefs.dtype != torch.float32
            or rows.shape != (len(beliefs), self.d)
            or rows.dtype != torch.bool
            or beliefs.device != self._device
            or rows.device != self._device
            or not 1 <= len(rows) <= len(self._input)
        ):
            raise ValueError("invalid Ascend OSD batch")
        n = len(rows)
        with self._lock, self._npu.device(self._device):
            x = self._input[:n]
            x[:, : self.m].copy_(beliefs)
            x[:, self.m : self.m + self.d].copy_(rows)
            stream = self._npu.current_stream(self._device)
            code = self._launch(
                stream.npu_stream,
                self._graph.data_ptr(),
                x.data_ptr(),
                self._result.data_ptr(),
                n,
                self.m,
                self.d,
                self._ascending,
            )
            if code:
                raise CapabilityError("invalid Ascend OSD launch dimensions")
            # Synchronous copy protects both reusable buffers across streams.
            masks = self._result[:n].cpu().numpy()[:, 0]
        return ((masks[:, None] >> self._bits) & 1).astype(bool), masks < 0
