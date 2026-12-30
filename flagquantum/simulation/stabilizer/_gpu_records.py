"""GPU evaluation of compiled affine measurement records for noiseless Cliffords."""

from __future__ import annotations

from functools import lru_cache
from types import ModuleType
from typing import Any

import torch

from ...errors import CapabilityError

# One GPU lane owns exactly one byte. The native builder supplies row offsets,
# ideal bits and nonzero masks. Both kernels consume the same random words.
_BODY = """
    uint width = plan[1];
    uint stride = packed ? (width + 7u) / 8u : width;
    uint base = (i / stride) * plan[0];
    uint first = (i % stride) * (packed ? 8u : 1u);
    uint result = 0;
    for (uint bit = 0; bit < (packed ? 8u : 1u) && first + bit < width; ++bit) {
        uint j = plan[2 + first + bit];
        uint end = plan[3 + first + bit];
        uint parity = plan[j++];
        uint acc = 0;
        for (; j < end; j += 2)
            acc ^= coins[base + plan[j]] & plan[j+1];
        result |= ((parity ^ POPCOUNT(acc)) & 1u) << bit;
    }
    out[i] = result;
}
"""

_METAL = """
#include <metal_stdlib>
using namespace metal;
#define POPCOUNT popcount
kernel void project(device uchar* out, device const uint* coins,
                    device const uint* plan, constant int& packed,
                    uint i [[thread_position_in_grid]]) {
""" + _BODY

_CUDA = """
typedef unsigned int uint;
#define POPCOUNT __popc
extern "C" __global__ void project(unsigned char* out, const uint* coins,
                                  const uint* plan, int packed, uint count) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
""" + _BODY


@lru_cache(maxsize=8)
def _kernel(device: torch.device) -> Any:
    if device.type == "mps":
        if not torch.backends.mps.is_available() or not hasattr(
            torch.mps, "compile_shader"
        ):
            raise CapabilityError(
                "GPU records require Metal and torch.mps.compile_shader"
            )
        return torch.mps.compile_shader(_METAL).project
    cuda = torch.get_device_module("cuda")
    compile_kernel = getattr(cuda, "_compile_kernel", None)
    if not cuda.is_available() or compile_kernel is None:
        raise CapabilityError("GPU records require CUDA and torch.cuda._compile_kernel")
    with cuda.device(device):
        return compile_kernel(_CUDA, "project")


class _GpuRecords:
    """One prepared projection. The parent stream owns all random draws."""

    def __init__(self, native: ModuleType, handle: object, device: str, columns: int):
        if device not in ("mps", "cuda"):
            raise CapabilityError("FQ_STABILIZER_DEVICE must be cpu, auto, mps or cuda")
        if device == "cuda" and not torch.get_device_module("cuda").is_available():
            raise CapabilityError("CUDA is not available for stabilizer records")
        self.device = torch.device(
            device,
            0 if device == "mps" else torch.get_device_module("cuda").current_device(),
        )
        try:
            metadata = native.projection(handle)
        except ValueError as error:
            raise CapabilityError(str(error)) from error
        plan = torch.frombuffer(metadata, dtype=torch.int32)
        if int(plan[1]) != columns:
            raise CapabilityError(
                "GPU projection width does not match the measurement record"
            )
        self.words = int(plan[0])
        self.columns = columns
        self.kernel = _kernel(self.device)
        self.plan = plan.to(self.device)

    def sample(
        self, native: ModuleType, handle: object, shots: int, packed: bool
    ) -> torch.Tensor:
        if shots <= 0:
            raise ValueError("GPU records require a positive shot count")
        stride = (self.columns + 7) // 8 if packed else self.columns
        # Bound temporary device allocations to 16 MiB each.
        tile = min((1 << 22) // max(self.words, 1), (1 << 24) // stride)
        # The parent generator emits pairs of 32-bit words. Only the final
        # tile may discard a half word, independent of the output format.
        tile -= tile % 2
        result = torch.empty((shots, stride), dtype=torch.uint8, device="cpu")
        for start in range(0, shots, tile):
            n = min(tile, shots - start)
            raw = native.random_words(handle, max(n * self.words, 1))
            coins = torch.frombuffer(raw, dtype=torch.int32).to(self.device)
            out = torch.empty(n * stride, dtype=torch.uint8, device=self.device)
            if self.device.type == "mps":
                self.kernel(out, coins, self.plan, int(packed))
            else:
                with torch.get_device_module(self.device).device(self.device):
                    self.kernel(
                        grid=((out.numel() + 255) // 256, 1, 1),
                        block=(256, 1, 1),
                        args=[out, coins, self.plan, int(packed), out.numel()],
                    )
            result[start : start + n].copy_(out.view(n, stride))
        return result if packed else result.view(torch.bool)
