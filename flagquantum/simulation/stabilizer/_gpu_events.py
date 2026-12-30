"""Fused sparse event sampling for embedded records and detector models."""

from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache
from types import ModuleType
from typing import Any

import torch

from ...errors import CapabilityError

_TILE_BYTES = 1 << 25

# A lane owns one shot. Thresholds contain the high and low words of a
# 53-bit cumulative probability, avoiding device-specific floating point.
_PHILOX = """
                // Philox4x32-10 counter = (shot low, draw, shot high, 0).
                uint x=i+cfg[9], y=draw++, z=cfg[10]+uint(x<i), w=0, k=cfg[0], l=cfg[1];
                for (uint r=0; r<10; ++r) {
                    uint a=HI(0xD2511F53u,x)^y^k, c=HI(0xCD9E8D57u,z)^w^l;
                    w=0xD2511F53u*x; y=0xCD9E8D57u*z; x=c; z=a;
                    k+=0x9E3779B9u; l+=0xBB67AE85u;
                }
                x &= 0x1fffffu;
"""

_BODY = (
    """
    uint n = cfg[2];
    if (i >= n) return;
    uint packed = cfg[3], mode = cfg[4], draw = 0;
    uint first = plan[0]*8u, last = first + plan[1]*8u;
    for (uint b = 0; b < plan[3]; b = b ? plan[b] : plan[4]) {
        // The prefix holds deterministic reference flips.
        uint count = b ? plan[b+2] : 1u;
        uint offsets = b + 3u + 2u*count;
        uint j = 0;
        while (j < count) {
            if (b && mode) {
                uint bit = plan[plan[offsets+j]] - last;
                uint value = mode == 1u ?
                    ((replay[i*plan[2]+bit/8u] >> (bit%8u)) & 1u) :
                    replay[i*cfg[8]+bit];
                if (!value) { ++j; continue; }
            } else if (b) {
"""
    + _PHILOX
    + """                uint lo=0, hi=count;
                while (lo<hi) {
                    uint mid=(lo+hi)/2u, p=b+3u+mid*2u;
                    if (x<plan[p] || (x==plan[p] && y<plan[p+1])) hi=mid;
                    else lo=mid+1u;
                }
                j+=lo;
                if (j>=count) break;
            }
            uint end=b ? plan[offsets+j+1] : plan[4];
            for (uint q=b ? plan[offsets+j] : 8u; q<end; ++q) {
                uint t=plan[q];
                uint field=t<first ? 0u : (t<last ? 1u : 2u);
                uint width=cfg[5+field];
                if (!width) continue;
                uint base=field==0 ? 0u : (field==1 ? cfg[5] : cfg[5]+cfg[6]);
                t-=field==0 ? 0u : (field==1 ? first : last);
                out[n*base+i*width+(packed ? t/8u : t)] ^= packed ? (1u<<(t%8u)) : 1u;
            }
            if (!b || plan[b+1]) break;
            ++j;
        }
    }
}
"""
)

_METAL = """
#include <metal_stdlib>
using namespace metal;
#define HI mulhi
kernel void events(device uchar* out, device const uint* plan, device const uint* cfg,
                   device const uchar* replay, uint i [[thread_position_in_grid]]) {
""" + _BODY
_CUDA_HEADER = """
typedef unsigned int uint;
#define HI __umulhi
extern "C" __global__ void events(unsigned char* out, const uint* plan,
                                   const unsigned char* replay,
                                   uint key_lo, uint key_hi, uint shots, uint fmt,
                                   uint replay_fmt, uint detectors, uint obs, uint errors,
                                   uint input_bits, uint start_lo, uint start_hi) {
    const uint cfg[] = {key_lo, key_hi, shots, fmt, replay_fmt, detectors, obs,
                        errors, input_bits, start_lo, start_hi};
    uint i=blockIdx.x*blockDim.x+threadIdx.x;
"""

_CUDA = _CUDA_HEADER + _BODY


# Detector events with a single logical bit, no reference flips or replay.
# Consume one Philox counter per iteration so lanes can advance independently
# across probability groups. Keep the logical parity local until the end.
_CUDA_DETECTORS = (
    _CUDA_HEADER
    + """
    if (i >= shots) return;
    uint first = plan[0]*8u, limit = plan[3], b = plan[4];
    uint j = 0, draw = 0, logical = 0;
    while (b < limit) {
        uint next = plan[b], count = plan[b+2], offsets = b+3u+2u*count;
        // Estimate the geometric gap using a short series for -log(1-p).
        // This estimate never decides which event fires.
        float p = (float(plan[b+3]) + float(plan[b+4])*0x1p-32f)*0x1p-21f;
        float rate = p*(1.f + p*(.5f + p*(1.f/3.f + p*.25f)));
        float scale = 0.69314718f / fmaxf(rate, 1.e-12f);
"""
    + _PHILOX
    + """
        float left = fmaxf(float(2097152u-x) - float(y)*0x1p-32f, 0x1p-32f);
        float gap = (21.f - __log2f(left))*scale;
        uint guess = uint(fminf(float(count), fmaxf(0.f, gap)));

        // Verify both bounds in the original 53-bit integer CDF. Search
        // the remaining half on a miss, including ties and extreme rates.
        using U64 = unsigned long long;
        U64 u = (U64(x)<<32) | y;
        uint t = b+3u+guess*2u;
        U64 low = guess ? (U64(plan[t-2])<<32) | plan[t-1] : 0;
        U64 high = guess < count ? (U64(plan[t])<<32) | plan[t+1] : (1ull<<53);
        uint lo = 0, hi = count;
        if (u < low) hi = guess;
        else if (u >= high) lo = guess+1;
        else lo = hi = guess;
        while (lo < hi) {
            uint mid = (lo+hi)/2u, q = b+3u+mid*2u;
            if (u < ((U64(plan[q])<<32) | plan[q+1])) hi = mid;
            else lo = mid+1;
        }
        j += lo;
        if (j < count) {
            uint start = plan[offsets+j], end = plan[offsets+j+1];
            #pragma unroll 5
            for (uint q = start; q < end; ++q) {
                uint target = plan[q];
                if (target < first)
                    out[i*detectors + (fmt ? target/8u : target)] ^=
                        fmt ? (1u << (target%8u)) : 1u;
                else logical ^= 1u;
            }
            ++j;
        }
        if (j >= count || plan[b+1]) {
            j = 0;
            b = next;
        }
    }
    out[shots*detectors+i] = logical;
}
"""
)


@lru_cache(maxsize=8)
def _kernel(device: torch.device, detectors: bool = False) -> Any:
    if device.type == "mps":
        if not torch.backends.mps.is_available() or not hasattr(
            torch.mps, "compile_shader"
        ):
            raise CapabilityError(
                "GPU events require Metal and torch.mps.compile_shader"
            )
        return torch.mps.compile_shader(_METAL).events
    cuda = torch.get_device_module("cuda")
    compile_kernel = getattr(cuda, "_compile_kernel", None)
    if compile_kernel is None:
        raise CapabilityError("GPU events require torch.cuda._compile_kernel")
    with cuda.device(device):
        return compile_kernel(_CUDA_DETECTORS if detectors else _CUDA, "events")


class _GpuEvents:
    def __init__(
        self,
        native: ModuleType,
        handle: object,
        device: str,
        widths: tuple[int, int, int],
    ):
        if device not in ("mps", "cuda"):
            raise CapabilityError("FQ_STABILIZER_DEVICE must be cpu, auto, mps or cuda")
        if device == "cuda" and not torch.get_device_module("cuda").is_available():
            raise CapabilityError("CUDA is unavailable")
        self.device = torch.device(
            device,
            0 if device == "mps" else torch.get_device_module("cuda").current_device(),
        )
        self.native, self.handle, self.widths = native, handle, widths
        try:
            plan = torch.frombuffer(native.gpu_event_plan(handle), dtype=torch.int32)
        except ValueError as error:
            raise CapabilityError(str(error)) from error
        if plan[5:8].tolist() != list(widths):
            raise CapabilityError("GPU event plan width mismatch")
        self._single_logical = (
            self.device.type == "cuda" and widths[1:] == (1, 0) and int(plan[4]) == 8
        )
        self.kernel = _kernel(self.device, self._single_logical)
        self.plan = plan.to(self.device)

    def device_batches(
        self, shots: int, rows: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield dense syndrome and observable views without a host copy."""
        if type(shots) is not int or shots < 0 or type(rows) is not int or rows < 1:
            raise ValueError("Expected nonnegative shots and positive batch size")
        d, o, _ = self.widths
        if d == 0:
            raise ValueError("Device decoding requires detectors")
        tile = min(rows, _TILE_BYTES // (d + o))
        if not tile:
            raise CapabilityError("GPU event row exceeds workspace bound")
        for _, n, out in self._tiles(shots, False, None, 0, [d, o, 0], tile):
            data = out.view(torch.bool)
            yield data[: n * d].view(n, d), data[n * d :].view(n, o)

    def _tiles(
        self,
        shots: int,
        packed: bool,
        errors: torch.Tensor | None,
        mode: int,
        widths: list[int],
        tile: int,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        stride = sum(widths)
        key = (
            self.native.gpu_event_key(self.handle)
            if shots and stride and not mode
            else 0
        )
        for start in range(0, shots, tile):
            if not stride:
                break
            n = min(tile, shots - start)
            params = [
                key & 0xFFFFFFFF,
                key >> 32,
                n,
                int(packed),
                mode,
                *widths,
                self.widths[2],
                start & 0xFFFFFFFF,
                start >> 32,
            ]
            replay = (
                self.plan
                if errors is None or not errors.numel()
                else errors[start : start + n]
                .clone(memory_format=torch.contiguous_format)
                .view(torch.uint8)
                .to(self.device)
            )
            out = torch.zeros(n * stride, dtype=torch.uint8, device=self.device)
            if self.device.type == "mps":
                cfg = (
                    torch.tensor(params, dtype=torch.int64, device="cpu")
                    .int()
                    .to(self.device)
                )
                self.kernel(out, self.plan, cfg, replay, threads=n)
            else:
                with torch.get_device_module(self.device).device(self.device):
                    block = 64 if self._single_logical else 256
                    self.kernel(
                        grid=((n + block - 1) // block, 1, 1),
                        block=(block, 1, 1),
                        args=[out, self.plan, replay, *params],
                    )
            yield start, n, out

    def run(
        self,
        shots: int,
        packed: bool = False,
        errors: torch.Tensor | None = None,
        return_errors: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        mode = 0 if errors is None else 1 if errors.dtype == torch.uint8 else 2
        if errors is not None and (
            errors.dtype not in (torch.uint8, torch.bool)
            or errors.shape
            != (shots, (self.widths[2] + 7) // 8 if mode == 1 else self.widths[2])
        ):
            raise ValueError("Invalid GPU replay dimensions or dtype")
        widths = [(w + 7) // 8 if packed else w for w in self.widths]
        if not return_errors:
            widths[2] = 0
        stride = sum(widths)
        # Keep the draw sequence independent of packing and error output.
        tile = _TILE_BYTES // max(1, stride, 0 if errors is None else errors.shape[1])
        if not tile:
            raise CapabilityError("GPU event row exceeds workspace bound")
        result = (
            [
                torch.empty(
                    (shots, w),
                    device="cpu",
                    dtype=torch.uint8 if packed else torch.bool,
                )
                for w in widths
            ]
            if not stride or shots > tile or not shots
            else []
        )
        for start, n, out in self._tiles(shots, packed, errors, mode, widths, tile):
            # Transfer all fields in one synchronization. The CPU views
            # occupy disjoint contiguous ranges of the same allocation.
            # CUDA scalar launch parameters avoid the configuration upload.
            # A blocking copy keeps the CPU result ready on return, even
            # when the caller runs on a non-default stream.
            if out.is_cuda and out.numel() >= 65536:
                try:
                    host = torch.empty_like(out, device="cpu", pin_memory=True)
                except torch.OutOfMemoryError:
                    host = out.cpu()
                else:
                    host.copy_(out)
            else:
                host = out.cpu()
            if n == shots:
                if not packed:
                    host = host.view(torch.bool)
                result = [
                    part.view(n, w)
                    for part, w in zip(
                        torch.split(host, [n * w for w in widths]), widths, strict=True
                    )
                ]
                break
            out = host
            offset = 0
            for w, dst in zip(widths, result, strict=True):
                if w:
                    dst[start : start + n].view(torch.uint8).copy_(
                        out[offset : offset + n * w].view(n, w)
                    )
                    offset += n * w
        return result[0], result[1], result[2] if return_errors else None

    def sample(
        self, native: ModuleType, handle: object, shots: int, packed: bool
    ) -> torch.Tensor:
        return self.run(shots, packed)[0]


def _event_engine(
    native: ModuleType, handle: object, widths: tuple[int, int, int]
) -> _GpuEvents | None:
    device = os.getenv("FQ_STABILIZER_DEVICE", "cpu")
    return (
        None
        if device in ("cpu", "auto")
        else _GpuEvents(native, handle, device, widths)
    )
