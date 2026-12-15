"""Experimental Metal batch matching for short, byte-aligned surgery windows."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.accelerator import _AcceleratorReplay
from flagquantum.qec._surgery.accelerator import _tables as _tables

# Each pair entry holds distance, two XOR words, and an ambiguity bit.
# An even subset is indexed by dropping its low bit (fixed by parity).
_SHADER = """
#include <metal_stdlib>
using namespace metal;
kernel void match_rows(device int* out, device uchar* data,
                       device const uint4* pairs, device const int* plan,
                       uint shot [[thread_position_in_grid]]) {
    const uint inf = 1073741823u;
    uint labels = plan[1], prediction = 0;
    device uchar* row = data + shot * uint(plan[0]);
    out[shot] = -1;
    for (int w = 0; w < plan[2]; ++w) {
        device const int* cut = plan + 3 + 4*w;
        uint left = cut[0], stop = cut[1], right = cut[2];
        uint size = right - left + 1;
        uint pending[32], used = 0;
        for (uint j = left; j < right; j += 8) {
            uint bits = row[j/8];
            while (bits) {
                if (used == 32) return;
                pending[used++] = j - left + ctz(bits);
                bits &= bits - 1;
            }
        }
        uint2 delta = uint2(0);
        while (used) {
            uint nodes[8], count = 0;
            uint component = pairs[uint(cut[3]) + pending[used-1]*(size+1)].w;
            for (uint p = 0; p < used;) {
                uint id = pending[p];
                if (pairs[uint(cut[3]) + id*(size+1)].w == component) {
                    if (count == 8) return;
                    nodes[count++] = id;
                    pending[p] = pending[--used];
                } else {
                    ++p;
                }
            }
            if (count & 1) nodes[count++] = size - 1;
            uint4 dp[128];
            dp[0] = uint4(0);
            uint limit = 1u << (count - 1);
            for (uint k = 1; k < limit; ++k) {
                uint mask = (k << 1) | (popcount(k) & 1);
                uint i = ctz(mask);
                uint rest = mask & (mask - 1);
                uint4 best = uint4(inf, 0, 0, 1);
                for (uint todo = rest; todo; todo &= todo - 1) {
                    uint j = ctz(todo);
                    uint4 edge = pairs[uint(cut[3]) + nodes[i]*size + nodes[j]];
                    uint4 sub = dp[(rest ^ (1u << j)) >> 1];
                    uint4 trial = uint4(edge.x + sub.x, edge.yz ^ sub.yz, edge.w | sub.w);
                    if (trial.x < best.x) best = trial;
                    else if (trial.x == best.x)
                        best.w |= trial.w | uint(any(trial.yz != best.yz));
                }
                dp[k] = best;
            }
            uint4 answer = dp[limit - 1];
            if (answer.w || answer.x >= inf) return;
            delta ^= answer.yz;
        }
        prediction ^= delta.x & ((1u << labels) - 1);
        for (uint part = 0; part < 2; ++part) {
            uint flips = delta[part];
            if (!part) flips &= ~((1u << labels) - 1);
            while (flips) {
                uint pos = stop + 32*part + ctz(flips) - labels;
                if (pos >= right) return;
                row[pos/8] ^= uchar(1u << (pos%8));
                flips &= flips - 1;
            }
        }
    }
    out[shot] = int(prediction);
}
"""


class _MetalReplay(_AcceleratorReplay):
    """Match packed rows on Apple GPUs."""

    def _prepare(self, pairs: NDArray[np.int32], plan: NDArray[np.int32]) -> None:
        if not torch.backends.mps.is_available() or not hasattr(
            torch.mps, "compile_shader"
        ):
            raise CapabilityError("requires Metal and torch.mps.compile_shader")
        self.shader = torch.mps.compile_shader(_SHADER)
        self.pairs = torch.from_numpy(pairs).to("mps")
        self.plan = torch.from_numpy(plan).to("mps")

    def _match(self, events: NDArray[np.uint8]) -> NDArray[np.int32]:
        data = torch.from_numpy(np.ascontiguousarray(events)).to("mps")
        out = torch.empty(len(events), dtype=torch.int32, device="mps")
        self.shader.match_rows(out, data, self.pairs, self.plan)
        return out.cpu().numpy()
