"""Replay-safe Hadamard basis changes for symmetric MPS circuits."""

from __future__ import annotations

import math

import torch

from .precision_prefix import Gate, _parity_eligible


class ParityFrame:
    """Prepare fixed gather maps once and check every new operator on device."""

    @classmethod
    def prepare(cls, n: int, gates: list[Gate], packed: torch.Tensor):
        if {w for w, _ in gates[:n]} != {(i,) for i in range(n)}:
            return None
        chunks = packed.cpu().split([m.numel() for _, m in gates])
        host = [(w, x.view_as(m)) for (w, m), x in zip(gates, chunks, strict=True)]
        if not _parity_eligible(n, host):
            return None
        return cls(n, gates, packed)

    def __init__(self, n: int, gates: list[Gate], packed: torch.Tensor):
        self.n = n
        self.active = torch.empty_like(packed)
        self.identity = torch.eye(2, device=packed.device, dtype=packed.dtype)
        self.h = packed.new_tensor([[1, 1], [1, -1]]) / math.sqrt(2)
        self.restore = torch.empty_like(self.h)
        self.zero = packed.new_zeros(1)
        # An extra zero at the end supplies off-diagonal structural zeros.
        z = packed.numel()
        expected, first, second, sign, scale = [], [], [], [], []
        for j, (w, _) in enumerate(gates):
            start = len(expected)
            if j < n:
                # Only the first column of each preparation is occupied.
                expected.extend((start, start + 1, start, start + 3))
                first.extend((start, z, z, start))
                second.extend([z] * 4)
                sign.extend([1] * 4)
                scale.extend([math.sqrt(2)] * 4)
            elif len(w) == 1:
                expected.extend((start, start + 1, start + 1, start))
                first.extend((start, z, z, start))
                second.extend((start + 1, z, z, start + 1))
                sign.extend((1, 1, 1, -1))
                scale.extend([1] * 4)
            else:
                # diag(a,b,b,a) becomes ((a+b) I + (a-b) XX) / 2.
                for k in range(16):
                    diagonal = k in (0, 5, 10, 15)
                    flip = k in (3, 6, 9, 12)
                    expected.append(
                        start if k in (0, 15) else start + 5 if diagonal else z
                    )
                    first.append(start if diagonal or flip else z)
                    second.append(start + 5 if diagonal or flip else z)
                    sign.append(-1 if flip else 1)
                    scale.append(0.5)
        self.indices = torch.tensor(expected + first + second, device=packed.device)
        self.sign = packed.new_tensor(sign)
        self.scale = packed.new_tensor(scale)

    def refresh(self, packed: torch.Tensor) -> None:
        source = torch.cat((packed, self.zero))
        expected, a, b = source.index_select(0, self.indices).chunk(3)
        transformed = (a + self.sign * b) * self.scale
        valid = (packed == expected).all() & (packed[: 4 * self.n : 4] != 0).all()
        valid = valid & torch.isfinite(transformed).all()
        self.active.copy_(torch.where(valid, transformed, packed))
        self.restore.copy_(torch.where(valid, self.h, self.identity))

    def buffers(self) -> tuple[torch.Tensor, ...]:
        return (
            self.active,
            self.restore,
            self.identity,
            self.h,
            self.zero,
            self.indices,
            self.sign,
            self.scale,
        )
