"""Bounded batches of small allowed MPO paths for a fixed U(1) window."""

from __future__ import annotations

import torch

from .u1 import Pair, Window

Path = tuple[Pair, Pair, torch.Tensor, torch.Tensor, complex]


def _padded_indices(metadata: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Map a batch of padded rectangles into contiguous unpadded storage."""
    row = torch.arange(height, device=metadata.device).view(1, -1, 1)
    col = torch.arange(width, device=metadata.device).view(1, 1, -1)
    start, h, w = metadata.view(-1, 3, 1, 1).unbind(1)
    return (start + row * w + col).masked_fill((row >= h) | (col >= w), -1)


def _pack(matrices: list[torch.Tensor], side: int) -> torch.Tensor:
    """Share source storage when the same environment occurs in several paths."""
    offsets: dict[int, int] = {}
    pieces = []
    metadata = []
    position = 0
    for x in matrices:
        if id(x) not in offsets:
            offsets[id(x)] = position
            pieces.append(x.flatten())
            position += x.numel()
        metadata.append((offsets[id(x)], x.shape[0], x.shape[1]))
    flat = torch.cat([*pieces, matrices[0].new_zeros(1)])
    return flat[_padded_indices(torch.tensor(metadata, device=flat.device), side, side)]


class Batch:
    """Pay packing costs once and contract all paths in two batched products."""

    @classmethod
    def bind(cls, window: Window, paths: list[Path]) -> Batch | None:
        if len(paths) < 8:
            return None
        h = max(max(lhs.shape) for _, _, lhs, _, _ in paths)
        w = max(max(rhs.shape) for _, _, _, rhs, _ in paths)
        # Keep padding out of large windows and limit the two factors, input
        # and intermediate to about one million complex elements altogether.
        if len(paths) * (h + w) ** 2 > 2**20:
            return None
        return cls(window, paths, h, w)

    def __init__(self, window: Window, paths: list[Path], h: int, w: int) -> None:
        like = paths[0][2]
        device = like.device
        weights = like.new_tensor([p[4] for p in paths])
        self.left = _pack([p[2] for p in paths], h) * weights[:, None, None]
        self.right = _pack([p[3] for p in paths], w).transpose(1, 2)
        inputs = []
        outputs: dict[Pair, list[int]] = {key: [] for key in window.parts}
        for j, (source, target, lhs, rhs, _) in enumerate(paths):
            inputs.append((window.parts[source].start, lhs.shape[1], rhs.shape[1]))
            outputs[target].append(j * h * w)
        self.source = _padded_indices(torch.tensor(inputs, device=device), h, w)
        # Invert the output scatter so every entry is reduced in a fixed
        # path order even when the same block receives several contributions.
        degree = max(map(len, outputs.values()))
        table = []
        for key, offsets in outputs.items():
            span = window.parts[key]
            cols = window.right[sum(key)]
            table.append(
                [span.start, cols, *offsets, *([-1] * (degree - len(offsets)))]
            )
        meta = torch.tensor(table, device=device)
        linear = torch.arange(window.size, device=device)
        block = torch.searchsorted(meta[1:, 0].contiguous(), linear, right=True)
        sizes = meta[block]
        local = linear - sizes[:, 0]
        index = (local // sizes[:, 1]) * w + local % sizes[:, 1]
        start = sizes[:, 2:]
        self.target = (start + index[:, None]).masked_fill(start < 0, -1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        blocks = torch.cat((x, x.new_zeros(1)))[self.source]
        values = torch.bmm(torch.bmm(self.left, blocks), self.right)
        flat = torch.cat((values.flatten(), x.new_zeros(1)))
        return flat[self.target].sum(1)
