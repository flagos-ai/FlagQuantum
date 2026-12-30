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


def _identity_ids(overlaps: list[torch.Tensor]) -> set[int]:
    """Check exact identities together, including overlaps of imperfect MPS bases."""
    if not overlaps:
        return set()
    flags = torch.stack(
        [
            (t.diagonal() == 1).all() & (torch.count_nonzero(t) == t.shape[0])
            for t in overlaps
        ]
    )
    return {id(t) for t, flag in zip(overlaps, flags.tolist(), strict=True) if flag}


class FactoredAction:
    """Distribute one common overlap over a sum of local MPO paths.

    Every nearest-neighbor path either starts inside or after the window,
    or ends inside or before it. One exterior matrix therefore always
    carries an overlap. Fuse paths sharing that matrix before applying it.
    """

    def __init__(
        self,
        window: Window,
        paths: list[Path],
        left: list[torch.Tensor],
        right: list[torch.Tensor],
    ) -> None:
        self.window = window
        identities = _identity_ids(left + right)
        right_ids = {id(t) for t in right}
        self.groups: dict[
            tuple[Pair, bool],
            tuple[torch.Tensor | None, list[tuple[Pair, torch.Tensor | None, complex]]],
        ] = {}
        for source, target, lhs, rhs, weight in paths:
            on_right = id(rhs) in right_ids
            shared, other = (rhs, lhs) if on_right else (lhs, rhs)
            key = (target, on_right)
            if key not in self.groups:
                self.groups[key] = (None if id(shared) in identities else shared, [])
            self.groups[key][1].append(
                (source, None if id(other) in identities else other, weight)
            )

    def __call__(
        self, x: torch.Tensor, remote: dict[Pair, torch.Tensor] | None = None
    ) -> torch.Tensor:
        y = torch.zeros_like(x)
        inputs = {key: self.window.view(x, key) for key in self.window.parts}
        if remote:
            inputs.update(remote)
        for (key, on_right), (overlap, terms) in self.groups.items():
            out = self.window.view(y, key)
            acc = out if overlap is None else torch.zeros_like(out)
            for source, operator, weight in terms:
                block = inputs[source]
                if operator is None:
                    acc.add_(block, alpha=weight)
                elif on_right:
                    acc.addmm_(operator, block, alpha=weight)
                else:
                    acc.addmm_(block, operator.T, alpha=weight)
            if overlap is not None:
                if on_right:
                    out.addmm_(acc, overlap.T)
                else:
                    out.addmm_(overlap, acc)
        return y
