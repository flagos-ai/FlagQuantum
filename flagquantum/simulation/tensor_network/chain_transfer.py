"""Exact transfer matrices for folded open chains with alternating CX rows."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import CircuitIR


@dataclass(frozen=True)
class ChainTransfer:
    """Device constants for a contiguous, pair-aligned interval of sites."""

    incoming: tuple[torch.Tensor, ...]
    controls: tuple[torch.Tensor, ...]
    family: torch.Tensor
    flip: torch.Tensor
    signs: torch.Tensor
    end: torch.Tensor
    indices: torch.Tensor
    last: bool
    depth: int
    width: int

    @classmethod
    def build(
        cls,
        program: CircuitIR,
        order: tuple[int, ...],
        z: tuple[int, ...],
        start: int,
        stop: int,
        device: torch.device,
    ) -> ChainTransfer | None:
        """Check every folded row before gathering the rank's angle slots."""
        n = program.n_wires
        if (
            not (0 <= start < stop <= n)
            or start % 2
            or stop % 2
            or n % 2
            or z != (*range(0, n, 2), n - 1)
        ):
            return None
        # The final odd CX row cancels in the observable. Rotations on
        # unobserved odd sites are absent and have identically zero gradient.
        rows, rest = divmod(len(order) - len(z), n)
        d = rows + 1
        if rest or d not in (6, 8, 10, 12, 14, 16):
            return None
        slots = {pos: i for i, pos in enumerate(order)}
        if len(slots) != len(order):
            return None
        ops = program.instructions
        families = []
        offsets = []
        pos = 0
        for layer in range(d):
            for wire in range(n):
                slot = len(order)
                axis = 0
                if layer < d - 1 or wire % 2 == 0 or wire == n - 1:
                    if pos >= len(ops) or pos not in slots:
                        return None
                    op = ops[pos]
                    if op.wires != (wire,) or op.name not in ("ry", "rx", "rz"):
                        return None
                    axis = ("ry", "rx", "rz").index(op.name)
                    slot = slots[pos]
                    pos += 1
                if start <= wire < stop:
                    families.append(axis)
                    offsets.append(slot)
            if layer < d - 1:
                for i in range(layer % 2, n - 1, 2):
                    if (
                        pos >= len(ops)
                        or ops[pos].name != "cx"
                        or ops[pos].wires != (i, i + 1)
                    ):
                        return None
                    pos += 1
        if pos != len(ops):
            return None
        m = d // 2
        indices = torch.arange(2**m, device=device)
        bits = [(indices >> i) & 1 for i in range(m)]
        c = tuple(b[None, :] for b in bits)
        r = tuple(b[: 2 ** (m - 1), None] for b in bits[:-1])
        family = torch.tensor(families, device=device).view(d, -1)
        eye = torch.eye(2, dtype=torch.complex128, device=device)
        flip = torch.stack([eye, eye.flip(0)])
        signs = torch.tensor([1.0, 1.0, -1.0, -1.0], device=device, dtype=torch.float64)
        end = torch.tensor([1.0, -1.0, -1.0, 1.0], device=device, dtype=torch.float64)
        return cls(
            r,
            c,
            family,
            flip,
            signs,
            end,
            torch.tensor(offsets, device=device),
            stop == n,
            d,
            stop - start,
        )

    @property
    def transfer_count(self) -> int:
        """Number of dense matrices built before the local product tree."""
        pairs = self.width // 2
        # At depth ten a dense 256 x 256 complex transfer costs 1 MiB.
        # Merge neighbours and keep any unpaired tail in the same batch.
        return (pairs + 1) // 2 if self.depth == 10 else pairs

    @property
    def matrix_bytes(self) -> int:
        """A dense double layer remains local even for a vector exchange."""
        side = 1 << (self.depth - 2)
        return side * side * self.flip.element_size()

    def boundary(self, angles: torch.Tensor, *, vector: bool) -> torch.Tensor:
        """Build a transfer matrix, or its open-end vector for a single cut."""
        a = (
            torch.nn.functional.pad(angles, (0, 1))
            .index_select(0, self.indices)
            .view(self.depth, self.width)
        )
        return _boundary(a, self, vector)


def _boundary(a: torch.Tensor, meta: ChainTransfer, vector: bool) -> torch.Tensor:
    r, c = meta.incoming, meta.controls
    family, flip, signs, end = meta.family, meta.flip, meta.signs, meta.end
    last = meta.last
    d, n = a.shape
    m = d // 2
    b = 2 ** (m - 1)
    z = torch.zeros_like(a)
    co, si = torch.cos(a / 2), torch.sin(a / 2)
    ry = torch.stack([co, -si, si, co], -1)
    rx = torch.stack([co, -1j * si, -1j * si, co], -1)
    rz = torch.stack([co - 1j * si, z, z, co + 1j * si], -1)
    gates = torch.where(
        (family == 0)[..., None],
        ry.to(torch.complex128),
        torch.where((family == 1)[..., None], rx, rz),
    ).view(d, n, 2, 2)
    ev, od = gates[:, ::2], gates[:, 1::2]
    # Collapse rotations around each incoming controlled flip.
    u = torch.cat([ev[1:-1:2], od[::2]])
    v = torch.cat([ev[2::2], od[1::2]])
    h = v[:, :, None] @ flip @ u[:, :, None]
    e = ev[0, :, c[0], 0]
    o = h[m - 1, :, c[0], r[0], 0]
    for i in range(m - 1):
        e = e * h[i, :, r[i], c[i + 1], c[i]]
        if i:
            o = o * h[m - 1 + i, :, c[i], r[i], r[i - 1]]
    e = e[:, :, :, None] * ev[-1, :, :, c[-1].flatten()].transpose(-1, -2)[:, None]
    o = o[:, :, :, None] * h[-1].transpose(-1, -2)[:, c[-1], r[-1]]
    # Keep the odd site output and the even site output as Kraus indices.
    w = torch.bmm(
        e.transpose(2, 3).reshape(n // 2, b * 2, 2 * b),
        o.transpose(1, 2).reshape(n // 2, b * 2, b * 2),
    )
    w = w.view(n // 2, b, 2, b, 2).transpose(2, 3).flatten(-2)
    if last:
        tail = w[-1:].sum(2, keepdim=True)
        w = torch.cat([w[:-1], torch.nn.functional.pad(tail, (0, 0, 0, b - 1))])
        sign = torch.cat([signs.expand(n // 2 - 1, 4), end[None]])[:, None, None]
    else:
        sign = signs
    if vector and d > 10:
        return _sweep_boundary(w, sign, last)
    if d > 10:
        raise ValueError("deep chain replay requires an open-end vector")
    count = meta.transfer_count
    if count < len(w):
        # Contract the internal control history on the ket before
        # forming the double layer. Flatten the two output indices
        # in the same order for amplitudes and observable signs.
        joined = len(w) // 2
        stop = 2 * joined
        lhs = w[:stop:2].transpose(2, 3).reshape(joined, 4 * b, b)
        rhs = w[1::2].reshape(joined, b, 4 * b)
        merged = (
            torch.bmm(lhs, rhs).view(joined, b, 4, b, 4).transpose(2, 3).flatten(-2)
        )
        weights = sign.reshape(-1, 4).expand(len(w), 4)
        sign = (weights[:stop:2, :, None] * weights[1::2, None, :]).flatten(1)
        if joined < count:
            # The last pair has only four output channels. Zero padding
            # preserves its Gram product and its terminal observable.
            merged = torch.cat([merged, torch.nn.functional.pad(w[-1:], (0, 12))])
            sign = torch.cat([sign, torch.nn.functional.pad(weights[-1:], (0, 12))])
        w = merged
        sign = sign[:, None, None]
    channels = w.shape[-1]
    # A batched Gram product traces the outputs without materializing
    # a separate transfer matrix for each output channel.
    gram = torch.bmm(
        (w * sign).reshape(count, b * b, channels), w.reshape(count, b * b, channels).mH
    )
    transfer = gram.view(count, b, b, b, b).transpose(2, 3)
    t = transfer.reshape(count, b * b, b * b)
    while len(t) > (2 if vector else 1):
        pair = torch.bmm(t[:-1:2], t[1::2])
        t = torch.cat([pair, t[-1:]]) if len(t) % 2 else pair
    if vector:
        # With only two ranks, the left interval starts at history zero
        # and the right interval ends there. Project before the last
        # product to avoid building unused rows or columns.
        if last:
            tail = t[-1, :, 0]
            return t[0] @ tail if len(t) == 2 else tail
        head = t[0, 0]
        return head @ t[1] if len(t) == 2 else head
    return t[0]


def _sweep_boundary(w: torch.Tensor, sign: torch.Tensor, last: bool) -> torch.Tensor:
    """Apply the signed Kraus maps directly to one open boundary.

    Each history has b amplitudes. Propagating a b by b environment
    avoids the b**4 entries of each double-layer transfer. Reverse the
    site order on the right interval. On the left, transpose without
    conjugating because the final join is bilinear.
    """
    pairs, side, _, channels = w.shape
    weights = sign.reshape(-1, channels).expand(pairs, channels)
    maps = w.permute(0, 3, 1, 2)
    if not last:
        maps = maps.transpose(-1, -2)
    maps = maps.contiguous()
    edge = w.new_zeros((side, side))
    edge[0, 0].fill_(1)
    for i in reversed(range(pairs)) if last else range(pairs):
        block = maps[i]
        edge = ((block @ edge @ block.mH) * weights[i, :, None, None]).sum(0)
    return edge.flatten()


def transfer_pullback(
    angles: torch.Tensor, local: torch.Tensor, peers: torch.Tensor, index: int
) -> torch.Tensor:
    """Differentiate only the local block inside the global scalar contraction.

    The left boundary starts in the zero history. The last interval sums
    the open right histories coherently and places the result in column zero.
    Each interval contributes a disjoint angle gradient. Only the replicated
    value needs averaging before the existing sum.
    """
    if len(peers) == 2:
        # Both vectors already include the bra. This dot is bilinear.
        objective = (local @ peers[1 - index]).real
    else:
        value = (local if index == 0 else peers[0])[0]
        for i in range(1, len(peers)):
            value = value @ (local if i == index else peers[i])
        objective = value[0].real
    (gradient,) = torch.autograd.grad(objective, angles)
    return torch.cat((objective.detach().view(1) / len(peers), gradient))
