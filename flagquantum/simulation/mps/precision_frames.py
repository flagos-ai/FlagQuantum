"""Strict double-precision retry in local Schmidt or parity bases."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import torch

from .models import MPSConfig, MPSTruncationRecord
from .precision_prefix import Gate
from .state import MPSState


def parity_gates(n: int, gates: list[Gate]) -> list[Gate] | None:
    """Recognize product |+> preparation followed by X rotations and ZZ gates."""
    if len(gates) < n or {w for w, _ in gates[:n]} != {(i,) for i in range(n)}:
        return None
    result = []
    for j, (w, matrix) in enumerate(gates):
        m = matrix.numpy()
        if j < n:
            if m[0, 0] != m[1, 0]:
                return None
            op = np.eye(2) * (np.sqrt(2) * m[0, 0])
        elif len(w) == 1:
            if m[0, 0] != m[1, 1] or m[0, 1] != m[1, 0]:
                return None
            op = np.diag([m[0, 0] + m[0, 1], m[0, 0] - m[0, 1]])
        else:
            a, b = m[0, 0], m[1, 1]
            if not np.array_equal(m, np.diag([a, b, b, a])):
                return None
            op = np.eye(4) * ((a + b) / 2) + np.eye(4)[::-1] * ((a - b) / 2)
        result.append((w, torch.from_numpy(op)))
    h = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex128) / np.sqrt(2)
    result.extend(((i,), h) for i in range(n))
    return result


@lru_cache(maxsize=256)
def _components(shape: tuple[int, int], support: bytes):
    """Cache only the exact nonzero pattern of small retry matrices.

    Values, singular vectors and truncation decisions are always recomputed.
    The input bytes are in C order, including for strided views.
    """
    mask = np.frombuffer(support, dtype=np.bool_).reshape(shape)
    todo = mask.any(axis=1)
    parts = []
    while todo.any():
        c = mask[todo.argmax()]
        while True:
            r = mask[:, c].any(axis=1)
            more = mask[r].any(axis=0)
            if (more == c).all():
                break
            c = more
        todo[r] = False
        r.flags.writeable = c.flags.writeable = False
        parts.append((r, c))
    return tuple(parts)


def _split(x: Any, cap: int):
    """Use independent SVDs for disconnected exact support, then globally sort."""
    rows, cols = x.shape
    rank = min(cap, rows, cols)
    if (
        x.all()
        or x.any(axis=1).all()
        and x.any(axis=0).all()
        and (x != 0).all(axis=1).any()
    ):
        u, s, v = np.linalg.svd(x, full_matrices=False)
        scale = np.sqrt(s[:rank])
        return u[:, :rank] * scale, scale[:, None] * v[:rank], s
    parts = []
    for r, c in _components(x.shape, (x != 0).tobytes()):
        u, s, v = np.linalg.svd(x[r][:, c], full_matrices=False)
        parts.extend((val, r, c, u[:, j], v[j]) for j, val in enumerate(s))
    parts.sort(key=lambda p: -p[0])
    a = np.zeros((rows, rank), complex)
    b = np.zeros((rank, cols), complex)
    s = np.zeros(min(rows, cols))
    for j, (val, r, c, u, v) in enumerate(parts):
        s[j] = val
        if j < rank:
            a[r, j] = u * np.sqrt(val)
            b[j, c] = v * np.sqrt(val)
    return a, b, s


def candidate(n: int, gates: list[Gate], cap: int, *, schmidt: bool) -> MPSState:
    """Keep free product sites in |0> and expose exact zeros on first interaction."""
    records = []
    swaps = splits = 0
    center = None
    sites = [np.array([1, 0], complex).reshape(2, 1, 1)] * n
    frames = [np.eye(2, dtype=complex)] * n
    free = set(range(n)) if schmidt else set()

    def step(i, op=None):
        nonlocal swaps, splits, center
        a, b = sites[i : i + 2]
        rows, cols = a.shape[1], b.shape[2]
        pair = a[:, None] @ b[None, :]
        if op is None:
            pair = pair.swapaxes(0, 1)
        else:
            pair = (op @ pair.reshape(4, -1)).reshape(2, 2, rows, cols)
        x = pair.transpose(0, 2, 1, 3).reshape(2 * rows, 2 * cols)
        u, v, s = _split(x, cap)
        splits += 1
        swaps += int(op is None)
        center = i + 1
        if len(s) > cap:
            records.append(
                MPSTruncationRecord(i, cap, len(s), float(s[cap:] @ s[cap:]), cap, 0.0)
            )
        sites[i] = u.reshape(2, rows, -1)
        sites[i + 1] = v.reshape(-1, 2, cols).transpose(1, 0, 2)

    for wires, m in gates:
        op = m.numpy()
        if len(wires) == 1:
            i = wires[0]
            if i in free:
                vec = (op @ frames[i])[:, 0]
                length = np.hypot(abs(vec[0]), abs(vec[1]))
                if not length:
                    raise ValueError("Zero product input")
                a, b = vec / length
                frames[i] = np.array([[a, -b.conjugate()], [b, a.conjugate()]])
                sites[i] = sites[i] * length
                continue
            sites[i] = np.einsum("pq,qab->pab", op @ frames[i], sites[i])
            frames[i] = np.eye(2)
            continue
        a, b = wires
        # Fixed 2x2 factors. Keep the same row and column order as kron.
        basis = np.multiply.outer(frames[a], frames[b]).transpose(0, 2, 1, 3)
        op = op @ basis.reshape(4, 4)
        if a in free and b in free:
            u, s, v = np.linalg.svd(op[:, 0].reshape(2, 2))
            frames[a], frames[b] = u, v.T
            op = np.zeros((4, 4), complex)
            op[0, 0], op[3, 0] = s
        else:
            frames[a] = frames[b] = np.eye(2)
        free.difference_update(wires)
        lo, hi = sorted(wires)
        mid = (lo + hi) // 2
        route = (*range(lo, mid), *range(hi - 1, mid, -1))
        for i in route:
            step(i)
        if a != lo:
            op = op.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
        step(mid, op)
        for i in reversed(route):
            step(i)
    tensors = [
        torch.from_numpy(np.einsum("pq,qab->apb", op, x)).contiguous().unsqueeze(0)
        for op, x in zip(frames, sites, strict=True)
    ]
    state = MPSState(tensors, config=MPSConfig(max_bond=cap))
    state.local_swap_count = swaps
    state.eager_two_site_regions = splits
    state.orthogonality_center = center
    state.truncation_records.extend(records)
    state.truncation_errors.extend(
        r.discarded_weight for r in records if r.discarded_weight > 0
    )
    state.svd_gradient_method = "none"
    return state
