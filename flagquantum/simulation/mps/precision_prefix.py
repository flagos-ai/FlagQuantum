"""Opt-in host precision prefix for prebuilt local MPS forwards."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import Any

import torch

from .models import MPSConfig, MPSTruncationRecord
from .state import MPSState, _balanced_forward

Gate = tuple[tuple[int, ...], torch.Tensor]


def _split(ctx: Any, x: Any, cap: int) -> tuple[Any, Any, list[Any]]:
    """Diagonalize the smaller Gram matrix, then measure projected norms.

    No eigenvalue is clipped or used as a rank threshold. Measuring each
    column of X V directly avoids taking square roots of noisy eigenvalues.
    """
    if x.cols > x.rows:
        left, right, values = _split(ctx, x.H, cap)
        return right.H, left.H, values
    if x.cols == 1:
        norm = ctx.norm(x)
        root = ctx.sqrt(norm)
        return (
            (x / root if root else ctx.zeros(x.rows, 1)),
            ctx.matrix([[root]]),
            [norm],
        )
    _, vectors = ctx.eighe(x.H * x)
    columns = x * vectors
    norms = [ctx.norm(columns[:, j]) for j in range(x.cols)]
    order = sorted(range(x.cols), key=norms.__getitem__, reverse=True)
    rank = min(cap, x.cols)
    left = ctx.zeros(x.rows, rank)
    right = ctx.zeros(rank, x.cols)
    for k, j in enumerate(order[:rank]):
        root = ctx.sqrt(norms[j])
        if root:
            left[:, k] = columns[:, j] / root
            right[k, :] = root * vectors[:, j].H
    return left, right, [norms[j] for j in order]


def _block_split(ctx: Any, x: Any, cap: int) -> tuple[Any, Any, list[Any]]:
    """Separate disconnected rows and columns using exact zeros only."""
    edges = [{j for j in range(x.cols) if x[i, j]} for i in range(x.rows)]
    todo = {i for i, t in enumerate(edges) if t}
    pieces = []
    while todo:
        rows = {min(todo)}
        while True:
            columns = set().union(*(edges[r] for r in rows))
            expanded = {r for r in todo if edges[r] & columns}
            if expanded == rows:
                break
            rows = expanded
        if len(rows) == x.rows and len(columns) == x.cols:
            return _split(ctx, x, cap)
        todo -= rows
        ix, iy = sorted(rows), sorted(columns)
        block = ctx.matrix([[x[i, j] for j in iy] for i in ix])
        factor, r, s = _split(ctx, block, cap)
        pieces.extend((v, factor, r, ix, iy, j) for j, v in enumerate(s))
    pieces.sort(key=lambda item: -item[0])
    width = min(x.rows, x.cols)
    rank = min(cap, width)
    left = ctx.zeros(x.rows, rank)
    right = ctx.zeros(rank, x.cols)
    for k, (_, factor, r, ix, iy, j) in enumerate(pieces[:rank]):
        for t, i in enumerate(ix):
            left[i, k] = factor[t, j]
        for t, i in enumerate(iy):
            right[k, i] = r[j, t]
    values = [v[0] for v in pieces] + [ctx.zero] * (width - len(pieces))
    return left, right, values


class _ParityTieError(ArithmeticError):
    """The truncation could select different vectors across symmetry sectors."""


def _parity_eligible(n: int, gates: Sequence[Gate]) -> bool:
    """Check the exact symmetry of a zero-input preparation and its suffix."""
    if {w for w, _ in gates[:n]} != {(j,) for j in range(n)}:
        return False
    for j, (w, matrix) in enumerate(gates):
        m = matrix.tolist()
        if j < n:
            if m[0][0] != m[1][0] or not m[0][0]:
                return False
        elif len(w) == 1:
            if m[0][0] != m[1][1] or m[0][1] != m[1][0]:
                return False
        else:
            a, b = m[0][0], m[1][1]
            if m != [[a, 0, 0, 0], [0, b, 0, 0], [0, 0, b, 0], [0, 0, 0, a]]:
                return False
    return True


def _parity_operator(ctx: Any, op: Any, preparing: bool) -> Any:
    """Conjugate by local Hadamards without rounding gate sums to double."""
    if preparing:
        # Only the first column acts on the product input.
        return ctx.eye(2) * (ctx.sqrt(2) * op[0, 0])
    if op.rows == 2:
        return ctx.diag([op[0, 0] + op[0, 1], op[0, 0] - op[0, 1]])
    a, b = op[0, 0], op[1, 1]
    result = ctx.eye(4) * ((a + b) / 2)
    for i in range(4):
        result[i, 3 - i] = (a - b) / 2
    return result


def _run(
    n: int,
    gates: Sequence[Gate],
    cap: int,
    end: int,
    digits: int,
    device: torch.device,
    *,
    route_cut: str = "",
    parity: bool = False,
) -> MPSState:
    from mpmath import mp

    ctx = mp.clone()
    ctx.dps = digits
    sites = [[ctx.ones(1, 1), ctx.zeros(1, 1)] for _ in range(n)]
    frames = [ctx.eye(2) for _ in range(n)]
    if parity and (route_cut or end != len(gates)):
        raise ValueError("Parity frames require the full circuit")
    free = set() if parity else set(range(n))
    records = []
    swaps = 0
    splits = 0
    center = None

    def pair(i: int, op: Any = None, reverse: bool = False) -> None:
        nonlocal swaps, splits, center
        first, second = sites[i : i + 2]
        rows, cols = first[0].rows, second[0].cols
        blocks = [a * b for a in first for b in second]
        flip = (0, 2, 1, 3)
        if op is None:
            blocks = [blocks[k] for k in flip]
            swaps += 1
        else:
            perm = flip if reverse else range(4)
            blocks = [
                sum(
                    (
                        op[perm[j], perm[k]] * blocks[k]
                        for k in range(4)
                        if op[perm[j], perm[k]]
                    ),
                    ctx.zeros(rows, cols),
                )
                for j in range(4)
            ]
        x = ctx.zeros(2 * rows, 2 * cols)
        for j, block in enumerate(blocks):
            p, q = divmod(j, 2)
            x[p * rows : (p + 1) * rows, q * cols : (q + 1) * cols] = block
        left, right, values = _block_split(ctx, x, cap)
        # Compare the boundary pair on its own scale. Tiny singular values
        # are retained and still participate in the convergence test.
        if (
            parity
            and len(values) > cap
            and values[cap - 1]
            and (values[cap - 1] - values[cap] <= values[cap - 1] * ctx.sqrt(ctx.eps))
        ):
            raise _ParityTieError
        sites[i] = [left[:rows, :], left[rows:, :]]
        sites[i + 1] = [right[:, :cols], right[:, cols:]]
        if len(values) > cap:
            records.append(
                MPSTruncationRecord(
                    bond=i,
                    kept_rank=cap,
                    original_rank=len(values),
                    discarded_weight=float(ctx.fsum(s * s for s in values[cap:])),
                    max_bond=cap,
                    cutoff=0.0,
                    source="two_site",
                )
            )
        splits += 1
        center = i + 1

    # Resume the final remote gate at its original balanced pivot. Moving
    # frames with the physical axes is necessary until routing is restored.
    pending: tuple[int, ...] = ()
    incoming: tuple[int, ...] = ()
    central = None
    if route_cut and (
        route_cut not in ("left", "center")
        or not 0 < end <= len(gates)
        or len(gates[end - 1][0]) != 2
        or abs(gates[end - 1][0][0] - gates[end - 1][0][1]) < 2
    ):
        raise ValueError("Expected a remote gate for a precision cut")
    for index, (wires, matrix) in enumerate(gates[:end], 1):
        op = ctx.matrix(matrix.detach().cpu().tolist())
        if parity:
            op = _parity_operator(ctx, op, index <= n)
        if len(wires) == 1:
            i = wires[0]
            if not parity:
                op = op * frames[i]
            if i in free:
                length = ctx.norm(op[:, 0])
                if not length:
                    raise ValueError("Zero product input after a single-site gate")
                u, v = op[0, 0] / length, op[1, 0] / length
                frames[i] = ctx.matrix([[u, -ctx.conj(v)], [v, ctx.conj(u)]])
                sites[i] = [length * a for a in sites[i]]
                continue
            if not parity:
                frames[i] = ctx.eye(2)
            a, b = sites[i]
            if parity:
                sites[i] = [op[0, 0] * a, op[1, 1] * b]
            else:
                sites[i] = [op[p, 0] * a + op[p, 1] * b for p in range(2)]
            continue
        a, b = wires
        lo, hi = sorted(wires)
        mid = (lo + hi) // 2
        route = (*range(lo, mid), *range(hi - 1, mid, -1))
        if index == end and route_cut == "left":
            for i in range(lo, mid):
                pair(i)
                frames[i], frames[i + 1] = frames[i + 1], frames[i]
            incoming = route[mid - lo :]
            pending = route[::-1]
            central = (matrix, mid, a > b)
            break
        # Fold local frames into the next physical operator. Routing SWAPs
        # merely carry these frames along and restore the logical order.
        if not parity:
            basis = ctx.matrix(4, 4)
            for j in range(4):
                for k in range(4):
                    basis[j, k] = frames[a][j // 2, k // 2] * frames[b][j % 2, k % 2]
            op = op * basis
        if a in free and b in free:
            # The only occupied input is |00>. Its Schmidt basis leaves
            # exact structural zeros in later routing matrices.
            u, s, v = ctx.svd_c(
                ctx.matrix([[op[0, 0], op[1, 0]], [op[2, 0], op[3, 0]]])
            )
            frames[a], frames[b] = u, v.T
            op = ctx.zeros(4, 4)
            op[0, 0], op[3, 0] = s[0], s[1]
        elif not parity:
            frames[a], frames[b] = ctx.eye(2), ctx.eye(2)
        free.difference_update(wires)
        for i in route:
            pair(i)
        pair(mid, op, wires[0] != lo)
        if index == end and route_cut == "center":
            for i in route:
                frames[i], frames[i + 1] = frames[i + 1], frames[i]
            pending = route[::-1]
            break
        for i in reversed(route):
            pair(i)

    if parity:
        frames = [ctx.matrix([[1, 1], [1, -1]]) / ctx.sqrt(2)] * n
    for i, op in enumerate(frames):
        a, b = sites[i]
        sites[i] = [op[p, 0] * a + op[p, 1] * b for p in range(2)]

    def convert(site: list[Any]) -> torch.Tensor:
        data = [[[complex(v) for v in row] for row in a.tolist()] for a in site]
        return (
            torch.tensor(data, dtype=torch.complex128, device=device)
            .transpose(0, 1)
            .unsqueeze(0)
            .contiguous()
        )

    state = MPSState([convert(site) for site in sites], config=MPSConfig(max_bond=cap))
    state.local_swap_count = swaps
    state.eager_two_site_regions = splits
    state.orthogonality_center = center
    state.truncation_records.extend(records)
    state.truncation_errors.extend(
        r.discarded_weight for r in records if r.discarded_weight > 0
    )
    state.svd_gradient_method = "none"
    if central is not None:
        for bond in incoming:
            state.apply_swap(bond)
        matrix, pivot, reverse = central
        state.apply_two(
            matrix.to(dtype=torch.complex128, device=device), pivot, reverse=reverse
        )
    for bond in pending:
        state.apply_swap(bond)
    for wires, matrix in gates[end:]:
        op = matrix.to(dtype=torch.complex128, device=device)
        if len(wires) == 1:
            state.apply_one(op, wires[0])
        elif abs(wires[1] - wires[0]) == 1:
            state.apply_two(op, min(wires), reverse=wires[0] > wires[1])
        else:
            state.apply_two_remote(op, wires)
    return state


def _prefix_end(n: int, gates: Sequence[Gate], layers: int = 2) -> int:
    """Include the requested runs of two-site gates and their preceding rotations."""
    end = len(gates)
    runs = 0
    pair = False
    for i, (wires, op) in enumerate(gates):
        k = len(wires)
        if (
            k not in (1, 2)
            or len(set(wires)) != k
            or not all(type(w) is int and 0 <= w < n for w in wires)
            or not isinstance(op, torch.Tensor)
            or op.layout != torch.strided
            or op.dtype not in (torch.complex64, torch.complex128)
            or op.shape != (1 << k, 1 << k)
            or op.requires_grad
        ):
            raise ValueError("Expected static one- or two-site complex gates")
        if k == 2 and not pair:
            runs += 1
        if pair and k == 1 and runs == layers:
            end = i
        pair = k == 2
    if not runs:
        raise ValueError("Precision prefix requires a two-site gate")
    return end


def _inner(a: MPSState, b: MPSState) -> complex:
    env = a.tensors[0].new_ones((1, 1))
    for left, right in zip(a.tensors, b.tensors, strict=True):
        env = sum(left[0, :, k, :].mH @ env @ right[0, :, k, :] for k in (0, 1))
    return complex(env.item())


def _agree(a: MPSState, b: MPSState) -> bool:
    x, y = _inner(a, a).real, _inner(b, b).real
    if not (0 < x < math.inf and 0 < y < math.inf and abs(x - y) <= 1e-7):
        return False
    overlap = abs(_inner(a, b)) / math.sqrt(x) / math.sqrt(y)
    return abs(1 - overlap * overlap) <= 1e-8


def run_precision_prefix(
    n: int,
    gates: Sequence[Gate],
    cap: int,
    *,
    device: torch.device | str = "cpu",
    full: bool = False,
) -> tuple[MPSState, int, int]:
    """Experimental forward-only retry for short static product-state circuits.

    Return the final state, number of prefix instructions and accepted
    decimal precision. Successive-precision agreement is a diagnostic,
    not an error bound on the shared complex128 suffix. No state is cached.
    """

    if (
        type(n) is not int
        or n < 2
        or type(cap) is not int
        or not (2 <= cap <= 8 or cap == 16)
    ):
        raise ValueError("Expected two or more sites and a cap in 2–8 or 16")
    if (
        not _balanced_forward(MPSConfig(max_bond=cap))
        or os.getenv("FQ_TRITON_MPS_JACOBI_DOUBLE") == "roundoff"
    ):
        raise ValueError("Requires no-grad balanced forward without a numerical floor")
    end = _prefix_end(n, gates)
    target = torch.device(device)
    extended = _prefix_end(n, gates, 3)
    if full:
        # Avoid a common double-precision suffix when competing parity
        # trajectories disagree even after changing basis.
        end = extended = len(gates)
    prepared = [
        (w, op.detach().cpu().resolve_conj().resolve_neg())
        for w, op in gates[:extended]
    ]
    if not all(bool(torch.isfinite(op).all()) for _, op in prepared):
        raise ValueError("Nonfinite prefix gate")
    sequence = prepared + list(gates[extended:])
    previous = None
    attempts = [(end, 48), (end, 96)]
    if extended != end:
        attempts.extend([(extended, 48), (extended, 96)])
    attempts.extend((extended, d) for d in (192, 384, 768, 1536))
    if full and _parity_eligible(n, prepared):
        # Compare entire independent trajectories. On a tie or disagreement
        # restart both precisions in the original basis.
        try:
            low = _run(n, sequence, cap, end, 48, target, parity=True)
            high = _run(n, sequence, cap, end, 96, target, parity=True)
            if _agree(low, high):
                return high, end, 96
        except _ParityTieError:
            pass
    last_end = None
    for end, digits in attempts:
        current = _run(n, sequence, cap, end, digits, target)
        if previous is not None and last_end == end and _agree(previous, current):
            return current, end, digits
        previous = current
        last_end = end
    raise RuntimeError("Precision prefix did not converge")
