"""CPU reference for capped, balanced MPS trajectories.

Unlike the untruncated reference, this isolates numerical disagreement at
a fixed bond cap. It does not replace any accuracy or performance gate.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import torch

from benchmarks.mps_forward_parity import Case, Gate, Sites


def balanced_sites(case: Case, gates: Sequence[Gate]) -> Sites:
    """Apply original gates in complex128 with independent NumPy SVDs."""
    if case.family != "brickwork" or min(case.wires, case.depth, case.cap) < 1:
        raise ValueError("Expected a positive-size brickwork case")
    zero = np.array([1, 0], dtype=np.complex128).reshape(1, 2, 1)
    sites = [zero] * case.wires
    cx = np.eye(4)[[0, 1, 3, 2]]
    sequence = iter(gates)
    for layer in range(case.depth):
        for i in range(case.wires):
            item = next(sequence, None)
            if item is None or item[0] != (i,) or item[1].shape != (2, 2):
                raise ValueError("Expected one rotation per site in order")
            rotation = item[1].detach().cpu().resolve_conj().numpy()
            if not np.isfinite(rotation).all():
                raise ValueError("Nonfinite rotation")
            sites[i] = rotation @ sites[i]
        for i in range(layer % 2, case.wires - 1, 2):
            item = next(sequence, None)
            if (
                item is None
                or item[0] != (i, i + 1)
                or not np.array_equal(item[1].detach().cpu().resolve_conj().numpy(), cx)
            ):
                raise ValueError("Expected a forward adjacent CX")
            x, y = sites[i : i + 2]
            a, b = x.shape[0], y.shape[-1]
            pair = x.reshape(a * 2, -1) @ y.reshape(-1, 2 * b)
            # Control-one rows interchange the two target blocks.
            pair[1::2] = pair[1::2].reshape(a, 2, b)[:, ::-1].reshape(a, 2 * b)
            u, s, vh = np.linalg.svd(pair, full_matrices=False)
            rank = min(len(s), case.cap, 2 * x.shape[-1])
            scale = np.sqrt(s[:rank])
            sites[i] = (u[:, :rank] * scale).reshape(a, 2, rank)
            sites[i + 1] = (scale[:, None] * vh[:rank]).reshape(rank, 2, b)
    if next(sequence, None) is not None:
        raise ValueError("Unexpected trailing gate")
    return [torch.from_numpy(site) for site in sites]


def balanced_norm2(case: Case, gates: Sequence[Gate]) -> float:
    """Contract the squared norm without materializing a dense state."""
    env = np.ones((1, 1), dtype=np.complex128)
    for site in balanced_sites(case, gates):
        a, b = site.numpy().transpose(1, 0, 2)
        env = a.conj().T @ env @ a + b.conj().T @ env @ b
    norm = float(env.item().real)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid capped reference norm")
    return norm


def capped_sites(
    case: Case,
    gates: Sequence[Gate],
    *,
    digits: int | None = None,
    observe: Callable[[int, Sites], None] | None = None,
    initial: Sites | None = None,
) -> Sites:
    """Independent balanced trajectory including each centered routing SWAP.

    Contract only two adjacent sites at a time. Reversing the order of a
    gate's wires permutes both its input and its output axes. Every split
    uses the same cap, including the swaps that restore the original order.
    """
    if case.family == "brickwork":
        if initial is not None:
            raise ValueError("Brickwork requires zero input")
        if observe is not None:
            raise ValueError("Brickwork does not support prefix traces")
        if digits is None:
            return balanced_sites(case, gates)
        # Explicit precision requests take the generic high-precision path
        # below, independent of the specialized CX implementation.
    if min(case.wires, case.cap, case.depth) < 1:
        raise ValueError("Expected positive dimensions")
    sites = [np.array([1, 0], dtype=np.complex128).reshape(1, 2, 1)] * case.wires
    swap = np.eye(4, dtype=np.complex128)[[0, 2, 1, 3]]

    ctx = None
    if digits is not None:
        from mpmath import mp

        ctx = mp.clone()
        ctx.dps = digits
        sites = [
            np.array([ctx.mpc(1), ctx.mpc(0)], dtype=object).reshape(1, 2, 1)
        ] * case.wires
        swap = np.eye(4, dtype=object)[[0, 2, 1, 3]]

    if initial is not None:
        # Preserve the supplied balanced factors. Canonicalization here
        # would change the local singular spectra before truncation.
        if len(initial) != case.wires:
            raise ValueError("Initial site count mismatch")
        previous = 1
        sites = []
        for t in initial:
            if (
                t.ndim != 3
                or t.shape[:2] != (previous, 2)
                or not 1 <= t.shape[2] <= case.cap
                or t.dtype != torch.complex128
                or not torch.isfinite(t).all()
            ):
                raise ValueError("Invalid initial site")
            previous = t.shape[2]
            x = t.detach().cpu().resolve_conj().resolve_neg().numpy()
            if ctx is not None:
                x = np.array([ctx.mpc(z) for z in x.flat], dtype=object).reshape(
                    x.shape
                )
            sites.append(x)
        if previous != 1:
            raise ValueError("Invalid initial right boundary")

    def apply(i: int, matrix: np.ndarray) -> None:
        x, y = sites[i : i + 2]
        a, b = x.shape[0], y.shape[2]
        theta = np.tensordot(x, y, axes=(2, 0))
        if ctx is not None:
            block = theta.transpose(1, 2, 0, 3).reshape(4, -1)
            applied = (
                (matrix @ block)
                .reshape(2, 2, a, b)
                .transpose(2, 0, 1, 3)
                .reshape(2 * a, 2 * b)
            )
            left, values, right = ctx.svd_c(
                ctx.matrix(applied.tolist()), full_matrices=False
            )
            rank = min(len(values), case.cap)
            scales = ctx.diag([ctx.sqrt(values[j]) for j in range(rank)])
            sites[i] = np.array(
                (left[:, :rank] * scales).tolist(), dtype=object
            ).reshape(a, 2, rank)
            sites[i + 1] = np.array(
                (scales * right[:rank, :]).tolist(), dtype=object
            ).reshape(rank, 2, b)
            return
        updated = np.einsum("pqij,aijb->apqb", matrix.reshape(2, 2, 2, 2), theta)
        u, s, vh = np.linalg.svd(updated.reshape(2 * a, 2 * b), full_matrices=False)
        r = min(case.cap, len(s))
        scale = np.sqrt(s[:r])
        sites[i] = (u[:, :r] * scale).reshape(a, 2, r)
        sites[i + 1] = (scale[:, None] * vh[:r]).reshape(r, 2, b)

    def snapshot() -> Sites:
        return [
            torch.from_numpy(site.astype(np.complex128, copy=True)) for site in sites
        ]

    for index, (wires, gate) in enumerate(gates, 1):
        if (
            len(wires) not in (1, 2)
            or len(set(wires)) != len(wires)
            or not all(0 <= i < case.wires for i in wires)
            or gate.shape != (2 ** len(wires),) * 2
        ):
            raise ValueError("Invalid operator or wires")
        matrix = gate.detach().cpu().to(torch.complex128).resolve_conj().numpy()
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite operator")
        if ctx is not None:
            matrix = np.array(
                [[ctx.mpc(z) for z in row] for row in matrix.tolist()], dtype=object
            )
        if len(wires) == 1:
            i = wires[0]
            sites[i] = matrix @ sites[i]
        else:
            left, right = sorted(wires)
            middle = (left + right) // 2
            route = [*range(left, middle), *range(right - 1, middle, -1)]
            for i in route:
                apply(i, swap)
            apply(middle, matrix if wires[0] == left else swap @ matrix @ swap)
            for i in reversed(route):
                apply(i, swap)
        if observe is not None:
            observe(index, snapshot())
    return snapshot()


def checked_sites(case: Case, gates: Sequence[Gate]) -> Sites:
    """Check numerical convergence for small capped trajectories.

    Repeated square roots in balanced splits can amplify roundoff in
    near-zero singular values. Increase working precision without imposing
    a new threshold. Round only the completed sites for overlap measurement.
    """
    from benchmarks.mps_forward_parity import fidelity, inner, requires_unit_fidelity

    if case.family == "brickwork" or requires_unit_fidelity(case):
        return capped_sites(case, gates)
    low = capped_sites(case, gates, digits=50)
    high = capped_sites(case, gates, digits=90)
    if not (
        abs(inner(low, low).real - inner(high, high).real) <= 1e-8
        and abs(1 - fidelity(low, high)) <= 1e-9
    ):
        raise ValueError("Independent capped reference failed precision convergence")
    return high
