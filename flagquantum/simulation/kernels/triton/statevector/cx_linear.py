"""Host-side proofs for disjoint, in-place CX permutations."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=512)
def involution(
    controls: tuple[int, ...], targets: tuple[int, ...]
) -> tuple[int, int] | None:
    """Return rank-one parity and flip masks, (0,0) for general involutions.

    Composing CXs is row addition over GF(2). An in-place exchange is safe
    iff A squared is identity, equivalently (A - I) squared is zero.
    """
    if not controls or len(controls) != len(targets):
        return None
    rows: dict[int, int] = {}
    for c, t in zip(controls, targets, strict=True):
        if not 0 <= c < 30 or not 0 <= t < 30 or c == t:
            return None
        rows[t] = rows.get(t, 1 << t) ^ rows.get(c, 1 << c)
    delta = {i: r ^ (1 << i) for i, r in rows.items() if r != 1 << i}
    for mask in set(delta.values()):
        residual = 0
        pending = mask
        while pending:
            bit = pending & -pending
            residual ^= delta.get(bit.bit_length() - 1, 0)
            pending ^= bit
        if residual:
            return None
    if len(set(delta.values())) == 1:
        return next(iter(delta.values())), sum(1 << i for i in delta)
    return 0, 0
