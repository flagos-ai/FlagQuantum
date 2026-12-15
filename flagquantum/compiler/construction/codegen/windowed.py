"""Reversible column windows for unsigned quadratic XOR oracles."""

from collections.abc import Mapping

from flagquantum.compiler.construction.codegen.borrowed_products import (
    _cx_cost,
    _toggle,
    factor_products,
)
from flagquantum.compiler.construction.mcx import _dirty_mcx
from flagquantum.core.ir.circuit import Instruction

_Word = tuple[int, ...]
_Columns = list[list[tuple[_Word, bool]]]


def _subset_transform(words: list[int], *, xor: bool) -> None:
    """Subset sums evaluate integer monomials. XOR recovers Boolean coefficients."""
    step = 1
    while step < len(words):
        for start in range(0, len(words), 2 * step):
            for i in range(start + step, start + 2 * step):
                if xor:
                    words[i] ^= words[i - step]
                else:
                    words[i] += words[i - step]
        step *= 2


class _NoWindowError(Exception):
    """No schedule fits the bounded carry or operation budget."""


def _seed(
    columns: _Columns, stop: int, target: _Word, dirty: _Word, limit: int
) -> list[Instruction]:
    """XOR just the incoming carry when every free slot holds a carry bit."""
    active = sorted(
        {q for row in columns[:stop] for controls, _ in row for q in controls}
    )
    if len(active) > 12:
        raise _NoWindowError
    values = [0] * (1 << len(active))
    for bit, row in enumerate(columns[:stop]):
        for controls, inverted in row:
            mask = sum(1 << active.index(q) for q in controls)
            if inverted:
                values[0] += 1 << bit
                values[mask] -= 1 << bit
            else:
                values[mask] += 1 << bit
    _subset_transform(values, xor=False)
    _subset_transform(values, xor=True)
    gates: list[Instruction] = []
    products: dict[int, list[int]] = {}
    for mask, value in enumerate(values):
        targets = tuple(q for i, q in enumerate(target) if value >> (stop + i) & 1)
        if targets:
            products[mask] = list(targets)
            controls = tuple(q for i, q in enumerate(active) if mask >> i & 1)
            gates.extend(_toggle(controls, targets, dirty))
            # Bound temporary expansion, then enforce the actual gate
            # budget after sharing products across destinations.
            if len(gates) > 2 * limit:
                raise _NoWindowError
    result = factor_products(active, (*target, *dirty), products, tuple(gates))
    if len(result) > limit:
        raise _NoWindowError
    return list(result)


def _bound(columns: _Columns, stop: int) -> int:
    """Upper bound on incoming carry, counting every term once."""
    return sum(len(col) << i for i, col in enumerate(columns[:stop])) >> stop


def _increment(
    controls: _Word, acc: _Word, clean: _Word, dirty: _Word
) -> list[Instruction]:
    """Share the carry prefix in idle zero slots until they run out."""
    if not acc:
        return []
    if len(controls) == 2 and clean and len(acc) > 1:
        flag = clean[0]
        prepare = Instruction("ccx", (*controls, flag))
        upper = _increment((flag, acc[0]), acc[1:], clean[1:], dirty)
        return [prepare, *upper, Instruction("cx", (flag, acc[0])), prepare]
    if len(controls) < 2:
        upper = _increment((*controls, acc[0]), acc[1:], clean, dirty)
        upper.append(Instruction("cx" if controls else "x", (*controls, acc[0])))
        return upper
    return [
        gate
        for i in reversed(range(len(acc)))
        for gate in _dirty_mcx((*controls, *acc[:i]), acc[i], dirty)
    ]


def _add(
    columns: _Columns,
    start: int,
    stop: int,
    acc: _Word,
    dirty: _Word,
    limit: int,
    *,
    dirty_top: bool = False,
) -> list[Instruction]:
    """Add selected columns modulo the accumulator width, high bits first."""
    gates: list[Instruction] = []
    bound = _bound(columns, start)
    for offset, row in enumerate(columns[start:stop]):
        for controls, inverted in row:
            bound += 1 << offset
            end = bound.bit_length()
            word = acc[offset:end]
            # The running bound proves higher accumulator bits are zero.
            # A borrowed XOR destination can have either initial value.
            clean = acc[end:-1] if dirty_top else acc[end:]
            block = _increment(controls, word, clean, dirty)
            if inverted:
                gates.extend(_increment((), word, clean, dirty))
                gates.extend(reversed(block))
            else:
                gates.extend(block)
            if len(gates) > limit:
                raise _NoWindowError
    return gates


def _carry(
    columns: _Columns,
    stop: int,
    target: _Word,
    spare: _Word,
    dirty: _Word,
    limit: int,
    copies: list[tuple[int, Instruction]] | None = None,
) -> list[Instruction]:
    """Prepare the low target bits of the carry into column stop from zero."""
    bound = _bound(columns, stop)
    size = min(len(target), bound.bit_length())
    if not size:
        return []
    free = spare + target[size:]
    high = target[:size]
    if not free:
        return _seed(columns, stop, high, dirty, limit)
    start = max(0, stop - len(free))
    low = free[: stop - start]
    # Prepare the preceding carry and add this window. Subtracting only
    # on the low slots restores the truncated preceding carry there,
    # without disturbing the newly computed high slots.
    acc = low + high
    gates = _carry(columns, start, acc, free[len(low) :], dirty, limit, copies)
    gates.extend(_add(columns, start, stop, acc, dirty, limit - len(gates)))
    # These low bits are final before cleanup. Record writes only on
    # the forward path, outside the reversible carry tape. The borrowed
    # word is little endian with only the top destination removed.
    if copies is not None:
        copies.extend(
            (len(gates), Instruction("cx", (q, dirty[start + i])))
            for i, q in enumerate(low)
        )
    gates.extend(reversed(_add(columns, start, stop, low, dirty, limit - len(gates))))
    gates.extend(
        reversed(
            _carry(columns, start, low, free[len(low) :], dirty, limit - len(gates))
        )
    )
    return gates


def _columns(
    coefficients: Mapping[_Word, int], width: int, splits: tuple[int, ...]
) -> _Columns:
    """Move runs of ones across a window boundary using a complemented term.

    For a bit product p, (2**s - 2**k)*p equals
    2**s*p + 2**k*(1-p) - 2**k. Fold all corrections into one
    constant modulo the output width before computing carry bounds.
    """
    columns: _Columns = [[] for _ in range(width)]
    constant = coefficients.get((), 0)
    for controls, value in coefficients.items():
        if not controls:
            continue
        for split in splits:
            if (value >> (split - 2)) & 3 != 3:
                continue
            k = split - 2
            while k and value >> (k - 1) & 1:
                k -= 1
            value += 1 << k
            constant -= 1 << k
            columns[k].append((controls, True))
        for i, row in enumerate(columns):
            if value >> i & 1:
                row.append((controls, False))
    for i, row in enumerate(columns):
        if constant >> i & 1:
            row.append(((), False))
    return columns


def windowed_xor(
    coefficients: Mapping[_Word, int], output: _Word, work: _Word, limit: int
) -> tuple[Instruction, ...] | None:
    """Compare exact schedules at the same width using the six-CX CCX cost."""
    width = len(output)
    split = width - len(work) - 1
    columns = _columns(coefficients, width, ())
    best = _schedule(columns, output, work, limit)
    # A shorter carry leaves more space to erase the preceding window.
    # Check both the top split and the boundary used for its cleanup.
    splits: tuple[int, ...] = ()
    for _ in range(2):
        if split < 2:
            break
        bits = _bound(columns, split).bit_length()
        recoded = _columns(coefficients, width, (*splits, split))
        if _bound(recoded, split).bit_length() < bits:
            splits = (*splits, split)
            columns = recoded
            bits = _bound(columns, split).bit_length()
            candidate = _schedule(columns, output, work, limit)
            if candidate is not None and (
                best is None or _cx_cost(candidate) < _cx_cost(best)
            ):
                best = candidate
        if bits >= len(work):
            break
        split -= len(work) - bits
    return best


def _schedule(
    columns: _Columns, output: _Word, work: _Word, limit: int
) -> tuple[Instruction, ...] | None:
    """Write one chunk at a time, using its top destination as the overflow bit."""
    result: list[Instruction] = []
    end = len(output)
    out = output[::-1]
    try:
        while end:
            start = max(0, end - len(work) - 1)
            low = work[: end - start - 1]
            # The top XOR destination is never a control. Its initial
            # value is arbitrary, so omit it from the inverse addition.
            top = out[end - 1]
            borrowed = tuple(q for q in out if q != top)
            # Only the low slots start clean. A carry into the dirty
            # top destination cannot be silently truncated.
            if _bound(columns, start).bit_length() > len(low):
                return None
            copies: list[tuple[int, Instruction]] = []
            carry = _carry(
                columns, start, low, (), borrowed, (limit - len(result)) // 2, copies
            )
            offset = 0
            for position, gate in copies:
                result.extend(carry[offset:position])
                result.append(gate)
                offset = position
            result.extend(carry[offset:])
            result.extend(
                _add(
                    columns,
                    start,
                    end,
                    (*low, top),
                    borrowed,
                    limit - len(result),
                    dirty_top=True,
                )
            )
            result.extend(
                Instruction("cx", (q, out[start + i])) for i, q in enumerate(low)
            )
            result.extend(
                reversed(_add(columns, start, end, low, borrowed, limit - len(result)))
            )
            result.extend(reversed(carry))
            if len(result) > limit:
                return None
            # The descent visits contiguous windows until a seed (or
            # zero carry) stops it. Only the untouched prefix remains.
            end = start - len(copies)
    except _NoWindowError:
        return None
    return tuple(result)
