"""Reversible column windows for unsigned quadratic XOR oracles."""

from collections.abc import Mapping
from dataclasses import dataclass

from flagquantum.compiler.construction.codegen.borrowed_products import (
    _cx_cost,
    _toggle,
    factor_products,
)
from flagquantum.compiler.construction.codegen.quadratic import Factor, factor_form
from flagquantum.compiler.construction.mcx import _dirty_mcx
from flagquantum.compiler.optimization.canonicalization import merge_self_inverse
from flagquantum.compiler.registers.arithmetic._arithmetic_kernels import _ripple_sweeps
from flagquantum.core.ir.circuit import CircuitIR, Instruction

_Word = tuple[int, ...]
_Rows = list[list[tuple[_Word, bool]]]


@dataclass(frozen=True)
class _Columns:
    rows: _Rows
    factor: Factor | None = None
    borrow_rows: bool = False
    adaptive_padding: bool = False
    original: _Rows | None = None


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
    rows = columns.rows[:stop]
    if columns.factor is not None:
        # Only the original basis permits a shared subset expansion.
        # Its quadratic terms are positive, so inverted bits are singletons.
        if columns.factor.prepare:
            raise _NoWindowError
        rows = [row.copy() for row in rows]
        for word, shift in columns.factor.tails:
            for i, q in enumerate(word, shift):
                if i < stop:
                    rows[i].append(((q,), False))
    active = sorted({q for row in rows for controls, _ in row for q in controls})
    if len(active) > 12:
        raise _NoWindowError
    values = [0] * (1 << len(active))
    for bit, row in enumerate(rows):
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
    maximum = sum(len(col) << i for i, col in enumerate(columns.rows[:stop]))
    if columns.original is not None:
        maximum += sum(len(col) << i for i, col in enumerate(columns.original[:stop]))
    factor = columns.factor
    if factor is not None:
        for word, shift in factor.tails:
            bits = max(0, min(stop - shift, len(word)))
            maximum += ((1 << bits) - 1) << shift
    return maximum >> stop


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


def _carry_layers(
    a: _Word, b: _Word
) -> tuple[tuple[Instruction, ...], tuple[Instruction, ...]]:
    """Encode propagate and carry bits in equal little-endian words."""
    k = len(a)
    prepare = [Instruction("cx", (x, y)) for x, y in zip(a, b, strict=True)]
    prepare.extend(Instruction("cx", (a[i - 1], a[i])) for i in reversed(range(1, k)))
    propagate = tuple(Instruction("ccx", (a[i], b[i], a[i + 1])) for i in range(k - 1))
    return tuple(prepare), propagate


def _controlled_modular(flag: int, source: _Word, target: _Word) -> list[Instruction]:
    """Add equal little-endian words without a clean incoming carry."""
    prepare, propagate = _carry_layers(source, target)
    gates = [*prepare, *propagate]
    for j in reversed(range(len(target))):
        # Consume source[j] XOR carry_in before restoring the carry chain.
        gates.append(Instruction("ccx", (flag, source[j], target[j])))
        if j:
            gates.append(propagate[j - 1])
    gates.extend(reversed(prepare))
    return gates


def _borrowed_row(
    flag: int, source: _Word, target: _Word, dirty: _Word
) -> list[Instruction]:
    """Borrow arbitrary high digits, then subtract just their contribution."""
    k = len(source)
    pad = dirty[: len(target) - k]
    if len(pad) + k != len(target):
        raise _NoWindowError
    # Adding source + 2**k * pad propagates the low carry into the
    # suffix. Subtracting pad there preserves that carry modulo the width.
    gates = _controlled_modular(flag, source + pad, target)
    if pad:
        gates.extend(reversed(_controlled_modular(flag, pad, target[k:])))
    return gates


def _controlled(
    source: _Word, flag: int, target: _Word, carry: int, clean: _Word, dirty: _Word
) -> list[Instruction]:
    """Ripple a source into the target modulo its width if flag is set."""
    gates: list[Instruction] = []
    back: list[Instruction] = []
    prev = carry
    # Majority temporarily stores the outgoing carry in a. After
    # undoing it, prev holds a XOR carry_in. Only the sum write and
    # the upper increment need the external control.
    for a, b in zip(source, target[: len(source)], strict=True):
        ab = Instruction("cx", (a, b))
        ac = Instruction("cx", (a, prev))
        m = Instruction("ccx", (b, prev, a))
        gates.extend((ab, ac, m))
        back.extend((ab, ac, Instruction("ccx", (flag, prev, b)), m))
        prev = a
    gates.extend(_increment((flag, prev), target[len(source) :], clean, dirty))
    gates.extend(reversed(back))
    return gates


def _row_add(
    columns: _Columns,
    start: int,
    stop: int,
    acc: _Word,
    dirty: _Word,
    limit: int,
    dirty_top: bool,
    bound: int,
) -> list[Instruction]:
    """Pack consecutive products sharing a control into reversible additions."""
    factor = columns.factor
    gates: list[Instruction] = []
    rows: list[tuple[int, int, _Word, _Word, bool]] = []
    groups: dict[tuple[int, bool], list[dict[int, int]]] = {}
    for i, row in enumerate(columns.rows[start:stop][: len(acc)]):
        for controls, inverted in row:
            if len(controls) != 2:
                rows.append((i + 1, i, controls, (), inverted))
                continue
            flag, src = controls[::-1] if columns.borrow_rows else controls
            chains = groups.setdefault((flag, inverted), [])
            # Each ripple source must be disjoint and free of repeated bits.
            for chain in chains:
                if i - 1 in chain and i not in chain and src not in chain.values():
                    chain[i] = src
                    break
            else:
                chains.append({i: src})
    for (flag, inverted), chains in groups.items():
        for chain in chains:
            rows.append(
                (max(chain) + 1, min(chain), (flag,), tuple(chain.values()), inverted)
            )
    # Process lower ends first to bound carry growth. At equal ends,
    # shorter rows contribute less and can leave more clean high bits.
    if columns.adaptive_padding:
        rows.sort(key=lambda row: (row[0], -row[1]))
    else:
        rows.sort()
    for end, i, controls, source, inverted in rows:
        bound += (1 << end) - (1 << i)
        high = bound.bit_length()
        word = acc[i:high]
        clean = acc[high:-1] if dirty_top else acc[high:]
        if inverted:
            gates.append(Instruction("x", (controls[0],)))
        available = clean + (factor.carry,) if factor else clean
        if len(source) >= 2 and available:
            block = _controlled(
                source, controls[0], word, available[-1], available[:-1], dirty
            )
        elif len(source) >= 2:
            block = _borrowed_row(controls[0], source, word, dirty)
        else:
            block = _increment(controls + source, word, available, dirty)
        # A short row can leave a long suffix. Once clean carry slots run
        # out, the increment uses a separate dirty ladder for each digit.
        # Compare a padded ripple even for a single product. The final
        # schedule must still fit the logical instruction budget.
        if columns.adaptive_padding and source and (available or len(source) == 1):
            padded = _borrowed_row(controls[0], source, word, dirty)
            if _cx_cost(padded) < _cx_cost(block):
                block = padded
        gates.extend(block)
        if inverted:
            gates.append(Instruction("x", (controls[0],)))
        if len(gates) > limit:
            raise _NoWindowError
    return gates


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
    factor = columns.factor
    gates: list[Instruction] = []
    bound = _bound(columns, start)
    if columns.original is not None:
        # Both bases share the accumulator and its incoming carry. Include
        # the first contribution in the bound before lending any high bits.
        square = _Columns(
            columns.original, factor, borrow_rows=True, adaptive_padding=True
        )
        gates.extend(_row_add(square, start, stop, acc, dirty, limit, dirty_top, bound))
        bound += sum(
            len(col) << j for j, col in enumerate(columns.original[start:stop])
        )
    if factor:
        gates.extend(factor.prepare)
    if factor is not None or columns.borrow_rows:
        gates.extend(
            _row_add(
                columns, start, stop, acc, dirty, limit - len(gates), dirty_top, bound
            )
        )
        bound += sum(len(col) << j for j, col in enumerate(columns.rows[start:stop]))
    else:
        for offset, row in enumerate(columns.rows[start:stop]):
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
    if factor is not None:
        gates.extend(reversed(factor.prepare))
        # Each linear term uses the original inputs after the inverse.
        for original, shift in factor.tails:
            left = max(start, shift)
            right = min(stop, shift + len(original), start + len(acc))
            if left >= right:
                continue
            source = original[left - shift : right - shift]
            target = acc[left - start : right - start]
            forward, backward = _ripple_sweeps(source[::-1], target[::-1], factor.carry)
            gates.extend(forward)
            bound += ((1 << len(source)) - 1) << (left - start)
            upper = acc[right - start : bound.bit_length()]
            gates.extend(_increment((factor.carry,), upper, (), dirty))
            gates.extend(backward)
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
    columns: list[list[tuple[_Word, bool]]] = [[] for _ in range(width)]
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
    return _Columns(columns)


def _factored_rows(
    terms: dict[_Word, int], width: int
) -> list[list[tuple[_Word, bool]]]:
    """Represent signed products by complementing only the row control."""
    rows: _Rows = [[] for _ in range(width)]

    def put(c: _Word, v: int, negative: bool) -> None:
        for i in range(width):
            if v >> i & 1:
                rows[i].append((c, negative))

    # -a*b = (1-a)*b - b. Collect corrections before encoding single bits.
    linear = {c: v for c, v in terms.items() if len(c) == 1}
    for c, v in terms.items():
        if len(c) != 2:
            continue
        put(c, abs(v), v < 0)
        if v < 0:
            linear[(c[1],)] = linear.get((c[1],), 0) + v
    constant = terms.get((), 0)
    # Signed binary digits avoid long runs of ones. Each negative
    # digit contributes a complemented bit and a constant correction.
    for c, v in linear.items():
        while v:
            bit = v & -v
            value = -bit if (v // bit) % 4 == 3 else bit
            if value < 0:
                constant -= bit
            put(c, bit, value < 0)
            v -= value
    put((), constant, False)
    return rows


def factored_xor(
    coefficients: Mapping[_Word, int],
    inputs: tuple[_Word, ...],
    output: _Word,
    work: _Word,
    limit: int,
) -> tuple[Instruction, ...] | None:
    """Schedule an exact quadratic form and its restored linear terms."""
    best = None
    for transform in (True, False):
        result = factor_form(coefficients, inputs, work, transform=transform)
        if result is None:
            continue
        terms, factor, spare = result
        candidate = _factored_schedule(terms, factor, spare, output, limit)
        # A change of basis may consume too many carry slots. Retry the
        # original variables only when the first plan changed them.
        if candidate is not None or not factor.prepare:
            best = candidate
            break
    split = factor_form(coefficients, inputs, work, split_square=True)
    if split is not None:
        candidate = _factored_schedule(*split, output, limit)
        if candidate is not None and (
            best is None or _cx_cost(candidate) < _cx_cost(best)
        ):
            best = candidate
    return best


def _factored_schedule(
    terms: dict[_Word, int], factor: Factor, spare: _Word, output: _Word, limit: int
) -> tuple[Instruction, ...] | None:
    rows = _factored_rows(terms, len(output))
    # A carry cleanup may end by undoing exactly the transform needed
    # by the next window. Keep copy gates in the tape so no cancellation
    # can cross a readout. Bound temporary expansion before compaction.
    before = factor.original_square
    original = _factored_rows(before, len(output)) if before is not None else None
    columns = _Columns(
        rows,
        factor,
        adaptive_padding=original is not None,
        original=original,
    )
    raw = _schedule(columns, output, spare, 2 * limit)
    if raw is None:
        return None
    if original is not None:
        return _compact_rows(raw, limit)
    compact: list[Instruction] = []
    for gate in raw:
        if compact and compact[-1] == gate:
            compact.pop()
        else:
            compact.append(gate)
    return tuple(compact) if len(compact) <= limit else None


def _compact_rows(
    raw: tuple[Instruction, ...], limit: int
) -> tuple[Instruction, ...] | None:
    width = 1 + max((q for gate in raw for q in gate.wires), default=0)
    gates = tuple(merge_self_inverse(CircuitIR(width, raw)).instructions)
    return gates if len(gates) <= limit else None


def borrowed_rows_xor(
    coefficients: Mapping[_Word, int],
    output: _Word,
    work: _Word,
    limit: int,
    *,
    fallback: bool = True,
) -> tuple[Instruction, ...] | None:
    """Reserve all scratch for carry windows and compare both orders on fallback."""
    rows = _columns(coefficients, len(output), ()).rows
    best = None
    # Padding can reduce CX at the expense of logical instructions.
    # Retain the original schedule whenever the alternative exceeds budget.
    orders = (False, True) if fallback else (True,)
    for adaptive in orders:
        columns = _Columns(rows, borrow_rows=True, adaptive_padding=adaptive)
        raw = _schedule(columns, output, work, 2 * limit)
        if raw is None:
            continue
        gates = _compact_rows(raw, limit)
        if gates is not None and (best is None or _cx_cost(gates) < _cx_cost(best)):
            best = gates
    return best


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
