"""Bounded word arithmetic for multi-register XOR oracles with optional small XOR expansions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from flagquantum.compiler.construction.analysis.lifetimes import analyze_lifetimes
from flagquantum.compiler.construction.codegen.arithmetic import (
    ArithmeticCandidate,
    Schedule,
)
from flagquantum.compiler.construction.codegen.arithmetic_trace import (
    InstructionSpan,
    ScheduleEvent,
    _ownership_transitions,
)
from flagquantum.compiler.construction.codegen.borrowed_products import (
    _cx_cost,
    _depth,
    _toggle,
)
from flagquantum.compiler.construction.codegen.windowed import (
    _carry_layers,
    _subset_transform,
    borrowed_rows_xor,
    factored_xor,
    windowed_xor,
)
from flagquantum.compiler.construction.mcx import _dirty_mcx
from flagquantum.compiler.construction.verification.bindings import verify_bindings
from flagquantum.compiler.frontends.structured.model import (
    HybridProgram,
    Operation,
    ValueId,
)
from flagquantum.compiler.registers.arithmetic._arithmetic_kernels import (
    _ripple_add,
    _ripple_sweeps,
    borrowed_less_xor,
    constant_multiply_accumulate,
)
from flagquantum.core.ir.circuit import CircuitIR, Instruction

_Word = tuple[int, ...]
_Gates = tuple[Instruction, ...]


@dataclass(frozen=True)
class _Plan:
    rule: str
    scratch: _Word
    prefix: _Gates
    writes: _Gates


def _extremum(
    ops: Sequence[Operation], roots: Mapping[ValueId, _Word], out: _Word
) -> _Plan | None:
    """Select between disjoint root words using two arbitrary output bits."""
    if (
        len(ops) not in (3, 5)
        or ops[0].name != "qint.less"
        or ops[-2].name != "qint.select"
    ):
        return None
    a, b = (v.id for v in ops[0].operands)
    pred = ops[0].results[0].id
    if (
        a == b
        or a not in roots
        or b not in roots
        or len(roots[a]) != len(roots[b])
        or len(out) != len(roots[a])
    ):
        return None
    p, x, y = (v.id for v in ops[-2].operands)
    if len(ops) == 5:
        zero, neg = ops[1:3]
        if (
            zero.name != "arith.constant"
            or zero.attributes["value"] != 0
            or neg.name != "qint.equal"
            or tuple(v.id for v in neg.operands) != (pred, zero.results[0].id)
        ):
            return None
        pred = neg.results[0].id
        x, y = y, x
    if p != pred or {x, y} != {a, b} or ops[-1].operands[0].id != ops[-2].results[0].id:
        return None
    gates = [
        Instruction("cx", (src, dst)) for src, dst in zip(roots[y], out, strict=True)
    ]
    # The comparator computes carry(~a+b+c). Unknown c only affects ties,
    # where the two controlled copies cancel. Split off the pivot's own
    # destination so neither copy can alter its control.
    for pivot, carry, indices in (
        (out[0], out[1], range(1, len(out))),
        (out[1], out[0], range(1)),
    ):
        compare = borrowed_less_xor(roots[a], roots[b], pivot, carry)
        copy = tuple(
            Instruction("ccx", (pivot, roots[key][i], out[i]))
            for i in indices
            for key in (x, y)
        )
        gates.extend((*copy, *compare, *reversed(copy), *reversed(compare)))
    return _Plan("borrowed_extremum", (), (), tuple(gates))


def _prefix_schedule(
    terms: Sequence[tuple[_Word, _Word]], out: _Word, scratch: _Word, limit: int
) -> _Gates | None:
    """Traverse sorted products, keeping common control prefixes live.

    Scratch i holds the AND of the first i+2 controls. Undo every
    differing suffix before reusing its slots. Only output qubits are
    borrowed by the residual toggle, so the cached prefix survives it.
    """
    gates: list[Instruction] = []
    stack: list[Instruction] = []
    previous: _Word = ()
    for controls, targets in terms:
        count = min(len(scratch), max(0, len(controls) - 2))
        while stack and (
            len(stack) > count
            or previous[: len(stack) + 1] != controls[: len(stack) + 1]
        ):
            gates.append(stack.pop())
        for i in range(len(stack), count):
            left = scratch[i - 1] if i else controls[0]
            gate = Instruction("ccx", (left, controls[i + 1], scratch[i]))
            stack.append(gate)
            gates.append(gate)
        remaining = (scratch[count - 1], *controls[count + 1 :]) if count else controls
        gates.extend(_toggle(remaining, targets, out))
        if len(gates) + len(stack) > limit:
            return None
        previous = controls
    gates.extend(reversed(stack))
    return tuple(gates)


def _borrowed_word(
    qubits: _Word, out: _Word, values: list[int], limit: int, scratch: _Word
) -> _Plan | None:
    """Rank feasible prefix depths by exact CCX expansion cost, depth and space."""
    _subset_transform(values, xor=True)
    terms = []
    for mask, word in enumerate(values):
        if not word:
            continue
        targets = tuple(q for i, q in enumerate(reversed(out)) if word >> i & 1)
        if targets:
            controls = tuple(q for i, q in enumerate(qubits) if mask >> i & 1)
            terms.append((controls, targets))
    best: _Plan | None = None
    rank: tuple[int, int, int] | None = None
    maximum = max((len(c) for c, _ in terms), default=0)
    for size in range(1 + min(len(scratch), max(0, maximum - 2))):
        if size == 1:
            terms.sort()
        gates = _prefix_schedule(terms, out, scratch[:size], limit)
        if gates is None:
            continue
        cost = _cx_cost(gates)
        if rank is not None and cost > rank[0]:
            continue
        score = (cost, _depth(gates), size)
        if rank is None or score < rank:
            rank = score
            rule = "cached_word_xor" if size else "borrowed_word_xor"
            best = _Plan(rule, scratch[:size], (), gates)
    return best


def _affine_xor(
    coefficients: Mapping[_Word, int],
    roots: Mapping[ValueId, _Word],
    out: _Word,
    work: _Word,
) -> _Plan | None:
    """Use reversible additions on padded inputs for coprime positive weights."""
    width = len(out)
    size = 2 * width - sum(map(len, roots.values())) + 1
    if size > len(work) or any(len(word) > width for word in roots.values()):
        return None
    words = []
    weights = []
    offset = 0
    for word in roots.values():
        weight = coefficients.get((word[-1],), 0)
        if weight <= 0 or any(
            coefficients.get((q,), 0) != weight << i
            for i, q in enumerate(reversed(word))
        ):
            return None
        pad = width - len(word)
        words.append(work[offset : offset + pad] + word)
        weights.append(weight)
        offset += pad
    constant = coefficients.get((), 0)
    if constant not in (0, sum(weights) - 1):
        return None
    # Replace the lower-weight word by the sum, subtracting its weight
    # from the other coefficient. With carry-in one, the same reduction
    # applies to (x+1) and (y+1) with a final implicit minus one.
    carry = work[offset]
    gates = [Instruction("x", (carry,))] if constant else []
    for _ in range(width):
        src = int(weights[1] > weights[0])
        dst = 1 - src
        # Fuse a power of two identical steps by shifting both the
        # addend and the carry-in. Drop overflow modulo the result width.
        shift = (weights[src] // weights[dst]).bit_length() - 1
        if shift >= width:
            return None
        gates.extend(
            _ripple_add(words[src][shift:], words[dst][: width - shift], carry, None)
        )
        weights[src] -= weights[dst] << shift
        if not weights[src]:
            if weights[dst] != 1:
                return None
            writes = tuple(
                Instruction("cx", (a, b)) for a, b in zip(words[dst], out, strict=True)
            )
            return _Plan("affine_input_sum", work[:size], tuple(gates), writes)
    return None


def _quadratic_alternative(
    coefficients: Mapping[_Word, int],
    inputs: tuple[_Word, ...],
    out: _Word,
    scratch: _Word,
    limit: int,
    windowed: _Gates | None,
) -> _Plan | None:
    """Compare factorizations and borrowed rows against the windowed schedule."""
    best = None
    cost = _cx_cost(windowed) if windowed is not None else None
    factored = factored_xor(coefficients, inputs, out, scratch, limit)
    if factored is not None:
        candidate_cost = _cx_cost(factored)
        if cost is None or candidate_cost < cost:
            best = _Plan("factored_polynomial", scratch, (), factored)
            cost = candidate_cost

    if not scratch or sum(map(len, inputs)) <= 12:
        return best
    if cost is not None:
        # Estimate four passes over each partial product (carry computation,
        # cleanup and their inverses). A controlled ripple digit uses three
        # CCX and four CX. Only prune optional searches, never the fallback.
        products = sum(
            v.bit_count() for key, v in coefficients.items() if len(key) == 2
        )
        if len(scratch) < max(map(len, inputs)) or cost <= 4 * (3 * 6 + 4) * products:
            return best
    rows = borrowed_rows_xor(coefficients, out, scratch, limit, fallback=cost is None)
    if rows is not None and (cost is None or _cx_cost(rows) < cost):
        return _Plan("borrowed_rows_xor", scratch, (), rows)
    return best


def _polynomial(
    ops: Sequence[Operation],
    roots: Mapping[ValueId, _Word],
    out: _Word,
    work: _Word,
    borrow_limit: int,
    *,
    fresh_capacity: int = 0,
) -> _Plan | None:
    """Collect integer coefficients of square-free input-bit products up to degree two."""
    if not 2 <= len(ops) <= 32 or not any(o.name == "qint.multiply" for o in ops):
        return None
    terms: dict[ValueId, dict[_Word, int]] = {
        key: {(q,): 1 << i for i, q in enumerate(reversed(word))}
        for key, word in roots.items()
    }
    for op in ops[:-1]:
        key = op.results[0].id
        if op.name == "arith.constant":
            terms[key] = {(): op.attributes["value"]}
            continue
        if op.name not in ("qint.multiply", "qint.add"):
            return None
        left, right = (terms[v.id] for v in op.operands)
        row: dict[_Word, int] = {}
        if op.name == "qint.add":
            row.update(left)
            for mask, k in right.items():
                row[mask] = row.get(mask, 0) + k
        else:
            for u, c in left.items():
                for v, d in right.items():
                    mask = tuple(sorted(set(u + v)))
                    if len(mask) > 2:
                        return None
                    row[mask] = row.get(mask, 0) + c * d
        terms[key] = row
    width = len(out)
    coefficients = terms[ops[-1].operands[0].id]
    quadratic = any(len(m) == 2 for m in coefficients)
    direct = fresh_capacity >= 2
    if borrow_limit and not direct:
        if not quadratic and width > 16:
            affine = _affine_xor(coefficients, roots, out, work)
            if (
                affine is not None
                and 2 * len(affine.prefix) + len(affine.writes) <= borrow_limit
            ):
                return affine
        qubits = tuple(q for word in roots.values() for q in word)
        scratch = work[: width - 1]
        schedule = (
            windowed_xor(coefficients, out, scratch, borrow_limit) if scratch else None
        )
        if quadratic and width > 16:
            better = _quadratic_alternative(
                coefficients,
                tuple(roots.values()),
                out,
                scratch,
                borrow_limit,
                schedule,
            )
            if better is not None:
                return better
        if len(qubits) <= 12:
            values = [0] * (1 << len(qubits))
            for controls, coefficient in coefficients.items():
                values[sum(1 << qubits.index(q) for q in controls)] = coefficient
            _subset_transform(values, xor=False)
            borrowed = _borrowed_word(qubits, out, values, borrow_limit, work)
            if borrowed is not None and (
                schedule is None or _cx_cost(borrowed.writes) <= _cx_cost(schedule)
            ):
                return borrowed
        if schedule is not None:
            return _Plan("windowed_polynomial", scratch, (), schedule)
        return None
    if not direct and len(work) < width:
        return None
    acc = out[::-1] if direct else work[:width]  # little-endian accumulator
    gates = [
        Instruction("x", (q,))
        for i, q in enumerate(acc)
        if coefficients.get((), 0) >> i & 1
    ]
    writes = (
        ()
        if direct
        else tuple(
            Instruction("cx", (a, b)) for a, b in zip(acc, reversed(out), strict=True)
        )
    )
    if not quadratic and not direct:
        # Reassemble complete root words for shift/add sweeps, sharing
        # zero padding and a single carry across all set coefficient bits.
        size = width + max(0, width - min(map(len, roots.values()))) + 1
        if len(work) < size:
            return None
        for word in roots.values():
            factor = coefficients.get((word[-1],), 0)
            if any(
                coefficients.get((q,), 0) != factor << i
                for i, q in enumerate(reversed(word))
            ):
                return None
            padding = max(0, width - len(word)) + 1
            gates.extend(
                constant_multiply_accumulate(
                    word, factor, acc[::-1], work[width : width + padding]
                )
            )
        return _Plan("affine_accumulator", work[:size], tuple(gates), writes)
    # With an odd width leave the extra bit in the upper half. Its
    # largest increment needs at most (block + 1) - 2 borrowed qubits.
    base = 0 if direct else width
    block = min(width // 2, fresh_capacity - 1) if direct else width // 2
    size = base + block + 1
    if len(work) < size:
        return None
    scratch = work[base : base + block]
    carry = work[size - 1]
    # Short rows can propagate beyond the row buffer. Input words
    # are disjoint from the carry and accumulator and are restored by
    # the dirty ladder before the next partial product is computed.
    dirty_qubits = scratch + tuple(q for word in roots.values() for q in word)
    if direct and width - block > len(dirty_qubits) + 2:
        return None
    columns: list[list[_Word]] = [[] for _ in acc]
    for controls, coefficient in coefficients.items():
        if controls:
            for shift in range(width):
                if coefficient >> shift & 1:
                    columns[shift].append(controls)
    # Each row packs one partial product per weight. Only propagate
    # beyond its top through bits reachable by the running upper bound.
    bound = coefficients.get((), 0)
    for start, column in enumerate(columns):
        while column:
            end = min(width, start + block)
            prepare = []
            added = 0
            for i in range(start, end):
                if columns[i]:
                    controls = columns[i].pop()
                    prepare.append(
                        Instruction(
                            "ccx" if len(controls) == 2 else "cx",
                            (*controls, scratch[i - start] if bound else acc[i]),
                        )
                    )
                    added += 1 << i
            if not bound:
                # The first partial row writes into a known-zero accumulator.
                gates.extend(prepare)
            else:
                high = min(width, (bound + added).bit_length())
                stop = min(end, high)
                forward, backward = _ripple_sweeps(
                    scratch[: stop - start][::-1], acc[start:stop][::-1], carry
                )
                gates.extend(prepare)
                gates.extend(forward)
                # A set carry increments the upper word. Its low bits must
                # be read before being flipped. The dirty ladder restores
                # the row before the reverse sweep consumes it.
                for i in reversed(range(stop, high)):
                    gates.extend(
                        _dirty_mcx((carry, *acc[stop:i]), acc[i], dirty_qubits)
                    )
                gates.extend(backward)
                gates.extend(reversed(prepare))
            bound += added
    if direct:
        return _Plan("fresh_polynomial", work[:size], (), tuple(gates))
    return _Plan("blocked_polynomial", work[:size], tuple(gates), writes)


def _wide_sum(
    ops: Sequence[Operation], roots: Mapping[ValueId, _Word], out: _Word
) -> _Plan | None:
    """Write the exact unsigned sum without a clean carry or Fourier phases."""
    if (
        len(ops) != 2
        or ops[0].name != "qint.add"
        or ops[0].results[0].id != ops[1].operands[0].id
    ):
        return None
    if {v.id for v in ops[0].operands} != set(roots):
        return None
    a, b = (word[::-1] for word in roots.values())
    if len(a) != len(b) or len(out) != len(a) + 1:
        return None
    prepare, propagate = _carry_layers(a, b)
    # Sum bit i is original b_i XOR (a_i XOR carry_i). The two
    # contributions to the overflow are read before and after encoding.
    gates = [Instruction("cx", (q, t)) for q, t in zip(b, out[:0:-1], strict=True)]
    gates.append(Instruction("cx", (a[-1], out[0])))
    gates.extend(prepare)
    gates.extend(propagate)
    gates.append(Instruction("ccx", (a[-1], b[-1], out[0])))
    gates.extend(Instruction("cx", (q, t)) for q, t in zip(a, out[:0:-1], strict=True))
    gates.extend(reversed(propagate))
    gates.extend(reversed(prepare))
    return _Plan("inplace_carry_sum", (), (), tuple(gates))


def _division_step(
    complement: _Word, prefix: _Word, flag: int, dirty: _Word, *, update: bool
) -> _Gates:
    """Test prefix > y and optionally subtract y+1, with no clean carry.

    With a = ~y and b = prefix, adding a modulo 2**k subtracts y+1.
    The overflow is the next quotient bit only when y fits in k bits.
    Encode p_i = a_i XOR b_i in b and t_i = a_i XOR carry_i in a.
    Then carry_(i+1) = a_i XOR (p_i AND t_i).
    """
    k = len(prefix)
    high = complement[:-k]
    a = complement[-k:][::-1]
    b = prefix[::-1]
    prepare, propagate = _carry_layers(a, b)
    # Mask both overflow terms by the same high bits. The first
    # toggle needs the original a, the second its encoded carry.
    gates = list(_toggle((*high, a[-1]), (flag,), dirty))
    gates.extend(prepare)
    gates.extend(propagate)
    gates.extend(_toggle((*high, a[-1], b[-1]), (flag,), dirty))
    for i in reversed(range(k)):
        # Consume t_i before undoing its incoming propagation. The
        # final inverse of prepare restores a and removes p from b.
        if update:
            gates.append(Instruction("ccx", (flag, a[i], b[i])))
        if i:
            gates.append(propagate[i - 1])
    gates.extend(reversed(prepare))
    return tuple(gates)


def _compact_division(
    dividend: _Word,
    source: _Word,
    out: _Word,
    work: _Word,
    count: int,
    offset: int,
    remainder: bool,
) -> _Plan | None:
    """Use the dividend as a running remainder and retain only quotient flags."""
    # Shift y to y + offset - 1 before complementing it. Keep enough
    # high bits to distinguish an oversized divisor from a wrapped one.
    addend = offset - 1
    width = max(len(dividend), ((1 << len(source)) - 1 + addend).bit_length())
    pad = width - len(source)
    size = pad + (count if remainder else count - 1)
    if len(work) < size:
        return None
    den = work[:pad] + source
    flags = work[pad:size]
    gates: list[Instruction] = []
    for shift in range(addend.bit_length()):
        if addend >> shift & 1:
            stop = width - shift
            for i in range(stop):
                gates.extend(_toggle(den[i + 1 : stop], (den[i],), dividend))
    gates.extend(Instruction("x", (q,)) for q in den)
    for k, flag in enumerate(flags, len(dividend) - count + 1):
        gates.extend(_division_step(den, dividend[:k], flag, out, update=True))
    if remainder:
        writes = tuple(
            Instruction("cx", (a, b))
            for a, b in zip(dividend[-len(out) :], out, strict=True)
        )
    else:
        # The last quotient bit needs neither a subtraction nor a saved flag.
        writes = tuple(
            Instruction("cx", (a, b)) for a, b in zip(flags, out[:-1], strict=True)
        )
        writes += _division_step(den, dividend, out[-1], out[:-1], update=False)
    return _Plan("compact_division", work[:size], tuple(gates), writes)


def _partitioned_division(
    dividend: _Word, source: _Word, out: _Word, work: _Word, remainder: bool, limit: int
) -> _Plan | None:
    """Group y by leading zeros to divide by y+1 with fewer saved flags.

    Only the copy into the output is controlled. Outside the selected
    group, the forward permutation and its inverse cancel even if the
    borrowed high bits of y contain arbitrary data.
    """
    if len(work) < 3 or len(dividend) != len(source) or len(out) != len(source):
        return None
    select = work[0]
    n = len(source)
    gates: list[Instruction] = []
    zeros = 0
    while zeros < n:
        # Retain one leading zero in the divisor. The running remainder
        # is at most y, so bringing down one more bit fits this window.
        cut = max(0, zeros - 1)
        den = source[cut:]
        flags = work[1:] + source[:cut]
        stop = min(n, len(flags))
        # Select y with at least zeros but fewer than stop leading
        # zeros. Include y=0 in the final group.
        flips = tuple(Instruction("x", (q,)) for q in source[:stop])
        test = _toggle(source[:zeros], (select,), out)
        if stop < n:
            test += _toggle(source[:stop], (select,), out)
        prefix = [*flips, *test, *reversed(flips)]
        prefix.extend(Instruction("x", (q,)) for q in den)
        for k, flag in enumerate(flags[:stop], n - stop + 1):
            window = dividend[max(0, k - len(den)) : k]
            prefix.extend(_division_step(den, window, flag, out, update=True))
        answer = dividend if remainder else flags[:stop]
        if len(gates) + 2 * len(prefix) + len(answer) > limit:
            return None
        gates.extend(prefix)
        gates.extend(
            Instruction("ccx", (select, a, b))
            for a, b in zip(answer, out[-len(answer) :], strict=True)
        )
        gates.extend(reversed(prefix))
        zeros = stop
    return _Plan("partitioned_division", work, (), tuple(gates))


class _MismatchError(Exception):
    """The SSA graph is not a complete restoring division."""


def _division(
    ops: Sequence[Operation],
    roots: Mapping[ValueId, _Word],
    out: _Word,
    work: _Word,
    borrow_limit: int,
) -> _Plan | None:
    """Match every dependency of x // (y+c) or x % (y+c) before fusing."""
    if len(ops) < 6 or ops[0].name != "arith.constant" or ops[1].name != "qint.add":
        return None
    offset = ops[0].attributes["value"]
    if not 1 <= offset <= 255:
        return None
    y, constant = (v.id for v in ops[1].operands)
    if y not in roots or constant != ops[0].results[0].id:
        return None
    x = next(k for k in roots if k != y)
    dividend, source = roots[x], roots[y]
    count = (((1 << len(dividend)) - 1) // offset).bit_length()
    if count < 2:
        return None
    divisor = ops[1].results[0].id
    remainder = ops[-2].attributes.get("operator") == "&"
    cursor = 2

    def take(
        name: str,
        *args: ValueId,
        number: int | None = None,
        operator: str | None = None,
    ) -> ValueId:
        nonlocal cursor
        if cursor >= len(ops) - 1:
            raise _MismatchError
        op = ops[cursor]
        cursor += 1
        if op.name != name or tuple(v.id for v in op.operands) != args:
            raise _MismatchError
        if number is not None and op.attributes["value"] != number:
            raise _MismatchError
        if operator is not None and (
            op.attributes["operator"] != operator
            or any(op.attributes.get("signed", ()))
        ):
            raise _MismatchError
        if name == "qint.subtract_mod" and op.results[0].type.parameters[0] != len(
            dividend
        ):
            raise _MismatchError
        return op.results[0].id

    try:
        residue = x
        digits = []
        if not remainder:
            zero = take("arith.constant", number=0)
        for shift in reversed(range(count)):
            trial = divisor
            if shift or not remainder:
                weight = take("arith.constant", number=1 << shift)
                if shift:
                    trial = take("qint.multiply", divisor, weight)
            smaller = take("qint.less", residue, trial)
            if not remainder:
                digits.append(take("qint.select", smaller, zero, weight))
                if not shift:
                    break
            difference = take("qint.subtract_mod", residue, trial)
            residue = take("qint.select", smaller, residue, difference)
        if remainder:
            mask = take("arith.constant", number=(1 << len(out)) - 1)
            result = take("qint.bitwise", residue, mask, operator="&")
        else:
            if len(out) != count:
                return None
            result = digits.pop()
            for digit in reversed(digits):
                result = take("qint.bitwise", digit, result, operator="^")
        if cursor != len(ops) - 1 or result != ops[-1].operands[0].id:
            return None
    except _MismatchError:
        return None
    compact = _compact_division(dividend, source, out, work, count, offset, remainder)
    if compact is not None:
        return compact
    if borrow_limit and offset == 1 and len(source) + len(dividend) > 12:
        return _partitioned_division(
            dividend, source, out, work, remainder, borrow_limit
        )
    if borrow_limit and len(source) + len(dividend) <= 12:
        values = [
            (a % (b + offset) if remainder else a // (b + offset))
            for a in range(1 << len(dividend))
            for b in range(1 << len(source))
        ]
        return _borrowed_word(
            source[::-1] + dividend[::-1], out, values, borrow_limit, work
        )
    return None


def wide_candidate(
    functions: Sequence[HybridProgram],
    entry: str,
    inputs: Mapping[ValueId, Sequence[int]],
    output: Sequence[int],
    workspace: Sequence[int],
    *,
    n_qubits: int,
    scheduling: Schedule,
    max_operations: int,
    max_workspace: int | None = None,
    fresh_output: bool = False,
) -> ArithmeticCandidate | None:
    """Require explicit fresh-register authority for direct accumulation."""
    if (
        len(inputs) != 2
        or not all(4 <= len(w) <= 32 for w in inputs.values())
        or not 2 <= len(output) <= 68
    ):
        return None
    verify_bindings(
        functions,
        inputs,
        output,
        entry=entry,
        n_qubits=n_qubits,
        workspace=workspace,
        workspace_state="fresh_zero",
    )
    analysis = analyze_lifetimes(functions, entry=entry)
    ops = analysis.program.body.blocks[0].operations
    roots = {k: tuple(w) for k, w in inputs.items()}
    out = tuple(output)
    work = tuple(workspace)
    bits = sum(map(len, roots.values()))
    large = max(map(len, roots.values())) > 8
    plan = _wide_sum(ops, roots, out) if large else None
    if plan is None:
        plan = _division(ops, roots, out, work, 0)
    # Fused words need no retained SSA intermediates. For larger inputs
    # the generic retain path can exhaust construction space before
    # selection gets to compare the bounded recompute schedule.
    if plan is None and (scheduling == "recompute" or large):
        plan = _extremum(ops, roots, out)
        if plan is None and bits > 8:
            capacity = 0
            if fresh_output and large:
                capacity = (
                    len(work)
                    if max_workspace is None
                    else min(len(work), max_workspace)
                )
            plan = _polynomial(ops, roots, out, work, 0, fresh_capacity=capacity)
    # Only expand up to 4096 assignments when the word schedule cannot
    # fit. Preserve the original for diagnostics if expansion fails.
    if (
        scheduling == "recompute"
        and max_workspace is not None
        and max_workspace >= 0
        and (plan is None or len(plan.scratch) > max_workspace)
    ):
        available = work[:max_workspace]
        compact = _division(ops, roots, out, available, max_operations)
        if compact is None and bits > 8:
            compact = _polynomial(ops, roots, out, available, max_operations)
        plan = compact or plan
    if plan is None or 2 * len(plan.prefix) + len(plan.writes) > max_operations:
        return None
    result = ops[-1].operands[0].id
    gates = (*plan.prefix, *plan.writes, *reversed(plan.prefix))
    start = len(plan.prefix)
    stop = start + len(plan.writes)
    size = len(plan.scratch)
    events = (
        ScheduleEvent("compute", result, (), plan.scratch, size, stop, 0, stop),
        ScheduleEvent(
            "uncompute", result, (), plan.scratch, size, start, stop, len(gates)
        ),
    )
    spans = [
        InstructionSpan(
            start,
            stop,
            "compute" if plan.rule == "fresh_polynomial" else "xor_write",
            result,
        )
    ]
    if start:
        spans.insert(0, InstructionSpan(0, start, "compute", result))
        spans.append(InstructionSpan(stop, len(gates), "uncompute", result))
    return ArithmeticCandidate(
        CircuitIR(n_qubits, gates),
        scheduling,
        analysis,
        events,
        size,
        0,
        instruction_spans=tuple(spans),
        ownership_transitions=_ownership_transitions(events),
        implementation="arithmetic",
        implementation_rules=((result, plan.rule),),
    )
