"""Exact changes of variables for unsigned binary quadratic forms."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from flagquantum.compiler.construction.mcx import _dirty_mcx
from flagquantum.compiler.registers.arithmetic._arithmetic_kernels import _ripple_sweeps
from flagquantum.core.ir.circuit import Instruction

_Word = tuple[int, ...]
_Form = tuple[int, int, int]
_Step = tuple[int, int, int]


@dataclass(frozen=True)
class Factor:
    prepare: tuple[Instruction, ...]
    tails: tuple[tuple[_Word, int], ...]
    carry: int
    original_square: dict[_Word, int] | None = None


def _pair(x: int, y: int) -> _Word:
    return (x, y) if x < y else (y, x)


def _expand(
    x: _Word, y: _Word, form: _Form, d: int = 0, e: int = 0
) -> dict[_Word, int]:
    """Collect bit monomials, using b*b == b for a single bit."""
    a, b, c = form
    result: dict[_Word, int] = {}
    for word, square, linear in ((x, a, d), (y, c, e)):
        for i, q in enumerate(word):
            single = (square << (2 * i)) + (linear << i)
            if single:
                result[(q,)] = single
            if square:
                for j, r in enumerate(word[:i]):
                    result[_pair(q, r)] = square << (i + j + 1)
    if b:
        for i, q in enumerate(x):
            for j, r in enumerate(y):
                result[_pair(q, r)] = b << (i + j)
    return result


def _changes(form: _Form) -> Iterator[tuple[_Form, _Step]]:
    """Substitute Y=m*y+k*x or its mirror, retaining unsigned integral forms."""
    for dst, (a, b, c) in enumerate((form[::-1], form)):
        if not b:
            continue
        for m in range(1, 9):
            if b % m or c % (m * m):
                continue
            cross, square = b // m, c // (m * m)
            for k in range(1, 9):
                u = a - k * cross + k * k * square
                v = cross - 2 * k * square
                # A completed square can leave a negative square term.
                # The row encoder implements that term with complemented controls.
                if v < 0 or (u < 0 and v != 0):
                    break
                yield ((u, v, square) if dst else (square, v, u)), (dst, m, k)


def _product_count(f: _Form) -> int:
    """Count triangular product tables, charging two for a full rectangle."""
    return f[0].bit_count() + 2 * f[1].bit_count() + f[2].bit_count()


def _plan(form: _Form) -> tuple[_Form, tuple[_Step, ...]]:
    """Compare up to two triangular changes by partial-product count."""

    best: tuple[_Form, tuple[_Step, ...]] = (form, ())
    rank = (_product_count(form), 0, 0)
    for f, step in _changes(form):
        candidates: list[tuple[_Form, tuple[_Step, ...]]] = [(f, (step,))]
        candidates.extend((h, (step, t)) for h, t in _changes(f))
        for g, steps in candidates:
            score = (_product_count(g), len(steps), sum(m + k for _, m, k in steps))
            if score < rank:
                best = (g, steps)
                rank = score
    return best


def _scale(
    word: _Word, m: int, pad: _Word, dirty: _Word, gates: list[Instruction]
) -> _Word:
    """Emit one low bit per step, retaining the quotient in the carry qubits."""
    shift = (m & -m).bit_length() - 1
    m >>= shift
    if m == 1:
        return pad[:shift] + word
    state = pad[shift : shift + m.bit_length()]
    result = list(pad[:shift])
    for bit in word:
        # Map (bit,c) to divmod(m*bit+c,2), where 0 <= c < m.
        if m == 3:
            low, high = state
            gates.extend(
                (
                    Instruction("cx", (bit, low)),
                    Instruction("ccx", (bit, low, high)),
                    Instruction("ccx", (low, high, bit)),
                )
            )
        else:
            # Add five or seven modulo eight. The original bit equals
            # the carry-out XOR the predicate that the residue is >= m.
            low, mid, high = state
            inc = (
                *_dirty_mcx((bit, low, mid), high, dirty),
                Instruction("ccx", (bit, low, mid)),
                Instruction("cx", (bit, low)),
            )
            if m == 5:
                gates.extend(inc)
                gates.append(Instruction("cx", (bit, high)))
                gates.append(Instruction("cx", (high, bit)))
                gates.extend((Instruction("x", (low,)), Instruction("x", (mid,))))
            else:
                gates.extend(reversed(inc))
            gates.extend(_dirty_mcx(state, bit, dirty))
            if m == 5:
                gates.extend((Instruction("x", (low,)), Instruction("x", (mid,))))
        result.append(state[0])
        state = (*state[1:], bit)
    return (*result, *state)


def _transform(
    words: list[_Word], steps: tuple[_Step, ...], work: _Word
) -> tuple[_Word, tuple[Instruction, ...]] | None:
    carry = work[0]
    spare = work[1:]
    gates: list[Instruction] = []
    for dst, m, k in steps:
        x, y = words[1 - dst], words[dst]
        width = (m * ((1 << len(y)) - 1) + k * ((1 << len(x)) - 1)).bit_length()
        size = width - len(y)
        if size >= len(spare):
            return None
        pad, spare = spare[:size], spare[size:]
        scaled = _scale(y, m, pad, x, gates)
        target = scaled + pad[len(scaled) - len(y) :]
        for i in range(k.bit_length()):
            if not (k >> i) & 1:
                continue
            forward, backward = _ripple_sweeps(
                x[::-1], target[i : i + len(x)][::-1], carry
            )
            gates.extend(forward)
            upper = target[i + len(x) :]
            if len(upper) > len(x) + 2:
                return None
            for j in reversed(range(len(upper))):
                gates.extend(_dirty_mcx((carry, *upper[:j]), upper[j], x))
            gates.extend(backward)
        words[dst] = target
    return spare, tuple(gates)


def factor_form(
    coefficients: Mapping[_Word, int],
    inputs: tuple[_Word, ...],
    work: _Word,
    *,
    transform: bool = True,
    split_square: bool = False,
) -> tuple[dict[_Word, int], Factor, _Word] | None:
    """Validate the entire coefficient map before using word-level identities."""
    if len(inputs) != 2 or min(map(len, inputs)) < 4 or len(work) < 2:
        return None
    x, y = (word[::-1] for word in inputs)
    a = coefficients.get(_pair(x[0], x[1]), 0) // 4
    b = coefficients.get(_pair(x[0], y[0]), 0)
    c = coefficients.get(_pair(y[0], y[1]), 0) // 4
    d = coefficients.get((x[0],), 0) - a
    e = coefficients.get((y[0],), 0) - c
    if min(a, b, c, d, e) < 0 or not (a or c):
        return None
    form = (a, b, c)
    expected = _expand(x, y, form, d, e)
    if () in coefficients:
        expected[()] = coefficients[()]
    if expected != coefficients:
        return None
    tails = tuple(
        (word, i)
        for word, weight in ((x, d), (y, e))
        for i in range(weight.bit_length())
        if weight >> i & 1
    )
    constant = coefficients.get((), 0)
    if split_square:
        return _split_product(form, x, y, work, constant, tails)
    reduced, steps = _plan(form) if transform else (form, ())
    words = [x, y]
    transformed = _transform(words, steps, work)
    if transformed is None:
        return None
    spare, prepare = transformed
    terms = _expand(words[0], words[1], reduced)
    terms[()] = constant
    return terms, Factor(prepare, tails, work[0]), spare


def _split_product(
    form: _Form,
    x: _Word,
    y: _Word,
    work: _Word,
    constant: int,
    tails: tuple[tuple[_Word, int], ...],
) -> tuple[dict[_Word, int], Factor, _Word] | None:
    """Add c*y^2 first, then x*(b*y + a*x), or the mirrored form."""
    a, b, c = form
    if not (1 <= b <= 8 and a and c and len(x) == len(y) <= len(work)):
        return None
    # Leave the cheaper square in the original basis. Only try a second
    # schedule when it removes partial products from the best single basis.
    if c.bit_count() > a.bit_count():
        x, y = y, x
        a, c = c, a
    if a > 8 or 2 + c.bit_count() >= _product_count(_plan(form)[0]):
        return None
    words = [x, y]
    transformed = _transform(words, ((1, b, a),), work)
    if transformed is None:
        return None
    spare, prepare = transformed
    original = _expand(x, y, (0, 0, c))
    original[()] = constant
    # Keep each multiplier row together even after qubit permutation. The
    # two words are disjoint, so each pair occurs exactly once.
    terms: dict[_Word, int] = {
        (flag, source): 1 << (i + j)
        for i, flag in enumerate(x)
        for j, source in enumerate(words[1])
    }
    return terms, Factor(prepare, tails, work[0], original), spare
