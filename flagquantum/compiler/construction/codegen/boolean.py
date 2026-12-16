"""Bounded algebraic normal forms for verified raw-word value candidates.

Each polynomial is a set of input-bit masks. Symmetric difference adds terms
over GF(2), and mask union multiplies square-free monomials (b*b = b).
Ripple addition and partial products expand only within the fixed bit budget.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from flagquantum.compiler.construction.analysis.arithmetic_rewrites import (
    normalize_arithmetic,
)
from flagquantum.compiler.construction.analysis.lifetimes import (
    LifetimeAnalysis,
    analyze_lifetimes,
)
from flagquantum.compiler.construction.codegen.borrowed_products import (
    _cx_cost,
    _depth,
    _toggle,
    factor_products,
)
from flagquantum.compiler.construction.verification.bindings import verify_bindings
from flagquantum.compiler.construction.verification.profile import _positive_integer
from flagquantum.compiler.frontends.structured.model import HybridProgram, ValueId
from flagquantum.core.controlled import _clean_mcx_instructions
from flagquantum.core.ir.circuit import CircuitIR, Instruction

_Poly = frozenset[int]
_Bits = tuple[_Poly, ...]
_ZERO: _Poly = frozenset()
_ONE: _Poly = frozenset({0})
_MAX_INPUT_BITS = 6
_MAX_WIDTH = 12
_MAX_OPERATIONS = 64
_MAX_PRODUCTS = 20_000


def _ordered_cubes(
    truth: frozenset[int], width: int, order: tuple[int, ...]
) -> tuple[tuple[int, int], ...]:
    memo: dict[tuple[int, frozenset[int]], tuple[tuple[int, int], ...]] = {}

    def cover(depth: int, points: frozenset[int]) -> tuple[tuple[int, int], ...]:
        key = depth, points
        if key in memo:
            return memo[key]
        if not points:
            result: tuple[tuple[int, int], ...] = ()
        elif len(points) == 1 << (width - depth):
            result = ((0, 0),)
        else:
            bit = 1 << order[depth]
            low = frozenset(point for point in points if not point & bit)
            high = frozenset(point ^ bit for point in points if point & bit)
            if low == high:
                result = cover(depth + 1, low)
            else:
                result = (
                    *((mask | bit, value) for mask, value in cover(depth + 1, low)),
                    *(
                        (mask | bit, value | bit)
                        for mask, value in cover(depth + 1, high)
                    ),
                )
        memo[key] = result
        return result

    return tuple(sorted(cover(0, truth)))


def _disjoint_cubes(
    assignments: Sequence[int], width: int
) -> tuple[tuple[int, int], ...]:
    """Merge exact adjacent cubes, retaining an independently checked partition."""
    if not 0 <= width <= 8:
        raise BooleanCandidateError("budget: predicate cube input width")
    truth = set(assignments)
    if any(not 0 <= word < 1 << width for word in truth):
        raise BooleanCandidateError("mapping: predicate cube assignment")
    cubes = tuple(((1 << width) - 1, word) for word in sorted(truth))
    while cubes:
        pending = set(cubes)
        following: list[tuple[int, int]] = []
        merged = False
        for mask, value in cubes:
            if (mask, value) not in pending:
                continue
            pending.remove((mask, value))
            for bit in range(width):
                other = mask, value ^ (1 << bit)
                if mask >> bit & 1 and other in pending:
                    pending.remove(other)
                    following.append((mask ^ (1 << bit), value & ~(1 << bit)))
                    merged = True
                    break
            else:
                following.append((mask, value))
        cubes = tuple(sorted(following))
        if not merged:
            break
    candidates = [cubes]
    # Reduced ordered decision diagrams preserve disjoint branches. Try a
    # fixed, bounded set of variable orders rather than relying on a single
    # minterm-merging order, which can fragment a simple union badly.
    natural = tuple(range(width))
    orders = {
        sequence[offset:] + sequence[:offset]
        for sequence in (natural, tuple(reversed(natural)))
        for offset in range(max(width, 1))
    }
    for order in sorted(orders):
        candidates.append(_ordered_cubes(frozenset(truth), width, order))

    def cost(
        parts: tuple[tuple[int, int], ...],
    ) -> tuple[int, int, tuple[tuple[int, int], ...]]:
        polarity = count = 0
        for mask, value in parts:
            flips = (polarity ^ (mask ^ value)) & mask
            polarity ^= flips
            count += flips.bit_count() + (
                2 * mask.bit_count() - 3 if mask.bit_count() >= 3 else 1
            )
        return (
            count + polarity.bit_count(),
            max((max(mask.bit_count() - 2, 0) for mask, _ in parts), default=0),
            parts,
        )

    admissible = [parts for parts in candidates if len(parts) <= 32]
    if not admissible:
        raise BooleanCandidateError("budget: predicate cube count")
    cubes = min(admissible, key=cost)
    covered: set[int] = set()
    for mask, value in cubes:
        matches = {word for word in range(1 << width) if word & mask == value}
        if covered.intersection(matches) or not matches.issubset(truth):
            raise BooleanCandidateError(
                "mapping: predicate cubes are not an exact partition"
            )
        covered.update(matches)
    if covered != truth:
        raise BooleanCandidateError("mapping: predicate cubes omit assignments")
    return cubes


class BooleanCandidateError(ValueError):
    """The optional Boolean family cannot supply a candidate."""

    def __init__(self, message: str, *, exhausted: bool = False) -> None:
        super().__init__(message)
        self.exhausted = exhausted


@dataclass(frozen=True)
class BooleanValueCandidate:
    circuit: CircuitIR
    output_terms: _Bits
    input_qubits: tuple[int, ...]
    workspace: tuple[int, ...]
    source_result: ValueId
    lifetimes: LifetimeAnalysis


class _Expansion:
    def __init__(self, truth_width: int | None = None) -> None:
        self.products_left = _MAX_PRODUCTS
        self.truth_width = truth_width
        self.one = _ONE if truth_width is None else frozenset(range(1 << truth_width))

    def multiply(self, left: _Poly, right: _Poly) -> _Poly:
        if self.truth_width is not None:
            # Point sets use intersection for Boolean multiplication. The
            # domain is at most 256 assignments; no monomial cross-product
            # is constructed. Ripple operations below keep the same semantics.
            self.products_left -= 1
            if self.products_left < 0:
                raise BooleanCandidateError("budget: Boolean truth operations")
            return left & right
        self.products_left -= len(left) * len(right)
        if self.products_left < 0:
            raise BooleanCandidateError("budget: Boolean term products")
        parity: set[int] = set()
        for a in left:
            for b in right:
                parity.symmetric_difference_update((a | b,))
        return frozenset(parity)

    def add_words(self, left: _Bits, right: _Bits, width: int) -> _Bits:
        carry = _ZERO
        bits = []
        for index in range(width):
            a = left[index] if index < len(left) else _ZERO
            b = right[index] if index < len(right) else _ZERO
            pair = a ^ b
            bits.append(pair ^ carry)
            if index + 1 < width:
                carry = self.multiply(a, b) ^ self.multiply(pair, carry)
        return tuple(bits)

    def multiply_words(self, left: _Bits, right: _Bits, width: int) -> _Bits:
        result: _Bits = ()
        for shift, bit in enumerate(right[:width]):
            if bit:
                partial = (_ZERO,) * shift + tuple(
                    self.multiply(term, bit) for term in left[: width - shift]
                )
                result = self.add_words(result, partial, width)
        return result or (_ZERO,) * width

    def subtract_words(self, left: _Bits, right: _Bits, width: int) -> _Bits:
        """Subtract modulo the already verified result width."""
        right = right[:width] + (_ZERO,) * max(0, width - len(right))
        negative = self.add_words(
            tuple(bit ^ self.one for bit in right), (self.one,), width
        )
        return self.add_words(left, negative, width)

    def bitwise_words(
        self, operator: str, operands: tuple[_Bits, ...], width: int
    ) -> _Bits:
        words = tuple(
            word[:width] + (_ZERO,) * max(0, width - len(word)) for word in operands
        )
        if operator == "~":
            return tuple(bit ^ self.one for bit in words[0])
        left, right = words
        if operator == "^":
            return tuple(a ^ b for a, b in zip(left, right, strict=True))
        products = tuple(self.multiply(a, b) for a, b in zip(left, right, strict=True))
        if operator == "&":
            return products
        return tuple(
            a ^ b ^ product for a, b, product in zip(left, right, products, strict=True)
        )

    def equal_words(self, left: _Bits, right: _Bits) -> _Bits:
        width = max(len(left), len(right))
        equal = self.one
        for mismatch in self.bitwise_words("^", (left, right), width):
            equal = self.multiply(equal, mismatch ^ self.one)
        return (equal,)

    def less_words(self, left: _Bits, right: _Bits) -> _Bits:
        # Visit from least to most significant: the highest mismatch wins.
        width = max(len(left), len(right))
        left += (_ZERO,) * (width - len(left))
        right += (_ZERO,) * (width - len(right))
        less = _ZERO
        for a, b in zip(left, right, strict=True):
            less ^= self.multiply(a ^ b, less ^ b)
        return (less,)

    def select_words(
        self, predicate: _Poly, yes: _Bits, no: _Bits, width: int
    ) -> _Bits:
        yes += (_ZERO,) * (width - len(yes))
        no += (_ZERO,) * (width - len(no))
        return tuple(
            b ^ self.multiply(predicate, a ^ b)
            for a, b in zip(yes[:width], no[:width], strict=True)
        )


def _borrowed_output_gates(
    input_qubits: Sequence[int], output: Sequence[int], bits: _Bits, max_operations: int
) -> tuple[Instruction, ...]:
    """XOR each shared monomial once, restoring all borrowed qubits."""
    targets: dict[int, list[int]] = {}
    for target, terms in zip(reversed(output), bits, strict=True):
        for mask in terms:
            targets.setdefault(mask, []).append(target)

    gates: list[Instruction] = []
    for mask, destinations in sorted(targets.items()):
        controls = tuple(w for i, w in enumerate(input_qubits) if mask & (1 << i))
        degree = len(controls)
        if degree <= 2:
            name = ("x", "cx", "ccx")[degree]
            gates.extend(Instruction(name, (*controls, t)) for t in destinations)
        else:
            if len(output) < 2:
                raise BooleanCandidateError(
                    "mapping: insufficient output bits to borrow"
                )
            gates.extend(_toggle(controls, destinations, output))
        if len(gates) > 8192:
            raise BooleanCandidateError(
                "budget: borrowed Boolean operations", exhausted=max_operations < 8192
            )
    chosen = factor_products(input_qubits, output, targets, tuple(gates))
    if len(chosen) > max_operations:
        raise BooleanCandidateError(
            "budget: borrowed Boolean operations", exhausted=True
        )
    return chosen


_Schedule = tuple[tuple[Instruction, ...], tuple[int, ...]]


def _products(bits: _Bits) -> dict[int, list[int]]:
    products: dict[int, list[int]] = {}
    for index, poly in enumerate(bits):
        for mask in sorted(poly):
            products.setdefault(mask, []).append(index)
    return products


def _best_polarity(bits: _Bits, support: int) -> tuple[int, _Bits]:
    """Shortlist one polarity by shared product cost over at most 64 choices."""
    best = (0, bits)
    cost: int | None = None
    polarity = support
    while True:
        transformed = bits
        remaining = polarity
        while remaining:
            bit = remaining & -remaining
            # Substitute x = 1 XOR x' in each square-free product.
            transformed = tuple(
                poly ^ frozenset(m ^ bit for m in poly if m & bit)
                for poly in transformed
            )
            remaining ^= bit
        estimate = (
            sum(
                (
                    (12 * (mask.bit_count() - 2) + 6 + 2 * (len(indices) - 1))
                    if mask.bit_count() >= 2
                    else len(indices)
                )
                for mask, indices in _products(transformed).items()
            )
            + 2 * polarity.bit_count()
        )
        if cost is None or estimate <= cost:
            cost = estimate
            best = polarity, transformed
        if not polarity:
            return best
        polarity = (polarity - 1) & support


def _product_schedule(
    products: dict[int, list[int]],
    qubits: Sequence[int],
    output: Sequence[int],
    scratch: tuple[int, ...],
    polarity: int,
    reverse: bool,
) -> _Schedule:
    """Share clean prefixes and borrow restored output bits for the remaining controls."""
    flips = tuple(
        Instruction("x", (w,)) for i, w in enumerate(qubits) if polarity >> i & 1
    )
    terms = []
    for mask, indices in products.items():
        controls = tuple(w for i, w in enumerate(qubits) if mask >> i & 1)
        if reverse:
            controls = controls[::-1]
        length = min(len(scratch), max(0, len(controls) - 2))
        terms.append((controls[: length + 1] if length else (), controls, indices))
    gates = list(flips)
    for prefix, controls, indices in sorted(terms):
        ladder = []
        if prefix:
            head = prefix[0]
            for qubit, target in zip(prefix[1:], scratch, strict=False):
                ladder.append(Instruction("ccx", (head, qubit, target)))
                head = target
            controls = (head, *controls[len(prefix) :])
        targets = [output[-1 - i] for i in indices]
        for gate in (*ladder, *_toggle(controls, targets, output), *reversed(ladder)):
            if gates and gates[-1] == gate:
                gates.pop()
            else:
                gates.append(gate)
    return (*gates, *reversed(flips)), scratch


def _choose_schedule(
    baseline: _Schedule,
    qubits: Sequence[int],
    output: Sequence[int],
    bits: _Bits,
    support: int,
    limit: int,
) -> _Schedule:
    """Minimize equal-weight relative resource use without worsening any baseline metric."""
    gates, scratch = baseline
    if not scratch or len(gates) < 16:
        return baseline
    cx, depth, width = _cx_cost(gates), _depth(gates), len(scratch)
    best = baseline
    score = 3 * cx * depth * width
    polarity, transformed = _best_polarity(bits, support)
    variants = [(0, bits)]
    if polarity:
        variants.append((polarity, transformed))
    for flips, polys in variants:
        products = _products(polys)
        # Each missing clean bit needs one dirty bit distinct from the pivot.
        for count in range(max(0, width + 1 - len(output)), width + 1):
            for reverse in (False, True):
                candidate = _product_schedule(
                    products, qubits, output, scratch[:count], flips, reverse
                )
                if len(candidate[0]) > limit:
                    continue
                c, d = _cx_cost(candidate[0]), _depth(candidate[0])
                if c > cx or d > depth:
                    continue
                value = c * depth * width + d * cx * width + count * cx * depth
                if value < score:
                    best, score = candidate, value
    return best


def _shared_ladders(
    input_qubits: Sequence[int],
    output: Sequence[int],
    bits: _Bits,
    workspace: Sequence[int],
    limit: int,
) -> tuple[tuple[Instruction, ...], tuple[int, ...]] | None:
    """Share clean AND prefixes across XOR terms when separate ladders do not fit."""
    terms = [
        (tuple(q for i, q in enumerate(input_qubits) if mask & (1 << i)), target)
        for target, masks in zip(reversed(output), bits, strict=True)
        for mask in masks
    ]
    if len(terms) > limit:
        return None
    required = max((len(c) - 2 for c, _ in terms), default=0)
    if required <= 0 or required > len(workspace):
        return None
    # Every term ends with its inverse ladder. Sorting by the computed
    # prefix puts matching uncompute/compute pairs next to one another.
    gates: list[Instruction] = []
    for controls, target in sorted(terms, key=lambda t: (t[0][:-1], t)):
        block = (
            _clean_mcx_instructions(
                controls, target, workspace[: max(0, len(controls) - 2)]
            )
            if controls
            else (Instruction("x", (target,)),)
        )
        for gate in block:
            if gates and gates[-1] == gate:
                gates.pop()
            else:
                gates.append(gate)
    if len(gates) > limit:
        return None
    return tuple(gates), tuple(workspace[:required])


def lower_boolean_value(
    functions: Sequence[HybridProgram],
    inputs: Mapping[ValueId, Sequence[int]],
    output: Sequence[int],
    *,
    entry: str,
    n_qubits: int,
    workspace: Sequence[int] = (),
    workspace_state: Literal[
        "fresh_zero", "caller_asserted_zero", "unknown"
    ] = "unknown",
    max_operations: int = 256,
    predicate_only: bool = False,
    _borrow_output: bool = False,
) -> BooleanValueCandidate:
    """Produce an optional XOR candidate for AO-04, without selecting it."""
    _positive_integer(max_operations, "max_operations")
    verify_bindings(
        functions,
        inputs,
        output,
        entry=entry,
        n_qubits=n_qubits,
        workspace=workspace,
        workspace_state=workspace_state,
    )
    width_limit = 24 if _borrow_output else _MAX_WIDTH
    if len(output) > width_limit:
        raise BooleanCandidateError("budget: Boolean input or output width")

    analysis = analyze_lifetimes(functions, entry=entry)
    original = analysis.program.body.blocks[0]
    if len(original.operations) > _MAX_OPERATIONS:
        raise BooleanCandidateError("budget: Boolean source operations")
    supported = {"arith.constant", "qint.add", "qint.multiply", "qint.subtract_mod"}
    if _borrow_output:
        input_bits = sum(map(len, inputs.values()))
        # Keep the wider profile exclusive to unsigned products. Narrow
        # selections include restoring division and remainder.
        product = any(op.name == "qint.multiply" for op in original.operations) and all(
            op.name in {"arith.constant", "qint.add", "qint.multiply"}
            for op in original.operations[:-1]
        )
        selection = input_bits <= _MAX_INPUT_BITS and any(
            op.name == "qint.select" for op in original.operations
        )
        if len(output) < 2 or input_bits > 8 or not (product or selection):
            raise BooleanCandidateError(
                "unsupported: bounded product or selection required"
            )
        if not product:
            width_limit = _MAX_WIDTH
            if len(output) > width_limit:
                raise BooleanCandidateError("budget: Boolean input or output width")
    predicate_profile = len(output) == 1 and any(
        op.name in {"qint.equal", "qint.less"} for op in original.operations[:-1]
    )
    if predicate_only and not predicate_profile:
        raise BooleanCandidateError("unsupported: expected a one-bit predicate")
    if predicate_profile:
        supported.update({"qint.equal", "qint.less", "qint.bitwise"})
    if any(op.name == "qint.bitwise" for op in original.operations[:-1]):
        supported.update({"qint.bitwise", "qint.equal"})
    if any(op.name == "qint.select" for op in original.operations[:-1]):
        supported.update({"qint.select", "qint.less", "qint.equal"})
    if any(op.name not in supported for op in original.operations[:-1]):
        raise BooleanCandidateError("unsupported: expected a pure word expression")
    normalized = normalize_arithmetic(analysis)
    block = normalized.program.body.blocks[0]
    input_width = sum(len(inputs[arg.id]) for arg in block.arguments)
    # Restoring division repeatedly multiplies dense Boolean polynomials.
    # Point sets bound each product by the small input domain instead.
    modular = input_width <= _MAX_INPUT_BITS and any(
        op.name == "qint.subtract_mod" for op in block.operations
    )
    truth_width = (
        input_width
        if (predicate_profile or _borrow_output or modular) and input_width <= 8
        else None
    )
    expand = _Expansion(truth_width)
    wires: list[int] = []
    values: dict[ValueId, _Bits] = {}
    for arg in block.arguments:
        argument_bits = []
        for wire in reversed(inputs[arg.id]):
            argument_bits.append(
                frozenset({1 << len(wires)})
                if truth_width is None
                else frozenset(
                    basis
                    for basis in range(1 << truth_width)
                    if basis & (1 << len(wires))
                )
            )
            wires.append(wire)
        values[arg.id] = tuple(argument_bits)

    for op in block.operations[:-1]:
        key = op.results[0].id
        evidence = normalized.facts[key]
        width = evidence.effective_width
        if width > width_limit:
            raise BooleanCandidateError("budget: Boolean intermediate width")
        constant = evidence.constant
        if constant is not None:
            values[key] = tuple(
                expand.one if constant & (1 << bit) else _ZERO for bit in range(width)
            )
        else:
            operands = tuple(values[value.id] for value in op.operands)
            if op.name == "qint.bitwise":
                signed = op.attributes.get("signed", (False,) * len(operands))
                extended = []
                for operand, bits, sign in zip(
                    op.operands, operands, signed, strict=True
                ):
                    declared = (
                        operand.type.parameters[0]
                        if operand.type.parameters
                        else len(bits)
                    )
                    bits += (_ZERO,) * max(0, declared - len(bits))
                    if sign and width > declared:
                        bits += (bits[declared - 1],) * (width - declared)
                    extended.append(bits)
                operands = tuple(extended)
                values[key] = expand.bitwise_words(
                    op.attributes["operator"], operands, width
                )
            elif op.name == "qint.select":
                predicate, yes, no = operands
                values[key] = expand.select_words(predicate[0], yes, no, width)
            else:
                a, b = operands
                if op.name == "qint.add":
                    values[key] = expand.add_words(a, b, width)
                elif op.name == "qint.subtract_mod":
                    values[key] = expand.subtract_words(a, b, width)
                elif op.name == "qint.equal":
                    values[key] = expand.equal_words(a, b)
                elif op.name == "qint.less":
                    values[key] = expand.less_words(a, b)
                else:
                    values[key] = expand.multiply_words(a, b, width)

    result = block.operations[-1].operands[0].id
    bits = values[result]
    bits += (_ZERO,) * (len(output) - len(bits))
    if truth_width is not None:
        polynomials = []
        for truth in bits:
            coefficients = [basis in truth for basis in range(1 << truth_width)]
            for bit in range(truth_width):
                for basis in range(len(coefficients)):
                    if basis & (1 << bit):
                        coefficients[basis] ^= coefficients[basis ^ (1 << bit)]
            polynomials.append(
                frozenset(
                    mask for mask, coefficient in enumerate(coefficients) if coefficient
                )
            )
        bits = tuple(polynomials)
    if _borrow_output:
        instructions = _borrowed_output_gates(wires, output, bits, max_operations)
        return BooleanValueCandidate(
            CircuitIR(n_qubits, instructions),
            bits,
            tuple(wires),
            (),
            original.operations[-1].operands[0].id,
            analysis,
        )
    support = 0
    for terms in bits:
        for mask in terms:
            support |= mask
    if support.bit_count() > (8 if predicate_profile else _MAX_INPUT_BITS):
        raise BooleanCandidateError(
            "budget: Boolean input or output width (active inputs)"
        )

    def recover_overflow() -> BooleanValueCandidate:
        if not predicate_profile:
            shared = _shared_ladders(
                wires, output, bits, workspace, min(max_operations, 256)
            )
            if shared is not None:
                sequence, scratch_used = _choose_schedule(
                    shared, wires, output, bits, support, min(max_operations, 256)
                )
                return BooleanValueCandidate(
                    CircuitIR(n_qubits, sequence),
                    bits,
                    tuple(wires),
                    scratch_used,
                    result,
                    analysis,
                )
        raise BooleanCandidateError(
            "budget: Boolean mapped operations", exhausted=max_operations < 256
        )

    used_workspace: tuple[int, ...] = ()
    gates: list[Instruction] = []
    for target, terms in zip(reversed(output), bits, strict=True):
        active = sorted(
            {i for mask in terms for i in range(len(wires)) if mask >> i & 1}
        )
        if predicate_profile and any(mask.bit_count() > 3 for mask in terms):
            satisfying = []
            for assignment in range(1 << len(active)):
                basis = sum(
                    1 << bit for i, bit in enumerate(active) if assignment >> i & 1
                )
                if sum(mask & basis == mask for mask in terms) % 2:
                    satisfying.append(assignment)
            polarity = 0
            for mask, value in _disjoint_cubes(satisfying, len(active)):
                selected = tuple(i for i in range(len(active)) if mask >> i & 1)
                controls = tuple(wires[active[i]] for i in selected)
                required = max(len(controls) - 2, 0)
                cube_workspace = tuple(workspace[:required])
                if len(cube_workspace) < required:
                    raise BooleanCandidateError(
                        "mapping: cube requires clean workspace"
                    )
                changed = (polarity ^ (mask ^ value)) & mask
                polarity ^= changed
                flips = tuple(
                    Instruction("x", (wires[active[i]],))
                    for i in range(len(active))
                    if changed >> i & 1
                )
                core = (
                    _clean_mcx_instructions(controls, target, cube_workspace)
                    if controls
                    else (Instruction("x", (target,)),)
                )
                mapped = (*flips, *core)
                if len(gates) + len(mapped) + polarity.bit_count() > min(
                    max_operations, 256
                ):
                    raise BooleanCandidateError(
                        "budget: Boolean mapped operations",
                        exhausted=max_operations < 256,
                    )
                gates.extend(mapped)
                used_workspace = tuple(
                    dict.fromkeys((*used_workspace, *cube_workspace))
                )
            gates.extend(
                Instruction("x", (wires[active[i]],))
                for i in range(len(active))
                if polarity >> i & 1
            )
            continue
        # A signed Boolean cube has exactly one satisfying assignment on its
        # support. Recognize it from the bounded ANF, independently of syntax.
        if any(mask.bit_count() > 3 for mask in terms):
            satisfying = []
            for assignment in range(1 << len(active)):
                basis = sum(
                    1 << bit for i, bit in enumerate(active) if assignment >> i & 1
                )
                if sum(mask & basis == mask for mask in terms) % 2:
                    satisfying.append(assignment)
            if len(satisfying) == 1:
                controls = tuple(wires[bit] for bit in active)
                cube_scratch = tuple(workspace[: max(len(controls) - 2, 0)])
                if len(cube_scratch) < len(controls) - 2:
                    raise BooleanCandidateError(
                        "mapping: cube requires clean workspace"
                    )
                flips = tuple(
                    Instruction("x", (wire,))
                    for i, wire in enumerate(controls)
                    if not satisfying[0] >> i & 1
                )
                mapped = (
                    *flips,
                    *_clean_mcx_instructions(controls, target, cube_scratch),
                    *flips,
                )
                if len(gates) + len(mapped) > min(max_operations, 256):
                    return recover_overflow()
                gates.extend(mapped)
                used_workspace = tuple(dict.fromkeys((*used_workspace, *cube_scratch)))
                continue
        for mask in sorted(terms):
            controls = tuple(w for i, w in enumerate(wires) if mask & (1 << i))
            degree = len(controls)
            required = max(degree - 2, 0)
            if len(workspace) < required:
                raise BooleanCandidateError(
                    "mapping: requires more workspace or factoring"
                )
            mapped_count = 2 * degree - 3 if degree >= 3 else 1
            if len(gates) + mapped_count > min(max_operations, 256):
                return recover_overflow()
            if degree >= 3:
                scratch = tuple(workspace[:required])
                used_workspace = tuple(dict.fromkeys((*used_workspace, *scratch)))
                gates.extend(_clean_mcx_instructions(controls, target, scratch))
            else:
                gates.append(
                    Instruction(("x", "cx", "ccx")[degree], (*controls, target))
                )
    sequence = tuple(gates)
    if not predicate_profile:
        sequence, used_workspace = _choose_schedule(
            (sequence, used_workspace),
            wires,
            output,
            bits,
            support,
            min(max_operations, 256),
        )
    return BooleanValueCandidate(
        CircuitIR(n_qubits, sequence),
        bits,
        tuple(wires),
        used_workspace,
        original.operations[-1].operands[0].id,
        analysis,
    )
