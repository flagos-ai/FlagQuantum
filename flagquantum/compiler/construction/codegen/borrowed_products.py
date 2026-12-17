"""Factor multi-output XOR polynomials without clean storage.

A mask denotes a product of input bits. The output word stores arbitrary
data, including entanglement. No temporary value may escape its XOR block.
"""

from collections.abc import Mapping, Sequence

from flagquantum.compiler.construction.mcx import _dirty_mcx
from flagquantum.compiler.optimization.canonicalization import merge_self_inverse
from flagquantum.core.ir.circuit import CircuitIR, Instruction

_Gates = tuple[Instruction, ...]


def _toggle(
    controls: tuple[int, ...], destinations: Sequence[int], output: Sequence[int]
) -> _Gates:
    """Toggle several targets using a single nonlinear product."""
    if len(controls) < 2:
        return tuple(
            Instruction("cx" if controls else "x", (*controls, t)) for t in destinations
        )
    pivot = destinations[0]
    fanout = tuple(Instruction("cx", (pivot, t)) for t in destinations[1:])
    borrowed = tuple(w for w in output if w != pivot)
    if len(borrowed) >= len(controls) - 2:
        toggle = _dirty_mcx(controls, pivot, borrowed)
    else:
        # A narrow output provides just one arbitrary bit b. Split the
        # conjunction into A and B. Each half restores the other half's
        # controls before they are read. The pivot receives
        # (b XOR A)*B XOR b*B = A*B, and b is restored.
        bridge = borrowed[0]
        split = (len(controls) + 1) // 2
        left, right = controls[:split], controls[split:]
        compute = _dirty_mcx(left, bridge, right)
        apply = _dirty_mcx((bridge, *right), pivot, left)
        toggle = (*compute, *apply, *reversed(compute), *reversed(apply))
    return (*fanout, *toggle, *reversed(fanout))


def _cx_cost(gates: Sequence[Instruction]) -> int:
    """Use the six-CX exact Toffoli expansion as a local ranking heuristic."""
    return sum(6 if g.name == "ccx" else int(g.name == "cx") for g in gates)


def _depth(gates: _Gates) -> int:
    """Compute the logical critical path before target conversion."""
    layer: dict[int, int] = {}
    for gate in gates:
        end = 1 + max(layer.get(w, 0) for w in gate.wires)
        for w in gate.wires:
            layer[w] = end
    return max(layer.values(), default=0)


def factor_products(
    input_qubits: Sequence[int],
    output: Sequence[int],
    targets: Mapping[int, list[int]],
    original: _Gates,
) -> _Gates:
    """Compare exact schedules at fixed width, preserving the original as a fallback."""

    def controls(mask: int) -> tuple[int, ...]:
        return tuple(w for i, w in enumerate(input_qubits) if mask >> i & 1)

    # Index all single-variable extensions of every eligible common factor.
    groups: dict[int, list[int]] = {}
    for term in sorted(targets):
        if term.bit_count() >= 3:
            for i in range(len(input_qubits)):
                if term >> i & 1:
                    groups.setdefault(term ^ (1 << i), []).append(term)
    remaining = set(targets)
    direct = {
        mask: _toggle(controls(mask), dst, output) for mask, dst in targets.items()
    }
    costs = {mask: _cx_cost(block) for mask, block in direct.items()}
    gates: list[Instruction] = []
    order = sorted(groups, key=lambda m: (-m.bit_count(), -len(groups[m]), m))
    for factor in order:
        extensions = [m for m in groups[factor] if m in remaining]
        if not extensions:
            continue
        # If the factor is also an output term, use its required toggle to
        # update the pivot. Otherwise restore the pivot with the inverse.
        stored = factor in remaining
        choices = targets[factor] if stored else output
        pivot = min(
            choices, key=lambda w: sum(costs[m] for m in extensions if w in targets[m])
        )
        selected = [m for m in extensions if pivot not in targets[m]]
        if not selected or (len(selected) == 1 and not stored):
            continue
        destinations = (
            (pivot, *(w for w in targets[factor] if w != pivot)) if stored else (pivot,)
        )
        compute = _toggle(controls(factor), destinations, output)
        # For each extra input v, b*v XOR (b XOR factor)*v = factor*v.
        # The two halves have identical controls apart from the pivot update.
        half = tuple(
            g
            for m in selected
            for g in _toggle((pivot, *controls(m ^ factor)), targets[m], output)
        )
        block = (
            *half,
            *compute,
            *reversed(half),
            *(() if stored else reversed(compute)),
        )
        original_cost = sum(costs[m] for m in selected) + (
            costs[factor] if stored else 0
        )
        if _cx_cost(block) >= original_cost:
            continue
        gates.extend(block)
        remaining.difference_update(selected)
        remaining.discard(factor)
    for mask in sorted(remaining):
        gates.extend(direct[mask])
    width = max((*input_qubits, *output)) + 1
    candidate = tuple(merge_self_inverse(CircuitIR(width, tuple(gates))).instructions)
    if (
        len(candidate) <= len(original)
        and _cx_cost(candidate) < _cx_cost(original)
        and _depth(candidate) <= _depth(original)
    ):
        return candidate
    return original
