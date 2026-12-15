"""Wide arithmetic must preserve root words, arbitrary XOR data and clean scratch."""

import pytest

from flagquantum.compiler.construction.codegen.arithmetic_trace import (
    replay_allocation_trace,
)
from flagquantum.compiler.construction.codegen.wide import wide_candidate
from flagquantum.compiler.frontends.python.python import capture
from tests.team.compiler.test_construction_multiplication import _image
from tests.team.compiler.test_construction_python import _cell, _width

pytestmark = pytest.mark.unit


def _build(
    expr: str,
    a: int,
    b: int,
    budget: int = 100_000,
    *,
    zero: bool = False,
    cap: int | None = None,
    capacity: int = 64,
):
    fn = _cell(f"def main(x,y):\n    return {expr}\n")
    graph = capture(fn, {"x": a, "y": b})
    x, y = graph.body.blocks[0].arguments
    width = _width(graph)
    start = a + b + width
    candidate = wide_candidate(
        (graph,),
        graph.name,
        {x.id: tuple(range(a)), y.id: tuple(range(a, a + b))},
        tuple(range(a + b, start)),
        () if zero else tuple(range(start, capacity)),
        n_qubits=capacity,
        scheduling="recompute",
        max_operations=budget,
        max_workspace=0 if zero else cap,
    )
    return candidate, width, fn


@pytest.mark.parametrize(
    "expr,a,b,rule",
    [
        ("x//(y+1)", 8, 8, "compact_division"),
        ("x%(y+1)", 8, 8, "compact_division"),
        ("x//(y+3)", 7, 4, "compact_division"),
        ("x%(y+5)", 5, 6, "compact_division"),
        ("x if x<y else y", 5, 5, "borrowed_extremum"),
        ("x if x>=y else y", 8, 8, "borrowed_extremum"),
        ("3*x+5*y+7", 8, 8, "affine_accumulator"),
        ("x*x+3*x*y+2*y+1", 8, 8, "blocked_polynomial"),
        ("(x+3)*(y+1)", 5, 6, "blocked_polynomial"),
    ],
)
def test_wide_oracles(expr, a, b, rule):
    candidate, w, fn = _build(expr, a, b)
    assert candidate is not None
    assert candidate.implementation_rules[0][1] == rule
    assert replay_allocation_trace(candidate).peak_workspace == candidate.peak_workspace
    if rule == "borrowed_extremum":
        assert candidate.peak_workspace == 0
    mask = (1 << w) - 1
    shift = 64 - a - b - w
    for x, y in [
        (0, 0),
        (1, 1),
        (9, 2),
        (1, 13),
        ((1 << a) - 1, 0),
        ((1 << a) - 1, (1 << b) - 1),
    ]:
        for z in [0, mask, mask & 0x55555]:
            initial = (((x << b) | y) << w) | z
            assert (
                _image(candidate.circuit, initial << shift)
                == (initial ^ fn(x, y)) << shift
            )
    assert _build(expr, a, b, len(candidate.circuit.instructions) - 1)[0] is None


@pytest.mark.parametrize("expr", ["x+y", "x*y*y", "(x//(y+1))+1", "x if x<y else x"])
def test_unmatched_graph_defers_to_general_lowering(expr):
    assert _build(expr, 5, 5)[0] is None


@pytest.mark.parametrize(
    "expr,a,b,limit",
    [
        ("x*y", 8, 8, 1200),
        ("3*x*x+2*x*y+5*y+7", 8, 8, 6000),
        ("x*x+3*x*y+2*y+1", 8, 8, 4000),
        ("(x+3)*(x+y+5)", 5, 7, 5000),
        ("7*x*x+9*y*y+13*x*y+1", 6, 6, 8000),
    ],
)
def test_partial_rows_propagate_carries(expr, a, b, limit):
    candidate, width, fn = _build(expr, a, b)
    assert candidate is not None
    assert len(candidate.circuit.instructions) <= limit
    assert candidate.peak_workspace == width + width // 2 + 1
    assert replay_allocation_trace(candidate).peak_workspace == candidate.peak_workspace
    for x in (0, 1, 2**a - 2, 2**a - 1):
        for y in (0, 1, 2**b - 2, 2**b - 1):
            z = 0xAAAAA & ((1 << width) - 1)
            initial = (x << (width + b)) | (y << width) | z
            shift = 64 - width - a - b
            assert (
                _image(candidate.circuit, initial << shift)
                == (initial ^ fn(x, y)) << shift
            )


@pytest.mark.parametrize(
    "expr,a,b",
    [
        ("x//(y+3)", 5, 4),
        ("x%(y+5)", 4, 5),
        ("(x+3)*(y+1)", 5, 4),
        ("x*x+3*x*y+2*y+1", 5, 5),
        ("3*x+5*y+7", 5, 5),
        ("x*y", 6, 6),
    ],
)
def test_borrowed_wide_word_xor(expr, a, b):
    candidate, width, fn = _build(expr, a, b, zero=True)
    assert candidate is not None and candidate.peak_workspace == 0
    assert candidate.implementation_rules[0][1] == "borrowed_word_xor"
    assert replay_allocation_trace(candidate).peak_workspace == 0
    shift = 64 - a - b - width
    gates = candidate.circuit.instructions
    assert all(max(g.wires) < 64 - shift for g in gates)
    assert _build(expr, a, b, len(gates) - 1, zero=True)[0] is None
    for x, y in ((0, 0), (3, 7), (12, 4), ((1 << a) - 1, (1 << b) - 1)):
        for z in (0, (1 << width) - 1, 0x55555 & ((1 << width) - 1)):
            initial = (((x << b) | y) << width) | z
            assert (
                _image(candidate.circuit, initial << shift)
                == (initial ^ fn(x, y)) << shift
            )


def test_no_exponential_expansion_beyond_twelve_inputs():
    assert _build("x*y", 7, 6, zero=True)[0] is None


@pytest.mark.parametrize(
    "expr", ["x*y", "x*x+3*x*y+2*y+1", "x//(y+1)", "x%(y+1)", "3*x+5*y+7"]
)
def test_prefix_cache_trades_clean_bits_for_entangling_gates(expr):
    costs = []
    for cap in (0, 1, 2, 4, 8):
        candidate, width, fn = _build(expr, 5, 5, cap=cap)
        assert candidate is not None
        used = candidate.peak_workspace
        assert replay_allocation_trace(candidate).peak_workspace == used <= cap
        start = 10 + width
        gates = candidate.circuit.instructions
        assert max(max(g.wires) for g in gates) < start + used
        costs.append(sum({"x": 0, "cx": 1, "ccx": 6}[g.name] for g in gates))
        shift = 64 - start
        for x, y in ((0, 0), (17, 9), (31, 31), (31, 0)):
            for z in (0, (1 << width) - 1, 0x55555 & ((1 << width) - 1)):
                initial = (((x << 5) | y) << width) | z
                assert (
                    _image(candidate.circuit, initial << shift)
                    == (initial ^ fn(x, y)) << shift
                )
    assert costs == sorted(costs, reverse=True)
    assert costs[-1] < costs[0]


def test_prefix_cache_respects_operation_and_expansion_limits():
    candidate, _, _ = _build("x*y", 5, 5, cap=4)
    assert candidate is not None
    assert (
        _build("x*y", 5, 5, len(candidate.circuit.instructions), cap=4)[0] is not None
    )
    assert _build("x*y", 5, 5, 8, cap=4)[0] is None
    regular, _, _ = _build("x*y", 7, 6, cap=1)
    assert regular is not None and regular.peak_workspace > 8
    assert regular.implementation_rules[0][1] == "blocked_polynomial"


@pytest.mark.parametrize(
    "expr,a,b,cap",
    [
        ("x*y", 7, 6, 8),
        ("x*y", 7, 7, 6),
        ("x*y", 8, 8, 8),
        ("3*x+5*y+7", 8, 8, 4),
        ("x*x+3*x*y+2*y+1", 7, 7, 8),
        ("x*x+3*x*y+2*y+1", 8, 8, 8),
        ("(x+3)*(y+1)", 6, 8, 8),
    ],
)
def test_windowed_arithmetic_preserves_dirty_output_and_clean_carries(expr, a, b, cap):
    candidate, width, fn = _build(expr, a, b, cap=cap)
    assert candidate is not None
    assert candidate.implementation_rules[0][1] == "windowed_polynomial"
    assert (
        replay_allocation_trace(candidate).peak_workspace
        == candidate.peak_workspace
        <= cap
    )
    start = a + b + width
    assert max(max(g.wires) for g in candidate.circuit.instructions) < start + cap
    shift = 64 - start
    mask = (1 << width) - 1
    for x, y in ((0, 0), (3, 7), (2**a - 1, 2**b - 1), (2**a - 2, 2**b - 3)):
        for z in (0, mask, 0xAAAAA & mask):
            initial = (((x << b) | y) << width) | z
            assert (
                _image(candidate.circuit, initial << shift)
                == (initial ^ fn(x, y)) << shift
            )


def test_windowed_operation_limit_covers_cleanup():
    candidate, _, _ = _build("x*y", 8, 8, cap=8)
    assert candidate is not None
    size = len(candidate.circuit.instructions)
    assert size < 3200
    exact, _, _ = _build("x*y", 8, 8, size, cap=8)
    assert exact is not None and exact.peak_workspace <= 8
    smaller, _, _ = _build("x*y", 8, 8, size - 1, cap=8)
    assert smaller is None or smaller.peak_workspace > 8


@pytest.mark.parametrize(
    "a,b,offset", [(7, 7, 1), (8, 8, 1), (8, 4, 3), (4, 8, 5), (8, 8, 85)]
)
@pytest.mark.parametrize("op", ["//", "%"])
def test_compact_division_restores_borrowed_words(a, b, offset, op):
    expr = f"x{op}(y+{offset})"
    count = (((1 << a) - 1) // offset).bit_length()
    padding = max(a, ((1 << b) + offset - 2).bit_length()) - b
    cap = padding + count - int(op == "//")
    candidate, width, fn = _build(expr, a, b, cap=cap)
    assert candidate is not None
    assert candidate.implementation_rules[0][1] == "compact_division"
    assert replay_allocation_trace(candidate).peak_workspace == cap
    start = a + b + width
    assert max(max(g.wires) for g in candidate.circuit.instructions) < start + cap
    mask = (1 << width) - 1
    for x, y in [
        (0, 0),
        ((1 << a) - 1, 0),
        ((1 << a) - 1, (1 << b) - 1),
        (offset, 0),
        (offset - 1, 0),
        (13, 4),
    ]:
        for z in (0, mask, 0x55 & mask):
            initial = (((x << b) | y) << width) | z
            shift = 64 - start
            assert (
                _image(candidate.circuit, initial << shift)
                == (initial ^ fn(x, y)) << shift
            )


def test_recoded_carry_reduces_eight_bit_polynomial_cost():
    expr = "x*x+3*x*y+2*y+1"
    candidate, _, _ = _build(expr, 8, 8, cap=8)
    assert candidate is not None and candidate.peak_workspace == 8
    cost = sum(
        {"x": 0, "cx": 1, "ccx": 6}[g.name] for g in candidate.circuit.instructions
    )
    assert cost <= 105_000


@pytest.mark.parametrize(
    "expr,rule",
    [
        ("x*y", "blocked_polynomial"),
        ("x*x+3*x*y+2*y+1", "blocked_polynomial"),
        ("3*x+5*y+7", "affine_accumulator"),
        ("x//(y+1)", "compact_division"),
        ("x%(y+1)", "compact_division"),
        ("x if x>=y else y", "borrowed_extremum"),
    ],
)
def test_sixteen_bit_arithmetic_restores_input_words(expr, rule):
    candidate, width, fn = _build(expr, 16, 16, capacity=128)
    assert candidate is not None and candidate.implementation_rules[0][1] == rule
    assert replay_allocation_trace(candidate).peak_workspace == candidate.peak_workspace
    shift = 128 - 32 - width
    for x, y in ((0, 0), (65535, 65535), (65535, 0), (65533, 13), (32767, 32768)):
        for z in (0, (1 << width) - 1, 0x555555555 & ((1 << width) - 1)):
            initial = (((x << 16) | y) << width) | z
            assert (
                _image(candidate.circuit, initial << shift)
                == (initial ^ fn(x, y)) << shift
            )


def test_larger_registers_defer_to_generic_lowering():
    assert _build("x*y", 33, 16, capacity=192)[0] is None


@pytest.mark.parametrize("expr", ["x//(y+1)", "x%(y+1)"])
@pytest.mark.parametrize("cap", [4, 8])
def test_partitioned_division_boundaries(expr, cap):
    candidate, width, fn = _build(expr, 16, 16, cap=cap, capacity=128)
    assert candidate is not None and width == 16
    assert candidate.implementation_rules[0][1] == "partitioned_division"
    assert replay_allocation_trace(candidate).peak_workspace == cap
    assert max(max(g.wires) for g in candidate.circuit.instructions) < 48 + cap
    for y in (0, 1, 7, 8, 511, 512, 513, 65535):
        x = 65535
        z = 0xA55A
        initial = (x << 32) | (y << 16) | z
        assert _image(candidate.circuit, initial << 80) == (initial ^ fn(x, y)) << 80
    smaller, _, _ = _build(
        expr, 16, 16, len(candidate.circuit.instructions) - 1, cap=cap, capacity=128
    )
    assert smaller is None or smaller.peak_workspace > cap


def test_sum_restores_borrowed_inputs_without_a_carry_wire():
    candidate, width, _ = _build("x+y", 16, 16, cap=0)
    assert candidate is not None and candidate.peak_workspace == 0
    for x, y in ((65535, 65535), (32767, 1), (1, 65535), (0, 0)):
        initial = (((x << 16) | y) << width) | 0x15555
        assert _image(candidate.circuit, initial << 15) == (initial ^ (x + y)) << 15


@pytest.mark.parametrize(
    "expr,bits,cap,rule",
    [
        ("3*x+5*y+7", 32, 7, "affine_input_sum"),
        ("5*x+3*y", 32, 7, "affine_input_sum"),
        ("x*y", 16, 12, "windowed_polynomial"),
        ("x*x+3*x*y+2*y+1", 16, 14, "windowed_polynomial"),
        ("x*y", 32, 24, "windowed_polynomial"),
        ("x*x+3*x*y+2*y+1", 32, 56, "windowed_polynomial"),
        ("x//(y+1)", 32, 8, "partitioned_division"),
        ("x%(y+1)", 32, 8, "partitioned_division"),
    ],
)
def test_wide_xor_preserves_arbitrary_targets(expr, bits, cap, rule):
    candidate, width, fn = _build(expr, bits, bits, cap=cap, capacity=256)
    assert candidate is not None and candidate.implementation_rules[0][1] == rule
    assert replay_allocation_trace(candidate).peak_workspace <= cap
    assert len(candidate.circuit.instructions) <= 100_000
    shift = 256 - 2 * bits - width
    mask = (1 << bits) - 1
    for x, y in ((mask, mask), (mask, 0), (mask - 1, 13), (mask // 3, mask // 2)):
        z = ((1 << width) - 1) // 3
        initial = (((x << bits) | y) << width) | z
        assert (
            _image(candidate.circuit, initial << shift) == (initial ^ fn(x, y)) << shift
        )
