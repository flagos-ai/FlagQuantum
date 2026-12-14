"""Check ordinary arithmetic lowering independently of Boolean plan selection."""

from collections.abc import Callable

import pytest

from flagquantum.compiler.construction.codegen.arithmetic import lower_arithmetic
from flagquantum.compiler.frontends.python.python import capture
from tests.team.compiler.test_construction_multiplication import _image
from tests.team.compiler.test_construction_python import _cell, _width

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("expression", "oracle"),
    [
        ("x//3", lambda x, y: x // 3),
        ("x%3", lambda x, y: x % 3),
        ("x//2", lambda x, y: x >> 1),
        ("x//(y+1)", lambda x, y: x // (y + 1)),
        ("x%(y+1)", lambda x, y: x % (y + 1)),
        ("x//(y+12)", lambda x, y: 0),
        ("x%(y+12)", lambda x, y: x),
        ("3//(y+1)", lambda x, y: 3 // (y + 1)),
        ("3%(y+1)", lambda x, y: 3 % (y + 1)),
        ("(x*y)%5", lambda x, y: (x * y) % 5),
        ("x//(1+y*2)", lambda x, y: x // (1 + y * 2)),
        ("(x%3)//2", lambda x, y: int(x % 3 == 2)),
        ("(x//3)*3+x%3", lambda x, y: x),
        ("x//(2+1)", lambda x, y: x // 3),
        ("x//1", lambda x, y: x),
        ("x%21", lambda x, y: x),
        ("x//21", lambda x, y: 0),
        ("x%1", lambda x, y: 0),
        ("x//(x+1)", lambda x, y: 0),
    ],
)
def test_division_xor_and_clean_work(
    expression: str, oracle: Callable[[int, int], int]
) -> None:
    graph = capture(
        _cell(f"def main(x,y):\n    return {expression}\n"), {"x": 3, "y": 2}
    )
    left, right = graph.body.blocks[0].arguments
    width = _width(graph)
    first_work = 5 + width
    circuit = lower_arithmetic(
        (graph,),
        {left.id: (0, 1, 2), right.id: (3, 4)},
        tuple(range(5, first_work)),
        entry="main",
        n_qubits=256,
        workspace=tuple(range(first_work, 256)),
        workspace_state="fresh_zero",
    )
    # Propagate basis bits only. No 256-qubit statevector is allocated.
    for x in range(8):
        for y in range(4):
            expected = oracle(x, y)
            assert 0 <= expected < 1 << width
            for target in range(1 << width):
                initial = (((x << 2) | y) << width) | target
                shift = circuit.n_wires - first_work
                assert (
                    _image(circuit, initial << shift) == (initial ^ expected) << shift
                )
