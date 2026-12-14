"""Full states of unsigned divmod expressions against independent classical oracles."""

from collections.abc import Callable
from typing import Literal

import pytest

from examples.synthesis.compare_states import compare_states
from flagquantum import synth
from flagquantum.compiler.frontends.structured.verifier import HybridVerificationError
from tests.integration.test_synthesis_native_expression_values import reference
from tests.team.compiler.test_construction_python_program import program_definition

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("objective", ["width", "depth"])
@pytest.mark.parametrize(
    ("expr", "fn"),
    [
        ("a%(b+1)", lambda a, b: a % (b + 1)),
        ("a%(b+3)", lambda a, b: a % (b + 3)),
        ("a//(b+9)", lambda a, b: 0),
        ("a%(b+9)", lambda a, b: a),
        ("3//(b+1)", lambda a, b: 3 // (b + 1)),
        ("3%(b+1)", lambda a, b: 3 % (b + 1)),
        (f"a//{1<<256}", lambda a, b: 0),
        ("a//1", lambda a, b: a),
        ("a//3", lambda a, b: a // 3),
        ("a//5", lambda a, b: a // 5),
        ("a//8", lambda a, b: 0),
        ("a%3", lambda a, b: a % 3),
        ("a%5", lambda a, b: a % 5),
        ("a%9", lambda a, b: a),
        ("(a+b)//3", lambda a, b: (a + b) // 3),
        ("a//(b+2)", lambda a, b: a // (b + 2)),
        ("a//(1+b)", lambda a, b: a // (1 + b)),
        ("(a%3)//2", lambda a, b: int(a % 3 == 2)),
        ("(a//3)*3+a%3", lambda a, b: a),
        ("a//(a+1)", lambda a, b: 0),
        ("a//2%3", lambda a, b: (a >> 1) % 3),
        ("(a+2*b)%7", lambda a, b: (a + 2 * b) % 7),
        ("a+11//3+7%3", lambda a, b: a + 4),
    ],
)
def test_division_state(
    expr: str, fn: Callable[[int, int], int], objective: Literal["width", "depth"]
) -> None:
    entry = program_definition(
        "from flagquantum.synth import phase\n"
        "@qfunc\n"
        "def main(a:Output[QNum[3]], b:Output[QNum[1]], res:Output[QNum]):\n"
        "    allocate(a)\n    allocate(b)\n"
        "    hadamard_transform(a)\n    hadamard_transform(b)\n"
        "    phase(a,-0.23)\n    res |= " + expr + "\n"
    )
    program = synth.synthesize(entry, objective=objective, max_qubits=18)
    width = len(program.registers["res"])
    assert all(0 <= fn(a, b) < 1 << width for a in range(8) for b in range(2))
    compare_states(
        program, reference((3, 1, width), fn, phase=-0.23), ("a", "b", "res")
    )


@pytest.mark.parametrize(
    "expr",
    [
        "a//0",
        "a%(b+0)",
        "a//(b+True)",
        f"a//{(1<<256)+1}",
        "a//b",
        "a//(b+0)",
        "a//True",
        "a//(b*b)",
        "a//(-2)",
        "a%0",
        "a%b",
        "a//(b%3)",
        "a//1.5",
    ],
)
def test_invalid_division(expr: str) -> None:
    entry = program_definition(
        "@qfunc\ndef main(a:Output[QNum[2]], b:Output[QNum[2]], res:Output[QNum]):\n"
        "    allocate(a)\n    allocate(b)\n"
        "    res |= " + expr + "\n"
    )
    with pytest.raises(HybridVerificationError):
        synth.synthesize(entry)


def test_division_obeys_budget() -> None:
    entry = program_definition(
        "@qfunc\ndef main(a:Output[QNum[3]],res:Output[QNum]):\n    allocate(a)\n    res |= a//3\n"
    )
    with pytest.raises(synth.SynthesisError):
        synth.synthesize(entry, max_qubits=3)
