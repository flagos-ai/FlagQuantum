"""Reversible expression XOR reads arbitrary targets and preserves clean work."""

import cmath
from collections.abc import Callable
from dataclasses import replace
from itertools import product

import pytest
import torch

import flagquantum as fq
from benchmarks.synthesis.verification import classical_apply, encode
from examples.synthesis.compare_states import compare_states
from flagquantum import synth
from flagquantum.compiler.construction.verification.register_profile import (
    verify_register_program,
)
from flagquantum.compiler.frontends.python.program import capture_program
from flagquantum.compiler.frontends.python.python import capture
from flagquantum.compiler.frontends.structured.verifier import HybridVerificationError
from flagquantum.compiler.optimization.resource_estimation import ResourceEstimate
from flagquantum.errors import PlanningError
from tests.integration.test_synthesis_native_exact_numbers import definition
from tests.register_program_cases import Registers
from tests.team.compiler.test_construction_register_cleanup import pending
from tools.synthesis_compiler_examples.register_cleanup.main import flag_value, less

pytestmark = pytest.mark.integration
CASES: tuple[tuple[str, int, Callable[[int, int], int]], ...] = (
    ("a+b", 3, lambda a, b: a + b),
    ("a*b", 4, lambda a, b: a * b),
    ("a*a+b", 4, lambda a, b: a * a + b),
    ("a^b", 2, lambda a, b: a ^ b),
    ("a<=b", 1, lambda a, b: int(a <= b)),
)


@pytest.mark.parametrize("expression,width,oracle", CASES)
def test_all_inputs_and_every_nonzero_target_restore_physical_workspace(
    expression: str,
    width: int,
    oracle: Callable[[int, int], int],
) -> None:
    program = synth.synthesize(
        definition(
            f"a:Output[QNum[2]],b:Output[QNum[2]],result:Output[QNum[{width}]]",
            f"allocate(a)\nallocate(b)\nallocate(result)\nresult ^= {expression}",
        )
    )
    wires = tuple(program.registers[name] for name in ("a", "b", "result"))
    for a, b, target in product(range(4), range(4), range(1 << width)):
        initial = encode((a, b, target), wires)
        expected = encode((a, b, target ^ oracle(a, b)), wires)
        assert classical_apply(program.circuit, initial) == expected


@pytest.mark.parametrize("expression,width,oracle", CASES)
def test_complete_phase_weighted_coherence_including_target(
    expression: str,
    width: int,
    oracle: Callable[[int, int], int],
) -> None:
    program = synth.synthesize(
        definition(
            f"a:Output[QNum[2]],b:Output[QNum[2]],result:Output[QNum[{width}]]",
            "allocate(a)\nallocate(b)\nallocate(result)\nhadamard_transform(a)\n"
            "hadamard_transform(b)\nhadamard_transform(result)\n"
            f"phase(0.13*a+0.17*b+0.19*result+0.23,1)\nresult ^= {expression}",
        )
    )
    size = 1 << (4 + width)
    matrix = torch.zeros((size, size), dtype=torch.complex128)
    for a, b, target in product(range(4), range(4), range(1 << width)):
        before = ((4 * a + b) << width) | target
        after = ((4 * a + b) << width) | (target ^ oracle(a, b))
        matrix[after, before] = torch.tensor(
            cmath.exp(1j * (0.13 * a + 0.17 * b + 0.19 * target + 0.23)),
            dtype=torch.complex128,
        )
    reference = fq.Circuit(4 + width, dtype=torch.complex128)
    for wire in range(4 + width):
        reference.h(wire)
    reference.any(*range(4 + width), matrix=matrix)
    compare_states(program, reference, ("a", "b", "result"))


@pytest.mark.parametrize("region", ["repeated", "adjoint", "within"])
def test_nonzero_target_zero_extension_inverse_and_within(region: str) -> None:
    body = "allocate(a)\nallocate(b)\nresult |= 5\nhadamard_transform(a)\nhadamard_transform(b)\n"
    if region == "repeated":
        body += "result ^= a<=b\nresult ^= a<=b"
    elif region == "adjoint":
        body += "result ^= a<=b\nwith adjoint():\n    result ^= a<=b"
    else:
        body += "with within():\n    result ^= a<=b\nwith apply():\n    phase(result-0.5,0.31)"
    program = synth.synthesize(
        definition("a:Output[QNum[2]],b:Output[QNum[2]],result:Output[QNum[3]]", body)
    )
    reference = fq.Circuit(7, dtype=torch.complex128).h(0).h(1).h(2).h(3).x(4).x(6)
    if region == "within":
        values = [
            cmath.exp(0.31j * ((target ^ int(a <= b)) - 0.5))
            for a, b, target in product(range(4), range(4), range(8))
        ]
        reference.any(
            *range(7), matrix=torch.diag(torch.tensor(values, dtype=torch.complex128))
        )
    compare_states(program, reference, ("a", "b", "result"))


@pytest.mark.parametrize(
    "ports,body,diagnostic",
    [
        (
            "a:Output[QNum[2]],result:Output[QNum[3]]",
            "allocate(a)\nresult ^= a+1",
            "uninitialized",
        ),
        (
            "a:Output[QNum[2]],result:Output[QBit]",
            "allocate(a)\nallocate(result)\nresult ^= a+1",
            "truncate",
        ),
        (
            "a:Output[QNum[2]],result:Output[QNum[2]]",
            "allocate(a)\nallocate(result)\nresult ^= result^a",
            "alias",
        ),
        (
            "a:Output[QNum[2,True,0]],result:Output[QNum[3]]",
            "allocate(a)\nallocate(result)\nresult ^= a",
            "numeric",
        ),
        (
            "a:Output[QNum[2]],result:Output[QNum[3,True,0]]",
            "allocate(a)\nallocate(result)\nresult ^= a",
            "unsigned",
        ),
        (
            "a:Output[QNum[2]],result:Output[QArray[QBit]]",
            "allocate(a)\nallocate(3,result)\nresult ^= a",
            "scalar",
        ),
    ],
)
def test_expression_xor_refusals_preserve_format_width_and_storage(
    ports: str,
    body: str,
    diagnostic: str,
) -> None:
    with pytest.raises(
        (synth.SynthesisError, HybridVerificationError), match=diagnostic
    ):
        synth.synthesize(definition(ports, body))


def test_borrowed_helper_expression_xor_covers_every_basis_and_target() -> None:
    helper = (
        "@qfunc\ndef xor(source:QNum[2],target:QNum[2]):\n" "    target ^= source\n"
    )
    program = synth.synthesize(
        definition(
            "source:Output[QNum[2]],target:Output[QNum[2]]",
            "allocate(source)\nallocate(target)\nxor(source,target)",
            helper,
        )
    )
    wires = tuple(program.registers[name] for name in ("source", "target"))
    for source, target in product(range(4), range(4)):
        initial = encode((source, target), wires)
        expected = encode((source, target ^ source), wires)
        assert classical_apply(program.circuit, initial) == expected


def test_borrowed_helper_expression_xor_preserves_coherence() -> None:
    helper = (
        "@qfunc\ndef xor(source:QNum[2],target:QNum[2]):\n" "    target ^= source\n"
    )
    program = synth.synthesize(
        definition(
            "source:Output[QNum[2]],target:Output[QNum[2]]",
            "allocate(source)\nallocate(target)\n"
            "hadamard_transform(source)\nhadamard_transform(target)\n"
            "phase(0.13*source+0.17*target+0.23,1)\nxor(source,target)",
            helper,
        )
    )
    reference = fq.Circuit(4, dtype=torch.complex128)
    for wire in range(4):
        reference.h(wire)
    diagonal = [
        cmath.exp(1j * (0.13 * source + 0.17 * target + 0.23))
        for source, target in product(range(4), range(4))
    ]
    reference.any(
        *range(4),
        matrix=torch.diag(torch.tensor(diagonal, dtype=torch.complex128)),
    )
    reference.cx(0, 2).cx(1, 3)
    compare_states(program, reference, ("source", "target"))


@pytest.mark.parametrize(
    "body,diagnostic",
    [
        ("target ^= source ^ target", "alias"),
        ("target ^= source", "complete raw register"),
    ],
)
def test_borrowed_helper_expression_xor_rejects_alias_and_partial_views(
    body: str, diagnostic: str
) -> None:
    helper = f"@qfunc\ndef xor(source:QNum[2],target:QNum[2]):\n    {body}\n"
    main = "allocate(source)\nallocate(target)\n"
    if "complete raw register" in diagnostic:
        main = "allocate(source)\nallocate(3,target)\nxor(source,target[1:3])"
        ports = "source:Output[QNum[2]],target:Output[QArray[QBit]]"
    else:
        main += "xor(source,target)"
        ports = "source:Output[QNum[2]],target:Output[QNum[2]]"
    with pytest.raises(
        (HybridVerificationError, synth.SynthesisError), match=diagnostic
    ):
        synth.synthesize(definition(ports, main, helper))


@pytest.mark.parametrize("repetitions", [1, 2])
def test_borrowed_xor_nested_helpers_use_formal_names(repetitions: int) -> None:
    helper = (
        "@qfunc\ndef mask(left:QNum,right:QNum):\n    right ^= left+1\n"
        "@qfunc\ndef nested(first:QNum,second:QNum):\n    mask(first,second)\n"
    )
    program = synth.synthesize(
        definition(
            "a:Output[QNum[2]],b:Output[QNum[3]]",
            "allocate(a)\nallocate(b)\n"
            + "\n".join("nested(a,b)" for _ in range(repetitions)),
            helper,
        )
    )
    wires = tuple(program.registers[name] for name in ("a", "b"))
    for a, b in product(range(4), range(8)):
        expected_b = b ^ (a + 1) if repetitions % 2 else b
        assert classical_apply(program.circuit, encode((a, b), wires)) == encode(
            (a, expected_b), wires
        )


@pytest.mark.parametrize(
    "ports,setup,call,diagnostic",
    [
        ("a:Output[QNum[2]]", "allocate(a)", "mask(a,a)", "disjoint"),
        (
            "a:Const[QNum[2]],b:Output[QNum[2]]",
            "allocate(b)",
            "mask(b,a)",
            "Output-only",
        ),
        (
            "a:Output[QNum[2]],b:Output[QNum[2]]",
            "allocate(a)",
            "mask(a,b)",
            "uninitialized",
        ),
    ],
)
def test_borrowed_xor_rejects_ownership_violations(
    ports: str, setup: str, call: str, diagnostic: str
) -> None:
    helper = "@qfunc\ndef mask(left:QNum,right:QNum):\n    right ^= left\n"
    with pytest.raises(
        (HybridVerificationError, synth.SynthesisError), match=diagnostic
    ):
        synth.synthesize(definition(ports, setup + "\n" + call, helper))


@pytest.mark.parametrize("constraint", ["operations", "qubits", "workspace", "memory"])
def test_borrowed_xor_budgets_use_lowered_resources(constraint: str) -> None:
    helper = (
        "@qfunc\ndef mask(left:QNum,right:QNum,target:QNum):\n"
        "    target ^= left*left+right\n"
    )
    entry = definition(
        "a:Output[QNum[2]],b:Output[QNum[2]],c:Output[QNum[4]]",
        "allocate(a)\nallocate(b)\nallocate(c)\nmask(a,b,c)",
        helper,
    )
    if constraint == "workspace":
        narrow = synth.synthesize(entry, max_workspace=0)
        assert narrow.report["workspace_qubits"] == 0
        assert narrow.circuit.n_wires == 8
        wires = tuple(narrow.registers[key] for key in ("a", "b", "c"))
        for a, b, target in product(range(4), range(4), range(16)):
            initial = encode((a, b, target), wires)
            expected = encode((a, b, target ^ (a * a + b)), wires)
            assert classical_apply(narrow.circuit, initial) == expected
        # Nine input bits now fit the bounded word fallback.
        wider = definition(
            "a:Output[QNum[4]],b:Output[QNum[5]],c:Output[QNum[9]]",
            "allocate(a)\nallocate(b)\nallocate(c)\nmask(a,b,c)",
            helper,
        )
        expanded = synth.synthesize(wider, max_workspace=0)
        assert expanded.circuit.n_wires == 18
        assert expanded.report["workspace_qubits"] == 0
        registers = tuple(expanded.registers[k] for k in ("a", "b", "c"))
        for a, b, target in product((0, 1, 15), (0, 5, 31), (0, 341, 511)):
            initial = encode((a, b, target), registers)
            assert classical_apply(expanded.circuit, initial) == encode(
                (a, b, target ^ (a * a + b)), registers
            )
        # Thirteen input bits exceed the bounded fallback.
        beyond = definition(
            "a:Output[QNum[6]],b:Output[QNum[7]],c:Output[QNum[13]]",
            "allocate(a)\nallocate(b)\nallocate(c)\nmask(a,b,c)",
            helper,
        )
        with pytest.raises(synth.SynthesisError, match="max_workspace"):
            synth.synthesize(beyond, max_workspace=0)
        return
    with pytest.raises((synth.SynthesisError, HybridVerificationError, PlanningError)):
        if constraint == "operations":
            synth.synthesize(entry, max_operations=1)
        elif constraint == "qubits":
            synth.synthesize(entry, max_qubits=4)
        else:
            synth.synthesize(entry, memory_limit_bytes=16)


def test_unsigned_xor_zero_work_candidate_preserves_every_target_column() -> None:
    entry = definition(
        "a:Output[QNum[2]],b:Output[QNum[2]],result:Output[QNum[3]]",
        "allocate(a)\nallocate(b)\nallocate(result)\nresult ^= a+b",
    )
    default = synth.synthesize(entry)
    constrained = synth.synthesize(entry, max_qubits=7, max_workspace=0)
    assert constrained.report["workspace_qubits"] == 0
    compact = constrained.report["resources"]
    original = default.report["resources"]
    assert isinstance(compact, ResourceEstimate)
    assert isinstance(original, ResourceEstimate)
    assert compact.n_qubits == 7
    assert compact.n_operations > original.n_operations
    actual = (
        fq.Circuit.from_ir(
            constrained.circuit,
            inputs=torch.eye(128, dtype=torch.complex128),
            bsz=128,
            dtype=torch.complex128,
        )
        .state()
        .reshape(128, 128)
    )
    indices = torch.arange(128)
    a, b, target = indices >> 5, (indices >> 3) & 3, indices & 7
    expected = torch.zeros_like(actual)
    expected[indices, (indices & ~7) | (target ^ (a + b))] = 1
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)


def test_xor_write_invalidates_a_dependent_cleanup_proof() -> None:
    builder, x, _, flag, graph = pending()
    identity = capture(flag_value, {"flag": 1})
    builder.emit("qreg.xor", x, flag, callee=identity.name)
    builder.emit("qreg.uncompute", flag)
    with pytest.raises(HybridVerificationError, match="register.uncompute"):
        verify_register_program(builder.finish(), (graph, identity))


def test_xor_never_establishes_fresh_zero_cleanup_authority() -> None:
    builder = Registers()
    x, y, flag = (
        builder.declare("x", 2),
        builder.declare("y", 2),
        builder.declare("flag", 1),
    )
    for value in (x, y, flag):
        builder.emit("qreg.allocate", value)
    graph = capture(less, {"x": 2, "y": 2})
    builder.emit("qreg.xor", flag, x, y, callee=graph.name)
    builder.emit("qreg.uncompute", flag)
    with pytest.raises(HybridVerificationError, match="register.uncompute"):
        verify_register_program(builder.finish(), (graph,))


def test_verifier_refuses_formatted_words_without_trusting_capture() -> None:
    root, functions = capture_program(
        definition(
            "a:Output[QNum[2]],result:Output[QNum[2]]",
            "allocate(a)\nallocate(result)\nresult ^= a",
        )
    )
    block = root.body.blocks[0]
    operations = tuple(
        (
            replace(op, attributes={**op.attributes, "numeric_format": (True, 0)})
            if op.name == "qreg.declare" and op.attributes["name"] == "a"
            else op
        )
        for op in block.operations
    )
    forged = replace(
        root, body=replace(root.body, blocks=(replace(block, operations=operations),))
    )
    with pytest.raises(HybridVerificationError, match="unsigned"):
        verify_register_program(forged, functions)


@pytest.mark.parametrize("constraint", ["operations", "qubits", "memory"])
def test_xor_budgets_use_actual_lowering(constraint: str) -> None:
    entry = definition(
        "a:Output[QNum[2]],b:Output[QNum[2]],result:Output[QNum[3]]",
        "allocate(a)\nallocate(b)\nallocate(result)\nresult ^= a+b",
    )
    with pytest.raises((synth.SynthesisError, HybridVerificationError, PlanningError)):
        if constraint == "operations":
            synth.synthesize(entry, max_operations=1)
        elif constraint == "qubits":
            synth.synthesize(entry, max_qubits=6)
        else:
            synth.synthesize(entry, memory_limit_bytes=16)


@pytest.mark.parametrize("expr,width", [("a*b", 32), ("a*a+3*a*b+2*b+1", 34)])
def test_wide_direct_accumulation_requires_fresh_output(expr: str, width: int) -> None:
    args = "a:Output[QNum],b:Output[QNum],c:Output[QNum]"
    init = "allocate(16,a)\nallocate(16,b)\n"
    fresh = definition(args, init + f"c |= {expr}")
    program = synth.synthesize(fresh, max_qubits=128, max_workspace=8)
    assert program.report["workspace_qubits"] <= 8
    registers = tuple(program.registers[k] for k in ("a", "b", "c"))
    x, y = 65535, 65534
    value = x * y if width == 32 else x * x + 3 * x * y + 2 * y + 1
    assert classical_apply(program.circuit, encode((x, y, 0), registers)) == encode(
        (x, y, value), registers
    )
    borrowed = definition(args, init + f"allocate({width},c)\nc ^= 123\nc ^= {expr}")
    with pytest.raises(synth.SynthesisError, match="max_workspace"):
        synth.synthesize(borrowed, max_qubits=128, max_workspace=8)
    xor = synth.synthesize(borrowed, max_qubits=128, max_workspace=16)
    registers = tuple(xor.registers[k] for k in ("a", "b", "c"))
    assert classical_apply(xor.circuit, encode((x, y, 0), registers)) == encode(
        (x, y, 123 ^ value), registers
    )


@pytest.mark.parametrize("expr", ["3*a+5*b+7", "a*b", "a*a+3*a*b+2*b+1"])
def test_fresh_32_bit_outputs_under_eight_work_qubits(expr: str) -> None:
    args = "a:Output[QNum],b:Output[QNum],c:Output[QNum]"
    entry = definition(args, f"allocate(32,a)\nallocate(32,b)\nc |= {expr}")
    program = synth.synthesize(entry, max_qubits=144, max_workspace=8)
    assert program.report["workspace_qubits"] <= 8
    registers = tuple(program.registers[k] for k in ("a", "b", "c"))
    x, y = (1 << 32) - 1, (1 << 32) - 2
    value = {
        "3*a+5*b+7": 3 * x + 5 * y + 7,
        "a*b": x * y,
        "a*a+3*a*b+2*b+1": x * x + 3 * x * y + 2 * y + 1,
    }[expr]
    assert classical_apply(program.circuit, encode((x, y, 0), registers)) == encode(
        (x, y, value), registers
    )


def test_factored_wide_xor_under_32_work_qubits() -> None:
    args = "a:Output[QNum],b:Output[QNum],c:Output[QNum]"
    entry = definition(
        args,
        "allocate(32,a)\nallocate(32,b)\nallocate(66,c)\nc ^= 123\nc ^= a*a+3*a*b+2*b+1",
    )
    program = synth.synthesize(entry, max_qubits=162, max_workspace=32)
    assert program.report["workspace_qubits"] <= 32
    registers = tuple(program.registers[k] for k in ("a", "b", "c"))
    x, y = (1 << 32) - 3, (1 << 32) - 5
    z = (1 << 65) + 5
    value = x * x + 3 * x * y + 2 * y + 1
    assert classical_apply(program.circuit, encode((x, y, z), registers)) == encode(
        (x, y, z ^ 123 ^ value), registers
    )
