"""Checked bound widths preserve native state, ownership and resource contracts."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import flagquantum as fq
from examples.synthesis.compare_states import compare_states
from flagquantum import synth
from flagquantum.compiler.construction.verification.register_profile import (
    verify_register_program,
)
from flagquantum.compiler.frontends.python.program import capture_program
from flagquantum.compiler.frontends.structured.verifier import HybridVerificationError
from flagquantum.errors import PlanningError
from tests.integration.test_synthesis_native_exact_numbers import definition

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_bound_width_helper_preserves_phase_and_named_readout(bits: int) -> None:
    function = definition(
        "bits:int,offset:int,q:Output[QNum]",
        "allocate(bits+offset,q)\nprepare(bits+offset,q)",
        "@qfunc\ndef prepare(width:int,q:QNum):\n"
        "    hadamard_transform(q)\n"
        "    phase(0.17*width*q,1)\n",
    )
    for offset in (0, 1):
        width = bits + offset
        program = synth.synthesize(
            function, classical_inputs={"bits": bits, "offset": offset}
        )
        reference = fq.Circuit(width, dtype=torch.complex128)
        for wire in range(width):
            reference.h(wire)
            reference.phase(wire, theta=0.17 * width * 2 ** (width - 1 - wire))
        compare_states(program, reference, ("q",))
        assert dict(program.probabilities(fq.run(program), registers=("q",))) == (
            pytest.approx(dict.fromkeys(((i,) for i in range(1 << width)), 2**-width))
        )


def test_repeated_and_concurrent_specializations_do_not_retain_width() -> None:
    function = definition(
        "bits:int,q:Output[QNum]", "allocate(bits,q)\nhadamard_transform(q)"
    )

    def build(bits: int) -> synth.Program:
        return synth.synthesize(function, classical_inputs={"bits": bits})

    widths = (1, 4, 2, 3)
    sequential = tuple(build(bits) for bits in widths)
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent = tuple(pool.map(build, widths))
    for programs in (sequential, concurrent):
        assert tuple(len(p.registers["q"]) for p in programs) == widths
        for bits, program in zip(widths, programs, strict=True):
            compare_states(
                program,
                _uniform_reference(bits),
                ("q",),
            )
    for left, right in zip(sequential, concurrent, strict=True):
        assert left.report["resources"] == right.report["resources"]


def _uniform_reference(bits: int) -> fq.Circuit:
    circuit = fq.Circuit(bits, dtype=torch.complex128)
    for wire in range(bits):
        circuit.h(wire)
    return circuit


def test_static_constants_array_reads_and_loop_indices_reuse_integer_evaluator() -> (
    None
):
    function = definition(
        "sizes:list[int],q:Output[QNum]",
        "for index in range(1):\n    allocate(+(sizes[index]*2)-WIDTH,q)\n"
        "hadamard_transform(q)",
        "WIDTH=1\n",
    )
    program = synth.synthesize(function, classical_inputs={"sizes": [2]})
    compare_states(program, _uniform_reference(3), ("q",))


def test_closure_integer_size_is_specialized_without_host_execution() -> None:
    width = 3

    @synth.qfunc
    def main(q: synth.Output[synth.QNum]) -> None:
        synth.allocate(width, q)
        synth.hadamard_transform(q)

    compare_states(synth.synthesize(main), _uniform_reference(3), ("q",))


@pytest.mark.parametrize("width", [1, 256])
def test_width_boundary_capture_does_not_allocate_dense_state(width: int) -> None:
    root, helpers = capture_program(
        definition("bits:int,q:Output[QNum]", "allocate(bits,q)"),
        classical_inputs={"bits": width},
    )
    verify_register_program(root, helpers)
    declarations = [
        op.results[0].type.parameters[0]
        for op in root.body.blocks[0].operations
        if op.name == "qreg.declare"
    ]
    assert declarations == [width]


@pytest.mark.parametrize("width", [0, -1, 257, 4097, True, 1.0])
def test_invalid_bound_sizes_are_refused(width: int | float) -> None:
    with pytest.raises(HybridVerificationError):
        synth.synthesize(
            definition("bits:int,q:Output[QNum]", "allocate(bits,q)"),
            classical_inputs={"bits": width},
        )


@pytest.mark.parametrize(
    "expression",
    [
        "missing",
        "True",
        "1.0",
        "q",
        "q[0]",
        "int(2)",
        "len([1,2])",
        "obj.width",
        "2**2",
        "4096*2",
        "+" * 33 + "1",
    ],
)
def test_nonstatic_or_out_of_contract_sizes_are_refused(expression: str) -> None:
    with pytest.raises(HybridVerificationError):
        synth.synthesize(definition("q:Output[QNum]", f"allocate({expression},q)"))


@pytest.mark.parametrize(
    "ports,body",
    [
        ("bits:int,q:Output[QNum[2]]", "allocate(bits,q)"),
        ("bits:int,q:Output[QNum]", "allocate(bits,q)\nallocate(bits,q)"),
        ("bits:int,q:Output[QNum]", "allocate(bits,q[0])"),
        ("bits:int,q:Const[QNum[3]]", "allocate(bits,q)"),
    ],
)
def test_declared_width_and_storage_ownership_are_not_bypassed(
    ports: str, body: str
) -> None:
    with pytest.raises(HybridVerificationError):
        synth.synthesize(definition(ports, body), classical_inputs={"bits": 3})


def test_width_and_memory_budgets_apply_after_binding() -> None:
    function = definition("bits:int,q:Output[QNum]", "allocate(bits,q)")
    with pytest.raises(synth.SynthesisError):
        synth.synthesize(function, classical_inputs={"bits": 4}, max_qubits=3)
    with pytest.raises(PlanningError):
        synth.synthesize(function, classical_inputs={"bits": 4}, memory_limit_bytes=16)


def test_bound_width_coherent_control_has_absolute_interference_phase() -> None:
    function = definition(
        "bits:int,q:Output[QNum],flag:Output[QBit]",
        "allocate(bits,q)\nallocate(flag)\nhadamard_transform(q)\nH(flag)\n"
        "control(flag,lambda:phase(q,0.23))",
    )
    for bits in (1, 3):
        program = synth.synthesize(function, classical_inputs={"bits": bits})
        reference = _uniform_reference(bits + 1)
        for wire in range(bits):
            reference.cphase(bits, wire, theta=0.23 * 2 ** (bits - 1 - wire))
        compare_states(program, reference, ("q", "flag"))


def test_bound_width_does_not_admit_bound_numeric_annotation_or_output_helper() -> None:
    with pytest.raises(HybridVerificationError):
        synth.synthesize(
            definition("bits:int,q:Output[QNum[bits]]", "allocate(bits,q)"),
            classical_inputs={"bits": 3},
        )
    with pytest.raises(HybridVerificationError, match="plain writable"):
        synth.synthesize(
            definition(
                "bits:int,q:Output[QNum]",
                "prepare(bits,q)",
                "@qfunc\ndef prepare(bits:int,q:Output[QNum]):\n"
                "    allocate(bits,q)\n",
            ),
            classical_inputs={"bits": 3},
        )


def test_single_argument_and_literal_forms_remain_equivalent() -> None:
    programs = (
        synth.synthesize(definition("q:Output[QNum[3]]", "allocate(q)")),
        synth.synthesize(definition("q:Output[QNum]", "allocate(3,q)")),
        synth.synthesize(
            definition("bits:int,q:Output[QNum]", "allocate(bits,q)"),
            classical_inputs={"bits": 3},
        ),
    )
    for program in programs:
        compare_states(program, fq.Circuit(3, dtype=torch.complex128), ("q",))
    assert programs[0].report["resources"] == programs[1].report["resources"]
    assert programs[1].report["resources"] == programs[2].report["resources"]


def test_bound_width_operation_and_workspace_budgets_are_not_bypassed() -> None:
    function = definition(
        "bits:int,q:Output[QNum]", "allocate(bits,q)\nhadamard_transform(q)"
    )
    with pytest.raises(synth.SynthesisError):
        synth.synthesize(function, classical_inputs={"bits": 3}, max_operations=2)
    compute = definition(
        "bits:int,x:Output[QNum],y:Output[QNum],result:Output[QNum]",
        "allocate(bits,x)\nallocate(bits,y)\nhadamard_transform(x)\n"
        "hadamard_transform(y)\nresult |= x*x+y",
    )
    # Three-bit operands can now borrow and restore output qubits.
    narrow = synth.synthesize(compute, classical_inputs={"bits": 3}, max_workspace=0)
    assert narrow.report["workspace_qubits"] == 0
    assert narrow.circuit.n_wires == 12
    joint = narrow.probabilities(fq.run(narrow), registers=("x", "y", "result"))
    expected = {(x, y, x * x + y): 1 / 64 for x in range(8) for y in range(8)}
    assert dict(joint) == pytest.approx(expected, abs=1e-12)

    # The bounded wide-word fallback can also restore ten input bits.
    wide = synth.synthesize(
        compute, classical_inputs={"bits": 5}, max_workspace=0, max_qubits=40
    )
    assert wide.report["workspace_qubits"] == 0
    assert wide.circuit.n_wires == 20
    with pytest.raises(synth.SynthesisError, match="max_operations"):
        synth.synthesize(
            compute,
            classical_inputs={"bits": 5},
            max_workspace=0,
            max_qubits=40,
            max_operations=16,
        )

    # Fourteen input bits exceed the bounded zero-workspace expansion.
    with pytest.raises(synth.SynthesisError, match="max_workspace"):
        synth.synthesize(
            compute,
            classical_inputs={"bits": 7},
            max_workspace=0,
            max_qubits=40,
        )


@pytest.mark.parametrize(
    "expression, oracle",
    [
        ("(5*x+1)//(y+5)", lambda x, y: (5 * x + 1) // (y + 5)),
        ("(2*x+3)%(y+2)", lambda x, y: (2 * x + 3) % (y + 2)),
        ("x+2 if 3*x+y>=5 else y+4", lambda x, y: x + 2 if 3 * x + y >= 5 else y + 4),
    ],
)
def test_shared_ladders_fit_bounded_outputs(expression, oracle) -> None:
    function = definition(
        "x:Output[QNum],y:Output[QNum],result:Output[QNum]",
        "allocate(3,x)\nallocate(3,y)\nhadamard_transform(x)\nhadamard_transform(y)\n"
        f"result |= {expression}",
    )
    program = synth.synthesize(function, max_qubits=18, max_operations=256)
    joint = program.probabilities(fq.run(program), registers=("x", "y", "result"))
    assert dict(joint) == pytest.approx(
        {(x, y, oracle(x, y)): 1 / 64 for x in range(8) for y in range(8)}, abs=1e-12
    )
    with pytest.raises(synth.SynthesisError):
        synth.synthesize(function, max_qubits=18, max_operations=16)


@pytest.mark.parametrize(
    "expression, oracle",
    [
        ("(x*x+2*x+1)//(y+1)", lambda x, y: (x * x + 2 * x + 1) // (y + 1)),
        ("(x*x+5*x+3)//(y+1)", lambda x, y: (x * x + 5 * x + 3) // (y + 1)),
        ("(5*x+y+5)%(y+5)", lambda x, y: (5 * x + y + 5) % (y + 5)),
    ],
)
def test_dense_division_all_inputs(expression, oracle) -> None:
    function = definition(
        "x:Output[QNum],y:Output[QNum],result:Output[QNum]",
        "allocate(3,x)\nallocate(3,y)\nhadamard_transform(x)\nhadamard_transform(y)\n"
        f"result |= {expression}",
    )
    program = synth.synthesize(function, max_qubits=18, memory_limit_bytes=64 * 1024**2)
    assert program.circuit.n_wires <= 15
    joint = program.probabilities(fq.run(program), registers=("x", "y", "result"))
    assert dict(joint) == pytest.approx(
        {(x, y, oracle(x, y)): 1 / 64 for x in range(8) for y in range(8)}, abs=1e-12
    )


@pytest.mark.parametrize("cap", [1, 2, 4, 8])
def test_workspace_cache_obeys_both_register_limits(cap: int) -> None:
    product = definition(
        "x:Output[QNum],y:Output[QNum],result:Output[QNum]",
        "allocate(5,x)\nallocate(5,y)\nresult |= x*y",
    )
    program = synth.synthesize(product, max_workspace=cap, max_qubits=24)
    used = program.report["workspace_qubits"]
    assert 0 < used <= min(cap, 4)
    assert program.circuit.n_wires == 20 + used
