"""Compilation-local analysis reuse preserves mutation and ownership boundaries."""

from __future__ import annotations

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.compiler import compile
from flagquantum.compiler.optimization import commutation, pipeline
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.core.parameters import Parameter
from tests.unit.test_native_block_optimization import _operator

pytestmark = pytest.mark.unit


def _program(theta: object = 0.2) -> CircuitIR:
    return CircuitIR(
        2,
        (
            Instruction("rz", (0,), {"theta": theta}),
            Instruction("cz", (0, 1)),
            Instruction("rz", (0,), {"theta": 0.3}),
        ),
    )


def test_identical_inputs_share_only_inside_one_optimization_call() -> None:
    program = _program()
    with patch.object(
        commutation, "_sweep_commutation", wraps=commutation._sweep_commutation
    ) as sweep:
        first = commutation.analyze_commutation(program)
        assert commutation.analyze_commutation(program) == first
        assert sweep.call_count == 2
        with commutation._reuse_commutation_analysis():
            scoped = commutation.analyze_commutation(program)
            assert commutation.analyze_commutation(program) is scoped
            assert sweep.call_count == 3
        commutation.analyze_commutation(program)
        assert sweep.call_count == 4
        with commutation._reuse_commutation_analysis():
            assert commutation.analyze_commutation(program) == scoped
            assert sweep.call_count == 5


@pytest.mark.parametrize(
    "theta", [Parameter("theta"), torch.tensor([0.2, 0.5], requires_grad=True)]
)
def test_parameter_values_are_not_read_or_retained(theta: object) -> None:
    with commutation._reuse_commutation_analysis():
        first = commutation.analyze_commutation(_program(theta))
        assert commutation.analyze_commutation(_program(0.7)) is first
    if isinstance(theta, torch.Tensor):
        assert theta.grad is None and theta.requires_grad


def test_mutating_parameter_presence_invalidates_the_structural_key() -> None:
    gate = Instruction("x", (0,))
    program = CircuitIR(1, (gate, Instruction("x", (0,))))
    with commutation._reuse_commutation_analysis():
        initial = commutation.analyze_commutation(program)
        assert isinstance(gate.params, dict)
        gate.params["not_a_declared_parameter"] = 0.5
        changed = commutation.analyze_commutation(program)
        assert changed != initial
        assert changed.blocks_by_qubit[0] == ((0,), (1,))
    assert changed == commutation.analyze_commutation(program)


@pytest.mark.parametrize("mutation", ["order", "qubits", "matrix", "opcode"])
def test_structural_changes_recompute_the_analysis(mutation: str) -> None:
    original = _program()
    gates = list(original.instructions)
    if mutation == "order":
        gates.insert(1, Instruction("h", (0,)))
    elif mutation == "qubits":
        gates[1] = Instruction("cx", (1, 0))
    elif mutation == "matrix":
        gates[0] = replace(gates[0], matrix=torch.eye(2))
    else:
        gates[0] = Instruction("rx", (0,), {"theta": 0.2})
    changed = replace(original, instructions=tuple(gates))
    with commutation._reuse_commutation_analysis():
        previous = commutation.analyze_commutation(original)
        actual = commutation.analyze_commutation(changed)
        assert actual is not previous
    assert actual == commutation.analyze_commutation(changed)


def test_changed_checker_does_not_inherit_another_checker_result() -> None:
    program = _program()
    with commutation._reuse_commutation_analysis():
        normal = commutation.analyze_commutation(program)
        with patch.object(commutation, "commute", return_value=False):
            refused = commutation.analyze_commutation(program)
        assert refused != normal
        assert commutation.analyze_commutation(program) == normal


def test_nested_and_expired_copied_contexts_do_not_retain_results() -> None:
    program = _program()
    with commutation._reuse_commutation_analysis():
        outer = commutation.analyze_commutation(program)
        copied = copy_context()
        with commutation._reuse_commutation_analysis():
            assert commutation.analyze_commutation(program) is not outer
        assert commutation.analyze_commutation(program) is outer
    assert copied.run(commutation.analyze_commutation, program) is not outer
    assert copied.run(commutation.analyze_commutation, program) is not copied.run(
        commutation.analyze_commutation, program
    )


def test_exception_closes_the_optimization_scope() -> None:
    program = _program()
    with (
        pytest.raises(RuntimeError, match="deliberate pass failure"),
        commutation._reuse_commutation_analysis(),
    ):
        scoped = commutation.analyze_commutation(program)
        raise RuntimeError("deliberate pass failure")
    assert commutation.analyze_commutation(program) is not scoped


def test_threaded_compilations_keep_independent_scopes() -> None:
    program = _program()

    def analyze() -> tuple[object, object]:
        with commutation._reuse_commutation_analysis():
            first = commutation.analyze_commutation(program)
            return first, commutation.analyze_commutation(program)

    with ThreadPoolExecutor(max_workers=2) as pool:
        pairs = list(pool.map(lambda _: analyze(), range(2)))
    assert all(a is b for a, b in pairs)
    assert pairs[0][0] is not pairs[1][0]


def test_default_workflow_matches_an_uncached_replacement_and_operator() -> None:
    source = (
        fq.Circuit(3).h(0).rz(0, theta=0.2).cx(0, 1).h(0).rz(0, theta=0.3).cx(0, 1).h(2)
    )
    with patch.object(
        commutation, "_sweep_commutation", wraps=commutation._sweep_commutation
    ) as sweep:
        current = compile(source)
        reused_sweeps = sweep.call_count
    with (
        patch.object(pipeline, "_reuse_commutation_analysis", nullcontext),
        patch.object(
            commutation, "_sweep_commutation", wraps=commutation._sweep_commutation
        ) as sweep,
    ):
        uncached = compile(source)
        uncached_sweeps = sweep.call_count
    assert reused_sweeps < uncached_sweeps
    assert current.to_dict() == uncached.to_dict()
    torch.testing.assert_close(
        _operator(current), _operator(source.to_ir()), atol=1e-12, rtol=0
    )
    assert compile(source).to_dict() == current.to_dict()


def test_memo_does_not_keep_input_tensors_alive() -> None:
    with commutation._reuse_commutation_analysis():
        theta = torch.tensor(0.2, requires_grad=True)
        observed = weakref.ref(theta)
        program = _program(theta)
        commutation.analyze_commutation(program)
        del program, theta
        gc.collect()
        assert observed() is None


def test_incremental_sweep_remaps_unchanged_wire_after_prefix_edit():
    spectator = (Instruction("z", (2,)), Instruction("s", (2,)), Instruction("h", (2,)))
    shared = Instruction("cx", (0, 1))
    initial = CircuitIR(3, (shared, *spectator, shared))
    edited = CircuitIR(3, (Instruction("x", (0,)), *initial.instructions))
    reference = commutation.analyze_commutation(edited)
    with (
        patch.object(commutation, "commute", wraps=commutation.commute) as check,
        commutation._reuse_commutation_analysis(),
    ):
        commutation.analyze_commutation(initial)
        check.reset_mock()
        actual = commutation.analyze_commutation(edited)
        assert check.call_count > 0
        assert all(
            2 not in gate.wires for call in check.call_args_list for gate in call.args
        )
    assert actual == reference
    assert actual.blocks_by_qubit[2] == ((2, 3), (4,))


def test_incremental_sweep_invalidates_both_operands_of_changed_pair():
    first = Instruction("cx", (0, 1))
    source = CircuitIR(3, (first, Instruction("z", (2,)), first))
    edited = CircuitIR(3, (first, Instruction("z", (2,)), Instruction("cx", (1, 0))))
    with commutation._reuse_commutation_analysis():
        commutation.analyze_commutation(source)
        result = commutation.analyze_commutation(edited)
    assert result == commutation.analyze_commutation(edited)
    assert result.blocks_by_qubit[0] == result.blocks_by_qubit[1] == ((0,), (2,))


def test_repeat_worklist_remaps_spectators_and_checks_both_operands():
    from flagquantum.compiler.optimization import commutation_cancellation as rules

    cx = Instruction("cx", (0, 1))
    x = Instruction("x", (2,))
    # The CX pair shares a block on wire 0 but not on wire 1.
    source = CircuitIR(3, (cx, x, Instruction("h", (1,)), cx, x, x))
    edited = CircuitIR(3, (Instruction("z", (1,)), *source.instructions))
    expected = rules.cancel_commuting_self_inverse(edited)
    with commutation._reuse_commutation_analysis():
        commutation.analyze_commutation(source)
        blocks = commutation.analyze_commutation(edited)
        assert tuple(commutation._repeat_positions(blocks, len(edited))) == (
            1,
            2,
            4,
            5,
            6,
        )
        assert rules.cancel_commuting_self_inverse(edited) == expected
    assert expected.instructions == (
        edited.instructions[0],
        cx,
        Instruction("h", (1,)),
        cx,
        x,
    )
    assert tuple(commutation._repeat_positions(blocks, len(edited))) == tuple(
        range(len(edited))
    )


def test_repeat_worklist_preserves_order_and_reads_new_angles():
    from flagquantum.compiler.optimization import commutation_cancellation as rules

    def program(theta):
        return CircuitIR(
            2,
            (
                Instruction("rz", (0,), params={"theta": theta}),
                Instruction("cz", (0, 1)),
                Instruction("rz", (0,), params={"theta": -0.5}),
            ),
        )

    with commutation._reuse_commutation_analysis():
        assert len(rules.merge_commuting_rotations(program(0.5))) == 1
        merged = rules.merge_commuting_rotations(program(0.75))
    assert merged.instructions[0].params["theta"] == 0.25
    assert merged.instructions[1].name == "cz"


def test_compact_index_preserves_order_and_sparse_lookup() -> None:
    ir = CircuitIR(
        12,
        (
            Instruction("cx", (11, 2)),
            Instruction("h", (2,)),
            Instruction("z", (11,)),
        ),
    )
    analysis = commutation.analyze_commutation(ir)
    index = analysis.block_index
    assert list(index) == [(0, 11), (2, 11), (0, 2), (1, 2)]
    assert len(index) == 4
    assert analysis.block_of(1, 11) is None
    assert analysis.block_of(0, 8) is None
    assert analysis.signature(0, (11, 2)) == (0, 0)
    assert index == dict(index)
    with pytest.raises(KeyError) as missing:
        _ = index[2, 2]
    assert missing.value.args == ((2, 2),)


def test_repeated_gate_descriptors_are_shared_only_in_one_sweep() -> None:
    source = _program()
    keys = commutation._structure(source)
    assert keys[0] is keys[2]
    assert keys[0] is not commutation._structure(source)[0]
    assert keys[0] != keys[1]
