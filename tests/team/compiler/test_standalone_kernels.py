"""Exercise the independent Rust kernels without the reference backend."""

import pytest
import torch

import flagquantum as fq
from flagquantum.compiler import CouplingMap
from flagquantum.compiler.artifacts.local_target import LocalTarget
from flagquantum.compiler.artifacts.upstream_static_compilation import (
    _DEVICE_GATE,
    _DEVICE_OPCODE,
    _UNITARY_PARAMETER_NAMES,
)
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.gate_matrix import gate_matrix

pytestmark = pytest.mark.unit
rust = pytest.importorskip("flagquantum.compiler._rust")


def _instruction_matrix(instruction: Instruction) -> torch.Tensor:
    dimension = 2 ** len(instruction.wires)
    matrix = gate_matrix(
        instruction, bsz=1, device=torch.device("cpu"), dtype=torch.complex128
    )
    return matrix.detach().reshape(dimension, dimension)


def _lifted_instruction(instruction: Instruction, width: int = 2) -> torch.Tensor:
    dimension = 2**width
    local = _instruction_matrix(instruction)
    lifted = torch.zeros((dimension, dimension), dtype=torch.complex128)
    for row in range(dimension):
        row_bits = [(row >> (width - 1 - wire)) & 1 for wire in range(width)]
        for column in range(dimension):
            column_bits = [(column >> (width - 1 - wire)) & 1 for wire in range(width)]
            if any(
                row_bits[wire] != column_bits[wire]
                for wire in range(width)
                if wire not in instruction.wires
            ):
                continue
            local_row = 0
            local_column = 0
            for wire in instruction.wires:
                local_row = (local_row << 1) | row_bits[wire]
                local_column = (local_column << 1) | column_bits[wire]
            lifted[row][column] = local[local_row][local_column]
    return lifted


def _instruction_product(ops: tuple[Instruction, ...]) -> torch.Tensor:
    total = torch.eye(4, dtype=torch.complex128)
    for instruction in ops:
        total = _lifted_instruction(instruction) @ total
    return total


@pytest.mark.parametrize("angle", [-6.3, -0.7, 0.0, 1.2, 3.141592653589793])
def test_packed_pulses_preserve_absolute_phase(angle: float) -> None:
    source = fq.Circuit(2, dtype=torch.complex128)
    source.h(1).rx(0, angle).cx(1, 0).ry(1, angle).rz(0, angle).x(1)
    target = LocalTarget(
        2,
        ((0, 1), (1, 0)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    packed, initial, final, phase = target.compile_device_circuit(
        source.to_ir(), _UNITARY_PARAMETER_NAMES, float, 19, (0, 1), lambda op: []
    )
    assert initial == final == [0, 1]
    gates = []
    for tag, a, b, theta in _DEVICE_GATE.iter_unpack(packed):
        name = _DEVICE_OPCODE[tag]
        gates.append(
            Instruction(
                name,
                (a, b) if name == "cx" else (a,),
                {"theta": theta} if name == "rz" else {},
            )
        )
    actual = fq.CircuitIR(2, tuple(gates), dtype="complex128")
    for state in torch.eye(4, dtype=torch.complex128):
        expected = fq.run(source, initial_state=state).statevector()
        result = fq.run(fq.Circuit.from_ir(actual), initial_state=state).statevector()
        torch.testing.assert_close(
            result * torch.exp(torch.tensor(1j * phase, dtype=torch.complex128)),
            expected,
            atol=1e-12,
            rtol=0,
        )


def test_restoration_uses_high_slots_and_respects_the_bound() -> None:
    layout = list(range(16))
    layout[14:] = [15, 14]
    edges = CouplingMap.line(16).edges
    assert rust.restore_static_layout(layout, edges, 2) == [(14, 15)]
    assert rust.restore_static_layout(layout, edges, 1) is None
    assert rust.restore_static_layout(layout, edges[:-1], 2) is None
    with pytest.raises(ValueError, match="layout"):
        rust.restore_static_layout([0, 0], [(0, 1)], 2)


def test_feedback_rejects_invalid_destination() -> None:
    with pytest.raises(ValueError, match="classical operand"):
        rust.simplify_feedback([(None, [([0], 2, True)])], 2, True)


def test_source_reduction_respects_phase_order_and_commutation() -> None:
    from math import pi

    from flagquantum.compiler.optimization.local_reduction import reduce_bound_source

    source = fq.CircuitIR(
        3,
        (
            Instruction("cx", (0, 1)),
            Instruction("rz", (0,), {"theta": 0.4}),
            Instruction("cx", (0, 1)),
            Instruction("cx", (0, 1)),
            Instruction("rx", (2,), {"theta": pi}),
            Instruction("rx", (2,), {"theta": pi}),
        ),
    )
    result = reduce_bound_source(source)
    assert result is not None
    assert result.instructions[:2] == source.instructions[:2]
    assert result.instructions[2].params["theta"] == 2 * pi
    noncommuting = [("cx", [0, 1], []), ("cx", [1, 2], []), ("cx", [0, 1], [])]
    assert len(rust.reduce_local_word(3, noncommuting)) == 3
    assert rust.reduce_local_word(3, [("h", [3], [])]) is None


def test_closed_search_replays_on_the_induced_line() -> None:
    from flagquantum.compiler.topology.upstream_sabre import _emit_refined_trace

    graph = CouplingMap.line(4)
    pairs = [(0, 3), (1, 2), (2, 0), (3, 1), (0, 3)]
    swaps = rust.restored_candidates(4, graph.edges, pairs)[0]
    assert swaps and len(swaps) <= 8
    identity = tuple(range(4))
    ops = tuple(Instruction("cx", pair) for pair in pairs)
    plan = _emit_refined_trace(ops, graph, identity, swaps)
    assert plan.final_logical_to_physical == identity
    assert all(graph.has_edge(*wires) for wires in plan.placements)
    assert rust.restored_candidates(4, [(0, 1), (2, 3)], pairs) == []


def test_compact_swap_preserves_the_full_operator() -> None:
    gates = rust.cz_swap(0, 1)
    assert len(gates) == 9
    compiled = fq.Circuit(2, dtype=torch.complex128)
    for opcode, a, b, theta in gates:
        if opcode == 0:
            compiled.rx(a, theta)
        else:
            assert opcode == 2
            compiled.cz(a, b)
    source = fq.Circuit(2, dtype=torch.complex128).swap(0, 1)
    for state in torch.eye(4, dtype=torch.complex128):
        expected = fq.run(source, initial_state=state).statevector()
        actual = fq.run(compiled, initial_state=state).statevector()
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("bit", [0, 1])
def test_feedback_layout_crosses_writes_and_rejoins_after_guard(bit: int) -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
        reset_instruction,
    )
    from flagquantum.runtime.options import ExecutionOptions

    source = fq.CircuitIR(
        3,
        (
            *((Instruction("x", (0,)),) if bit else ()),
            Instruction("cx", (0, 2)),
            measurement_instruction(2, classical_bit=0),
            conditional_instruction("cx", (2, 1), conditions={0: 1}),
            reset_instruction(0),
            measurement_instruction(1, classical_bit=1),
            measurement_instruction(0, classical_bit=2),
        ),
        dtype="complex128",
    )
    target = {"coupling_map": CouplingMap.line(3), "basis_gates": ("rx", "rz", "cz")}
    out = fq.compile(source, target=target, target_qubits=(2, 1, 0))
    options = ExecutionOptions(seed=123)
    expected = fq.run(source, options=options, shots=32)
    actual = fq.run(fq.CircuitIR.from_json(out.to_json()), options=options, shots=32)
    assert expected.measurements[1].value.tolist() == [[bit, bit, 0]] * 32
    for observed, reference in zip(
        actual.measurements, expected.measurements, strict=True
    ):
        torch.testing.assert_close(observed.value, reference.value, rtol=0, atol=0)


def test_synthesized_unitaries_are_not_self_inverse_by_default() -> None:
    barrier = ("opaque", [0], [])
    pair = ("cx", [0, 1], [])
    assert rust.reduce_local_word(2, [pair, barrier, barrier, pair]) == [
        (index, None) for index in range(4)
    ]


@pytest.mark.parametrize(
    "kind,wire,rotation",
    [
        ("cx", 0, "rx"),
        ("cx", 0, "ry"),
        ("cx", 1, "ry"),
        ("cx", 1, "rz"),
        ("cz", 0, "rx"),
        ("cz", 1, "ry"),
        ("cx", 0, "x"),
        ("cx", 1, "y"),
        ("cz", 0, "x"),
    ],
)
def test_standard_conjugation_is_exact_on_arbitrary_inputs(
    kind: str, wire: int, rotation: str
) -> None:
    from flagquantum.compiler.optimization.local_reduction import reduce_bound_source

    pair = Instruction(kind, (0, 1))
    middle = Instruction(
        rotation, (wire,), {"theta": -0.728} if rotation.startswith("r") else {}
    )
    source = fq.CircuitIR(2, (pair, middle, pair), dtype="complex128")
    result = reduce_bound_source(source, compact=True)
    assert result is not None
    assert sum(len(op.wires) == 2 for op in result) < 2
    _assert_exact_word(source, result)


def _assert_exact_word(source: fq.CircuitIR, result: fq.CircuitIR) -> None:
    assert all(op.matrix is None for op in result)
    for state in torch.eye(2**source.n_wires, dtype=torch.complex128):

        def execute(ir: fq.CircuitIR, state: torch.Tensor = state) -> torch.Tensor:
            return fq.run(fq.Circuit.from_ir(ir), initial_state=state).statevector()

        torch.testing.assert_close(execute(result), execute(source), atol=1e-12, rtol=0)


@pytest.mark.parametrize("second", ["cz", "cx"])
def test_pair_rewrite_preserves_order_and_spectators(second: str) -> None:
    from flagquantum.compiler.optimization.local_reduction import reduce_bound_source

    source = fq.CircuitIR(
        3,
        (
            Instruction("cx", (1, 0)),
            Instruction("h", (2,)),
            Instruction(second, (0, 1)),
        ),
        dtype="complex128",
    )
    result = reduce_bound_source(source, compact=True)
    assert result is not None
    assert sum(len(op.wires) == 2 for op in result) == 1
    _assert_exact_word(source, result)


def test_phase_is_paid_once_across_disjoint_runs() -> None:
    from flagquantum.compiler.optimization.local_reduction import reduce_bound_source

    program = fq.Circuit(3, dtype=torch.complex128)
    program.ry(0, 0.239).rz(1, -0.923).x(2).rx(0, 0.543).x(1).rz(2, 0.731).cx(0, 1)
    source = program.to_ir()
    result = reduce_bound_source(source, compact=True)
    assert result is not None and len(result) < len(source)
    _assert_exact_word(source, result)


def test_restored_device_route_preserves_every_input() -> None:
    source = fq.Circuit(4, dtype=torch.complex128)
    source.h(0).ry(3, 0.3).cx(0, 3).rx(1, -0.8).cx(1, 2).cx(3, 1).cx(2, 0)
    target = {
        "coupling_map": CouplingMap.line(4),
        "basis_gates": ("rz", "sx", "x", "cx"),
    }
    result = fq.compile(source, target=target)
    _assert_exact_word(source.to_ir(), result)


@pytest.mark.parametrize("real", [True, False])
def test_standard_pair_synthesis_bounds_entanglers(real: bool) -> None:
    from flagquantum.compiler.optimization.local_reduction import reduce_bound_source

    source = fq.Circuit(3, dtype=torch.complex128)
    for i in range(6):
        a, b = (0, 2) if i % 2 else (2, 0)
        if real:
            source.ry(a, 0.17 + i).ry(b, -0.56 * i - 0.11)
        else:
            source.rx(a, 0.12 + i).ry(b, 0.32 * i + 0.2).rz(a, -0.2 * i - 0.37)
        source.cx(a, b)
        if i == 2:
            source.h(1)
    result = reduce_bound_source(source.to_ir(), compact=True)
    assert result is not None
    assert sum(len(op.wires) == 2 for op in result) <= (2 if real else 3)
    _assert_exact_word(source.to_ir(), result)


def test_restored_path_uses_physical_order() -> None:
    from flagquantum.compiler._rust import compile_sx_cx_word

    path = ((2, 0), (0, 3), (3, 1))
    source = fq.Circuit(4, dtype=torch.complex128)
    source.ry(1, 0.17).cx(1, 2).cx(3, 2).cx(0, 1).cx(3, 2).cx(2, 1)
    body = [(op.name, op.wires, tuple(op.params.values())) for op in source.to_ir()]
    packed, placement, _ = compile_sx_cx_word(4, path, body, 19, 8, True)
    assert placement == list(range(4))
    assert packed
    result = fq.compile(
        source,
        target={
            "coupling_map": CouplingMap(4, path),
            "basis_gates": ("rz", "sx", "x", "cx"),
        },
    )
    _assert_exact_word(source.to_ir(), result)


@pytest.mark.parametrize("middle", ["cx", "cz"])
def test_contract_repeated_interactions_with_a_spectator(middle: str) -> None:
    from flagquantum.compiler.optimization.local_reduction import reduce_bound_source

    source = fq.Circuit(3, dtype=torch.complex128)
    source.cx(2, 0).h(1)
    if middle == "cx":
        source.ry(2, -0.31).cx(2, 0).ry(2, 0.25)
    else:
        source.x(0).cz(0, 2)
    source.cx(2, 0)
    result = reduce_bound_source(source.to_ir(), compact=True)
    assert result is not None
    assert sum(len(op.wires) == 2 for op in result) == 1
    _assert_exact_word(source.to_ir(), result)


def test_noncommuting_controls_keep_their_full_operator() -> None:
    from flagquantum.compiler.optimization.local_reduction import reduce_bound_source

    source = fq.Circuit(2, dtype=torch.complex128)
    source.cx(0, 1).ry(0, 0.32).cx(0, 1).ry(1, -0.56).cx(0, 1)
    result = reduce_bound_source(source.to_ir(), compact=True)
    assert result is not None
    _assert_exact_word(source.to_ir(), result)


def test_consolidated_device_block_keeps_absolute_phase() -> None:
    from flagquantum.compiler.artifacts.local_target import LocalTarget

    source = fq.Circuit(2, dtype=torch.complex128)
    source.ry(0, 0.2).cx(0, 1).ry(0, -0.31).cx(0, 1).ry(0, 0.12).cx(0, 1).z(1)
    basis = ("rz", "sx", "x", "cx")
    local = LocalTarget(
        2, ((0, 1), (1, 0)), basis, link_errors=None, optimization_level=2
    )
    choices = local._pulse_candidates(source.to_ir())
    assert len(choices) == 2
    assert sum(op.name == "cx" for op in choices[1][0]) == 1
    result = fq.compile(
        source, target={"coupling_map": CouplingMap.line(2), "basis_gates": basis}
    )
    _assert_exact_word(source.to_ir(), result)


def test_bound_fixed_point_preserves_phase_and_source_indices() -> None:
    ops = [
        ("cx", [0, 1], []),
        ("rx", [0], [4 * torch.pi]),
        ("cx", [0, 1], []),
        ("ry", [1], [0.3]),
        ("ry", [1], [0.4]),
    ]
    assert rust.reduce_bound_word(2, ops, False) == ([(3, 0.7)], [])
    ops[1] = ("rx", [0], [2 * torch.pi])
    assert rust.reduce_bound_word(2, ops, False) == (
        [(0, None), (1, 2 * torch.pi), (2, None), (3, 0.7)],
        [],
    )


def test_phase_inverse_crosses_control_only() -> None:
    phase = ("s", [0], [])
    inverse = ("sdg", [0], [])
    control = ("cx", [0, 1], [])
    target = ("cx", [1, 0], [])
    assert rust.reduce_local_word(2, [phase, control, inverse]) == [(1, None)]
    assert len(rust.reduce_local_word(2, [phase, target, inverse])) == 3
    assert len(rust.reduce_local_word(2, [phase, phase])) == 2


def test_closed_route_replays_disjoint_frontiers() -> None:
    from flagquantum.compiler import compile

    q = fq.Circuit(4, dtype=torch.complex128)
    q.h(0).s(0).cx(0, 3).cx(1, 2).sdg(3).cx(3, 1).h(2).cx(0, 2)
    graph = CouplingMap.line(4)
    result = compile(q, coupling_map=graph)
    assert all(graph.has_edge(*op.wires) for op in result if len(op.wires) == 2)
    _assert_exact_word(q.to_ir(), result)


@pytest.mark.parametrize("angle", [0.27, -0.48, 2 * torch.pi, 4 * torch.pi])
def test_parity_phase_preserves_the_full_operator(angle: float) -> None:
    from flagquantum.compiler.optimization.local_reduction import reduce_bound_source

    q = fq.Circuit(3, dtype=torch.complex128)
    q.rz(0, 0.2).cx(0, 1).rz(1, angle).cx(0, 1).h(2).rz(0, 0.1)
    q.swap(0, 2).rz(0, -0.1).h(1).cx(2, 1).rz(1, 0.5).cx(2, 1)
    result = reduce_bound_source(q.to_ir(), compact=True)
    assert result is not None
    assert not any(op.name == "cx" for op in result)
    _assert_exact_word(q.to_ir(), result)


def test_phase_network_rejects_open_or_higher_weight_parity() -> None:
    a = ("cx", [0, 1], [])
    b = ("cx", [1, 2], [])
    z = ("rz", [2], [0.125])
    assert rust.compact_phase_word(3, [b, z]) is None
    assert rust.compact_phase_word(3, [a, b, z, b, a]) is None
    assert rust.compact_phase_word(3, [b, z, ("h", [1], []), b]) is None
    assert rust.compact_phase_word(3, [b, ("rz", [2], [float("nan")]), b]) is None
    assert rust.compact_phase_word(129, [b, z, b]) is None


def test_phase_network_handles_high_bit_and_reversed_controls() -> None:
    a = ("cx", [127, 0], [])
    b = ("cx", [0, 127], [])
    word = [a, ("rz", [0], [0.25]), a, b, ("rz", [127], [0.5]), b]
    edits = rust.compact_phase_word(128, word)
    assert [op for _, op in edits if op is not None] == [("rzz", [0, 127], [0.75])]


def test_idle_layers_keep_the_absolute_phase_of_a_control_chain() -> None:
    from flagquantum.compiler import compile

    q = fq.Circuit(4, dtype=torch.complex128)
    for i in range(4):
        q.ry(i, 0.11 + i).rz(i, 0.19 + i)
    q.cx(0, 1).cx(1, 2).cx(2, 3)
    for i in range(4):
        q.ry(i, 0.23 + i)
    result = compile(q, coupling_map=CouplingMap.line(4))
    layers = [0] * 4
    for op in result:
        depth = max(layers[w] for w in op.wires) + 1
        for wire in op.wires:
            layers[wire] = depth
    assert max(layers) <= 5
    _assert_exact_word(q.to_ir(), result)


def test_pending_single_qubit_gates_follow_the_state_across_swaps() -> None:
    graph = CouplingMap.line(3)
    swaps = [(0, 1), (0, 1)]
    timing = rust.retime_closed_trace(3, graph.edges, [(1,), (0, 2)], swaps)
    assert timing is not None
    sequence, placements, offsets, anchors = timing
    assert sequence == [1, 0]
    assert placements == [[0], [1, 2]]
    assert offsets == [0, 2]
    assert anchors == [0, 0]
    with pytest.raises(ValueError, match="unrestored"):
        rust.retime_closed_trace(3, graph.edges, [(1,)], swaps[:1])
    with pytest.raises(ValueError, match="edge"):
        rust.retime_closed_trace(3, graph.edges, [(1,)], [(0, 2)])
    with pytest.raises(ValueError, match="operand"):
        rust.retime_closed_trace(3, graph.edges, [(3,)], swaps)


def test_routed_conjugation_keeps_both_logical_operands_on_cache_hits() -> None:
    from flagquantum.compiler.optimization.two_qubit_optimization import (
        collapse_two_qubit_blocks,
    )

    ops = []
    for a, b in [(0, 1), (2, 3)]:
        for name, wires in [("h", (b,)), ("cx", (a, b)), ("h", (b,))]:
            ops.append(
                Instruction(
                    name,
                    wires,
                    metadata={
                        "layout_mapped": a == 0,
                        "source_instruction_index": len(ops),
                        "logical_wires": (
                            tuple(1 - i for i in wires) if a == 0 else wires
                        ),
                    },
                )
            )
    result = collapse_two_qubit_blocks(fq.CircuitIR(4, tuple(ops)))
    assert [op.name for op in result] == ["cz", "cz"]
    assert [op.metadata["logical_wires"] for op in result] == [(1, 0), (2, 3)]
    assert [op.metadata["source_instruction_index"] for op in result] == [1, 4]


def test_routed_conjugation_skips_unfenced_and_shared_targets() -> None:
    triple = [("h", [1]), ("cx", [0, 1]), ("h", [1])]
    word = [
        ("x", [1]),
        *triple,
        ("x", [1]),
        ("swap", [0, 1]),
        triple[0],
        ("x", [2]),
        *triple[1:],
    ]
    assert rust.routed_conjugations(3, word) == [(6, 8, 9)]
    assert rust.routed_conjugations(2, triple + triple[1:]) == [(0, 1, 2)]
    assert rust.routed_conjugations(1, triple) is None


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_local_product_replay_and_device_lowering(dtype: torch.dtype) -> None:
    from flagquantum.compiler.optimization.local_reduction import consolidate_targetless
    from flagquantum.errors import CapabilityError

    source = (
        fq.Circuit(2, dtype=dtype).ry(0, 0.2).cx(0, 1).ry(1, 0.23).cx(1, 0).ry(1, 0.42)
    )
    ir = consolidate_targetless(source.to_ir())
    assert [op.name for op in ir] == ["unitary"]
    circuit = fq.Circuit.from_ir(ir)
    for state in torch.eye(4, dtype=dtype):
        torch.testing.assert_close(
            fq.run(circuit, initial_state=state).statevector(),
            fq.run(source, initial_state=state).statevector(),
        )
    from flagquantum.compiler.pipeline import _has_upstream_compiler

    if not _has_upstream_compiler():
        assert [op.name for op in fq.compile(source)] == ["unitary"]
        lowered = fq.compile(
            ir,
            target=dict(
                coupling_map=CouplingMap.line(2), basis_gates=("rz", "sx", "x", "cx")
            ),
        )
        assert all(op.matrix is None for op in lowered)
    matrix = ir.instructions[0].matrix
    getattr(matrix, "tensor", matrix).zero_()
    with pytest.raises(CapabilityError):
        fq.run(fq.Circuit.from_ir(ir), initial_state=state)


def test_local_product_keeps_disjoint_phase_before_last_interaction() -> None:
    from flagquantum.compiler.optimization.local_reduction import consolidate_targetless

    q = fq.Circuit(3).cx(1, 0).ry(1, 0.31).ry(0, 0.42).sdg(2).cx(1, 0).cx(0, 2).s(2)
    out = consolidate_targetless(q.to_ir())
    assert [op.name for op in out] == ["sdg", "unitary", "cx", "s"]


def test_named_candidate_requires_exact_replay() -> None:
    from dataclasses import replace

    from flagquantum.compiler.artifacts.local_target import _verified_named_word
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _upstream_matrix_values,
    )
    from flagquantum.compiler.optimization.local_reduction import consolidate_targetless

    source = (
        fq.Circuit(3, dtype=torch.complex128)
        .ry(0, 0.25)
        .cx(0, 1)
        .ry(1, 0.17)
        .cx(1, 0)
        .x(2)
        .to_ir()
    )
    fused = consolidate_targetless(source)
    restored = fq.CircuitIR.from_dict(fused.to_dict())
    receipt = restored.metadata["local_product_word"]
    bound = [
        (
            replace(op, matrix=_upstream_matrix_values(op), metadata={})
            if op.matrix is not None
            else op
        )
        for op in restored
    ]

    def replay(data):
        return _verified_named_word(3, data, bound, _UNITARY_PARAMETER_NAMES)

    assert replay(receipt).instructions == source.instructions
    assert replay([("ry", [0], [float("nan")]), *receipt[1:]]) is None
    assert replay([("ry", [3], [0.25]), *receipt[1:]]) is None
    assert replay(list(reversed(receipt))) is None
    assert replay([*receipt[:-1], ("h", [2], [])]) is None
    bound[0] = replace(bound[0], matrix=[[-v for v in row] for row in bound[0].matrix])
    assert replay(receipt) is None


@pytest.mark.parametrize("reverse", [False, True])
def test_closed_product_pulses_preserve_phase(reverse: bool) -> None:
    from math import pi

    a, b = (1, 0) if reverse else (0, 1)
    ops = (
        Instruction("u3", (a,), {"theta": 0.3, "phi": 0.6, "lbd": -0.12}),
        Instruction("rxx", (a, b), {"theta": -0.77}),
        Instruction("ryy", (b, a), {"theta": 1.2}),
        Instruction("cy", (a, b)),
        Instruction("cz", (b, a)),
        Instruction("y", (a,)),
        Instruction("rz", (b,), {"theta": pi}),
        Instruction("sx", (b,)),
        Instruction("cx", (a, b)),
        Instruction("sx", (b,)),
    )
    src = fq.CircuitIR(2, ops, dtype="complex128")
    packed, layout, phase = rust.compile_sx_cx_word(
        2,
        [(0, 1)],
        [(op.name, op.wires, tuple(op.params.values())) for op in src],
        19,
        8,
        True,
    )
    assert layout == [0, 1]
    gates = []
    for tag, i, j, theta in _DEVICE_GATE.iter_unpack(packed):
        name = _DEVICE_OPCODE[tag]
        gates.append(
            Instruction(
                name,
                (i, j) if name == "cx" else (i,),
                {"theta": theta} if name == "rz" else {},
            )
        )
    out = fq.CircuitIR(2, tuple(gates), dtype="complex128")
    factor = torch.exp(torch.tensor(phase * 1j, dtype=torch.complex128))
    for state in torch.eye(4, dtype=torch.complex128):

        def run(ir, state=state):
            return fq.run(fq.Circuit.from_ir(ir), initial_state=state).statevector()

        torch.testing.assert_close(run(src), factor * run(out), atol=1e-12, rtol=0)


def test_direct_candidate_checks_current_reduction_after_serialization() -> None:
    from dataclasses import replace

    from flagquantum.compiler.artifacts.local_target import _direct_candidate
    from flagquantum.compiler.optimization.local_reduction import reduce_bound_source

    source = fq.Circuit(2).ry(0, 0.2).ry(0, 0.3).cx(0, 1).to_ir()
    reduced = reduce_bound_source(source, compact=True, capture_source=True)
    assert reduced is not None
    current = fq.CircuitIR.from_dict(reduced.to_dict())
    record = current.metadata["local_source_word"]
    assert _direct_candidate(record, current) == (
        ("ry", (0,), (0.2,)),
        ("ry", (0,), (0.3,)),
        ("cx", (0, 1), ()),
    )
    changed = replace(
        current,
        instructions=(Instruction("ry", (0,), {"theta": 0.4}), current.instructions[1]),
    )
    assert _direct_candidate(record, changed) is None
    for bad in [
        [("cx", (0, 0), ())],
        [("ry", (0,), (float("inf"),))],
        [("x", (2,), ())],
        [("unknown", (0,), ())],
        list(record) * 100,
    ]:
        assert _direct_candidate(bad, current) is None


def test_removed_interaction_does_not_require_a_connected_source() -> None:
    from flagquantum.compiler.optimization.local_reduction import reduce_bound_source

    source = fq.Circuit(3).cx(0, 2).rz(0, 0.2).cx(0, 2).h(1).to_ir()
    reduced = reduce_bound_source(source, compact=True, capture_source=True)
    assert reduced is not None and all(len(op.wires) == 1 for op in reduced)
    target = LocalTarget(
        3,
        ((0, 1), (1, 0)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    packed, initial, final, _ = target.compile_restored_device_circuit(
        reduced, _UNITARY_PARAMETER_NAMES, float, 19, None, lambda op: []
    )
    assert packed and initial == final == [0, 1, 2]


def test_pulse_reuse_is_keyed_by_matrix_contents() -> None:
    target = LocalTarget(
        2,
        ((0, 1), (1, 0)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    matrix = torch.eye(4, dtype=torch.complex128).tolist()
    block = fq.CircuitIR(2, (Instruction("unitary", (0, 1), matrix=matrix),))
    first = target._pulse_words(block)
    assert target._pulse_words(block) is first
    matrix[2], matrix[3] = matrix[3], matrix[2]
    second = target._pulse_words(block)
    assert first != second
    assert any(name == "cx" for name, _, _ in second[0][0])


@pytest.mark.parametrize("reverse", [False, True])
def test_product_pulses_absolute_phase(reverse: bool) -> None:
    ops = (
        Instruction("ry", (0,), {"theta": 0.7}),
        Instruction("cx", (0, 1)),
        Instruction("ry", (1,), {"theta": -0.36}),
        Instruction("cx", (0, 1)),
    )
    src = fq.CircuitIR(2, ops, dtype="complex128")
    [(a, b, indices, matrix)] = rust.targetless_blocks(
        2, [(op.name, op.wires, tuple(op.params.values())) for op in ops]
    )
    assert list(indices) == list(range(4))
    gates, phase = rust.product_pulses(matrix, (a, b), reverse)
    assert {tuple(w) for name, w, _ in gates if name == "cx"} == {
        (b, a) if reverse else (a, b)
    }
    out = fq.CircuitIR(
        2,
        tuple(
            Instruction(name, tuple(w), {"theta": p[0]} if p else {})
            for name, w, p in gates
        ),
        dtype="complex128",
    )
    factor = torch.exp(torch.tensor(phase * 1j, dtype=torch.complex128))
    for state in torch.eye(4, dtype=torch.complex128):
        expected = fq.run(fq.Circuit.from_ir(src), initial_state=state).statevector()
        actual = fq.run(fq.Circuit.from_ir(out), initial_state=state).statevector()
        torch.testing.assert_close(expected, factor * actual, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    ("name", "wires", "params"),
    [
        ("cy", (0, 1), {}),
        ("cy", (1, 0), {}),
        ("rxx", (0, 1), {"theta": -0.73}),
        ("rxx", (1, 0), {"theta": -0.73}),
        ("ryy", (0, 1), {"theta": 1.19}),
        ("ryy", (1, 0), {"theta": 1.19}),
    ],
)
def test_targetless_two_qubit_directions_match_gate_matrix(
    name: str, wires: tuple[int, int], params: dict[str, float]
) -> None:
    ops = (
        Instruction("h", (0,)),
        Instruction(name, wires, params),
        Instruction("rz", (1,), {"theta": -0.37}),
        Instruction("ry", (0,), {"theta": 0.42}),
        Instruction(name, wires, params),
    )
    word = [(op.name, op.wires, tuple(op.params.values())) for op in ops]
    [(_, _, members, matrix)] = rust.targetless_blocks(2, word)
    assert members == list(range(len(ops)))
    torch.testing.assert_close(
        torch.tensor(matrix, dtype=torch.complex128),
        _instruction_product(ops),
        atol=2e-15,
        rtol=0,
    )


def test_targetless_mixed_local_and_two_qubit_matrix_matches_gate_matrix() -> None:
    ops = (
        Instruction("u3", (0,), {"theta": 0.31, "phi": 0.63, "lbd": -0.12}),
        Instruction("h", (1,)),
        Instruction("rxx", (0, 1), {"theta": -0.77}),
        Instruction("ry", (1,), {"theta": 0.28}),
        Instruction("cy", (1, 0)),
        Instruction("rz", (0,), {"theta": 0.44}),
        Instruction("ryy", (1, 0), {"theta": 1.21}),
        Instruction("sdg", (1,)),
        Instruction("cy", (0, 1)),
        Instruction("rx", (0,), {"theta": -0.19}),
    )
    word = [(op.name, op.wires, tuple(op.params.values())) for op in ops]
    [(_, _, members, matrix)] = rust.targetless_blocks(2, word)
    assert members == list(range(len(ops)))
    torch.testing.assert_close(
        torch.tensor(matrix, dtype=torch.complex128),
        _instruction_product(ops),
        atol=2e-15,
        rtol=0,
    )


def test_closed_route_reuse_checks_bound_values_and_records(monkeypatch) -> None:
    target = LocalTarget(
        2,
        ((0, 1), (1, 0)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    calls = []
    original = rust.compile_sx_cx_word

    def count(*args):
        calls.append(args[3])
        return original(*args)

    monkeypatch.setattr(rust, "compile_sx_cx_word", count)
    source = fq.Circuit(2).ry(0, 0.31).cx(0, 1).to_ir()

    def route(seed=19, layout=None):
        return target.compile_restored_device_circuit(
            source, _UNITARY_PARAMETER_NAMES, float, seed, layout, lambda op: []
        )

    packed, initial, final, phase = route()
    initial.reverse()
    final.reverse()
    assert route() == (packed, [0, 1], [0, 1], phase)
    assert calls == [19]
    source.instructions[0].params["theta"] = 0.67
    assert route()[0] != packed
    route(31)
    route(31, (1, 0))
    assert calls == [19, 19, 31, 31]
    source.metadata["local_source_word"] = (("x", (0,), ()),)
    route(31)
    route(31)
    assert len(calls) == 5
    source.metadata["local_product_word"] = []
    route(31)
    route(31)
    assert len(calls) == 7


def test_closed_route_rechecks_mutable_matrix() -> None:
    target = LocalTarget(
        2,
        ((0, 1), (1, 0)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    matrix = torch.eye(4, dtype=torch.complex128)
    source = fq.CircuitIR(2, (Instruction("unitary", (0, 1), matrix=matrix),))

    def route():
        return target.compile_restored_device_circuit(
            source,
            _UNITARY_PARAMETER_NAMES,
            float,
            19,
            None,
            lambda op: op.matrix.tolist(),
        )

    first = route()
    assert route() == first
    matrix[[2, 3]] = matrix[[3, 2]]
    assert route() != first
    matrix.zero_()
    with pytest.raises(ValueError, match="unitary constraints"):
        route()


@pytest.mark.parametrize("limit", ["count", "bytes"])
def test_interleaved_routes_evict_least_recent_program(monkeypatch, limit: str) -> None:
    from flagquantum.compiler.artifacts import local_target

    target = LocalTarget(
        2,
        ((0, 1), (1, 0)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    calls = []
    original = rust.compile_sx_cx_word

    def count(*args):
        calls.append(args[3])
        return original(*args)

    monkeypatch.setattr(rust, "compile_sx_cx_word", count)

    def route(angle: float):
        source = fq.Circuit(2).ry(0, angle).cx(0, 1).to_ir()
        return target.compile_restored_device_circuit(
            source, _UNITARY_PARAMETER_NAMES, float, 19, None, lambda op: []
        )

    if limit == "bytes":
        # All programs differ only in rotation angle and pack to equal size.
        monkeypatch.setattr(local_target, "_PACKED_BUDGET", 4 * len(route(0.01)[0]))
        capacity = 4
    else:
        capacity = local_target._ROUTE_LIMIT
    angles = [(i + 1) / 100 for i in range(capacity)]
    results = [route(t) for t in angles]
    assert route(angles[0]) == results[0]
    route(0.75)
    assert route(angles[0]) == results[0]
    assert len(calls) == capacity + 1
    assert route(angles[1]) == results[1]
    assert len(calls) == capacity + 2


def test_packed_operand_validation_preserves_instruction_contract() -> None:
    from flagquantum.core.ir.circuit import IRValidationError

    assert Instruction(" CX ", (0, 1)).name == "cx"
    for wires in [(0, 0), (0, -1), (-1, 0)]:
        with pytest.raises(IRValidationError):
            Instruction("cx", wires)
    for angle in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(IRValidationError):
            Instruction("rz", (0,), {"theta": angle})
    with pytest.raises(TypeError):
        Instruction("rz", (0,), {"theta": True})


def test_route_cache_resists_cyclic_scans(monkeypatch) -> None:
    from flagquantum.compiler.artifacts import local_target

    monkeypatch.setattr(local_target, "_ROUTE_LIMIT", 4)
    target = LocalTarget(
        2,
        ((0, 1), (1, 0)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    original = rust.compile_sx_cx_word
    calls = []

    def count(*args):
        calls.append(args[3])
        return original(*args)

    monkeypatch.setattr(rust, "compile_sx_cx_word", count)
    sources = [fq.Circuit(2).ry(0, i / 10).cx(0, 1).to_ir() for i in range(1, 10)]

    def route(program):
        return target.compile_restored_device_circuit(
            program, _UNITARY_PARAMETER_NAMES, float, 19, None, lambda op: []
        )

    expected = [route(s) for s in sources[:5]]
    calls.clear()
    for _ in range(12):
        assert [route(s) for s in sources[:5]] == expected
    assert len(calls) < 60
    # Repeated access promotes each member of a new working set.
    for s in sources[5:]:
        assert route(s) == route(s)
    calls.clear()
    for s in sources[5:]:
        route(s)
    assert not calls


def test_bound_source_replay_requires_exact_reconstruction(monkeypatch) -> None:
    from flagquantum.compiler.artifacts import local_target

    word = (("ry", (0,), (0.25,)), ("ry", (0,), (0.5,)), ("cx", (0, 1), ()))
    reference = fq.Circuit(2).ry(0, 0.75).cx(0, 1).to_ir()
    expected = local_target._operands(reference)
    assert rust.source_candidate_indices(2, word, expected) == [0, 1, 2]
    assert rust.source_candidate_indices(2, word, expected[::-1]) is None
    assert (
        rust.source_candidate_indices(
            2, word, (("ry", (0,), (0.7500000000000001,)), expected[1])
        )
        is None
    )
    assert local_target._direct_candidate(list(word), reference) == word
    for entry in (
        ("x", (-1,), ()),
        ("x", (1 << 100,), ()),
        ("cx", (1, 1), ()),
        ("ry", (0,), (float("nan"),)),
        ("opaque", (0,), ()),
    ):
        assert local_target._direct_candidate((entry,) + word, reference) is None

    def unexpected(*args):
        pytest.fail("An exact native replay should not rebuild the source IR")

    monkeypatch.setattr(local_target, "_replay_source", unexpected)
    assert local_target._direct_candidate(word, reference) == word


def test_phase_network_defers_to_full_replay() -> None:
    from flagquantum.compiler.artifacts.local_target import _direct_candidate, _operands
    from flagquantum.compiler.optimization.local_reduction import reduce_bound_source

    source = fq.Circuit(2).cx(0, 1).rz(1, 0.42).cx(0, 1).to_ir()
    reduced = reduce_bound_source(source, compact=True, capture_source=True)
    assert reduced is not None
    word = reduced.metadata["local_source_word"]
    assert rust.compact_phase_word(2, word)
    assert rust.source_candidate_indices(2, word, _operands(reduced)) is None
    assert _direct_candidate(word, reduced) == _direct_candidate(list(word), reduced)


@pytest.mark.parametrize("pair", [(0, 1), (1, 0)])
def test_pulse_matrix_and_absolute_phase(pair):
    from flagquantum.compiler.artifacts import local_target as lt

    a, b = pair
    gates = (
        Instruction("sx", (a,)),
        Instruction("cx", (b, a)),
        Instruction("rz", (b,), {"theta": 0.421}),
        Instruction("x", (a,)),
        Instruction("cx", pair),
    )
    matrix = lt._product(gates, pair, matrix_reader=lt._numeric_matrix)
    actual, _ = rust.pulse_block(pair, lt._pulse_factors(gates), lt._FUSED_PRODUCT)
    assert actual == [list(row) for row in matrix]
    source = [[-1j * z for z in row] for row in matrix]
    phase, error = lt._pulse_witness(source, gates, pair)
    assert abs(phase + 1j) < 1e-13 and error < 1e-13
    source[0][0] += 0.01
    assert lt._pulse_witness(source, gates, pair) is None
    assert rust.pulse_block(pair, [([0, 2], None)], False) is None


@pytest.mark.parametrize(
    "angle,skip",
    [
        (0.0, False),
        (-0.0, False),
        (1e-10, False),
        (-1e-10, False),
        (1.5707963267948966, False),
        (6.283185307179586, False),
        (0.41, True),
    ],
)
def test_pulse_cx_reduction_boundaries(angle, skip):
    from flagquantum.compiler.artifacts import local_target as lt

    cx = Instruction("cx", (0, 1))
    gates = (cx, Instruction("rz", (1,), {"theta": angle}), cx)
    _, minimal = rust.pulse_block((0, 1), lt._pulse_factors(gates), lt._FUSED_PRODUCT)
    assert minimal is skip
    swap = (cx, Instruction("cx", (1, 0)), cx)
    assert rust.pulse_block((0, 1), lt._pulse_factors(swap), lt._FUSED_PRODUCT)[1]


def test_cx_screen_does_not_skip_a_verified_reduction() -> None:
    import math
    import random

    from flagquantum.compiler.artifacts import local_target as lt

    rng = random.Random(20261216)
    pair = (0, 1)
    for count in (2, 3):
        for _ in range(256):
            gates = []
            for _ in range(count):
                gates.extend(
                    Instruction(
                        "rz",
                        (rng.randrange(2),),
                        {"theta": rng.uniform(-math.pi, math.pi)},
                    )
                    for _ in range(2)
                )
                gates.append(
                    Instruction("cx", pair if rng.random() < 0.5 else pair[::-1])
                )
            gates.extend(
                Instruction(
                    "rz",
                    (rng.randrange(2),),
                    {"theta": rng.uniform(-math.pi, math.pi)},
                )
                for _ in range(2)
            )
            factors = lt._pulse_factors(gates)
            assert factors is not None
            matrix, screened = rust.pulse_block(pair, factors, lt._FUSED_PRODUCT)
            if not screened:
                continue
            [(word, _)] = rust.synthesize_static_cz([matrix])
            assert sum(opcode == 2 for opcode, *_ in word) == count


def test_packed_cost_counts_phase_on_least_occupied_wire():
    from math import tau

    from flagquantum.compiler.artifacts.local_target import _packed_cost

    word = _DEVICE_GATE.pack(ord("X"), 0, 0, 0.0) + _DEVICE_GATE.pack(
        ord("C"), 0, 1, 0.0
    )
    assert _packed_cost(word, 2) == (5, 1, len(word))
    assert _packed_cost(word, 2, scalar=tau) == (1, 2, 2)
    assert _packed_cost(word, 2, scalar=0.1) == (1, 4, 4)
    assert _packed_cost(word, 3, scalar=0.1) == (1, 2, 4)
    assert _packed_cost(b"", 2, scalar=0.1) == (0, 2, 2)
    for malformed in [word[:-1], _DEVICE_GATE.pack(ord("C"), 0, 2, 0.0)]:
        with pytest.raises(ValueError, match="invalid packed device word"):
            rust.packed_cost(malformed, 2, 0)


def test_product_replay_checks_untouched_gates_and_absolute_matrix() -> None:
    word = (
        ("ry", (0,), (0.25,)),
        ("cy", (0, 1), ()),
        ("x", (2,), ()),
        ("cy", (0, 1), ()),
        ("rz", (1,), (-0.125,)),
    )
    [(a, b, _, matrix)] = rust.targetless_blocks(3, word)
    bound = [("x", (2,), (), None), ("unitary", (a, b), (), matrix)]
    products, live = rust.verified_products(3, word, bound)
    assert products == rust.targetless_blocks(3, word)
    assert live == [0, 2, 4]
    assert rust.verified_products(3, word, [("h", (2,), (), None), bound[1]]) is None
    assert rust.verified_products(3, word, bound[::-1]) is None
    assert rust.verified_products(3, word, bound + [bound[0]]) is None
    negative = [[-z for z in row] for row in matrix]
    assert (
        rust.verified_products(3, word, [bound[0], ("unitary", (a, b), (), negative)])
        is None
    )
    for invalid in [
        ("ry", (0,), (float("nan"),)),
        ("ry", (3,), (0.25,)),
        ("ry", (0, 1), (0.25,)),
    ]:
        assert rust.verified_products(3, (invalid, *word[1:]), bound) is None


def test_product_replay_rederives_source_order_and_rejects_moved_anchor() -> None:
    word = (
        ("ry", (0,), (0.25,)),
        ("cy", (0, 1), ()),
        ("x", (2,), ()),
        ("cy", (0, 1), ()),
        ("rz", (1,), (-0.125,)),
    )
    [(a, b, _, matrix)] = rust.targetless_blocks(3, word)
    bound = [("x", (2,), (), None), ("unitary", (a, b), (), matrix)]

    reordered = (word[0], word[2], word[1], word[3], word[4])
    [(_, _, members, reordered_matrix)] = rust.targetless_blocks(3, reordered)
    assert members == [0, 2, 3, 4]
    assert reordered_matrix == matrix
    assert rust.verified_products(3, reordered, bound) == (
        [(a, b, members, matrix)],
        [0, 1, 4],
    )

    early = [
        ("ry", (0,), (0.25,), None),
        ("unitary", (a, b), (), matrix),
        bound[0],
        ("rz", (1,), (-0.125,), None),
    ]
    assert rust.verified_products(3, word, early) is None
    assert (
        rust.verified_products(
            3,
            word,
            [bound[0], ("unitary", (b, a), (), matrix)],
        )
        is None
    )
    perturbed = [[complex(value) for value in row] for row in matrix]
    perturbed[0][0] += 1e-12
    assert (
        rust.verified_products(
            3,
            word,
            [bound[0], ("unitary", (a, b), (), perturbed)],
        )
        is None
    )


def test_product_replay_binds_each_receipt_to_its_source_block() -> None:
    word = (
        ("h", (4,), ()),
        ("ry", (0,), (0.25,)),
        ("cy", (0, 1), ()),
        ("x", (4,), ()),
        ("ry", (2,), (0.31,)),
        ("cx", (2, 3), ()),
        ("rz", (1,), (-0.125,)),
        ("cy", (1, 0), ()),
        ("ry", (3,), (0.17,)),
        ("rxx", (3, 2), (0.7,)),
    )
    first, second = rust.targetless_blocks(5, word)
    assert first[:3] == (0, 1, [1, 2, 6, 7])
    assert second[:3] == (2, 3, [4, 5, 8, 9])
    bound = [
        ("h", (4,), (), None),
        ("x", (4,), (), None),
        ("unitary", first[:2], (), first[3]),
        ("unitary", second[:2], (), second[3]),
    ]
    products, live = rust.verified_products(5, word, bound)
    assert products == [first, second]
    assert live == list(range(10))
    assert rust.verified_products(5, word, bound[:2] + bound[2:][::-1]) is None
    substituted = [*bound]
    substituted[2] = ("unitary", first[:2], (), second[3])
    assert rust.verified_products(5, word, substituted) is None


@pytest.mark.parametrize("theta", [0.0, -3.141592653589793, 0.024, 6.283185307179586])
def test_local_phase_matches_ir_product(theta: float, monkeypatch) -> None:
    from flagquantum.compiler.artifacts import local_target as lt

    op = Instruction("ry", (0,), {"theta": theta})
    leaves = lt.synthesize_one_qubit(op, z_rotation="rz", pulse_opcode="sx")
    assert leaves is not None
    actual = lt._local_phase(op, leaves)
    monkeypatch.setattr(lt, "_has_rust_compiler", lambda: False)
    assert actual == pytest.approx(lt._local_phase(op, leaves), abs=1e-14, rel=0)


def test_matrix_route_hit_reads_values_and_reuses_validation(monkeypatch) -> None:
    from flagquantum.compiler.artifacts import local_target as lt

    target = LocalTarget(
        2,
        ((0, 1), (1, 0)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    matrix = torch.eye(4, dtype=torch.complex128)
    source = fq.CircuitIR(2, (Instruction("unitary", (0, 1), matrix=matrix),))
    checks = []
    verify = rust.is_unitary_operator

    def count(values):
        checks.append(values)
        return verify(values)

    monkeypatch.setattr(rust, "is_unitary_operator", count)

    def route():
        return target.compile_restored_device_circuit(
            source,
            _UNITARY_PARAMETER_NAMES,
            float,
            19,
            None,
            lambda op: op.matrix.tolist(),
        )

    first = route()
    assert route() == first
    assert len(checks) == 1
    matrix[0, 0] = 1 + 1e-10
    assert not verify(matrix.tolist())
    assert lt.pair_unitary(matrix.tolist())
    matrix[0, 0] = 1 + 1e-8
    with pytest.raises(ValueError, match="unitary constraints"):
        route()
    assert len(checks) == 2
    matrix[0, 0] = 1
    assert route() == first
    assert len(checks) == 2


def test_prepared_topology_preserves_seeded_routes_and_checks_width() -> None:
    edges = [(0, 1), (1, 2), (2, 3)]
    target = rust.prepare_topology(4, edges)
    gates = [("cx", (0, 3), ()), ("ry", (1,), (0.75,)), ("cx", (3, 1), ())]
    for seed in (2, 17, 42, 2):
        expected = rust.compile_sx_cx_word(4, edges, gates, seed, 8, True)
        assert rust.compile_sx_cx_word(4, target, gates, seed, 8, True) == expected
    with pytest.raises(ValueError, match="width mismatch"):
        rust.compile_sx_cx_word(3, target, [], 0, 1, True)
    with pytest.raises(ValueError, match="coupling edge"):
        rust.prepare_topology(4, [(0, 4)])


def test_closed_word_cancellation_keeps_order_and_fallback() -> None:
    target = rust.prepare_topology(3, [(0, 1), (1, 2)])
    phase = ("s", (0,), ())
    cy = ("cy", (0, 1), ())
    independent = ("ry", (2,), (0.2,))
    cx = ("cx", (0, 2), ())
    gates = [phase, cy, independent, cy, ("sdg", (0,), ()), cx]
    expected = rust.compile_sx_cx_word(3, target, [independent, cx], 1, 8, True)
    assert rust.compile_sx_cx_word(3, target, gates, 1, 8, True, True) == expected
    for op in [("custom", (1,), ()), ("cx", (1, 1), ()), ("h", (3,), ())]:
        assert rust.compile_sx_cx_word(3, target, [op, op], 1, 8, True, True) is None


def test_verified_product_routes_without_rebinding_matrix(monkeypatch) -> None:
    from flagquantum.compiler.artifacts import local_target as lt
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _upstream_matrix_values,
    )
    from flagquantum.compiler.optimization.local_reduction import consolidate_targetless

    source = consolidate_targetless(
        fq.Circuit(2, dtype=torch.complex128)
        .ry(0, 0.25)
        .cx(0, 1)
        .ry(1, 0.17)
        .cx(1, 0)
        .to_ir()
    )
    assert source.metadata["local_product_word"]

    def route():
        target = LocalTarget(
            2,
            ((0, 1), (1, 0)),
            ("rz", "sx", "x", "cx"),
            link_errors=None,
            optimization_level=2,
        )
        return target.compile_restored_device_circuit(
            source, _UNITARY_PARAMETER_NAMES, float, 19, None, _upstream_matrix_values
        )

    with monkeypatch.context() as patch:
        patch.setattr(LocalTarget, "_replay_products", lambda *args: None)
        reference = route()

    def unexpected_replace(*args, **kwargs):
        pytest.fail("verified products should not rebuild matrix instructions")

    monkeypatch.setattr(lt, "replace", unexpected_replace)
    assert route() == reference


@pytest.mark.parametrize("fused", [False, True])
def test_native_kak_reconstructs_absolute_phase(fused: bool) -> None:
    import cmath

    from flagquantum.compiler.optimization import two_qubit_synthesis as synthesis

    dtype = torch.complex128
    x = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    y = torch.tensor([[0, -1j], [1j, 0]], dtype=dtype)
    z = torch.tensor([[1, 0], [0, -1]], dtype=dtype)
    generator = torch.Generator().manual_seed(173)
    samples = torch.randn(16, 4, 4, generator=generator, dtype=dtype)
    operators = list(torch.linalg.qr(samples).Q)
    operators.extend(
        torch.tensor(synthesis._named_entangler_matrix(name), dtype=dtype)
        for name in ("cx", "cz")
    )
    operators.append(torch.eye(4, dtype=dtype) * cmath.exp(0.73j))
    for matrix in operators:
        result = rust.kak_decomposition(matrix.tolist(), fused)
        assert result is not None
        a, b, c, phase, *factors = result
        left, right, before_left, before_right = (
            torch.tensor(factor, dtype=dtype) for factor in factors
        )
        central = torch.linalg.matrix_exp(
            1j * (a * torch.kron(x, x) + b * torch.kron(y, y) + c * torch.kron(z, z))
        )
        rebuilt = (
            cmath.exp(1j * phase)
            * torch.kron(left, right)
            @ central
            @ torch.kron(before_left, before_right)
        )
        torch.testing.assert_close(rebuilt, matrix, rtol=0, atol=1e-12)


def test_native_kak_precision_fallback(monkeypatch) -> None:
    from flagquantum.compiler.optimization import two_qubit_synthesis as synthesis

    matrix = torch.eye(4, dtype=torch.complex128).tolist()
    matrix[0][0] += 1e-10
    assert synthesis._is_unitary(matrix)
    assert rust.kak_decomposition(matrix, synthesis._FUSED_PRODUCT) is None
    matrix[0][0] = 1.0
    expected = synthesis._scalar_weyl_decomposition(matrix)
    monkeypatch.setattr(rust, "kak_decomposition", lambda *_: None)
    assert synthesis._weyl_decomposition(matrix) == expected


@pytest.mark.parametrize(
    "theta", [0.0, 1e-12, 0.413, torch.pi / 2, -torch.pi / 2, torch.pi]
)
def test_batched_pulses_match_scalar_candidates(theta: float) -> None:
    target = LocalTarget(
        3,
        ((0, 1), (1, 0)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    program = fq.CircuitIR(
        3,
        (
            Instruction("u3", (0,), dict(theta=theta, phi=-0.21, lbd=0.56)),
            Instruction("ry", (2,), dict(theta=theta)),
            Instruction("rxx", (2, 1), dict(theta=theta)),
            Instruction("ryy", (1, 0), dict(theta=-theta)),
            Instruction("h", (2,)),
            Instruction("s", (1,)),
            Instruction("sdg", (0,)),
            Instruction("z", (2,)),
            Instruction("cx", (1, 0)),
            Instruction("cx", (0, 1)),
        ),
    )
    expected = tuple(
        (tuple((op.name, op.wires, tuple(op.params.values())) for op in seq), angle)
        for seq, angle in target._pulse_candidates(program)
    )
    assert target._native_pulse_words(program) == expected
    assert target._pulse_words(program) == expected


def test_unsupported_pulse_batch_uses_scalar_path() -> None:
    target = LocalTarget(
        2,
        ((0, 1), (1, 0)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    program = fq.CircuitIR(2, (Instruction("sxdg", (0,)),))
    assert target._native_pulse_words(program) is None
    seq, angle = target._pulse_candidates(program)[0]
    word = tuple((op.name, op.wires, tuple(op.params.values())) for op in seq)
    assert target._pulse_words(program) == ((word, angle),)


@pytest.mark.parametrize("count", [2, 3])
def test_native_cx_template_matches_scalar_with_large_labels(
    count: int, monkeypatch
) -> None:
    from flagquantum.compiler.optimization import two_qubit_synthesis as synthesis

    generator = torch.Generator().manual_seed(511)
    dtype = torch.complex128
    cx = torch.tensor(synthesis._named_entangler_matrix("cx"), dtype=dtype)
    samples = torch.randn(8, 2, 2, generator=generator, dtype=dtype)
    factors = torch.linalg.qr(samples).Q.contiguous()

    def pair(i):
        return torch.kron(factors[2 * i], factors[2 * i + 1])

    matrix = pair(0)
    for i in range(count):
        matrix = pair(i + 1) @ cx @ matrix

    original = synthesis._cx_pulse_leaves
    seen = []

    def compare(pulses, baseline, qubits, metadata):
        seen.append(len(pulses) // 2 - 1)
        actual = original(pulses, baseline, qubits, metadata)
        assert actual
        assert actual == synthesis._scalar_cx_template(
            pulses, baseline, qubits, metadata
        )
        return actual

    monkeypatch.setattr(synthesis, "_cx_pulse_leaves", compare)
    result = synthesis.synthesize_two_qubit(
        matrix.tolist(),
        qubits=(2**80, 1),
        entangler="cx",
        z_rotation="rz",
        pulse_opcode="sx",
        metadata={"origin": "test"},
    )
    assert seen == [count]
    assert result and all(op.metadata == {"origin": "test"} for op in result)
    assert all(op.wires == (2**80, 1) for op in result if op.name == "cx")


def test_native_template_declines_invalid_factors_and_ties() -> None:
    identity = [[1.0 + 0j, 0j], [0j, 1.0 + 0j]]
    assert rust.cx_pulse_template([identity] * 6, None, False) == []
    assert rust.cx_pulse_template([identity] * 8, None, False) is None
    identity[1][1] = complex(float("nan"))
    assert rust.cx_pulse_template([identity] * 6, None, True) is None


@pytest.mark.parametrize("count", [1, 4, 10])
def test_cz_routes_preserve_individual_candidates_and_phase(count: int) -> None:
    edges = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    target = rust.prepare_topology(4, edges)
    word = [("ryy", (0, 2), (0.25,)), ("s", (1,), ())]
    positions = []
    for i in range(count):
        a, b = i % 4, (i + 1) % 4
        positions.append(len(word))
        word.extend([("cz", (a, b), ()), ("rx", (a,), (0.2 * i,))])

    expected = []
    for i in positions[:8]:
        variant = word.copy()
        variant[i] = ("cz", word[i][1][::-1], ())
        expected.append(rust.compile_sx_cx_word(4, target, variant, 19, 8, True))
    expected.append(rust.compile_sx_cx_word(4, target, word, 19, 8, True))
    actual = rust.cz_routes(target, word, 19)
    assert actual == expected
    assert [x[2].hex() for x in actual] == [x[2].hex() for x in expected]


def test_packed_cx_cancellation_tracks_both_wire_sets() -> None:
    cx = _DEVICE_GATE.pack(ord("C"), 0, 1, 0.0)
    control = _DEVICE_GATE.pack(ord("C"), 0, 2, 0.0)
    target = _DEVICE_GATE.pack(ord("C"), 2, 1, 0.0)
    rz = _DEVICE_GATE.pack(ord("Z"), 0, 0, 0.4)
    sx = _DEVICE_GATE.pack(ord("S"), 1, 0, 0.0)
    middle = control + rz + target + sx
    assert rust.cancel_packed_cx(3, cx + middle + cx + cx) == middle + cx
    assert rust.cancel_packed_cx(3, cx + cx) == b""
    for tag, a, b in [("C", 1, 0), ("C", 2, 0), ("C", 1, 2), ("Z", 1, 0), ("X", 0, 0)]:
        barrier = _DEVICE_GATE.pack(ord(tag), a, b, 0.3)
        assert rust.cancel_packed_cx(3, cx + barrier + cx) is None
    for invalid in [cx[:-1], control, b"?" + cx[1:]]:
        with pytest.raises(ValueError, match="invalid packed"):
            rust.cancel_packed_cx(2, invalid)


def test_closed_routing_consolidates_before_inserting_swaps() -> None:
    circuit = fq.Circuit(3, dtype="complex128").h(0).cz(0, 2).rz(0, 0.31)
    circuit.cz(0, 1).cz(0, 2).rx(2, 0.62)
    target = dict(coupling_map=CouplingMap.line(3), basis_gates=("rz", "sx", "x", "cx"))
    result = fq.compile(circuit, target=target)
    assert sum(op.name == "cx" for op in result) == 1
    state = torch.arange(1, 9, dtype=torch.float64).to(torch.complex128)
    state /= state.norm()
    torch.testing.assert_close(
        fq.run(fq.Circuit.from_ir(result), initial_state=state).statevector(),
        fq.run(circuit, initial_state=state).statevector(),
        atol=1e-12,
        rtol=0,
    )


def test_phase_layers_preserve_standard_pass_results() -> None:
    from math import pi

    from flagquantum.compiler.optimization.local_reduction import reduce_phase_layers
    from flagquantum.compiler.optimization.pipeline import _optimize_to_fixed_point

    for width in (2, 3, 4, 6, 8):
        wires = list(reversed(range(width)))
        circuit = fq.Circuit(width, dtype="complex128")
        for j, a in enumerate(wires):
            circuit.h(a)
            for k, b in enumerate(wires[j + 1 :], 1):
                angle = pi / (2 ** (k + 1))
                circuit.phase(a, angle).phase(b, angle)
                circuit.cx(a, b).phase(b, -angle).cx(a, b)
        for reversal in (False, True):
            if reversal:
                for j in range(width // 2):
                    a, b = wires[j], wires[-1 - j]
                    circuit.cx(a, b).cx(b, a).cx(a, b)
            source = circuit.to_ir()
            reduced = reduce_phase_layers(source)
            assert reduced is not None
            expected = _optimize_to_fixed_point(source, 2)
            assert reduced.instructions == expected.instructions
            assert fq.compile(circuit).instructions == expected.instructions


def test_phase_layers_decline_inexact_inverse() -> None:
    from math import pi

    from flagquantum.compiler.optimization.local_reduction import reduce_phase_layers

    circuit = fq.Circuit(2).h(0).phase(0, pi / 4).phase(1, pi / 4)
    circuit.cx(0, 1).phase(1, -pi / 4 + 1e-9).cx(0, 1).h(1)
    assert reduce_phase_layers(circuit.to_ir()) is None


def test_closed_path_handles_nonlocal_rotations() -> None:
    circuit = fq.Circuit(6, dtype="complex128")
    circuit.ryy(5, 1, 1.98).rxx(5, 4, 3.57).cz(3, 1)
    circuit.rxx(5, 2, -3.61).cx(5, 1).rxx(4, 0, 0.61)
    target = dict(coupling_map=CouplingMap.line(6), basis_gates=("rz", "sx", "x", "cx"))
    result = fq.compile(circuit, target=target)
    assert sum(op.name == "cx" for op in result) <= 44
    assert all(abs(op.wires[0] - op.wires[1]) == 1 for op in result if op.name == "cx")
    state = torch.arange(1, 65, dtype=torch.float64).to(torch.complex128)
    state /= state.norm()
    torch.testing.assert_close(
        fq.run(fq.Circuit.from_ir(result), initial_state=state).statevector(),
        fq.run(circuit, initial_state=state).statevector(),
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize("pair", [(0, 1), (1, 0)])
def test_batched_cz_matches_scalar_phase_and_order(pair: tuple[int, int]) -> None:
    target = LocalTarget(
        2,
        ((0, 1), (1, 0)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    source = fq.Circuit(2, dtype=torch.complex128)
    source.phase(1, -0.31).cz(*pair).ryy(0, 1, 0.27).cz(*pair)
    block = source.to_ir()
    expected = tuple(
        (tuple((op.name, op.wires, tuple(op.params.values())) for op in seq), angle)
        for seq, angle in target._pulse_candidates(block)
    )
    assert target._native_pulse_words(block) == expected


def test_rotation_routes_keep_phase_and_reject_invalid_blocks() -> None:
    top = rust.prepare_topology(2, [(0, 1)])
    ops = [
        ("phase", [0], [0.31]),
        ("rxx", [0, 1], [0.43]),
        ("ryy", [1, 0], [0.71]),
    ]
    routes = rust.consolidated_routes(top, 19, ops)
    assert len(routes) == 2
    source = fq.Circuit(2, dtype=torch.complex128)
    source.phase(0, 0.31).rxx(0, 1, 0.43).ryy(1, 0, 0.71)
    for (word, layout, scalar), corrections in routes:
        assert layout == [0, 1]
        circuit = fq.Circuit(2, dtype=torch.complex128)
        for tag, a, b, theta in _DEVICE_GATE.iter_unpack(word):
            if tag == ord("C"):
                circuit.cx(a, b)
            elif tag == ord("Z"):
                circuit.rz(a, theta)
            elif tag == ord("S"):
                circuit.sx(a)
            else:
                assert tag == ord("X")
                circuit.x(a)
        angle = scalar + sum(corrections)
        circuit.rz(0, -2 * angle).phase(0, 2 * angle)
        _assert_exact_word(source.to_ir(), circuit.to_ir())
    for bad in [
        ("ryy", [0, 2], [0.2]),
        ("ryy", [0, 1], [1e-13]),
        ("ryy", [0, 1], [float("nan")]),
    ]:
        assert rust.consolidated_routes(top, 19, ops[:2] + [bad]) == []


@pytest.mark.parametrize("extra", [[], [(0, 2)]])
def test_layout_word_restores_both_endpoints(extra) -> None:
    edges = [(0, 1), (1, 2), (2, 3)] + extra
    top = rust.prepare_topology(4, edges)
    ops = [
        ("phase", [2], [0.31]),
        ("cx", [0, 3], []),
        ("rxx", [3, 1], [0.43]),
        ("ryy", [2, 0], [0.71]),
        ("cz", [1, 2], []),
    ]
    source = fq.Circuit(4, dtype=torch.complex128)
    source.phase(2, 0.31).cx(0, 3).rxx(3, 1, 0.43).ryy(2, 0, 0.71).cz(1, 2)
    result = rust.layout_word(top, ops, 19, 30)
    assert result is not None
    word, layout, scalar = result
    assert layout == list(range(4))
    circuit = fq.Circuit(4, dtype=torch.complex128)
    for tag, a, b, theta in _DEVICE_GATE.iter_unpack(word):
        if tag == ord("C"):
            assert tuple(sorted((a, b))) in edges
            circuit.cx(a, b)
        elif tag == ord("Z"):
            circuit.rz(a, theta)
        elif tag == ord("S"):
            circuit.sx(a)
        else:
            assert tag == ord("X")
            circuit.x(a)
    circuit.rz(0, -2 * scalar).phase(0, 2 * scalar)
    _assert_exact_word(source.to_ir(), circuit.to_ir())
    assert rust.layout_word(top, ops, 19, 6) is None
    disconnected = rust.prepare_topology(4, [(0, 1), (2, 3)])
    assert rust.layout_word(disconnected, ops, 19, 30) is None
    for bad in [("cx", [1, 1], []), ("phase", [0], [1e-13]), ("rx", [4], [1.0])]:
        assert rust.layout_word(top, ops + [bad], 19, 30) is None


def test_short_product_routes_keep_absolute_phase_and_spectators() -> None:
    top = rust.prepare_topology(3, [(0, 1), (1, 2)])
    ops = [
        ("cx", [0, 2], []),
        ("phase", [1], [0.41]),
        ("rxx", [0, 2], [0.31]),
    ]
    source = fq.Circuit(3, dtype=torch.complex128)
    source.cx(0, 2).phase(1, 0.41).rxx(0, 2, 0.31)
    routes = rust.short_product_routes(top, 19, ops)
    assert len(routes) == 2
    for (word, layout, scalar), corrections in routes:
        assert layout == [0, 1, 2]
        circuit = fq.Circuit(3, dtype=torch.complex128)
        for tag, a, b, theta in _DEVICE_GATE.iter_unpack(word):
            if tag == ord("C"):
                assert abs(a - b) == 1
                circuit.cx(a, b)
            elif tag == ord("Z"):
                circuit.rz(a, theta)
            elif tag == ord("S"):
                circuit.sx(a)
            else:
                assert tag == ord("X")
                circuit.x(a)
        angle = scalar + sum(corrections)
        circuit.rz(0, -2 * angle).phase(0, 2 * angle)
        _assert_exact_word(source.to_ir(), circuit.to_ir())
    disconnected = rust.prepare_topology(3, [(0, 1)])
    assert rust.short_product_routes(disconnected, 19, ops) == []
    for bad in [
        ("cx", [2, 0], []),
        ("rxx", [0, 2], [1e-13]),
        ("rxx", [2, 0], [float("nan")]),
        ("cx", [0, 0], []),
        ("cx", [0, 3], []),
    ]:
        assert rust.short_product_routes(top, 19, ops[:2] + [bad]) == []


def test_symmetric_decompositions_keep_phase_and_directed_cx() -> None:
    from flagquantum.compiler.artifacts.local_target import _packed_cost

    top = rust.prepare_topology(3, [(0, 1), (1, 2), (0, 2)])
    ops = [
        ("phase", [1], [0.41]),
        ("rxx", [1, 2], [0.31]),
        ("cx", [0, 1], []),
        ("cz", [2, 0], []),
        ("ryy", [2, 1], [-0.71]),
    ]
    source = fq.Circuit(3, dtype=torch.complex128)
    source.phase(1, 0.41).rxx(1, 2, 0.31).cx(0, 1).cz(2, 0).ryy(2, 1, -0.71)
    budget = (100, 200, 300)
    word, layout, angle = rust.symmetric_decompositions(top, ops, 19, budget)
    assert layout == [0, 1, 2]
    circuit = fq.Circuit(3, dtype=torch.complex128)
    for tag, a, b, theta in _DEVICE_GATE.iter_unpack(word):
        if tag == ord("C"):
            circuit.cx(a, b)
        elif tag == ord("Z"):
            circuit.rz(a, theta)
        elif tag == ord("S"):
            circuit.sx(a)
        else:
            assert tag == ord("X")
            circuit.x(a)
    circuit.rz(0, -2 * angle).phase(0, 2 * angle)
    _assert_exact_word(source.to_ir(), circuit.to_ir())
    cost = _packed_cost(bytes(word), 3, scalar=angle)
    assert rust.symmetric_decompositions(top, ops, 19, cost) is None
    assert rust.symmetric_decompositions(top, ops, 19, (100, 200, 1)) is None
    line = rust.prepare_topology(3, [(0, 1), (1, 2)])
    assert rust.symmetric_decompositions(line, ops, 19, budget) is None


@pytest.mark.parametrize("ceiling", [24, 32])
def test_reflected_placement_preserves_phase_and_directed_cx(ceiling: int) -> None:
    line = rust.prepare_topology(4, [(0, 1), (1, 2), (2, 3)])
    ops = [
        ("cz", [0, 2], []),
        ("rxx", [3, 1], [0.25]),
        ("cx", [1, 2], []),
        ("ryy", [1, 0], [-0.4]),
    ]
    source = fq.Circuit(4, dtype=torch.complex128)
    source.cz(0, 2).rxx(3, 1, 0.25).cx(1, 2).ryy(1, 0, -0.4)
    # Add cancelling pairs to leave room for either search strategy.
    base, _, phase = rust.restored_placement(line, ops, 19, ceiling)
    padded = bytes(base) + _DEVICE_GATE.pack(ord("C"), 0, 1, 0.0) * 32
    word, angle = rust.reflected_placement(
        line, ops, 19, ceiling, (padded, bool(phase))
    )
    result = fq.Circuit(4, dtype=torch.complex128)
    for tag, a, b, theta in _DEVICE_GATE.iter_unpack(word):
        if tag == ord("C"):
            assert abs(a - b) == 1
            result.cx(a, b)
        elif tag == ord("Z"):
            result.rz(a, theta)
        elif tag == ord("S"):
            result.sx(a)
        else:
            assert tag == ord("X")
            result.x(a)
    result.rz(0, -2 * angle).phase(0, 2 * angle)
    _assert_exact_word(source.to_ir(), result.to_ir())
    assert (
        rust.reflected_placement(line, ops, 19, ceiling, (bytes(word), bool(angle)))
        is None
    )


@pytest.mark.parametrize("pairs", [1, 16])
def test_closed_retry_preserves_polar_angle_and_y_sign(pairs: int) -> None:
    line = rust.prepare_topology(4, [(0, 1), (1, 2), (2, 3)])
    ops = [
        ("u3", [0], [0.3, -0.5, 0.6]),
        ("y", [2], []),
        ("cx", [0, 1], []),
        ("cz", [1, 2], []),
        ("cz", [2, 3], []),
    ]
    source = fq.Circuit(4, dtype=torch.complex128)
    source.u3(0, 0.3, -0.5, 0.6).y(2).cx(0, 1).cz(1, 2).cz(2, 3)
    base, _, phase = rust.compile_sx_cx_word(4, line, ops, 19, 4, True)
    # Pad a valid route with identities to exercise both search budgets.
    padded = bytes(base) + _DEVICE_GATE.pack(ord("X"), 0, 0, 0.0) * 32
    padded += _DEVICE_GATE.pack(ord("C"), 0, 1, 0.0) * (2 * (pairs - 1))
    word, angle = rust.retry_closed_route(line, ops, 19, (padded, bool(phase)))
    result = fq.Circuit(4, dtype=torch.complex128)
    for tag, a, b, theta in _DEVICE_GATE.iter_unpack(word):
        if tag == ord("C"):
            assert abs(a - b) == 1
            result.cx(a, b)
        elif tag == ord("Z"):
            result.rz(a, theta)
        elif tag == ord("S"):
            result.sx(a)
        else:
            assert tag == ord("X")
            result.x(a)
    result.rz(0, -2 * angle).phase(0, 2 * angle)
    _assert_exact_word(source.to_ir(), result.to_ir())
    assert rust.retry_closed_route(line, ops, 19, (b"", False)) is None


def test_restored_retry_respects_final_depth_and_size() -> None:
    from flagquantum.compiler.artifacts.local_target import _packed_cost

    ring = rust.prepare_topology(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    ops = [("cx", [0, 2], []), ("cx", [3, 0], []), ("cx", [0, 1], [])]
    baseline = rust.restored_placement(ring, ops, 19, 6)
    assert _packed_cost(bytes(baseline[0]), 4, scalar=baseline[2]) == (6, 5, 6)
    # The retry is not admissible if the caller has only four gates left.
    assert rust.restored_placement(ring, ops, 19, 6, (4, 4)) == baseline
    word, layout, phase = rust.restored_placement(ring, ops, 19, 6, (5, 6))
    assert layout == [0, 1, 2, 3]
    assert phase == 0.0
    assert _packed_cost(bytes(word), 4, scalar=phase) == (5, 4, 5)
    source = fq.Circuit(4, dtype=torch.complex128)
    source.cx(0, 2).cx(3, 0).cx(0, 1)
    result = fq.Circuit(4, dtype=torch.complex128)
    for tag, a, b, _ in _DEVICE_GATE.iter_unpack(word):
        assert tag == ord("C") and abs(a - b) in (1, 3)
        result.cx(a, b)
    _assert_exact_word(source.to_ir(), result.to_ir())


@pytest.mark.parametrize("count", range(4))
def test_verified_cx_word_matches_ir_pulses(count: int) -> None:
    from cmath import phase

    from flagquantum.compiler.artifacts.local_target import _shorter_pulses
    from flagquantum.compiler.optimization.two_qubit_synthesis import _device_cx_word

    source = fq.Circuit(2, dtype=torch.complex128)
    source.rz(0, 0.37).sx(1)
    for i in range(count):
        source.cx(i % 2, 1 - i % 2)
    matrix = _instruction_product(tuple(source.to_ir())).tolist()
    assert _device_cx_word(matrix, count) is None
    result = _device_cx_word(matrix, count + 1)
    expected = _shorter_pulses(matrix, (0, 1), count + 1)
    assert result is not None and expected is not None
    raw, ratio = result
    assert [(name, tuple(wires), tuple(params)) for name, wires, params in raw] == [
        (op.name, tuple(op.wires), tuple(op.params.values())) for op in expected[0]
    ]
    assert phase(ratio) == expected[1]


def test_scalar_repair_follows_z_through_swap_and_respects_depth() -> None:
    def gate(name: str, a: int, b: int = 0, theta: float = 0.0) -> bytes:
        return _DEVICE_GATE.pack(ord(name), a, b, theta)

    rz = gate("Z", 0, theta=0.37)
    swap = gate("C", 0, 1) + gate("C", 1, 0) + gate("C", 0, 1)
    assert rust.phase_site(rz + swap, 2) == (0, 1)
    assert rust.phase_site(rz + swap, 3) is None
    assert rust.phase_site(rz + gate("C", 1, 0), 2) is None
    assert rust.phase_site(rz + gate("S", 0), 2) is None
    assert rust.phase_site(rz + gate("X", 0), 2) is None
    assert rust.phase_site(rz + gate("C", 0, 2), 2) is None
    assert rust.phase_site(rz[:-1], 2) is None

    source = fq.Circuit(2, dtype=torch.complex128)
    source.rz(0, 0.37).cx(0, 1).cx(1, 0).cx(0, 1)
    source.rz(1, -0.82).phase(1, 0.82)
    folded = fq.Circuit(2, dtype=torch.complex128)
    folded.rz(0, 0.37 - 0.82).cx(0, 1).cx(1, 0).cx(0, 1).phase(1, 0.82)
    _assert_exact_word(source.to_ir(), folded.to_ir())


def test_device_instruction_mappings_and_invalid_inputs() -> None:
    from flagquantum.core.ir.circuit import IRValidationError

    params = {"theta": 0.37}
    first = Instruction("rz", (0,), params)
    second = Instruction("rz", (0,), params)
    params["theta"] = 1.0
    assert first.params == second.params == {"theta": 0.37}
    assert first.params is not second.params and first.metadata is not second.metadata
    with pytest.raises(IRValidationError):
        Instruction("cx", (1, 1))
    with pytest.raises(IRValidationError):
        Instruction("sx", (-1,))
    with pytest.raises(IRValidationError):
        Instruction("rz", (1,), {"theta": float("inf")})
    with pytest.raises(TypeError):
        Instruction("rz", (1,), {"theta": True})


def test_unchanged_passes_reuse_ir_and_recheck_live_angles() -> None:
    from flagquantum.compiler.optimization.canonicalization import (
        merge_adjacent_rotations,
        merge_self_inverse,
        remove_identity_gates,
    )
    from flagquantum.compiler.optimization.one_qubit_optimization import (
        collapse_one_qubit_runs,
    )
    from flagquantum.compiler.optimization.two_qubit_optimization import (
        collapse_two_qubit_blocks,
    )

    angle = torch.tensor(0.25)
    gate = Instruction("rz", (0,), {"theta": angle})
    cx = Instruction("cx", (0, 1))
    source = fq.CircuitIR(2, (gate, cx, gate))
    for transform in (
        remove_identity_gates,
        merge_self_inverse,
        merge_adjacent_rotations,
        collapse_one_qubit_runs,
        collapse_two_qubit_blocks,
    ):
        assert transform(source) is source
    angle.zero_()
    angle.requires_grad_()
    assert remove_identity_gates(source) is source
    angle.requires_grad_(False)
    assert remove_identity_gates(source).instructions == (cx,)
    assert len(source.instructions) == 3


def test_restored_word_rejects_invalid_gates_before_scalar_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.artifacts.artifact_compilation import (
        ArtifactCompilationError,
    )
    from flagquantum.compiler.artifacts.upstream_static_compilation import (
        _prepare_native_topology,
    )

    compiler = _prepare_native_topology(CouplingMap.line(3), ("rz", "sx", "x", "cx"))
    source = fq.CircuitIR(3, (Instruction("x", (0,)),))

    def emit(
        *args: object, **kwargs: object
    ) -> tuple[bytes, list[int], list[int], float]:
        return packed, [0, 1, 2], [0, 1, 2], 0.25

    monkeypatch.setattr(compiler.native, "compile_device_circuit", emit)
    packed = _DEVICE_GATE.pack(ord("C"), 1, 0, 0.0)
    assert compiler._compile_word(source, 19, None)[0] == [Instruction("cx", (1, 0))]
    for tag, a, b, message in (
        ("C", 0, 2, "unsupported edge"),
        ("C", 0, 3, "unsupported edge"),
        ("X", 3, 0, "invalid physical slot"),
    ):
        packed = _DEVICE_GATE.pack(ord(tag), a, b, 0.0)
        with pytest.raises(ArtifactCompilationError, match=message):
            compiler._compile_word(source, 19, None)


def test_restored_cache_hits_keep_output_mappings_independent() -> None:
    source = fq.Circuit(3, dtype=torch.complex128)
    source.ry(0, 0.37).cx(0, 2).rz(1, 0.22)
    target = {
        "coupling_map": CouplingMap.line(3),
        "basis_gates": ("rz", "sx", "x", "cx"),
    }
    first = fq.compile(source, target=target)
    rotation = next(op for op in first if op.name == "rz")
    assert isinstance(rotation.params, dict) and isinstance(rotation.metadata, dict)
    rotation.params["theta"] = 7.0
    rotation.metadata["modified"] = True
    second = fq.compile(source, target=target)
    assert all("modified" not in op.metadata for op in second)
    _assert_exact_word(source.to_ir(), second)


@pytest.mark.parametrize("ring", [False, True])
def test_sparse_finish_matches_sequential_selection(ring: bool) -> None:
    from math import remainder, tau

    edges = [(0, 1), (1, 2), (2, 3)]
    if ring:
        edges.append((3, 0))
    target = rust.prepare_topology(4, edges)
    ops = [
        ("ryy", [0, 2], [0.42]),
        ("rx", [0], [0.31]),
        ("rxx", [0, 2], [-0.7]),
        ("cz", [2, 3], []),
        ("cz", [1, 2], []),
    ]
    base, _, phase = rust.compile_sx_cx_word(4, target, ops, 7, 1, True)
    # Keep the physical input equivalent while changing the search window.
    for padding in (0, 2, 4, 8):
        raw = bytes(base) + _DEVICE_GATE.pack(ord("C"), 0, 1, 0.0) * padding
        candidate = rust.reflected_placement(
            target, ops, 7, 16, (raw, bool(remainder(phase, tau)))
        )
        word, angle = candidate or (raw, phase)
        candidate = rust.resynthesize_schedule(target, bytes(word), angle) or candidate
        word, angle = candidate or (raw, phase)
        if not ring or bytes(word)[::17].count(b"C") >= 10:
            trial = rust.retry_closed_route(
                target, ops, 7, (bytes(word), bool(remainder(angle, tau)))
            )
            candidate = trial or candidate
        assert rust.finish_sparse(target, ops, 7, 16, raw, phase) == candidate


def test_chain_candidates_keep_order_under_contention() -> None:
    from concurrent.futures import ThreadPoolExecutor

    line = rust.prepare_topology(6, [(i, i + 1) for i in range(5)])
    ops = [
        ("rxx", [0, 4], [0.2]),
        ("cx", [4, 1], []),
        ("ryy", [4, 0], [-0.4]),
        ("rz", [1], [0.1]),
        ("cx", [2, 5], []),
    ]
    alternate = [
        (name, wires[::-1] if name in {"rxx", "ryy"} else wires, params)
        for name, wires, params in ops
    ]
    expected = (
        rust.consolidated_routes(line, 17, ops),
        rust.exact_path_word(line, ops),
        rust.compile_sx_cx_word(6, line, alternate, 17, 8, True),
    )
    assert expected[1] is not None
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [
            pool.submit(rust.chain_routes, line, 17, ops, alternate) for _ in range(16)
        ]
        for job in jobs:
            assert job.result() == expected


def test_prepared_reverse_placement_matches_serial_retry() -> None:
    line = rust.prepare_topology(4, [(0, 1), (1, 2), (2, 3)])
    ops = [
        ("ryy", [0, 3], [0.42]),
        ("y", [2], []),
        ("rxx", [2, 0], [-0.23]),
        ("cx", [3, 1], []),
    ]
    bound = (20, 50, 80)
    forward, reverse = rust.placement_pair(line, ops, 13, bound)
    assert forward == rust.restored_placement(line, ops, 13, bound[0], bound[1:])
    assert reverse is not None
    word, _, phase = rust.compile_sx_cx_word(4, line, ops, 13, 1, True)
    baseline = (bytes(word) + _DEVICE_GATE.pack(ord("X"), 0, 0, 0.0) * 32, bool(phase))
    args = (line, ops, 13, bound, baseline, None)
    prepared = (bytes(reverse[0]), reverse[1])
    assert rust.retry_restored(*args, prepared) == rust.retry_restored(*args)


@pytest.mark.parametrize("phase", [False, True])
def test_chain_native_product_order_matches_adapter(phase: bool) -> None:
    from flagquantum.compiler.artifacts.local_target import _reverse_repeated_products

    line = rust.prepare_topology(6, [(i, i + 1) for i in range(5)])
    ops = (
        ("rxx", (0, 4), (0.2,)),
        ("cx", (4, 1), ()),
        ("ryy", (4, 0), (-0.4,)),
        ("rxx", (1, 3), (0.3,)),
        ("phase" if phase else "rz", (2,), (0.1,)),
    )
    alternate = _reverse_repeated_products(ops)
    exact = rust.exact_path_word(line, ops)
    assert (exact is None) == phase
    expected = (
        rust.consolidated_routes(line, 17, ops),
        exact,
        None if phase else rust.compile_sx_cx_word(6, line, alternate, 17, 8, True),
    )
    assert rust.chain_routes(line, 17, ops) == expected
    singleton = ops[2:]
    assert rust.chain_routes(line, 17, singleton) == (
        rust.consolidated_routes(line, 17, singleton),
        rust.exact_path_word(line, singleton),
        None,
    )


def test_long_product_orientations_keep_order_under_contention() -> None:
    from concurrent.futures import ThreadPoolExecutor

    line = rust.prepare_topology(6, [(i, i + 1) for i in range(5)])
    ops = [("ryy", [0, 4], [0.2]), ("cx", [0, 4], [])]
    ops += [("cx", [i % 5, (i + 1) % 5], []) for i in range(22)]
    expected = rust.short_product_routes(line, 17, ops)
    assert len(expected) == 2
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [
            pool.submit(rust.short_product_routes, line, 17, ops) for _ in range(12)
        ]
        for task in tasks:
            assert task.result() == expected


@pytest.mark.parametrize("fixed", [True, False])
def test_manual_search_respects_both_endpoints_and_strict_cost(fixed: bool) -> None:
    edges = [(0, 1), (1, 2)]
    pairs = [(0, 2)] * 64
    path = rust.shorten_manual_route(3, edges, pairs, 3, fixed)
    assert path == ([(1, 2), (1, 2)] if fixed else [(1, 2)])
    assert rust.shorten_manual_route(3, edges, pairs, len(path), fixed) is None
    assert rust.shorten_manual_route(3, edges, pairs + [(0, 2)], 5, fixed) is None
    assert rust.shorten_manual_route(3, edges, [(0, 1)], 2, fixed) == []
    assert rust.shorten_manual_route(7, edges, pairs, 5, fixed) is None
    with pytest.raises(ValueError, match="invalid manual routing interaction"):
        rust.shorten_manual_route(3, edges, [(2, 2)], 4, fixed)
    with pytest.raises(ValueError, match="invalid static coupling edge"):
        rust.shorten_manual_route(3, [(0, 3)], pairs, 4, fixed)


def test_manual_refinement_rejects_a_deeper_shortcut() -> None:
    from flagquantum.compiler.topology import upstream_sabre
    from flagquantum.compiler.topology.routing_strategy import _topology_cost_model

    graph = CouplingMap(4, ((0, 3), (3, 1), (1, 2), (2, 0)))
    source = (
        fq.Circuit(4)
        .ry(1, 0.1)
        .ry(3, 0.2)
        .rx(0, 0.3)
        .ry(0, 0.4)
        .cx(1, 0)
        .cx(3, 1)
        .cx(0, 2)
        .rx(3, 0.5)
        .ry(1, 0.6)
        .ry(0, 0.7)
        .cx(2, 3)
        .cx(0, 1)
        .cx(1, 3)
        .cx(3, 0)
        .ry(1, 0.8)
        .ry(1, 0.9)
        .rx(2, 1.0)
        .cx(0, 1)
    )
    model = _topology_cost_model(graph, 4, "test")
    plan = upstream_sabre._plan_local_manual(source.to_ir(), model, "sabre_layout")
    assert plan is not None
    assert upstream_sabre._planned_depth(plan, graph) <= 11


@pytest.mark.parametrize("fixed", [False, True])
def test_compact_layout_keeps_trial_order_and_full_trace(fixed: bool) -> None:
    from flagquantum.compiler.topology import sabre, upstream_sabre

    graph = CouplingMap.line(5)
    source = fq.Circuit(5).cx(1, 4).h(2).cx(3, 0).cx(1, 2).cx(4, 2).cx(0, 2).to_ir()
    initial = tuple(range(5)) if fixed else sabre.plan_sabre_layout(source, graph)
    expected = sabre.plan_sabre_swaps(source, graph, initial_layout=initial)
    assert upstream_sabre._compact_layout_plan(source, graph, fixed) == expected


def test_manual_layout_declines_incomplete_search() -> None:
    streams = (b"", b"", b"")
    assert rust.manual_layout_trials(3, [(0, 1)], [(0, 2)], streams, 5) is None
    edges = [(0, 1), (1, 2)]
    assert rust.manual_layout_trials(3, edges, [(0, 2)], streams, 5) is None
    assert rust.manual_layout_trials(3, edges, [(0, 2)] * 65, streams, 5) is None
    with pytest.raises(ValueError, match="invalid manual layout operands"):
        rust.manual_layout_trials(3, edges, [(1, 1)], streams, 5)
    assert rust.manual_frontier(3, edges, [(0, 2)] * 33, False, 2, 4) is None
    assert rust.manual_frontier(3, edges, [(0, 2)] * 2, True, 2, 3) is None


def test_reverse_frontier_retimes_local_gates_and_restores_output() -> None:
    from flagquantum.compiler.topology import upstream_sabre
    from flagquantum.compiler.topology.routing_strategy import _topology_cost_model
    from flagquantum.compiler.topology.sabre import plan_restore_swaps

    graph = CouplingMap(6, ((0, 3), (3, 4), (2, 4), (1, 2), (1, 5), (0, 5)))
    source = (
        fq.Circuit(6)
        .h(3)
        .cx(1, 2)
        .cx(3, 5)
        .h(3)
        .cx(2, 5)
        .h(5)
        .h(3)
        .cx(4, 0)
        .cx(2, 1)
        .cx(0, 2)
        .h(3)
        .h(5)
        .to_ir()
    )
    model = _topology_cost_model(graph, 6, "test")
    plan = upstream_sabre._plan_local_manual(source, model, "sabre_layout")
    assert plan is not None
    assert len(plan.swaps) + len(plan_restore_swaps(plan, graph)) <= 3
    assert upstream_sabre._planned_depth(plan, graph) <= 9
    assert sorted(plan.sequence) == list(range(len(source)))


def test_numeric_gate_list_uses_requested_device_slots() -> None:
    target = LocalTarget(
        3,
        ((0, 1), (1, 0), (1, 2), (2, 1)),
        ("rz", "sx", "x", "cx"),
        link_errors=None,
        optimization_level=2,
    )
    gates, start, end, phase = target.compile(
        [("rz", [0], [0.3]), ("cx", [0, 1], [])], 19, 2, [2, 1]
    )
    assert start == end == [2, 1]
    assert gates == [("rz", [2], [0.3]), ("cx", [2, 1], [])]
    assert phase == pytest.approx(0.0)
    for op in [("cx", [0, 0], []), ("rz", [0], [float("nan")]), ("x", [2], [])]:
        with pytest.raises(ValueError):
            target.compile([op], 19, 2)
    with pytest.raises(ValueError):
        target.compile([], 19, 2, [1, 1])


def test_targetless_tags_keep_wire_format_order() -> None:
    tags = rust.targetless_gate_names()
    assert len(set(tags)) == len(tags) == 52
    assert (tags[0], tags[22], tags[29], tags[-1]) == (
        "global_phase",
        "cx",
        "cp",
        "rcccx",
    )


def test_wide_manual_frontier_validates_search_limits() -> None:
    edges = [(i, i + 1) for i in range(7)]
    result = rust.manual_frontier(8, edges, [(0, 2), (0, 2)], False, 24, 6)
    assert result is not None and len(result[0]) == 1
    assert rust.manual_frontier(8, edges, [(0, 2)] * 2, False, 33, 6) is None
    assert rust.manual_frontier(11, edges, [(0, 2)] * 2, False, 2, 6) is None


def test_reverse_replay_moves_interaction_across_swap() -> None:
    from flagquantum.compiler.topology import upstream_sabre
    from flagquantum.compiler.topology.routing_strategy import _topology_cost_model
    from flagquantum.compiler.topology.sabre import plan_restore_swaps

    graph = CouplingMap(6, ((2, 3), (2, 4), (4, 5), (0, 5), (0, 1)))
    source = (
        fq.Circuit(6)
        .cx(5, 3)
        .h(1)
        .cx(5, 0)
        .cx(0, 1)
        .cx(0, 5)
        .h(0)
        .h(2)
        .h(0)
        .h(3)
        .h(0)
        .h(0)
        .cx(1, 4)
        .to_ir()
    )
    plan = upstream_sabre._plan_local_manual(
        source, _topology_cost_model(graph, 6, "test"), "sabre_layout"
    )
    assert plan is not None
    assert len(plan.swaps) + len(plan_restore_swaps(plan, graph)) <= 4
    assert upstream_sabre._planned_depth(plan, graph) <= 9
    assert sorted(plan.sequence) == list(range(len(source)))


def test_wide_fixed_route_can_defer_a_ready_pair() -> None:
    from flagquantum.compiler.topology import upstream_sabre
    from flagquantum.compiler.topology.routing_strategy import _topology_cost_model
    from flagquantum.compiler.topology.sabre import plan_restore_swaps

    graph = CouplingMap(7, ((0, 6), (3, 6), (1, 3), (3, 4), (2, 4), (5, 6)))
    source = (
        fq.Circuit(7).cx(1, 4).cx(3, 4).h(1).h(0).h(2).h(3).cx(0, 2).cx(3, 4).to_ir()
    )
    plan = upstream_sabre._plan_local_manual(
        source, _topology_cost_model(graph, 7, "test"), "sabre"
    )
    assert plan is not None
    assert len(plan.swaps) + len(plan_restore_swaps(plan, graph)) == 6
    assert upstream_sabre._planned_depth(plan, graph) <= 8


@pytest.mark.parametrize("width", [9, 10])
def test_manual_frontier_uses_full_wide_layout(width: int) -> None:
    edges = [(i, i + 1) for i in range(width - 1)]
    ops = [(0, width - 1), (width - 1,), (width - 1, 0)]
    result = rust.manual_frontier(width, edges, ops, True, 32, 32)
    assert result is not None
    path, _ = result
    assert len(path) == 2 * (width - 2)
    slots = list(range(width))
    for a, b in path:
        assert (a, b) in edges
        slots[a], slots[b] = slots[b], slots[a]
    assert slots == list(range(width))
