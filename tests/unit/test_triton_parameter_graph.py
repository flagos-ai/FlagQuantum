"""Parameter refresh invariants for the local Triton executor."""

import pytest
import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.runtime.executors.statevector.triton_parameter_graph import (
    prepare_parameter_graph,
)
from flagquantum.simulation.statevector import triton_cut as cut
from flagquantum.simulation.statevector import triton_layers as layers
from flagquantum.simulation.statevector.triton_binding import (
    bind_factors,
    matrix_binder,
    parameter_slots,
)
from flagquantum.simulation.statevector.triton_bound_layers import _phase_layer, _prefix

pytestmark = pytest.mark.unit
CPU = torch.device("cpu")


@pytest.mark.parametrize("split", [0, 2, 3])
def test_dynamic_binding_matches_scalar_lowering(split):
    np = pytest.importorskip("numpy")
    program = CircuitIR(
        5,
        (
            Instruction("u3", (1,), {"lbd": 0.2, "phi": 0.4, "theta": 0.9}),
            Instruction("ry", (1,), {"theta": 0.1}),
            Instruction("h", (3,)),
            Instruction("rxx", (1, 3), {"theta": -0.1}),
            Instruction("rz", (0,), {"theta": 0.3}),
            Instruction("cphase", (4, 0), {"theta": -0.6}),
            Instruction("cx", (3, 0)),
            Instruction("rzz", (0, 3), {"theta": -0.3}),
            Instruction("rx", (3,), {"theta": 0.19}),
            Instruction("rx", (1,), {"theta": 0.2}),
        ),
    )
    slots = parameter_slots(program)
    assert slots[:3] == ((0, "theta"), (0, "phi"), (0, "lbd"))
    bind = matrix_binder(program, slots, CPU)
    structure = tuple((i.name, i.wires) for i in program.instructions)
    plan = cut._layout(5, structure, split, 2)
    for shift in (0.0, 0.12, -0.35):
        values = torch.tensor(
            [program.instructions[i].params[k] + shift for i, k in slots]
        )
        ops = bind(values)
        word = tuple(
            (i.name, i.wires, tuple((k, v + shift) for k, v in i.params.items()))
            for i in program.instructions
        )
        for op, gate in zip(ops, word, strict=True):
            np.testing.assert_allclose(op.numpy(), layers._matrix(gate), atol=1e-6)
        bound = bind_factors(
            plan,
            tuple(i.name for i in program.instructions),
            ops,
            torch.eye(2, dtype=torch.complex64),
        )
        steps, packed = cut._lower(5, word, split, 2)
        for step in steps:
            for offset in range(step.offset, step.offset + 1 + int(step.branch)):
                actual = bound[offset].flatten().numpy()
                np.testing.assert_allclose(
                    actual, packed[offset, : actual.size], atol=1e-6
                )


def test_dynamic_parity_refresh():
    np = pytest.importorskip("numpy")
    edges = [(i, j) for i in range(5) for j in range(i)] + [(0, 7), (9, 6)]
    payload = _phase_layer(10, list(enumerate(edges)), CPU)
    assert payload is not None
    for angle in (0.9, -0.5):
        word = tuple(
            ("rzz", pair, (("theta", angle / (i + 1)),)) for i, pair in enumerate(edges)
        )
        actual = payload([torch.from_numpy(m) for m in layers._operators(word)])
        np.testing.assert_allclose(
            actual.numpy(), layers._parity_terms(10, word), atol=1e-6
        )


def test_shared_control_prefix_respects_projection_limit():
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    items = tuple(
        i
        for _ in range(9)
        for i in (
            Instruction("ry", (2,), {"theta": 0.2}),
            Instruction("cx", (2, 3)),
            Instruction("rx", (1,), {"theta": -0.8}),
            Instruction("cz", (1, 2)),
        )
    )
    stop, execute = _prefix(items, 2, 5, CPU)
    word = tuple((i.name, i.wires, tuple(i.params.items())) for i in items)
    expected_stop, left, right = layers._fanout_prefix(5, word, 2)
    assert stop == expected_stop < len(items)
    torch.testing.assert_close(
        execute(
            [torch.tensor(m, dtype=torch.complex64) for m in layers._operators(word)]
        ),
        (left.T @ right).reshape(1, -1),
        atol=1e-6,
        rtol=1e-5,
    )


def test_invalid_graph_inputs():
    with pytest.raises(ValueError, match="No dynamic"):
        parameter_slots(CircuitIR(2, (Instruction("h", (0,)),)))
    with pytest.raises(ValueError, match="Unsupported"):
        parameter_slots(
            CircuitIR(
                2,
                (
                    Instruction(
                        "rx", (0,), {"theta": torch.tensor(0.1, requires_grad=True)}
                    ),
                ),
            )
        )
    with pytest.raises(ValueError, match="CUDA program"):
        prepare_parameter_graph(CircuitIR(2, ()), "cpu")


@pytest.mark.gpu
def test_parameter_graph_replay_across_streams():
    from flagquantum.runtime.executors.statevector.triton_local import (
        execute_local_triton,
    )
    from flagquantum.runtime.executors.statevector.triton_parameter_graph import (
        parameter_graph_profile,
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    profile = parameter_graph_profile(device, 25)
    if profile is None or not profile.full_factors:
        pytest.skip("Calibrated parameter graph profile required")

    def program(angle):
        return CircuitIR(
            25,
            tuple(Instruction("ry", (w,), {"theta": angle}) for w in range(25))
            + tuple(Instruction("cx", (w, w + 1)) for w in range(0, 24, 2)),
        )

    runner = prepare_parameter_graph(program(0.0), str(device))
    values = torch.zeros(len(runner.slots), device=device)
    with pytest.raises(ValueError):
        runner.replay(values[:-1])
    with pytest.raises(ValueError):
        runner.replay(values.clone().requires_grad_())
    with pytest.raises(ValueError, match="slot"):
        runner.replay_scalars((0.0,))
    first = runner.replay(values)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        host_result = runner.replay_scalars((0.35,) * len(runner.slots))
        second = runner.replay(torch.full_like(values, 0.35))
    torch.cuda.current_stream(device).wait_stream(stream)
    expected = execute_local_triton(
        program(0.35), device=str(device), precision="complex64"
    )
    assert torch.linalg.vector_norm(second - expected).item() < 1e-4
    torch.testing.assert_close(host_result, second)
    retained = runner.replay_scalars((0.0,) * len(runner.slots))
    assert len({t.data_ptr() for t in (first, host_result, second, retained)}) == 4
    torch.testing.assert_close(retained, first)
    torch.testing.assert_close(host_result, expected, atol=1e-6, rtol=1e-5)
    assert first[0, 0].item() == 1 and torch.count_nonzero(first).item() == 1


def _ring(depth, shift=0.0):
    wires = tuple((7 * i) % 25 for i in range(25))
    items = [Instruction("h", (w,)) for w in wires]
    for j in range(depth):
        items.extend(
            Instruction("rzz", (w, wires[(i + 1) % 25]), {"theta": shift + 0.01 * i})
            for i, w in enumerate(wires)
        )
        items.extend(
            Instruction("rx", (w,), {"theta": 0.13 * j - shift}) for w in wires
        )
    return CircuitIR(25, tuple(items))


@pytest.mark.parametrize("depth", [3, 6])
def test_phase_cut_budget(monkeypatch, depth):
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    from flagquantum.simulation.statevector import triton_bound_layers as bound

    program = _ring(depth)
    groups = layers._parity_groups(
        25, tuple(i.wires for i in program.instructions[25:])
    )

    def lower(subprogram, device, *, partition):
        positions = partition.positions or tuple(range(25))
        assert (
            sum(
                (positions[i.wires[0]] < partition.split)
                != (positions[i.wires[1]] < partition.split)
                for i in subprogram.instructions
                if len(i.wires) == 2
            )
            <= partition.limit
        )
        return lambda ops: ops

    monkeypatch.setattr(bound, "factor_evolution", lower)
    stop, evolve = bound._compact_prefix(program, groups, CPU)
    assert evolve is not None and stop > 0
    assert (stop == len(groups)) == (depth == 3)
    expected = list(range(25)) + [
        25 + i for _, indices in groups[:stop] for i in indices
    ]
    assert evolve(list(range(len(program.instructions)))) == expected
    assert (cut._choose_split(program.instructions, 25) is not None) == (depth == 3)
    cut._phase_prefix.cache_clear()
    monkeypatch.setattr(cut, "_graph_partition", lambda *_: None)
    assert bound._compact_prefix(program, groups, CPU) == (0, None)
    cut._phase_prefix.cache_clear()


@pytest.mark.gpu
def test_phase_prefix_and_suffix_rebind():
    from flagquantum.runtime.executors.statevector.triton_local import (
        execute_local_triton,
    )
    from flagquantum.runtime.executors.statevector.triton_parameter_graph import (
        parameter_graph_profile,
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    profile = parameter_graph_profile(device, 25)
    if profile is None or not profile.full_factors:
        pytest.skip("Calibrated parameter graph profile required")
    runner = prepare_parameter_graph(_ring(6), str(device))
    for shift in (0.12, -0.21):
        program = _ring(6, shift)
        values = torch.tensor(
            [program.instructions[i].params[k] for i, k in runner.slots],
            dtype=torch.float32,
            device=device,
        )
        expected = execute_local_triton(
            program, device=str(device), precision="complex64"
        )
        assert torch.linalg.vector_norm(runner.replay(values) - expected).item() < 1e-4


@pytest.mark.gpu
def test_graph_failure_restores_nondefault_caller_stream(monkeypatch):
    from flagquantum.compute.local.pytorch import CUDAGraphReplay

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    caller = torch.cuda.Stream()
    private = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    capture = CUDAGraphReplay(graph, private, torch.empty(1, device="cuda"))

    def fail(_graph):
        assert torch.cuda.current_stream() == private
        raise RuntimeError("test launch failed")

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", fail)
    with torch.cuda.stream(caller):
        with pytest.raises(RuntimeError, match="test launch failed"):
            capture.replay()
        assert torch.cuda.current_stream() == caller
