"""Plan-boundary checks for automatic parameter graph admission."""

from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.runtime.executors.statevector.graphs import adaptive as auto

pytestmark = pytest.mark.unit
DEVICE = torch.device("cuda:0")


def _circuit(angle, wire=0):
    return CircuitIR(
        25,
        (Instruction("ry", (wire,), {"theta": angle}),)
        + tuple(Instruction("cx", (i % 24, i % 24 + 1)) for i in range(32)),
    )


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.setattr(auto, "_history", OrderedDict())
    monkeypatch.setattr(
        auto, "parameter_graph_profile", lambda *_: SimpleNamespace(full_factors=True)
    )
    monkeypatch.setattr(auto, "cuda_stream_is_capturing", lambda _: False)
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "highest")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (16 << 30, 32 << 30))
    monkeypatch.setattr(
        auto.aot, "wide_matrix_aot_functions", lambda *_: {"matrix1": 1}
    )
    monkeypatch.setattr(auto.aot, "matrix_context", lambda _: 42)
    monkeypatch.setattr(
        auto.aot, "matrix_replay_allowed", lambda _, context: context == 42
    )
    prepare = Mock()
    monkeypatch.setattr(auto, "prepare_parameter_graph", prepare)
    return prepare


def test_identical_values_and_distinct_wiring_do_not_trigger_capture(policy):
    eager = Mock(return_value="eager")
    for wire in range(20):
        for _ in range(8):
            assert (
                auto.run_adaptive(_circuit(0.1, wire), "cuda:0", None, eager) == "eager"
            )
    assert len(auto._history) == auto._MAX_HISTORY
    assert all(e.changes == 0 for e in auto._history.values())
    policy.assert_not_called()


def test_bound_angles_preserve_autograd_and_limit(policy):
    cpu = torch.tensor(0.125)
    assert auto._scalar_program(_circuit(cpu)).instructions[0].params["theta"] == 0.125
    assert auto._scalar_program(_circuit(cpu.requires_grad_())) is None
    program = _circuit(0.125)
    assert (
        auto.run_adaptive(program, "cuda:0", auto._budget(25) - 1, lambda p: p)
        is program
    )
    assert not auto._history
    policy.assert_not_called()


def test_quick_eager_steps_extend_capture_horizon():
    fast = auto._Stream(0, eager_ms=[0.1, 0.2, 0.1])
    regular = auto._Stream(0, eager_ms=[10, 9, 11])
    assert not any(fast.ready(auto._COSTS[25]) for _ in range(20))
    assert not any(regular.ready(auto._COSTS[25]) for _ in range(5))
    assert regular.ready(auto._COSTS[25])


def test_memory_pressure_releases_graph_and_skips_capture(policy, monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (1, 32 << 30))
    entry = auto._Stream(0, changes=20, graph=Mock())
    for _ in range(2):
        assert not auto._admit(entry, _circuit(0.1), DEVICE)
        assert entry.graph is None and entry.changes == 0
    policy.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        ValueError("missing kernel"),
        auto.CaptureDeclinedError(),
        torch.cuda.OutOfMemoryError(),
    ],
)
def test_capture_refusal_is_not_retried(policy, error):
    policy.side_effect = error
    entry = auto._Stream(0, changes=20)
    for i in range(2):
        assert (
            auto._execute(entry, _circuit(0.1), DEVICE, (float(i),), lambda _: "ok")
            == "ok"
        )
    assert entry.declined
    policy.assert_called_once()


def test_unknown_cuda_error_propagates(policy):
    policy.side_effect = RuntimeError("failed to end capture")
    with pytest.raises(RuntimeError, match="failed to end"):
        auto._admit(auto._Stream(0), _circuit(0.1), DEVICE)


def test_nonblocking_slow_replay_retires_graph():
    start = Mock()
    end = Mock()
    end.query.side_effect = [False, True]
    start.elapsed_time.return_value = 4.5
    entry = auto._Stream(
        0,
        graph=Mock(),
        eager_ms=[2.0, 2.0, 10.0],
        replay_ms=[3.0, 1.0],
        pending=(start, end, True),
    )
    entry.collect()
    start.elapsed_time.assert_not_called()
    entry.collect()
    assert entry.declined and entry.graph is None


def test_graph_count_is_bounded(policy):
    for i in range(3):
        entry = auto._Stream(i, last_seen=i * 20)
        auto._history[(DEVICE, 25, None, (("ry", (i,), ("theta",)),))] = entry
        assert auto._admit(entry, _circuit(0.1, i), DEVICE)
    assert [s.graph is not None for s in auto._history.values()] == [False, True, True]


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("width", [22, 25])
def test_public_plan_replays_changing_named_parameters(monkeypatch, width):
    import flagquantum as fq

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    profile = auto.parameter_graph_profile(DEVICE, width)
    if (
        profile is None
        or not profile.full_factors
        or auto.aot.wide_matrix_aot_functions(
            DEVICE, ("matrix1", "matrix2", "factor-quad")
        )
        is None
    ):
        pytest.skip("Requires calibrated precompiled kernels")
    monkeypatch.setattr(auto, "_history", OrderedDict())
    monkeypatch.setattr(auto, "_COSTS", {25: (0.0, 1.0)})
    monkeypatch.setattr(auto, "_AMPERE_COSTS", {width: (0.0, 1.0)})
    c = fq.Circuit(width, dtype=torch.complex64)
    c.ry(0, fq.Parameter("angle"))
    for i in range(32):
        c.cx(i % (width - 1), i % (width - 1) + 1)
    options = fq.ExecutionOptions(
        backend="triton", device="cuda:0", require_gradients=False
    )
    initial = fq.run(c, options=options, inputs={"angle": 0.0})
    with torch.no_grad():
        from flagquantum.runtime._runtime_inputs import _BindingTemplate

        for angle in (0.5, 0.8, -0.32):
            if angle == 0.8:
                monkeypatch.setattr(
                    _BindingTemplate,
                    "bind",
                    lambda *args: pytest.fail("active graph should use slots"),
                )
            state = fq.run(initial.plan, inputs={"angle": angle}).statevector()
            assert state[0, 0].real.item() == pytest.approx(
                torch.cos(torch.tensor(angle / 2)).item(), abs=2e-6
            )
    assert next(iter(auto._history.values())).graph is not None
    assert initial.statevector()[0, 0].item() == 1


def test_alternating_active_graphs_do_not_recapture(policy):
    for i in range(2):
        key = (DEVICE, 25, None, (("ry", (i,), ("theta",)),))
        auto._history[key] = auto._Stream(i, graph=Mock(), last_seen=10 + i)
    assert not auto._admit(auto._Stream(3, last_seen=12), _circuit(0.2), DEVICE)
    policy.assert_not_called()


def test_ordinary_replay_in_outer_capture_skips_policy(policy, monkeypatch):
    monkeypatch.setattr(auto, "cuda_stream_is_capturing", lambda _: True)
    program = _circuit(0.1)
    assert auto.run_adaptive(program, "cuda:0", None, lambda p: p) is program
    assert not auto._history
    policy.assert_not_called()


@pytest.mark.parametrize("width", range(22, 28))
def test_ampere_capture_requires_observed_changes(width):
    setup, saving = auto._AMPERE_COSTS[width]
    stream = auto._Stream(0)
    assert setup > saving > 0
    while (stream.changes + 1) * saving < setup:
        assert not stream.ready((setup, saving))
    assert stream.ready((setup, saving))


def test_graph_profile_preserves_hopper_limits(monkeypatch):
    from flagquantum.runtime.executors.statevector.graphs import parameters as graph

    profile = SimpleNamespace(full_factors=True)
    monkeypatch.setattr(graph, "cuda_wide_matrix_costs", lambda *_: profile)
    monkeypatch.setattr(graph, "cuda_ampere_factor_costs", lambda *_: None)
    assert graph.parameter_graph_profile(DEVICE, 24) is None
    assert graph.parameter_graph_profile(DEVICE, 25) is profile
    assert graph.parameter_graph_profile(DEVICE, 28) is None
    monkeypatch.setattr(graph, "cuda_wide_matrix_costs", lambda *_: None)
    assert graph.parameter_graph_profile(DEVICE, 25) is None
    monkeypatch.setattr(graph, "cuda_ampere_factor_costs", lambda *_: profile)
    assert graph.parameter_graph_profile(DEVICE, 22) is profile
    assert graph.parameter_graph_profile(DEVICE, 21) is None
    profile.full_factors = False
    assert graph.parameter_graph_profile(DEVICE, 25) is None


def test_short_capture_amortizes_setup_and_rechecks_kernels(policy, monkeypatch):
    program = CircuitIR(
        2, (Instruction("ry", (0,), {"theta": 0.1}), Instruction("cx", (0, 1)))
    )
    entry = auto._Stream(0)
    for _ in range(399):
        assert not entry.ready(auto._SHORT_MATRIX_COST)
    assert entry.ready(auto._SHORT_MATRIX_COST)
    check = Mock(return_value={1: 1, 2: 2})
    monkeypatch.setattr(auto.aot, "small_matrix_aot_functions", check)
    assert auto._admit(entry, program, DEVICE)
    assert auto._admit(entry, program, DEVICE)
    denied = Mock(return_value=False)
    monkeypatch.setattr(auto.aot, "matrix_replay_allowed", denied)
    assert not auto._admit(entry, program, DEVICE)
    denied.assert_called_once_with(DEVICE, 42)
    check.assert_called_once_with(DEVICE, (1, 2))
    policy.assert_called_once()


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("width", [2, 16])
def test_short_named_graph_rebinds_all_slots(monkeypatch, width):
    import flagquantum as fq

    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_name(DEVICE) != "NVIDIA A100-SXM4-40GB"
    ):
        pytest.skip("Requires the A100 short matrix profile")
    if auto.aot.small_matrix_aot_functions(DEVICE, (1, 2)) is None:
        pytest.skip("Requires the precompiled small matrix kernels")
    monkeypatch.setattr(auto, "_history", OrderedDict())
    monkeypatch.setattr(auto, "_SHORT_MATRIX_COST", (0.0, 1.0))
    x, y = fq.Parameter("x"), fq.Parameter("y")
    c = fq.Circuit(width, dtype=torch.complex64).ry(0, x).cx(0, width - 1)
    c.rz(width - 1, y).rx(0, x)
    options = fq.ExecutionOptions(
        backend="triton", device="cuda:0", require_gradients=False
    )
    angles = [{"x": 0.1 + i * 0.11, "y": -0.3 + i * 0.2} for i in range(6)]
    with torch.no_grad():
        first = fq.run(c, options=options, inputs=angles[0])
        plan = fq.ExecutionPlan.from_json(first.plan.to_json())
        outputs = [fq.run(plan, inputs=v).statevector() for v in angles[1:]]
        assert next(iter(auto._history.values())).graph is not None
        # Force independent eager execution and check retained outputs after all replays.
        monkeypatch.setattr(auto, "_target", lambda *_: None)
        for values, actual in zip(angles, [first.statevector(), *outputs], strict=True):
            expected = fq.run(plan, inputs=values).statevector()
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def test_short_graph_polls_again_and_releases_under_pressure(policy, monkeypatch):
    program = CircuitIR(2, (Instruction("ry", (0,), {"theta": 0.1}),))
    entry = auto._Stream(0)
    memory = Mock(side_effect=[(16 << 30, 32 << 30), (0, 32 << 30)])
    monkeypatch.setattr(torch.cuda, "mem_get_info", memory)
    monkeypatch.setattr(auto.aot, "small_matrix_aot_functions", lambda *_: {1: 1})
    for _ in range(32):
        assert auto._admit(entry, program, DEVICE)
    memory.assert_called_once_with(DEVICE)
    assert not auto._admit(entry, program, DEVICE)
    assert entry.graph is None and entry.memory_poll == 0
    policy.assert_called_once()


def test_named_replay_shares_graph_but_not_names_or_literals(policy, monkeypatch):
    from flagquantum.core.parameters import Parameter

    def program(name, constant):
        return CircuitIR(
            25,
            (
                Instruction("ry", (0,), {"theta": Parameter(name)}),
                Instruction("rz", (1,), {"theta": constant}),
                Instruction("ry", (2,), {"theta": Parameter(name)}),
            ),
        )

    left, right = program("x", 0.25), program("y", -0.5)
    key = auto._key(left, DEVICE)
    assert key == auto._key(right, DEVICE)
    a, b = auto.NamedReplay(key[-1]), auto.NamedReplay(key[-1])
    graph = Mock()
    entry = auto._Stream(
        0,
        slots=((0, "theta"), (1, "theta"), (2, "theta")),
        graph=graph,
        replay_ms=[1.0] * 3,
    )
    auto._history[key] = entry
    a(left, "cuda:0", None, {"x": torch.tensor(0.125)})
    graph.replay_scalars.assert_called_once_with((0.125, 0.25, 0.125))
    b(right, "cuda:0", None, {"y": 0.75})
    graph.replay_scalars.assert_called_with((0.75, -0.5, 0.75))
    a(left, "cuda:0", None, {"x": 0.375})
    graph.replay_scalars.assert_called_with((0.375, 0.25, 0.375))
    with monkeypatch.context() as env:
        env.setenv("FQ_TRITON_AOT_DIRECTORY", "other-artifacts")
        assert a(left, "cuda:0", None, {"x": 0.5}) is None
    entry.release()
    assert a(left, "cuda:0", None, {"x": 0.5}) is None
    assert graph.replay_scalars.call_count == 3


def test_short_graph_declines_missing_capture_context(policy, monkeypatch):
    program = CircuitIR(2, (Instruction("ry", (0,), {"theta": 0.1}),))
    entry = auto._Stream(0)
    monkeypatch.setattr(auto.aot, "small_matrix_aot_functions", lambda *_: {1: 1})
    monkeypatch.setattr(auto.aot, "matrix_context", lambda _: None)
    assert not auto._admit(entry, program, DEVICE)
    assert entry.graph is None and entry.declined
