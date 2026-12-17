"""Plan-boundary checks for automatic parameter graph admission."""

from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.runtime.executors.statevector import triton_auto_graph as auto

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
        auto, "cuda_wide_matrix_costs", lambda *_: SimpleNamespace(full_factors=True)
    )
    monkeypatch.setattr(auto, "cuda_stream_is_capturing", lambda _: False)
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "highest")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (16 << 30, 32 << 30))
    monkeypatch.setattr(
        auto.aot, "wide_matrix_aot_functions", lambda *_: {"matrix1": 1}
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
    assert not any(fast.ready(25) for _ in range(20))
    assert not any(regular.ready(25) for _ in range(5))
    assert regular.ready(25)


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
def test_public_plan_replays_changing_named_parameters(monkeypatch):
    import flagquantum as fq

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    profile = auto.cuda_wide_matrix_costs(DEVICE, 25)
    if (
        profile is None
        or not profile.full_factors
        or auto.aot.wide_matrix_aot_functions(
            DEVICE, ("matrix1", "matrix2", "factor-quad")
        )
        is None
    ):
        pytest.skip("Requires matching H800 precompiled kernels")
    monkeypatch.setattr(auto, "_history", OrderedDict())
    monkeypatch.setattr(auto, "_COSTS", {25: (0.0, 1.0)})
    c = fq.Circuit(25, dtype=torch.complex64)
    c.ry(0, fq.Parameter("angle"))
    for i in range(32):
        c.cx(i % 24, i % 24 + 1)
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
