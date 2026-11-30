"""Compose the actual LP14 dependency channels on a closed target subspace."""

from math import sqrt

import numpy as np
import pytest

from flagquantum.algorithms.primitives.luis_perina_state import (
    luis_perina_state_inverse_program,
    luis_perina_state_program,
)
from flagquantum.compiler.registers.phase.textbook_qft_component import (
    textbook_qft_program,
)
from flagquantum.core.ir import Instruction
from flagquantum.core.ir.program import ProgramRecord
from flagquantum.ecosystem._hubbard_walk_component_library import (
    capture_hubbard_walk_context,
)
from tests.unit.test_sparse_chemistry_prepare import _branch
from tests.unit.test_sparse_chemistry_prepare_component import bind_used_workspace

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def _channel(
    record: ProgramRecord, initial: dict[int, complex], outcome: int
) -> dict[int, complex]:
    bound, width = bind_used_workspace(record, allow_workspace_outputs=True)
    total = bound.circuit.n_wires
    gates = tuple(
        gate
        for operation in bound.circuit.instructions
        for gate in (
            (
                Instruction("cx", operation.wires),
                Instruction("cx", tuple(reversed(operation.wires))),
                Instruction("cx", operation.wires),
            )
            if operation.name == "swap"
            else (operation,)
        )
    )
    measurements = sum(g.name == "measure" for g in gates)
    state = _branch(
        gates,
        total,
        (outcome,) * measurements,
        {key << (total - width): value for key, value in initial.items()},
        normalize_measurements=True,
    )
    wires = tuple(wire for word in bound.outputs for wire in word)
    output_mask = sum(1 << (total - wire - 1) for wire in wires)
    assert sum(abs(v) ** 2 for k, v in state.items() if k & ~output_mask) < 1e-20
    return {
        sum(
            ((key >> (total - wire - 1)) & 1) << (len(wires) - i - 1)
            for i, wire in enumerate(wires)
        ): value
        for key, value in state.items()
        if abs(value) > 1e-12
    }


def test_actual_lp14_closed_target_channel_and_exact_window_recovery() -> None:
    from qualtran.bloqs.phase_estimation.lp_resource_state_test import (
        get_resource_state,
    )
    from qualtran.bloqs.phase_estimation.qubitization_qpe import (
        _qubitization_qpe_hubbard_model_small,
    )

    source = _qubitization_qpe_hubbard_model_small.make()
    assert source.m_bits == 14
    context = capture_hubbard_walk_context(source.walk, retain_signal_junk=True)
    assert context.positive_reflection_pair is not None
    targets = {0: complex(1 / sqrt(6)), 1: 1j / sqrt(3), 3: complex(-1 / sqrt(2))}
    for outcome in (0, 1):
        for record in context.pair():
            actual = _channel(record, targets, outcome)
            assert actual == pytest.approx(
                {key: -value for key, value in targets.items()}, abs=3e-10
            )
        for control in (0, 1):
            for record in context.pair(controlled=True):
                initial = {(control << 18) | k: v for k, v in targets.items()}
                actual = _channel(record, initial, outcome)
                sign = -1 if control else 1
                assert actual == pytest.approx(
                    {key: sign * value for key, value in initial.items()}, abs=3e-10
                )
            # Reflection excludes target qubits. Its three retained signal
            # columns match those in the full target words above.
            reflection_input = {(control << 10) | k: v for k, v in targets.items()}
            for record in context.positive_reflection_pair:
                actual = _channel(record, reflection_input, outcome)
                assert actual == pytest.approx(
                    {key: sign * value for key, value in reflection_input.items()},
                    abs=3e-10,
                )

    # Every even power of this invariant -1 walk channel is identity. Each
    # source zero-controlled reflection pair cancels in both control sectors.
    # Thus the complete root acts on the phase word by its low-bit sign and
    # Fourier body, preserving the entire coherent target state.
    window = _channel(luis_perina_state_program(14), {0: 1 + 0j}, 0)
    assert (
        max(
            abs(window.get(k, 0) - value)
            for k, value in enumerate(get_resource_state(14))
        )
        < 1e-10
    )
    signed = {key: -value if key & 1 else value for key, value in window.items()}
    output = _channel(textbook_qft_program(14, adjoint=True), signed, 0)
    expected = np.fft.fft(np.array([signed.get(k, 0) for k in range(1 << 14)]))
    expected /= sqrt(1 << 14)
    assert max(abs(output.get(k, 0) - v) for k, v in enumerate(expected)) < 1e-9
    assert sum(abs(v) ** 2 for v in output.values()) == pytest.approx(1, abs=1e-10)
    restored = _channel(textbook_qft_program(14), output, 1)
    restored = {key: -v if key & 1 else v for key, v in restored.items()}
    final = _channel(luis_perina_state_inverse_program(14), restored, 1)
    assert final == pytest.approx({0: 1 + 0j}, abs=1e-9)
