"""Controlled directional predicate outputs retain the original prefix image."""

from collections import Counter
from itertools import product

from tests._reference_dependencies import unavailable_reference

try:
    import numpy as np
except ModuleNotFoundError as _reference_import_error:
    unavailable_reference(_reference_import_error)

import pytest
import torch

from flagquantum.compiler.registers.control.control_predicate import ControlRegister
from flagquantum.compiler.registers.control.controlled_predicate_component import (
    positive_controlled_predicate_program,
)
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir.program.register_types import (
    quantum_bit_type,
    unsigned_register_type,
)
from flagquantum.core.ir.program.registers import Register
from tests.unit.measurement_certificate import certify_erasure_histories
from tests.unit.measurement_checks import forced_branch

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("activation", ((0, 1), (1, 0, 1)))
@pytest.mark.parametrize("external_count", (1, 2))
@pytest.mark.parametrize("packed", (False, True))
def test_controlled_prefix_image_matches_original_classical_outputs_and_all_histories(
    activation: tuple[int, ...], external_count: int, packed: bool
) -> None:
    from qualtran import CtrlSpec, QUInt
    from qualtran.bloqs.mcmt.ctrl_spec_and import CtrlSpecAnd

    count = len(activation)
    encoded = sum(bit << (count - i - 1) for i, bit in enumerate(activation))
    original = CtrlSpecAnd(
        CtrlSpec(qdtypes=QUInt(count), cvs=encoded)
        if packed
        else CtrlSpec(cvs=np.array(activation))
    )
    record = positive_controlled_predicate_program(
        (
            (
                Register("ctrl_0", unsigned_register_type(count))
                if packed
                else Register("ctrl_0", quantum_bit_type(), (count,))
            ),
        ),
        (
            (
                ControlRegister(count, (encoded,))
                if packed
                else ControlRegister(1, activation)
            ),
        ),
        control_count=external_count,
    )
    logical = count + external_count
    inputs = (
        (
            tuple((i,) for i in range(external_count))
            + (tuple(range(external_count, logical)),)
        )
        if packed
        else tuple((i,) for i in range(logical))
    )
    provisional = bind_register_program(
        record,
        inputs,
        clean=tuple(range(logical, logical + 24)),
        allow_workspace_outputs=True,
    )
    total = max(w for event in provisional.events for w in event.qubits) + 1
    clean = tuple(range(logical, total))
    bound = bind_register_program(
        record, inputs, clean=clean, allow_workspace_outputs=True
    )
    events = certify_erasure_histories(
        bound.circuit.instructions,
        n_wires=bound.circuit.n_wires,
        zero_wires=clean,
        check_clean_output=False,
    )
    counts = Counter(g.name for g in bound.circuit.instructions)
    assert events == counts["measure"] == external_count * (count - 1)
    assert counts["t"] + counts["tdg"] == 4 * (external_count + 1) * (count - 1)
    for word in product((0, 1), repeat=logical):
        values = original.call_classically(
            ctrl_0=(
                sum(
                    bit << (count - i - 1)
                    for i, bit in enumerate(word[external_count:])
                )
                if packed
                else np.array(word[external_count:])
            )
        )
        active = all(word[:external_count])
        prefixes = (
            (*tuple(int(values[1]) >> i & 1 for i in reversed(range(count - 2))),)
            if count > 2
            else ()
        )
        expected_bits = (
            *word,
            *(bit if active else 0 for bit in prefixes),
            int(values[-1]) if active else 0,
        )
        expected_index = sum(
            bit << (bound.circuit.n_wires - wire - 1)
            for bit, wire in zip(
                expected_bits,
                (wire for group in bound.outputs for wire in group),
                strict=True,
            )
        )
        initial = torch.zeros(1 << bound.circuit.n_wires, dtype=torch.complex128)
        initial[
            sum(bit << (bound.circuit.n_wires - i - 1) for i, bit in enumerate(word))
        ] = 1
        expected = torch.zeros_like(initial)
        expected[expected_index] = 1
        for history in product((0, 1), repeat=events):
            torch.testing.assert_close(
                forced_branch(initial, bound.circuit.instructions, history)
                * 2 ** (events / 2),
                expected,
                atol=1e-11,
                rtol=0,
            )
