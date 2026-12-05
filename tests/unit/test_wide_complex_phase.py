"""Wide ArcTan tables feed the existing phase and mean component owners."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from cmath import exp
from collections import Counter
from itertools import product
from math import pi, sqrt

import pytest

from flagquantum.compiler.registers.layout.register_binding import bind_register_program
from flagquantum.compiler.registers.lookup.arctan_lookup import (
    _arctan_magnitude_word,
    _arctan_magnitude_words,
    arctan_lookup_ir,
    arctan_lookup_requirements,
)
from flagquantum.core.ir import CircuitIR
from tests.unit.measurement_certificate import certify_erasure_histories
from tests.unit.measurement_checks import certified_and_channel_map
from tests.unit.sparse_register_execution import execute_sparse_register
from tests.unit.test_complex_phase_oracle import (
    fixture,
)
from tests.unit.test_complex_phase_oracle import (
    frozen_source as frozen_source,
)
from tests.unit.test_mean_estimation_component import _build
from tests.unit.test_mean_estimation_operator import (
    locked_mean_files as locked_mean_files,
)

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def _bits(value: int, width: int) -> tuple[int, ...]:
    return tuple(value >> bit & 1 for bit in reversed(range(width)))


@pytest.mark.parametrize("value", (0, 1, 8191, 2**53, 2**54, 2**64))
@pytest.mark.parametrize("precision", (4, 32, 62))
def test_compile_time_words_retain_source_binary64_saturation_and_wrap(
    value: int, precision: int
) -> None:
    from qualtran.bloqs.arithmetic.trigonometric import ArcTan

    source = ArcTan(max(1, value.bit_length()), precision)
    if value == 2**64:
        with pytest.raises(TypeError, match="Cannot cast") as failure:
            source.apply(value, 0, 0)
        with pytest.raises(type(failure.value), match="Cannot cast"):
            _arctan_magnitude_word(value, precision)
    else:
        assert _arctan_magnitude_word(value, precision) == source.apply(value, 0, 0)[2]


@pytest.mark.parametrize("precision", (4, 32, 62))
def test_wide_table_matches_every_original_word(precision: int) -> None:
    from qualtran.bloqs.arithmetic.trigonometric import ArcTan

    source = ArcTan(13, precision)
    assert _arctan_magnitude_words(13, precision) == tuple(
        source.apply(x, 0, 0)[2] for x in range(8192)
    )


@pytest.mark.parametrize("width,precision", ((13, 4), (1, 33), (2, 62)))
def test_wide_occupied_lookup_all_histories_and_complex_cleanup(
    width: int, precision: int
) -> None:
    from qualtran.bloqs.arithmetic.trigonometric import ArcTan

    source = ArcTan(width, precision)
    scratch, slots = arctan_lookup_requirements(width, precision)
    logical = width + 1 + precision
    gates = arctan_lookup_ir(
        tuple(range(width)),
        width,
        tuple(range(width + 1, logical)),
        tuple(range(logical, logical + scratch)),
        tuple(range(slots)),
    )
    addresses = (0, 1, 2, 15, 4096, 8191) if width == 13 else tuple(range(1 << width))
    inputs, expected = [], []
    for x, sign, target in product(addresses, (0, 1), (0, (1 << precision) - 1)):
        returned, out_sign, out_word = source.apply(x, sign, target)
        clean = (0,) * scratch
        inputs.append(_bits(x, width) + (sign,) + _bits(target, precision) + clean)
        expected.append(
            _bits(returned, width) + (out_sign,) + _bits(out_word, precision) + clean
        )
    count = Counter(g.name for g in gates)
    assert certified_and_channel_map(gates, tuple(inputs)) == (
        tuple(expected),
        count["measure"],
    )
    assert certified_and_channel_map(gates, tuple(expected)) == (
        tuple(inputs),
        count["measure"],
    )
    scale = sqrt(sum((i + 1) ** 2 + (2 - i) ** 2 for i in range(len(inputs))))
    amplitudes = tuple(complex(i + 1, 2 - i) / scale for i in range(len(inputs)))
    before = {
        int("".join(map(str, bits)), 2): a
        for bits, a in zip(inputs, amplitudes, strict=True)
    }
    after = {
        int("".join(map(str, bits)), 2): a
        for bits, a in zip(expected, amplitudes, strict=True)
    }
    ir = CircuitIR(logical + scratch, gates)
    for seed in (0, 19):
        assert execute_sparse_register(ir, before, seed=seed) == pytest.approx(after)
        assert execute_sparse_register(ir, after, seed=seed) == pytest.approx(before)


@pytest.mark.parametrize("width,precision", ((13, 4), (1, 33), (2, 62)))
def test_existing_append_phase_uses_wide_lookup_and_erases_work(
    width: int, precision: int
) -> None:
    from qualtran.bloqs.arithmetic.trigonometric import ArcTan

    ir = fixture(width, precision).to_ir()
    source = ArcTan(width, precision)
    addresses = (0, 1, 4096, 8191) if width == 13 else tuple(range(1 << width))
    work = ir.n_wires - width
    scale = sqrt(sum((x + 1) ** 2 + 4 for x in addresses))
    initial = {x << work: complex(x + 1, -2) / scale for x in addresses}
    expected = {}
    for x in addresses:
        _, sign, word = source.apply(x, 0, 0)
        expected[x << work] = initial[x << work] * exp(
            (-1 if sign else 1) * 1j * pi * word / 2**precision
        )
    inverse = fixture(width, precision, adjoint=True).to_ir()
    for seed in (0, 31):
        assert execute_sparse_register(ir, initial, seed=seed) == pytest.approx(
            expected, abs=1e-11
        )
        assert execute_sparse_register(inverse, expected, seed=seed) == pytest.approx(
            initial, abs=1e-11
        )


def _literal_source_phase(value: int, width: int, precision: int) -> complex:
    pytest.importorskip("cirq")
    import cirq
    from qualtran.bloqs.arithmetic.trigonometric import ArcTan

    _, sign, word = ArcTan(width, precision).apply(value, 0, 0)
    qubits = cirq.LineQubit.range(2)
    amplitude = 1 + 0j
    for bit in range(precision):
        digit = word >> (precision - bit - 1) & 1
        for polarity, coefficient in ((0, 1), (1, -1)):
            gate = (cirq.Z ** (coefficient / 2 ** (1 + bit))).controlled(
                control_values=[polarity]
            )
            operations = cirq.decompose(
                gate.on(*qubits),
                keep=lambda op: len(op.qubits) <= 1
                or op.gate == cirq.CNOT
                or isinstance(op.gate, cirq.CZPowGate),
            )
            matrix = cirq.Circuit(operations).unitary(qubit_order=qubits)
            amplitude *= complex(matrix[2 * sign + digit, 2 * sign + digit])
    return amplitude


@pytest.mark.parametrize("width,precision", ((13, 4), (1, 33), (2, 62)))
def test_wide_mean_pair_retains_literal_source_phases_and_both_directions(
    width: int, precision: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cirq")
    pytest.importorskip("numpy")
    import sys

    import cirq
    import numpy as np
    from qualtran.bloqs.mean_estimation.mean_estimation_operator import (
        CodeForRandomVariable,
        MeanEstimationOperator,
    )
    from qualtran.bloqs.mean_estimation.mean_estimation_operator_test import (
        BernoulliEncoder,
        BernoulliSynthesizer,
    )

    values = (0, (1 << width) - 1)
    source = MeanEstimationOperator(
        CodeForRandomVariable(
            BernoulliSynthesizer(0.37, 1), BernoulliEncoder(0.37, values, 1, width)
        ),
        precision,
    )
    phase = np.diag([_literal_source_phase(x, width, precision) for x in values])
    reflection = cirq.unitary(source.reflect)
    references = (reflection @ phase, phase.conj().T @ reflection)
    pair = _build(source)
    clean = tuple(range(2, 2 + 2 * width + precision + 6))
    for program, expected in zip(pair, references, strict=True):
        bound = bind_register_program(program, ((1,),), clean=clean, borrowed=(0,))
        assert bound.outputs == ((1,),)
        live: set[int] = set()
        for event in bound.events:
            if event.kind == "allocate":
                live.update(event.qubits)
            else:
                live.difference_update(event.qubits)
        assert not live
        ir = CircuitIR.from_json(bound.circuit.to_json())
        assert certify_erasure_histories(
            ir.instructions,
            n_wires=ir.n_wires,
            zero_wires=clean,
            check_clean_output=False,
        ) == sum(g.name == "measure" for g in ir.instructions)
        with monkeypatch.context() as patch:
            for name in ("qualtran", "cirq", "kickmix"):
                patch.setitem(sys.modules, name, None)
            stride = 1 << (ir.n_wires - 2)
            for spectator, column, seed in product((0, 1), (0, 1), (0, 19)):
                initial = {(2 * spectator + column) * stride: 1 + 0j}
                target = {
                    (2 * spectator + row) * stride: complex(expected[row, column])
                    for row in range(2)
                    if abs(expected[row, column]) > 1e-12
                }
                actual = execute_sparse_register(ir, initial, seed=seed)
                # Compare every amplitude, including roundoff on private wires.
                assert all(
                    actual.get(key, 0) == pytest.approx(target.get(key, 0), abs=1e-11)
                    for key in actual.keys() | target.keys()
                )
                assert (
                    sum(
                        abs(amplitude) ** 2
                        for key, amplitude in actual.items()
                        if key % stride
                    )
                    < 1e-24
                )


@pytest.mark.parametrize("precision", (63, 64))
def test_source_codec_failure_keeps_available_phase_and_mean_parent_calls(
    precision: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qualtran.bloqs.arithmetic.trigonometric import ArcTan
    from qualtran.bloqs.mean_estimation.complex_phase_oracle import ComplexPhaseOracle
    from qualtran.bloqs.mean_estimation.complex_phase_oracle_test import ExampleSelect
    from qualtran.bloqs.mean_estimation.mean_estimation_operator import (
        CodeForRandomVariable,
        MeanEstimationOperator,
    )
    from qualtran.bloqs.mean_estimation.mean_estimation_operator_test import (
        BernoulliEncoder,
        BernoulliSynthesizer,
    )

    from flagquantum.core.ir.program import verify_program_record
    from tests.unit.test_complex_phase_component_library import (
        _resolve,
        _source_operations,
    )

    phase = ComplexPhaseOracle(ExampleSelect(1), precision)
    operations, _ = _source_operations(phase)
    assert len(operations) == 2 * precision + 4
    source = MeanEstimationOperator(
        CodeForRandomVariable(
            BernoulliSynthesizer(0.37, 1), BernoulliEncoder(0.37, (0, 1), 1, 1)
        ),
        precision,
    )
    graphs = (_resolve(phase, 0, monkeypatch), *_build(source))
    for graph in graphs:
        assert verify_program_record(graph) == ()
        missing = tuple(f for f in graph.functions if not f.blocks)
        assert missing and all(
            any(
                r.name == "target" and r.bitsize == precision for r in f.registers or ()
            )
            for f in missing
        )
        with pytest.raises(ValueError, match="requires component bodies"):
            bind_register_program(graph, ((0,),), clean=tuple(range(1, precision + 8)))
    with pytest.raises(OverflowError, match="too large"):
        ArcTan(1, precision).apply(0, 0, 0)
