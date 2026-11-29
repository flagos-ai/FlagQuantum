"""Original phase wrapper libraries retain exact caller-owned child contexts."""

from collections import Counter
from collections.abc import Mapping
from itertools import product
from typing import Any

from tests._reference_dependencies import unavailable_reference

try:
    import numpy as np
except ModuleNotFoundError as _reference_import_error:
    unavailable_reference(_reference_import_error)

import pytest

from flagquantum.compiler.formats.legacy_component_library import (
    deserialize_component_library,
    serialize_component_library,
)
from flagquantum.compiler.formats.legacy_component_resolution import (
    ResolvedArgument,
    resolve_component_program,
)
from flagquantum.compiler.formats.legacy_word_factories import _rename_program
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir import CircuitIR
from flagquantum.core.ir.program import (
    FunctionRecord,
    ProgramRecord,
    verify_program_record,
)
from flagquantum.core.ir.program.registers import Register
from flagquantum.ecosystem.cirq._complex_phase_constructor_library import (
    complex_phase_constructor_factories,
)
from tests.unit.bit_view_call_checks import assert_source_bit_view_calls
from tests.unit.measurement_certificate import certify_erasure_histories
from tests.unit.sparse_register_execution import execute_sparse_register
from tests.unit.test_complex_phase_component_library import _reference_operator
from tests.unit.test_complex_phase_oracle import frozen_source as frozen_source
from tests.unit.test_hamiltonian_gqsp_component_library import _capture
from tests.unit.test_legacy_arithmetic_factories import _factories, _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def _resolve(source: Any, encoder: Any, depth: int) -> ProgramRecord:
    import sys

    from qualtran import CtrlSpec

    original = (_capture(encoder, "encoder"), _capture(encoder.adjoint(), "erase"))
    positive_pairs = []
    positive = encoder
    for count in range(1, 4):
        positive = positive.get_ctrl_system(CtrlSpec())[0]
        positive_pairs.append(
            (
                _capture(positive, f"positive_encoder_{count}"),
                _capture(positive.adjoint(), f"positive_erase_{count}"),
            )
        )
    owned: dict[FunctionRecord, tuple[ProgramRecord, ProgramRecord]] = {}

    def make_encoder(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        assert arguments == {"bitsize": encoder.bitsize}
        pair = (
            _rename_program(original[0], name),
            _rename_program(original[1], name + "_inverse"),
        )
        assert registers == pair[0].functions[0].registers
        owned[pair[0].functions[0]] = pair
        return pair[0]

    def positive_encoder(child: FunctionRecord) -> tuple[ProgramRecord, ProgramRecord]:
        if child in owned:
            return positive_pairs[0]
        for index, pair in enumerate(positive_pairs[:-1]):
            if child == pair[0].functions[0]:
                return positive_pairs[index + 1]
        raise AssertionError("Unknown positive encoder context")

    encoded = serialize_component_library(_library(source, depth))
    library = deserialize_component_library(encoded)
    assert serialize_component_library(library) == encoded
    key = type(encoder).__module__ + "." + type(encoder).__qualname__
    factories = {
        **_factories(),
        key: make_encoder,
        **complex_phase_constructor_factories(
            encoder_owner=owned.__getitem__,
            positive_encoder_owner=positive_encoder,
            target_names=lambda child: ("target",) if child in owned else (),
        ),
    }
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "kickmix", "cirq"}
    }
    with pytest.MonkeyPatch.context() as blocked:
        for key, value in denied.items():
            blocked.setitem(sys.modules, key, value)
        record = resolve_component_program(library, 0, factories)
    assert verify_program_record(record) == ()
    return record


def _source(mode: str, precision: int) -> tuple[Any, Any, Any]:
    from qualtran import Controlled, CtrlSpec
    from qualtran._infra.adjoint import Adjoint
    from qualtran.bloqs.mcmt.controlled_via_and import ControlledViaAnd
    from qualtran.bloqs.mean_estimation.complex_phase_oracle import ComplexPhaseOracle
    from qualtran.bloqs.mean_estimation.complex_phase_oracle_test import ExampleSelect

    encoder = ExampleSelect(1)
    base = ComplexPhaseOracle(encoder, precision)
    if mode.startswith("word:"):
        source = base
        for letter in mode[5:]:
            if letter == "A":
                source = Adjoint(source)
            elif letter == "N":
                source = ControlledViaAnd(source, CtrlSpec(cvs=0))
            elif letter == "G":
                source = ControlledViaAnd(source, CtrlSpec(cvs=np.array([0, 1])))
            else:
                source = Controlled(source, CtrlSpec())
        return source, encoder, base
    source = {
        "forward": base,
        "inverse": Adjoint(base),
        "positive": base.controlled(),
        "negative": base.controlled(CtrlSpec(cvs=0)),
        "grouped": base.controlled(CtrlSpec(cvs=np.array([0, 1]))),
        "control_inverse": Controlled(Adjoint(base), CtrlSpec()),
        "inverse_control": Adjoint(base.controlled()),
        "inverse_negative": Adjoint(base.controlled(CtrlSpec(cvs=0))),
        "double_inverse": Adjoint(Adjoint(base)),
        "double_positive": Controlled(base.controlled(), CtrlSpec()),
        "control_control_inverse": Controlled(
            Controlled(Adjoint(base), CtrlSpec()), CtrlSpec()
        ),
        "control_inverse_control": Controlled(Adjoint(base.controlled()), CtrlSpec()),
        "inverse_double_positive": Adjoint(Controlled(base.controlled(), CtrlSpec())),
    }[mode]
    return source, encoder, base


@pytest.mark.parametrize("precision", (0, 1, 3))
@pytest.mark.parametrize("depth", (0, 1))
@pytest.mark.parametrize(
    "mode",
    (
        "forward",
        "inverse",
        "positive",
        "negative",
        "grouped",
        "control_inverse",
        "inverse_control",
        "inverse_negative",
        "double_inverse",
        "double_positive",
        "control_control_inverse",
        "control_inverse_control",
        "inverse_double_positive",
        "word:CCC",
        "word:CCAC",
        "word:CACC",
        "word:ACCA",
        "word:ACAC",
        "word:AACA",
        "word:CN",
        "word:NC",
        "word:CNC",
        "word:ACN",
        "word:ANC",
        "word:CNA",
        "word:ACNA",
        "word:AG",
        "word:GA",
        "word:CG",
        "word:ACG",
        "word:GC",
        "word:GCA",
        "word:CGC",
        "word:AGCC",
    ),
)
def test_actual_wrapper_library_keeps_source_operands_and_complex_channel(
    mode: str, depth: int, precision: int
) -> None:

    source, encoder, base = _source(mode, precision)
    record = _resolve(source, encoder, depth)
    assert_source_bit_view_calls(source.decompose_bloq(), record)
    base_matrix = _reference_operator(base).numpy()
    if mode in {
        "inverse",
        "control_inverse",
        "inverse_control",
        "inverse_negative",
        "control_control_inverse",
        "control_inverse_control",
        "inverse_double_positive",
    }:
        base_matrix = base_matrix.conj().T
    width = int(source.signature.n_qubits())
    expected = np.eye(1 << width, dtype=complex)
    if mode.startswith("word:"):
        expected = base_matrix
        for letter in mode[5:]:
            if letter == "A":
                expected = expected.conj().T
                continue
            size = len(expected)
            extended = np.eye(size * (4 if letter == "G" else 2), dtype=complex)
            start = 0 if letter == "N" else size
            extended[start : start + size, start : start + size] = expected
            expected = extended
        offset = None
    else:
        offset = {
            "forward": 0,
            "inverse": 0,
            "double_inverse": 0,
            "positive": 2,
            "negative": 0,
            "grouped": 2,
            "control_inverse": 2,
            "inverse_control": 2,
            "inverse_negative": 0,
            "double_positive": 6,
            "control_control_inverse": 6,
            "control_inverse_control": 6,
            "inverse_double_positive": 6,
        }[mode]
    if offset is not None:
        expected[offset : offset + 2, offset : offset + 2] = base_matrix
    ports = []
    cursor = 0
    for register in record.functions[0].registers or ():
        for _ in register.all_idxs():
            size = int(register.bitsize)
            ports.append(tuple(range(cursor, cursor + size)))
            cursor += size
    assert cursor == width
    clean = tuple(range(width + 1, width + 12))
    bound = bind_register_program(record, tuple(ports), clean=clean, borrowed=(width,))
    assert bound.outputs == tuple(ports)
    ir = CircuitIR.from_json(bound.circuit.to_json())
    assert (
        certify_erasure_histories(
            ir.instructions,
            n_wires=ir.n_wires,
            zero_wires=clean,
            check_clean_output=False,
        )
        == Counter(g.name for g in ir.instructions)["measure"]
    )
    stride = 1 << (ir.n_wires - width)
    spectator = 1 << (ir.n_wires - width - 1)
    for column, borrow, seed in product(range(1 << width), (0, 1), (0, 19)):
        initial = {column * stride + borrow * spectator: 1 + 0j}
        target = {
            row * stride + borrow * spectator: complex(expected[row, column])
            for row in range(1 << width)
            if abs(expected[row, column]) > 1e-12
        }
        actual = execute_sparse_register(ir, initial, seed=seed)
        assert all(
            actual.get(key, 0) == pytest.approx(target.get(key, 0), abs=1e-11)
            for key in actual.keys() | target.keys()
        )


@pytest.mark.parametrize("word", ("GC", "GCA", "CGC", "AGCC"))
@pytest.mark.parametrize("depth", (0, 1))
def test_source_refused_controlled_directional_predicates_keep_explicit_native_parents(
    word: str, depth: int
) -> None:
    from qualtran import DecomposeTypeError

    source, encoder, _ = _source("word:" + word, 1)
    original = source.decompose_bloq()
    opaque = [
        b.bloq for b, _, _ in original.iter_bloqsoqs() if "CtrlSpecAnd" in str(b.bloq)
    ]
    assert len(opaque) == 2
    for child in opaque:
        with pytest.raises(DecomposeTypeError, match="non-thru"):
            child.decompose_bloq()
    record = _resolve(source, encoder, depth)
    assert_source_bit_view_calls(original, record)
    assert all(function.blocks for function in record.functions)
    ports, cursor = [], 0
    for register in record.functions[0].registers or ():
        for _ in register.all_idxs():
            width = int(register.bitsize)
            ports.append(tuple(range(cursor, cursor + width)))
            cursor += width
    bind_register_program(record, tuple(ports), clean=tuple(range(cursor, cursor + 40)))


def test_actual_mixed_constructor_appends_and_runs_without_source_sdks() -> None:
    import sys

    import torch

    from examples.algorithms.binary_field_arithmetic import FieldOperation
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.runtime.dynamic.execution import run_dynamic
    from tests.unit.test_mean_estimation_multiple_controls import bind

    source, encoder, base = _source("word:CNC", 1)
    record = _resolve(source, encoder, 0)
    operator = torch.eye(16, dtype=torch.complex128)
    operator[10:12, 10:12] = _reference_operator(base)
    with pytest.MonkeyPatch.context() as blocked:
        for sdk in ("qualtran", "cirq", "kickmix"):
            blocked.setitem(sys.modules, sdk, None)
        bound, logical, clean = bind(record)
        assert logical == 4
        ir = CircuitIR.from_json(bound.circuit.to_json())
        weights = torch.tensor(
            [complex(i + 1, 3 * i - 8) for i in range(16)], dtype=torch.complex128
        )
        weights /= weights.norm()
        stride = 1 << len(clean)
        initial = torch.zeros(1 << ir.n_wires, dtype=torch.complex128)
        initial[::stride] = weights
        expected = torch.zeros_like(initial)
        expected[::stride] = operator @ weights
        circuit = DynamicCircuit(ir.n_wires, inputs=initial, dtype=initial.dtype)
        circuit.append(FieldOperation(ir.n_wires, ir.instructions))
        result = run_dynamic(circuit, shots=2, seed=71, strategy="trajectory")
        torch.testing.assert_close(
            result.final_states.reshape(2, -1),
            expected.expand(2, -1),
            atol=1e-11,
            rtol=0,
        )
