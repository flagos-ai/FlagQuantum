import decimal
import fractions
import json
from pathlib import Path

import pytest
import torch

import flagquantum as fq
import flagquantum.runtime as fqr
from flagquantum.core.ir import (
    IR_VERSION,
    CircuitIR,
    Instruction,
    IRSerializationError,
    IRValidationError,
    MeasurementNode,
    ObservableNode,
)
from flagquantum.runtime.executors.jax.statevector.records import (
    JAXStatevectorShardState,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (lambda: Instruction("", (0,)), "opcode cannot be empty"),
        (lambda: Instruction("cx", (0,)), "requires 2 qubit"),
        (lambda: Instruction("rx", (0,)), "missing parameter"),
        (lambda: Instruction("unknown", (0,)), "custom operations require"),
        (lambda: CircuitIR(0, ()), "n_wires must be positive"),
        (
            lambda: CircuitIR(2, (Instruction("cx", (0, 2)),)),
            "outside circuit range",
        ),
        (
            lambda: MeasurementNode("sample", (0,), shots=0),
            "shots must be a positive",
        ),
    ],
)
def test_invalid_ir_fails_with_actionable_errors(factory, message):
    with pytest.raises((IRValidationError, ValueError), match=message):
        factory()


def test_circuit_rejects_out_of_bounds_gate_at_construction():
    with pytest.raises(ValueError, match="outside circuit range"):
        fq.Circuit(2).cx(0, 2)


def test_ir_v1_round_trip_is_deterministic_and_hashes_all_content():
    theta = fq.Parameter("theta")
    ir = CircuitIR(
        2,
        (
            Instruction("h", (0,)),
            Instruction("rx", (1,), params={"theta": theta + 0.25}),
            Instruction("custom", (0,), matrix=torch.eye(2, dtype=torch.complex64)),
        ),
        dtype="complex64",
        shape=(1, 4),
        observables=(ObservableNode("pauli_z", (1,), coefficient=0.5),),
        measurements=(MeasurementNode("sample", (0, 1), shots=100),),
        metadata={"seed": 7},
    )

    text = ir.to_json()
    restored = CircuitIR.from_json(text)

    assert restored.version == IR_VERSION == "1.0"
    assert restored.to_json() == text
    assert restored.content_hash == ir.content_hash
    assert len(restored.content_hash) == 64
    assert restored.dtype == "complex64"
    assert restored.shape == (1, 4)
    assert restored.observables[0].name == "pauli_z"
    assert restored.measurements[0].shots == 100
    assert torch.equal(
        restored.instructions[2].matrix, torch.eye(2, dtype=torch.complex64)
    )

    changed = CircuitIR.from_dict({**ir.to_dict(), "metadata": {"seed": 8}})
    assert changed.content_hash != ir.content_hash


def test_circuit_from_ir_inherits_precision_unless_explicitly_overridden():
    ir = CircuitIR(
        1,
        (Instruction("h", (0,)),),
        dtype="complex128",
        shape=(1, 2),
    )

    restored = fq.Circuit.from_ir(ir)
    overridden = fq.Circuit.from_ir(ir, dtype=torch.complex64)

    assert restored.dtype == torch.complex128
    assert restored.runtime_config.complex_dtype == "complex128"
    assert restored.state().dtype == torch.complex128
    assert overridden.dtype == torch.complex64
    assert overridden.state().dtype == torch.complex64


@pytest.mark.parametrize("mode", ("statevector", "mps", "tensor_network"))
def test_compiled_batched_ir_executes_with_its_declared_batch_size(mode):
    angles = torch.tensor([0.1, 0.2, 0.3])
    program = fq.compile(fq.Circuit(2, bsz=3).ry(0, angles).cx(0, 1))

    assert program.metadata["batch_size"] == 3
    assert fq.plan(program, outputs=fq.expectation(fq.Z(0))).batch_size == 3
    batched = (
        fq.run(
            program,
            outputs=fq.expectation(fq.Z(0)),
            options=fq.ExecutionOptions(method=mode),
        )
        .expectation()
        .reshape(-1)
    )
    # Independent reference: the same program executed once per batch entry.
    expected = torch.stack(
        [
            fq.run(
                fq.Circuit(2).ry(0, float(angle)).cx(0, 1),
                outputs=fq.expectation(fq.Z(0)),
            )
            .expectation()
            .reshape(-1)
            for angle in angles
        ]
    ).reshape(-1)

    assert batched.shape == expected.shape == angles.shape
    assert torch.allclose(batched, expected, atol=1e-6, rtol=0)


def test_declared_ir_batch_size_conflict_is_rejected_before_execution():
    program = fq.Circuit(2, bsz=3).ry(0, torch.tensor([0.1, 0.2, 0.3])).cx(0, 1).to_ir()

    with pytest.raises(ValueError, match="program batch constraint"):
        fq.run(
            program,
            outputs=fq.expectation(fq.Z(0)),
            options=fq.ExecutionOptions(batch_size=2),
        )


def test_serialized_ir_rejects_wrong_kind_version_and_invalid_json():
    payload = fq.Circuit(1).h(0).to_ir().to_dict()
    with pytest.raises(IRSerializationError, match="not a FlagQuantum"):
        CircuitIR.from_dict({**payload, "kind": "other"})
    with pytest.raises(IRValidationError, match="unsupported IR version"):
        CircuitIR.from_dict({**payload, "version": "99.0"})
    with pytest.raises(IRSerializationError, match="invalid CircuitIR JSON"):
        CircuitIR.from_json("{")


def _measurement_payload(shots: object) -> dict[str, object]:
    """A serialized program whose only unusual value is the stored shots field."""

    payload = CircuitIR(
        1,
        (Instruction("h", (0,)),),
        measurements=(MeasurementNode("counts", (0,), shots=7),),
    ).to_dict()
    payload["measurements"] = [dict(payload["measurements"][0], shots=shots)]
    return payload


@pytest.mark.parametrize(
    "shots",
    [
        2.7,  # a float is not a count, and 2.7 is not even whole
        2.0,  # whole, but still a float the caller wrote as a float
        7.0,
        "7",  # a string is text, not a number
        True,  # an int by inheritance, but int(True) == 1 is not "one shot"
        False,
        decimal.Decimal(7),
        fractions.Fraction(7, 1),
        torch.tensor(7.0),
        7j,
    ],
)
def test_measurement_shots_refuses_a_value_that_is_not_a_shot_count(shots: object):
    """`shots` says how many times to run, so it must be an integer, not a rounding."""

    with pytest.raises(TypeError, match="shots must be an integer"):
        MeasurementNode("counts", (0,), shots=shots)
    with pytest.raises(TypeError, match="shots must be an integer"):
        CircuitIR.from_dict(_measurement_payload(shots))


@pytest.mark.parametrize("shots", [0, -1, -1024])
def test_measurement_shots_refuses_a_non_positive_count(shots: int):
    with pytest.raises(IRValidationError, match="shots must be a positive integer"):
        MeasurementNode("counts", (0,), shots=shots)
    with pytest.raises(IRValidationError, match="shots must be a positive integer"):
        CircuitIR.from_dict(_measurement_payload(shots))


@pytest.mark.parametrize("shots", [1, 7, 1024])
def test_measurement_shots_accepts_an_integral_scalar_from_another_library(shots: int):
    """The count is what matters, so an integer scalar from elsewhere is a count."""

    assert MeasurementNode("counts", (0,), shots=shots).shots == shots
    assert MeasurementNode("counts", (0,), shots=torch.tensor(shots)).shots == shots
    assert (
        CircuitIR.from_dict(_measurement_payload(shots)).measurements[0].shots == shots
    )


def test_stored_measurement_shots_survive_a_round_trip_unchanged():
    """A stored program is data: a round trip must not rewrite its shot count."""

    program = CircuitIR(
        2,
        (Instruction("h", (0,)),),
        measurements=(MeasurementNode("counts", (0, 1), shots=64),),
    )

    restored = CircuitIR.from_dict(program.to_dict())

    assert restored.measurements[0].shots == 64
    assert restored.to_dict()["measurements"][0]["shots"] == 64
    assert restored.content_hash == program.content_hash


def _program_payload(**overrides: object) -> dict[str, object]:
    """A serialized program whose only unusual values are the ones overridden."""

    payload = CircuitIR(2, (Instruction("h", (0,)),)).to_dict()
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(
    "n_wires",
    [
        2.7,  # a float is not a wire count, and 2.7 is not even whole
        2.0,  # whole, but still a float the caller wrote as a float
        3.999,  # int() would have made this a 3-wire program
        "3",  # a string is text, not a number
        True,  # an int by inheritance, but int(True) == 1 is not one wire
        False,
        decimal.Decimal(3),
        fractions.Fraction(3, 1),
        torch.tensor(3.0),
        3j,
        None,
    ],
)
def test_ir_refuses_a_wire_count_that_is_not_an_integer(n_wires: object):
    """`n_wires` says how wide the program is, so it must not be rounded to one."""

    with pytest.raises(TypeError, match="n_wires must be an integer"):
        CircuitIR(n_wires, ())
    with pytest.raises(TypeError, match="n_wires must be an integer"):
        CircuitIR.from_dict(_program_payload(n_wires=n_wires))


@pytest.mark.parametrize("n_wires", [0, -1, -1024])
def test_ir_refuses_a_non_positive_wire_count(n_wires: int):
    with pytest.raises(IRValidationError, match="n_wires must be positive"):
        CircuitIR(n_wires, ())
    with pytest.raises(IRValidationError, match="n_wires must be positive"):
        CircuitIR.from_dict(_program_payload(n_wires=n_wires))


@pytest.mark.parametrize("n_wires", [1, 2, 7])
def test_ir_accepts_a_wire_count_from_another_library(n_wires: int):
    """`operator.index` is the protocol, so scalar integer types are counts."""

    assert CircuitIR(n_wires, ()).n_wires == n_wires
    assert CircuitIR(torch.tensor(n_wires), ()).n_wires == n_wires
    assert CircuitIR.from_dict(_program_payload(n_wires=n_wires)).n_wires == n_wires


@pytest.mark.parametrize(
    "shape",
    [
        [2.5, 4.0],
        [2, "4"],
        [2, True],
        [decimal.Decimal(2), 4],
        [torch.tensor(2.0), 4],
    ],
)
def test_ir_refuses_a_shape_dimension_that_is_not_an_integer(shape: list):
    """A shape entry is a dimension, and a rounded dimension is another shape."""

    with pytest.raises(TypeError, match="IR shape dimension must be an integer"):
        CircuitIR(2, (), shape=tuple(shape))
    with pytest.raises(TypeError, match="IR shape dimension must be an integer"):
        CircuitIR.from_dict(_program_payload(shape=shape))


def test_a_wire_count_survives_a_round_trip_unchanged():
    """A stored program is data: a round trip must not rewrite its width."""

    program = CircuitIR(3, (Instruction("h", (2,)),))
    restored = CircuitIR.from_dict(program.to_dict())

    assert restored.n_wires == 3
    assert restored.to_dict()["n_wires"] == 3
    assert restored.content_hash == program.content_hash


def test_a_refused_wire_count_is_refused_by_the_ir_and_by_a_circuit_alike():
    """The two boundaries that carry this count must not disagree about it."""

    for value in (2.7, "3", True):
        with pytest.raises(TypeError):
            CircuitIR(value, ())
        with pytest.raises(TypeError):
            fq.Circuit(value)


def test_executor_boundary_rejects_non_ir_input_before_dispatch():
    class InvalidProgram:
        def to_ir(self):
            return {"n_wires": 2}

    with pytest.raises(TypeError, match="executors require CircuitIR"):
        fqr.run_native(InvalidProgram())


def test_public_api_snapshot_and_internal_root_exports_are_closed():
    snapshot = json.loads(
        (ROOT / "docs" / "public_api_v1.json").read_text(encoding="utf-8")
    )
    assert sorted(fq.__all__) == snapshot["stable_exports"]
    assert "JAXStatevectorShardState" not in fq.__all__
    with pytest.raises(AttributeError):
        getattr(fq.experimental.distributed, "JAXStatevectorShardState")
    with pytest.raises(AttributeError):
        getattr(fq, "JAXStatevectorShardState")
    assert JAXStatevectorShardState is not None


def test_large_mps_circuit_ir_uses_symbolic_amplitude_shape():
    ir = fq.Circuit(16_384).ry(0, theta=0.1).to_ir()

    assert ir.shape == (1,)
    assert ir.metadata["logical_state_shape"] == {
        "batch_size": 1,
        "amplitude_dimension": "power_of_two",
        "amplitude_exponent": 16_384,
    }
    assert len(ir.content_hash) == 64


@pytest.mark.parametrize("owner", ["instruction", "observable", "measurement"])
def test_ir_range_error_preserves_all_wires_and_index(owner):
    def node(wires):
        if owner == "instruction":
            return Instruction("cx", wires)
        if owner == "observable":
            return ObservableNode("pauli_z", wires)
        return MeasurementNode("sample", wires, shots=2)

    args = dict(instructions=())
    args[owner + "s"] = (node((0, 1)), node((5, 3)), node((4, 6)))
    with pytest.raises(IRValidationError) as exc:
        CircuitIR(n_wires=2, **args)
    assert (
        str(exc.value)
        == f"{owner} 1 references qubit(s) (5, 3) outside circuit range [0, 1]"
    )
