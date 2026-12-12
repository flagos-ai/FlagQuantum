"""Public observable and output requests remain mathematical and backend-neutral."""

from __future__ import annotations

import decimal
import fractions
from collections.abc import Callable

import pytest
import torch

import flagquantum as fq
from flagquantum.core.measurement import OutputRequest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("scalar", [True, None, 1j, "2", object()])
def test_observable_scaling_preserves_unsupported_operand_protocol(
    scalar: object,
) -> None:
    observable = fq.Z(0)

    assert observable.__mul__(scalar) is NotImplemented
    with pytest.raises(TypeError):
        _ = observable * scalar


@pytest.mark.parametrize("scalar", [float("nan"), float("inf"), -float("inf")])
def test_observable_scaling_rejects_nonfinite_coefficients(scalar: float) -> None:
    with pytest.raises(ValueError, match="coefficients must be finite"):
        _ = scalar * fq.Z(0)


def test_pauli_observables_and_hamiltonian_expectation() -> None:
    circuit = fq.Circuit(2).h(0).cx(0, 1)

    outputs = (
        fq.expectation(fq.X(0) @ fq.X(1), name="xx"),
        fq.expectation(fq.Y(0) @ fq.Y(1), name="yy"),
        fq.expectation(0.5 * (fq.X(0) @ fq.X(1)) - fq.Z(0) + 2 * fq.I()),
    )
    result = fq.run(circuit, outputs=outputs)

    torch.testing.assert_close(result.expectation("xx"), torch.tensor([1.0]))
    torch.testing.assert_close(result.expectation("yy"), torch.tensor([-1.0]))
    torch.testing.assert_close(result.expectation(2), torch.tensor([2.5]))
    assert len(result.expectations) == 3


def test_the_exact_expectation_does_not_depend_on_the_representation() -> None:
    """One observable answers the same through the tableau as through the state.

    The stabilizer mode is an execution choice, not a different output contract,
    so a caller that asks for an expectation gets the same three results in the
    same order whichever representation ran. The values are asserted against the
    observable rather than against the other mode alone: two routes agreeing on a
    zero would say nothing, so the signed term carries a `-1`, the parity term a
    `0`, and the weighted sum a coefficient that has to be applied.
    """

    circuit = fq.Circuit(3).h(0).cx(0, 1).cx(1, 2).z(1)
    outputs = (
        fq.expectation(fq.X(0) @ fq.X(1) @ fq.X(2), name="xxx"),
        fq.expectation(fq.Z(0) @ fq.Z(1) @ fq.Z(2), name="zzz"),
        fq.expectation(0.5 * (fq.X(0) @ fq.X(1) @ fq.X(2)) - fq.Z(0) + 2 * fq.I()),
    )

    state = fq.run(
        circuit, options=fq.ExecutionOptions(method="statevector"), outputs=outputs
    )
    tableau = fq.run(
        circuit, options=fq.ExecutionOptions(method="stabilizer"), outputs=outputs
    )

    assert tableau.runtime["execution_path"] == "local_stabilizer"
    assert len(state.expectations) == len(tableau.expectations) == 3
    for result in (state, tableau):
        torch.testing.assert_close(result.expectation("xxx"), torch.tensor([-1.0]))
        torch.testing.assert_close(result.expectation("zzz"), torch.tensor([0.0]))
        torch.testing.assert_close(result.expectation(2), torch.tensor([1.5]))


def test_hamiltonian_expectation_preserves_autograd() -> None:
    theta = torch.tensor(0.3, requires_grad=True)
    result = fq.run(
        fq.Circuit(1).ry(0, theta=theta),
        outputs=fq.expectation(2 * fq.Z(0) + fq.X(0)),
    )

    result.expectation().sum().backward()

    torch.testing.assert_close(
        theta.grad,
        torch.cos(theta) - 2 * torch.sin(theta),
    )


def test_probability_sample_and_count_outputs() -> None:
    circuit = fq.Circuit(2).h(0).cx(0, 1)

    probabilities = fq.run(circuit, outputs=fq.probabilities(qubits=(1, 0)))
    samples = fq.run(circuit, outputs=fq.samples(qubits=0), shots=8)
    counts = fq.run(circuit, outputs=fq.counts(), shots=16)

    torch.testing.assert_close(
        probabilities.probabilities,
        torch.tensor([[0.5, 0.0, 0.0, 0.5]]),
    )
    assert samples.samples is not None
    assert samples.samples.shape == (1, 8, 1)
    assert sum(counts.counts[0].values()) == 16


def test_pauli_basis_sampling_uses_requested_axes() -> None:
    circuit = fq.Circuit(2).h(0).h(1).s(1)

    result = fq.run(
        circuit,
        outputs=(
            fq.samples(fq.X(0) @ fq.Y(1)),
            fq.counts(fq.X(0) @ fq.Y(1)),
        ),
        shots=12,
    )

    assert result.samples is not None
    assert result.samples.shape == (1, 12, 2)
    assert result.samples.eq(0).all()
    assert result.counts == [{"00": 12}]

    with pytest.raises(ValueError, match="exactly one Pauli product"):
        fq.samples(fq.X(0) + fq.Z(0))


def test_output_validation_fails_before_execution() -> None:
    circuit = fq.Circuit(1)

    with pytest.raises(ValueError, match="requires shots"):
        fq.run(circuit, outputs=fq.samples())
    with pytest.raises(ValueError, match="disjoint qubits"):
        _ = fq.X(0) @ fq.Z(0)
    with pytest.raises(ValueError, match="outside"):
        fq.run(circuit, outputs=fq.expectation(fq.X(2)))
    with pytest.raises(TypeError, match="OutputRequest"):
        fq.run(circuit, outputs=("probabilities",))


@pytest.mark.parametrize(
    "shots",
    [
        2.7,  # a float is not a count, and 2.7 is not even whole
        2.0,  # whole, but still a float the caller wrote as a float
        1000.0,
        "16",  # a string is text, not a number
        True,  # an int by inheritance, but int(True) == 1 is not "one shot"
        False,
        decimal.Decimal(16),
        fractions.Fraction(16, 1),
        torch.tensor(16.0),
    ],
)
def test_run_refuses_a_shots_value_that_is_not_a_count(shots: object) -> None:
    """A count that is rounded is a different number of shots than the caller wrote."""

    circuit = fq.Circuit(2).h(0).cx(0, 1)

    with pytest.raises(TypeError, match="shots must be an integer"):
        fq.run(circuit, outputs=fq.counts(), shots=shots)
    with pytest.raises(TypeError, match="shots must be an integer"):
        fq.run(circuit, outputs=fq.samples(qubits=0), shots=shots)
    with pytest.raises(TypeError, match="shots must be an integer"):
        fq.run(circuit, outputs=fq.counts(fq.Z(0)), shots=shots)


@pytest.mark.parametrize("shots", [1, 16])
def test_run_counts_exactly_the_requested_number_of_shots(shots: int) -> None:
    """The count that is accepted is the count that is drawn, per batch entry."""

    circuit = fq.Circuit(2, bsz=2).h(0).cx(0, 1)

    result = fq.run(circuit, outputs=fq.counts(), shots=shots)

    assert [sum(entry.values()) for entry in result.counts] == [shots, shots]


def test_output_requests_are_serialized_in_an_explicit_plan() -> None:
    circuit = fq.Circuit(2).h(0).cx(0, 1)

    plan = fq.plan(circuit, outputs=fq.expectation(fq.X(0) @ fq.X(1)))
    restored = fq.ExecutionPlan.from_json(plan.to_json())
    result = fq.run(restored)

    assert restored.program_fingerprint == plan.program_fingerprint
    torch.testing.assert_close(result.expectation(), torch.tensor([1.0]))


@pytest.mark.parametrize("factory", (fq.probabilities, fq.samples, fq.counts))
@pytest.mark.parametrize("wire", (True, False, 0.5, 2.0, "0", "01"))
def test_output_requests_reject_a_wire_that_is_not_an_integer(
    factory: Callable[..., OutputRequest], wire: object
) -> None:
    """A wire label is an integer, and a wrong type is a ``TypeError``.

    ``counts(True)``, ``counts("0")`` and ``counts([0.5])`` used to be refused with
    ``ValueError``, which is the error for a magnitude; the errors-module boundary
    reserves ``TypeError`` for a wrong Python type, and the package's other label-taking
    entry points already refuse these with it.
    """

    for wires in (wire, (wire,)):
        with pytest.raises(TypeError, match="qubit must be an integer"):
            factory(wires)


@pytest.mark.parametrize("factory", (fq.probabilities, fq.samples, fq.counts))
@pytest.mark.parametrize("wire", (-1, -7))
def test_output_requests_reject_a_negative_scalar_and_sequence_wire(
    factory: Callable[..., OutputRequest], wire: int
) -> None:
    for wires in (wire, (wire,)):
        with pytest.raises(ValueError, match="qubit must be a non-negative integer"):
            factory(wires)


@pytest.mark.parametrize("factory", (fq.probabilities, fq.samples, fq.counts))
def test_a_refused_output_wire_names_its_own_kind(
    factory: Callable[..., OutputRequest],
) -> None:
    """The refusal says which request was mistyped, not just that a wire was."""

    with pytest.raises(TypeError, match=f"{factory.__name__} output qubit"):
        factory(0.5)


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        (None, ()),
        (0, (0,)),
        (7, (7,)),
        ([0, 1], (0, 1)),
        ((1, 0), (1, 0)),
    ],
)
def test_a_legal_output_selection_records_the_wires_the_caller_named(
    selection: object, expected: tuple[int, ...]
) -> None:
    """Refusing the mistyped values must not change what the legal ones denote."""

    assert fq.counts(selection).wires == expected
    assert fq.samples(selection).wires == expected
    assert fq.probabilities(selection).wires == expected


def test_an_integral_wire_that_is_not_exactly_an_int_is_still_a_label() -> None:
    """``operator.index`` is the label rule, so an integer is not required to be ``int``.

    The rule these entry points had was ``type(wire) is not int``, which refused values
    that do denote a label.  This pins the deliberate change.
    """

    assert fq.counts(torch.tensor(1)).wires == (1,)
    assert fq.counts([torch.tensor(1), 0]).wires == (1, 0)


def test_an_observable_wire_is_read_by_the_same_rule() -> None:
    with pytest.raises(TypeError, match="observable qubit must be an integer, got 0.5"):
        fq.X(0.5)
    with pytest.raises(TypeError, match="observable qubit must be an integer, got '0'"):
        fq.Z("0")
    with pytest.raises(
        TypeError, match="observable qubit must be an integer, got True"
    ):
        fq.Y(True)
    with pytest.raises(ValueError, match="observable qubit must be a non-negative"):
        fq.X(-1)


def test_a_repeated_output_wire_is_still_refused_as_before() -> None:
    with pytest.raises(ValueError, match="output qubits must be unique"):
        fq.counts([0, 0])
    with pytest.raises(ValueError, match="output qubits must be unique"):
        fq.samples([1, 1, 1])


def test_density_matrix_output_traces_out_unnamed_qubits() -> None:
    """A density-matrix request keeps the named qubits and traces out the rest.

    The state is deliberately not symmetric between the two qubits, so a result
    built in ascending order rather than in the order the caller named would
    differ here instead of passing by coincidence.
    """

    circuit = (
        fq.Circuit(2, dtype=torch.complex128).ry(0, theta=0.7).ry(1, theta=1.1).cx(0, 1)
    )

    full = fq.run(circuit, outputs=fq.density_matrix())
    first = fq.run(circuit, outputs=fq.density_matrix(qubits=0))
    second = fq.run(circuit, outputs=fq.density_matrix(qubits=1))
    reversed_order = fq.run(circuit, outputs=fq.density_matrix(qubits=(1, 0)))

    assert full.density_matrix.shape == (1, 4, 4)
    assert full.density_matrix[0].diagonal().sum().real.item() == pytest.approx(1.0)

    # Each single-qubit reduction is the 2x2 block structure of the full matrix
    # with the other qubit contracted, and its own trace is one.
    torch.testing.assert_close(
        first.density_matrix,
        torch.tensor([[[0.8824, 0.2871], [0.2871, 0.1176]]], dtype=torch.complex128),
        atol=1e-4,
        rtol=0,
    )
    torch.testing.assert_close(
        second.density_matrix,
        torch.tensor([[[0.6735, 0.4456], [0.4456, 0.3265]]], dtype=torch.complex128),
        atol=1e-4,
        rtol=0,
    )
    assert first.density_matrix[0].diagonal().sum().real.item() == pytest.approx(1.0)
    assert second.density_matrix[0].diagonal().sum().real.item() == pytest.approx(1.0)

    # Naming the qubits in the other order is a different basis order, not the
    # same matrix: the entry the caller reads at [0, 1] is a different amplitude.
    assert reversed_order.density_matrix.shape == (1, 4, 4)
    assert not torch.allclose(
        reversed_order.density_matrix, full.density_matrix, atol=1e-6
    )
    assert reversed_order.measurement(0).qubits == (1, 0)
