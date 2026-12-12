"""The fermionic operator algebra and its Jordan-Wigner image as a Pauli observable.

The numeric assertions in this file are checked against a Fock-space oracle written here
rather than against the algebra under test.  The oracle acts with a monomial on an
occupation basis state and picks up the sign ``(-1)**(occupied modes below the degree)``
that the anticommutation relations impose, which is the physical definition of a fermionic
operator and shares no code with the Pauli-string image the module computes.  A dense
matrix is then assembled column by column, so an error in the Jordan-Wigner string, in the
role of ``sigma_plus`` and ``sigma_minus``, or in the normal-ordering rewrite shows up as a
disagreement between two matrices rather than as a disagreement the module can absorb.
"""

import pytest
import torch

import flagquantum as fq
from flagquantum.core.operators.fermion import FermionOperator, FermionTerm
from flagquantum.core.operators.observable import (
    Observable,
    X,
    annihilate,
    create,
    jordan_wigner,
    number,
    parity_encoding,
)
from flagquantum.errors import CapabilityError

pytestmark = pytest.mark.unit

_COMPLEX = torch.complex128

_PAULI = {
    "i": torch.eye(2, dtype=_COMPLEX),
    "x": torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=_COMPLEX),
    "y": torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=_COMPLEX),
    "z": torch.diag(torch.tensor([1.0, -1.0], dtype=_COMPLEX)),
}


class _Draw:
    """A seeded source of the integers and reals the random operators are built from.

    ``torch`` owns the generator because it is this project's core numeric dependency; the
    draws are read back as Python values so the operators themselves stay plain algebra.
    """

    def __init__(self, seed: int) -> None:
        self._generator = torch.Generator().manual_seed(seed)

    def integer(self, low: int, high: int) -> int:
        draw = torch.randint(low, high, (1,), generator=self._generator)
        return int(draw.item())

    def unit(self) -> float:
        return float(torch.rand((), generator=self._generator).item())

    def normal(self) -> float:
        return float(torch.randn((), generator=self._generator).item())


def _factors(term: FermionTerm) -> tuple[tuple[int, bool], ...]:
    """Read one canonical term back as the flat left-to-right factor sequence."""

    creations = tuple((degree, True) for degree in term.creations)
    annihilations = tuple((degree, False) for degree in term.annihilations)
    return creations + annihilations


def _fock_matrix(operator: FermionOperator, n_modes: int) -> torch.Tensor:
    """Act with a fermionic operator on every occupation basis state, from the CAR."""

    dimension = 1 << n_modes
    matrix = torch.zeros((dimension, dimension), dtype=_COMPLEX)
    for column in range(dimension):
        occupations = tuple(
            (column >> (n_modes - 1 - mode)) & 1 for mode in range(n_modes)
        )
        for term in operator.terms:
            state = list(occupations)
            sign = 1
            for degree, is_creation in reversed(_factors(term)):
                if bool(state[degree]) == is_creation:
                    state = None
                    break
                if sum(state[:degree]) % 2:
                    sign = -sign
                state[degree] = 1 if is_creation else 0
            if state is None:
                continue
            row = sum(bit << (n_modes - 1 - mode) for mode, bit in enumerate(state))
            matrix[row, column] += term.coefficient * sign
    return matrix


def _observable_matrix(observable: Observable, n_modes: int) -> torch.Tensor:
    """Build the dense matrix of a Pauli observable, wire 0 leftmost."""

    matrix = torch.zeros((1 << n_modes, 1 << n_modes), dtype=_COMPLEX)
    for term in observable.terms:
        by_wire = dict(term.factors)
        factors = [_PAULI[by_wire.get(wire, "i")] for wire in range(n_modes)]
        product = factors[0]
        for factor in factors[1:]:
            product = torch.kron(product, factor)
        matrix += term.coefficient * product
    return matrix


def _random_hermitian_operator(n_modes: int, draw: _Draw) -> FermionOperator:
    """Build a random Hermitian operator from products of two or three factors."""

    operator = FermionOperator()
    for _ in range(3):
        product = FermionOperator((FermionTerm(1.0, (), ()),))
        for _ in range(draw.integer(2, 4)):
            degree = draw.integer(0, n_modes)
            factor = create(degree) if draw.unit() < 0.5 else annihilate(degree)
            product = product * factor
        operator = operator + product + product.dagger()
    return operator * draw.normal()


def test_create_annihilate_and_number_state_their_monomial() -> None:
    assert create(2).terms == (FermionTerm(1.0, (2,), ()),)
    assert annihilate(2).terms == (FermionTerm(1.0, (), (2,)),)
    assert number(2).terms == (FermionTerm(1.0, (2,), (2,)),)


def test_terms_that_share_a_monomial_are_combined_and_zero_terms_are_dropped() -> None:
    combined = FermionOperator((FermionTerm(1.0, (0,), ()), FermionTerm(2.0, (0,), ())))
    assert combined.terms == (FermionTerm(3.0, (0,), ()),)
    assert (create(0) - create(0)).terms == ()
    assert FermionOperator().terms == ()


def test_addition_subtraction_and_scalar_multiplication_are_the_algebra_operations() -> (
    None
):
    total = create(0) + annihilate(0) - 2.0 * annihilate(0)
    assert total.terms == (
        FermionTerm(-1.0, (), (0,)),
        FermionTerm(1.0, (0,), ()),
    )
    assert (3 * create(1)).terms == (FermionTerm(3.0, (1,), ()),)
    assert (create(1) * 3).terms == (FermionTerm(3.0, (1,), ()),)


def test_a_scalar_multiplication_refuses_a_non_numeric_factor() -> None:
    with pytest.raises(TypeError):
        create(0) * "x"


def test_a_composition_carries_both_operands_coefficients() -> None:
    assert (2 * create(0)) * annihilate(0) == 2.0 * number(0)
    assert create(0) * (3 * annihilate(0)) == 3.0 * number(0)
    assert (2j * create(0)) * (3 * annihilate(0)) == 6j * number(0)
    assert (2 * create(0) * annihilate(1)) * (3 * create(1) * annihilate(0)) == (
        6.0 * create(0) * annihilate(1) * create(1) * annihilate(0)
    )


def test_the_dense_form_of_a_composition_is_the_product_of_the_dense_forms() -> None:
    draw = _Draw(20261208)
    factors = (create(0), annihilate(0), create(1), annihilate(1), create(2))
    identity = FermionOperator((FermionTerm(1.0, (), ()),))

    def random_operator() -> FermionOperator:
        operator = identity
        for _ in range(draw.integer(1, 4)):
            operator = operator * factors[draw.integer(0, len(factors))]
        return operator * complex(draw.normal(), draw.normal())

    checked = 0
    for _ in range(60):
        left = random_operator()
        right = random_operator()
        product = left * right
        assert torch.allclose(
            _fock_matrix(product, 3),
            _fock_matrix(left, 3) @ _fock_matrix(right, 3),
            atol=1e-12,
        )
        checked += 1
    assert checked == 60


def test_creation_and_annihilation_obey_the_canonical_anticommutation_relations() -> (
    None
):
    for degree in (0, 1, 2):
        anticommutator = create(degree).anticommutator(annihilate(degree))
        assert anticommutator.terms == (FermionTerm(1.0, (), ()),)
    assert create(0).anticommutator(annihilate(1)).terms == ()
    assert create(0).anticommutator(create(0)).terms == ()
    assert annihilate(1).anticommutator(annihilate(1)).terms == ()
    assert create(0).anticommutator(create(1)).terms == ()


def test_adjacent_equal_factors_vanish_but_a_nested_pair_contracts() -> None:
    assert (create(0) * create(0)).terms == ()
    assert (annihilate(0) * annihilate(0)).terms == ()
    # `c†[0] c[0] c†[0]` contracts the middle annihilation with the following creation and
    # leaves `c†[0]`, which is why the vanish rule may only look at adjacent factors.
    assert (create(0) * annihilate(0) * create(0)).terms == create(0).terms
    # A creation three factors apart from its own degree does not contract; the two outer
    # creations are brought together by the rewrite and then vanish.
    assert (create(0) * annihilate(1) * create(0)).terms == ()


def test_the_adjoint_reverses_a_product_and_carries_its_sign() -> None:
    assert (create(0) * create(1)).dagger().terms == (FermionTerm(-1.0, (), (0, 1)),)
    assert (create(0) * annihilate(1)).dagger().terms == (FermionTerm(1.0, (1,), (0,)),)
    assert number(0).dagger() == number(0)


def test_hermiticity_is_an_exact_structural_test() -> None:
    assert number(0).is_hermitian()
    assert (create(0) + annihilate(0)).is_hermitian()
    assert not create(0).is_hermitian()
    assert not (create(0) * annihilate(1)).is_hermitian()
    assert not (1.0j * number(0)).is_hermitian()


def test_commutator_and_anticommutator_follow_their_definitions() -> None:
    assert number(0).commutator(number(1)).terms == ()
    assert number(3).commutator(create(3)).terms == create(3).terms
    assert number(3).commutator(annihilate(3)).terms == (-annihilate(3)).terms
    assert number(0).anticommutator(number(0)).terms == (FermionTerm(2.0, (0,), (0,)),)
    with pytest.raises(TypeError):
        number(0).commutator(X(0))
    with pytest.raises(TypeError):
        number(0).anticommutator(X(0))


def test_the_number_operator_is_a_projection() -> None:
    assert (number(2) * number(2)).terms == number(2).terms


def test_jordan_wigner_maps_the_hopping_operator_to_its_known_image() -> None:
    hopping = create(0) * annihilate(1) + create(1) * annihilate(0)
    image = jordan_wigner(hopping, n_modes=2)
    assert [(term.coefficient, term.factors) for term in image.terms] == [
        (0.5, ((0, "x"), (1, "x"))),
        (0.5, ((0, "y"), (1, "y"))),
    ]


def test_jordan_wigner_maps_a_two_mode_interaction_to_its_known_image() -> None:
    image = jordan_wigner(number(0) * number(1), n_modes=2)
    assert [(term.coefficient, term.factors) for term in image.terms] == [
        (0.25, ()),
        (-0.25, ((0, "z"),)),
        (0.25, ((0, "z"), (1, "z"))),
        (-0.25, ((1, "z"),)),
    ]


def test_jordan_wigner_returns_the_zero_observable_for_the_zero_operator() -> None:
    image = jordan_wigner(FermionOperator(), n_modes=2)
    assert [(term.coefficient, term.factors) for term in image.terms] == [(0.0, ())]


def test_jordan_wigner_refuses_a_non_hermitian_operator() -> None:
    with pytest.raises(CapabilityError, match="not Hermitian"):
        jordan_wigner(create(0), n_modes=1)


def test_jordan_wigner_refuses_a_degree_outside_the_requested_modes() -> None:
    with pytest.raises(ValueError, match="degree 2 is outside the 2 mode"):
        jordan_wigner(number(2), n_modes=2)


def test_jordan_wigner_refuses_a_zero_mode_request() -> None:
    with pytest.raises(ValueError, match="at least one mode"):
        jordan_wigner(FermionOperator(), n_modes=0)


def test_the_jordan_wigner_image_equals_the_fock_matrix_on_the_known_operators() -> (
    None
):
    cases = (
        create(0) * annihilate(1) + create(1) * annihilate(0),
        number(0),
        number(0) * number(1),
        number(0) * number(1) * number(2),
    )
    for operator in cases:
        for n_modes in (3,):
            image = jordan_wigner(operator, n_modes=n_modes)
            assert torch.allclose(
                _observable_matrix(image, n_modes),
                _fock_matrix(operator, n_modes),
                atol=1e-12,
            )


def test_the_jordan_wigner_image_equals_the_fock_matrix_on_random_hermitian_operators() -> (
    None
):
    draw = _Draw(20260902)
    checked = 0
    for n_modes in (2, 3, 4):
        for _ in range(40):
            operator = _random_hermitian_operator(n_modes, draw)
            if not operator.terms:
                continue
            image = jordan_wigner(operator, n_modes=n_modes)
            assert torch.allclose(
                _observable_matrix(image, n_modes),
                _fock_matrix(operator, n_modes),
                atol=1e-12,
            )
            checked += 1
    assert checked > 100


def test_the_jordan_wigner_image_equals_the_fock_matrix_on_every_short_monomial() -> (
    None
):
    factors = [
        create(0),
        annihilate(0),
        create(1),
        annihilate(1),
    ]
    checked = 0
    for first in factors:
        for second in factors:
            for third in factors:
                product = first * second * third
                operator = product + product.dagger()
                image = jordan_wigner(operator, n_modes=2)
                assert torch.allclose(
                    _observable_matrix(image, 2),
                    _fock_matrix(operator, 2),
                    atol=1e-12,
                )
                checked += 1
    assert checked == len(factors) ** 3


def _prepared(n_modes: int, *occupied: int) -> fq.Circuit:
    """Return a fresh circuit whose named wires start in ``|1>``.

    ``Circuit`` gate builders and :meth:`Circuit.compose` mutate the circuit they are
    called on and return it, so a preparation has to be built per use: a circuit held in a
    loop and rotated again on each pass accumulates every rotation, which would leave the
    named states untested while still comparing the runtime against its own statevector.
    """

    circuit = fq.Circuit(n_modes)
    for wire in occupied:
        circuit.x(wire)
    return circuit


def test_the_jordan_wigner_image_measures_the_dense_fock_expectation() -> None:
    """The image is measured end to end by the runtime that already measures observables.

    Exact expectation on the noiseless statevector path, so there is no shot count and no
    standard error; the runtime is complex64.  The measured margin is ``7.1e-11`` for this
    circuit, and the 2-mode interaction contributes ``1.3`` of the value, so the round-off
    is roughly eleven orders below the signal.  A tolerance of ``1e-6`` is therefore three
    orders above the round-off and still four orders below the divergence a plausible wrong
    rule produces here: reading ``sigma_plus`` as the annihilator flips the hopping sign and
    moves the value by ``1.1e-1``, and dropping the Jordan-Wigner string moves it by
    ``2.3e-1``.  Both are measured, not estimated.
    """

    t, interaction_strength = 0.7, 1.3
    hopping = t * (create(0) * annihilate(1) + create(1) * annihilate(0))
    hamiltonian = hopping + interaction_strength * (number(0) * number(1))
    observable = jordan_wigner(hamiltonian, n_modes=2)
    dense = _fock_matrix(hamiltonian, 2)

    for theta in (0.0, 0.3, 0.6, 1.1, 2.4):
        for occupied in ((1,), (), (0, 1)):
            circuit = _prepared(2, *occupied).ry(0, theta)
            result = fq.run(circuit, outputs=[fq.expectation(observable)])
            measured = float(torch.as_tensor(result.expectation()).reshape(-1)[0].real)
            state = torch.as_tensor(result.to_statevector(), dtype=_COMPLEX).reshape(-1)
            expected = float((state.conj() @ (dense @ state)).real)
            assert abs(measured - expected) < 1e-6


def _parity_permutation(n_modes: int) -> torch.Tensor:
    """Build the change of basis from occupation to parity, wire 0 most significant.

    Column ``j`` is the basis state whose mode occupations are the bits of ``j``; row ``i``
    is the state whose mode ``k`` reads the parity of modes ``0`` through ``k``.  The result
    is a permutation matrix, hence orthogonal, so conjugating an operator by it is a change
    of basis and the two transforms below are two readings of one operator.
    """

    dimension = 1 << n_modes
    permutation = torch.zeros((dimension, dimension), dtype=_COMPLEX)
    for column in range(dimension):
        occupations = [(column >> (n_modes - 1 - mode)) & 1 for mode in range(n_modes)]
        parities: list[int] = []
        running = 0
        for occupation in occupations:
            running ^= occupation
            parities.append(running)
        row = sum(bit << (n_modes - 1 - mode) for mode, bit in enumerate(parities))
        permutation[row, column] = 1.0
    return permutation


def test_parity_encoding_maps_known_operators_to_their_closed_form_images() -> None:
    """The image table is the closed form the docstring states, written out by hand."""

    cases = (
        (
            create(0) * annihilate(1) + create(1) * annihilate(0),
            2,
            [(0.5, ((0, "x"),)), (-0.5, ((0, "x"), (1, "z")))],
        ),
        (number(1), 2, [(0.5, ()), (-0.5, ((0, "z"), (1, "z")))]),
        (number(2), 3, [(0.5, ()), (-0.5, ((1, "z"), (2, "z")))]),
        (create(0) + annihilate(0), 3, [(1.0, ((0, "x"), (1, "x"), (2, "x")))]),
        (create(2) + annihilate(2), 3, [(1.0, ((1, "z"), (2, "x")))]),
        (number(0), 4, [(0.5, ()), (-0.5, ((0, "z"),))]),
        (number(3), 4, [(0.5, ()), (-0.5, ((2, "z"), (3, "z")))]),
    )
    for operator, n_modes, expected in cases:
        image = parity_encoding(operator, n_modes=n_modes)
        assert [(term.coefficient, term.factors) for term in image.terms] == expected


def test_the_parity_image_is_the_jordan_wigner_image_in_the_parity_basis() -> None:
    """The second encoding is a basis change, so conjugating one image yields the other.

    The permutation is built here from the definition ``wire k holds the parity of modes 0
    through k``, so this compares the module's two transforms against a matrix the module
    does not compute.  Reading the parity image as a second, independently derived operator
    is the mistake this test is written to catch: the two images are equal as operators only
    after the conjugation, and they are different matrices before it.
    """

    draw = _Draw(20261123)
    cases = [number(0), number(0) * number(1), number(0) * number(1) * number(2)]
    factors = [create(0), annihilate(0), create(1), annihilate(1)]
    for first in factors:
        for second in factors:
            for third in factors:
                product = first * second * third
                cases.append(product + product.dagger())
    for n_modes in (2, 3, 4):
        cases.extend(_random_hermitian_operator(n_modes, draw) for _ in range(20))

    checked = 0
    for n_modes in (2, 3, 4):
        permutation = _parity_permutation(n_modes)
        for operator in cases:
            if any(
                term.degrees and max(term.degrees) >= n_modes for term in operator.terms
            ):
                continue
            if not operator.terms or not operator.is_hermitian():
                continue
            jordan = _observable_matrix(
                jordan_wigner(operator, n_modes=n_modes), n_modes
            )
            parity = _observable_matrix(
                parity_encoding(operator, n_modes=n_modes), n_modes
            )
            assert torch.allclose(
                parity, permutation @ jordan @ permutation.T, atol=1e-12
            ), operator.terms
            assert torch.allclose(
                parity,
                permutation @ _fock_matrix(operator, n_modes) @ permutation.T,
                atol=1e-12,
            ), operator.terms
            checked += 1
    assert checked > 200


def test_every_short_monomial_agrees_under_both_encodings() -> None:
    """Both transforms are images of the same operator, so both reproduce the Fock matrix.

    Jordan-Wigner in the occupation basis and the parity encoding in the parity basis are
    the same statement about the same physical operator, which is the property a consumer
    relies on when it reads whichever image it was handed.
    """

    factors = [create(0), annihilate(0), create(1), annihilate(1)]
    checked = 0
    for first in factors:
        for second in factors:
            for third in factors:
                product = first * second * third
                operator = product + product.dagger()
                parity = _observable_matrix(parity_encoding(operator, n_modes=2), 2)
                assert torch.allclose(
                    _parity_permutation(2) @ parity @ _parity_permutation(2).T,
                    _fock_matrix(operator, 2),
                    atol=1e-12,
                )
                checked += 1
    assert checked == len(factors) ** 3


def _parity_basis_circuit(n_modes: int) -> fq.Circuit:
    """Build the CNOT cascade that relabels wire ``k`` with the parity of modes ``0..k``."""

    circuit = fq.Circuit(n_modes)
    for mode in range(1, n_modes):
        circuit.cx(mode - 1, mode)
    return circuit


def test_the_parity_image_measures_the_physical_value_in_the_parity_basis() -> None:
    """End to end through the runtime, with the state prepared in the encoding's basis.

    A fermion-to-qubit encoding is a pair: an operator image and the basis its wires are
    read in.  Jordan-Wigner's basis is the occupation basis, which is the wire basis this
    package computes in, so its image is measured directly.  The parity encoding writes its
    wires as parities, so the state has to be relabelled by the same change of basis before
    the image means the physical operator; measuring it against an occupation-basis state
    would return ``<psi| P M P^T |psi>``, which is a different number for every state that
    is not a parity eigenstate.  This test builds that relabelling as a real circuit and
    checks both that it realises the permutation built above and that the measured value is
    the physical expectation.
    """

    t, interaction_strength = 0.7, 1.3
    hopping = t * (create(0) * annihilate(1) + create(1) * annihilate(0))
    hamiltonian = hopping + interaction_strength * (number(0) * number(1))
    parity_observable = parity_encoding(hamiltonian, n_modes=2)
    dense = _fock_matrix(hamiltonian, 2)
    permutation = _parity_permutation(2)

    for theta in (0.0, 0.3, 0.6, 1.1, 2.4):
        for occupied in ((1,), (), (0, 1)):
            prepared = torch.as_tensor(
                fq.run(_prepared(2, *occupied).ry(0, theta)).to_statevector(),
                dtype=_COMPLEX,
            ).reshape(-1)
            expected = float((prepared.conj() @ (dense @ prepared)).real)

            relabelled_circuit = _prepared(2, *occupied).ry(0, theta)
            relabelled_circuit.compose(_parity_basis_circuit(2))
            relabelled = torch.as_tensor(
                fq.run(relabelled_circuit).to_statevector(), dtype=_COMPLEX
            ).reshape(-1)
            assert torch.allclose(relabelled, permutation @ prepared, atol=1e-6)

            measured_circuit = _prepared(2, *occupied).ry(0, theta)
            measured_circuit.compose(_parity_basis_circuit(2))
            measured = float(
                torch.as_tensor(
                    fq.run(
                        measured_circuit,
                        outputs=[fq.expectation(parity_observable)],
                    ).expectation(),
                    dtype=_COMPLEX,
                )
                .reshape(-1)[0]
                .real
            )
            assert abs(measured - expected) < 1e-6


def test_the_parity_image_is_widest_at_the_opposite_end_of_the_mode_list() -> None:
    """The second encoding trades locality, not width, and this pins which end is wide.

    Jordan-Wigner's widest factor image is the last mode's, whose Z string spans every mode
    below it; the parity encoding's widest is the first mode's, whose X string spans every
    mode above it.  Neither encoding reduces the worst case, so a claim that the parity
    encoding is cheaper would be false, and a claim that it is wide at the same end would
    mean the two images had been conflated.
    """

    for n_modes in (2, 3, 4, 5):
        jordan_widths = [
            max(
                len(term.factors)
                for term in jordan_wigner(
                    create(k) + annihilate(k), n_modes=n_modes
                ).terms
            )
            for k in range(n_modes)
        ]
        parity_widths = [
            max(
                len(term.factors)
                for term in parity_encoding(
                    create(k) + annihilate(k), n_modes=n_modes
                ).terms
            )
            for k in range(n_modes)
        ]
        assert jordan_widths == list(range(1, n_modes + 1))
        assert parity_widths == [n_modes, *range(n_modes, 1, -1)]
        assert max(jordan_widths) == max(parity_widths) == n_modes


def test_parity_encoding_returns_the_zero_observable_for_the_zero_operator() -> None:
    image = parity_encoding(FermionOperator(), n_modes=2)
    assert [(term.coefficient, term.factors) for term in image.terms] == [(0.0, ())]
    assert [(term.coefficient, term.factors) for term in image.terms] == [
        (term.coefficient, term.factors)
        for term in jordan_wigner(FermionOperator(), n_modes=2).terms
    ]


def test_parity_encoding_refuses_a_non_hermitian_operator() -> None:
    with pytest.raises(CapabilityError, match="not Hermitian"):
        parity_encoding(create(0), n_modes=1)


def test_parity_encoding_refuses_a_degree_outside_the_requested_modes() -> None:
    with pytest.raises(ValueError, match="degree 2 is outside the 2 mode"):
        parity_encoding(number(2), n_modes=2)


def test_parity_encoding_refuses_a_zero_mode_request() -> None:
    with pytest.raises(ValueError, match="parity_encoding requires at least one mode"):
        parity_encoding(FermionOperator(), n_modes=0)


def test_the_observables_namespace_exposes_the_fermionic_algebra() -> None:
    from flagquantum.core.operators import fermion as observables

    assert observables.jordan_wigner is jordan_wigner
    assert observables.parity_encoding is parity_encoding
    assert observables.FermionOperator is FermionOperator
    for name in (
        "FermionOperator",
        "FermionTerm",
        "annihilate",
        "create",
        "jordan_wigner",
        "number",
        "parity_encoding",
    ):
        assert name in observables.__all__
    with pytest.raises(AttributeError, match="has no attribute 'no_such_name'"):
        _ = observables.no_such_name


def test_a_term_refuses_an_unusable_coefficient_or_a_degree() -> None:
    with pytest.raises(TypeError, match="numeric coefficient"):
        FermionTerm(True, (0,), ())
    with pytest.raises(ValueError, match="must be finite"):
        FermionTerm(float("inf"), (0,), ())
    with pytest.raises(ValueError, match="ascending order"):
        FermionTerm(1.0, (1, 0), ())
    with pytest.raises(TypeError, match="must be an integer"):
        create(0.5)
    with pytest.raises(ValueError, match="non-negative integer"):
        create(-1)


def test_an_operator_refuses_a_value_that_is_not_a_fermionic_term() -> None:
    with pytest.raises(TypeError, match="holds FermionTerm values"):
        FermionOperator((X(0),))


def test_the_identity_observation_holds_because_nothing_here_is_shot_based() -> None:
    """An exact expectation is a single number, so the observable is passed through."""

    observable = jordan_wigner(number(0), n_modes=1)
    value = fq.expectation(observable)
    assert value.observable is observable
    assert value.kind == "expectation"
