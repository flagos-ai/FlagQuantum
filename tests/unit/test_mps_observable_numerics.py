import pytest
import torch

from flagquantum.runtime.executors.mps.reverse_observables import (
    parse_mps_heisenberg_terms,
)
from flagquantum.runtime.executors.mps.state import RankOwnedMPSState
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.observables import (
    mps_heisenberg_local_scan,
    mps_z_zz_local_scan,
    transfer_mps_operator_environment,
    transfer_mps_operator_right_environment,
)

pytestmark = pytest.mark.unit


def _site(bit: int) -> torch.Tensor:
    tensor = torch.zeros((1, 1, 2, 1), dtype=torch.complex128)
    tensor[0, 0, bit, 0] = 1
    return tensor


def test_local_z_zz_scan_tracks_single_and_adjacent_channels() -> None:
    base = torch.ones((1, 1, 1), dtype=torch.complex128)
    outputs = mps_z_zz_local_scan(
        (base, torch.zeros_like(base), torch.zeros_like(base), torch.zeros_like(base)),
        (_site(0), _site(1)),
        (0, 1),
        {0: (0,)},
        {1: (1,)},
        compiled=False,
    )

    torch.testing.assert_close(outputs[2].real, torch.ones_like(base.real))
    torch.testing.assert_close(outputs[3].real, -torch.ones_like(base.real))


def test_local_heisenberg_scan_matches_product_state_energy() -> None:
    base = torch.ones((1, 1, 1), dtype=torch.complex128)
    zeros = tuple(torch.zeros_like(base) for _ in range(4))
    coefficients = (
        torch.tensor([1.0, 2.0]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        torch.tensor([3.0]),
    )

    outputs = mps_heisenberg_local_scan(
        (base, *zeros),
        (_site(0), _site(0)),
        (0, 1),
        coefficients,
    )

    torch.testing.assert_close(
        outputs[-1].real,
        torch.full_like(base.real, 6.0),
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_heisenberg_scan_preserves_bell_correlations_and_gradients(
    dtype: torch.dtype,
) -> None:
    left = torch.zeros((1, 1, 2, 2), dtype=dtype)
    right = torch.zeros((1, 2, 2, 1), dtype=dtype)
    left[0, 0, 0, 0] = left[0, 0, 1, 1] = 2**-0.5
    right[0, 0, 0, 0] = right[0, 1, 1, 0] = 1
    base = torch.ones((1, 1, 1), dtype=dtype)
    real_dtype = base.real.dtype
    field = torch.tensor([0.3, -0.7], dtype=real_dtype, requires_grad=True)
    x = torch.tensor([2.0], dtype=real_dtype, requires_grad=True)
    y = torch.tensor([-3.0], dtype=real_dtype, requires_grad=True)
    z = torch.tensor([4.0], dtype=real_dtype, requires_grad=True)

    outputs = mps_heisenberg_local_scan(
        (base, *(torch.zeros_like(base) for _ in range(4))),
        (left, right),
        (0, 1),
        (field, x, y, z),
    )
    energy = outputs[-1].real.sum()
    energy.backward()

    torch.testing.assert_close(energy, torch.tensor(9.0, dtype=real_dtype))
    torch.testing.assert_close(field.grad, torch.zeros_like(field))
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    torch.testing.assert_close(y.grad, -torch.ones_like(y))
    torch.testing.assert_close(z.grad, torch.ones_like(z))


@pytest.mark.parametrize(
    ("dtype", "tolerance"),
    [(torch.complex64, 1e-4), (torch.complex128, 1e-10)],
)
@pytest.mark.parametrize(
    ("left", "physical", "right"),
    [
        (2, 2, 1),
        (7, 4, 1),
        (3, 2, 5),
        (64, 2, 1),
        (1, 2, 4),
        (9, 3, 4),
    ],
)
def test_right_transfer_folds_the_leg_it_names_when_the_bonds_differ(
    dtype: torch.dtype,
    tolerance: float,
    left: int,
    physical: int,
    right: int,
) -> None:
    """The two bond legs of a site tensor are different legs.

    ``T[i, p, r]`` contracts the left bond ``i`` with the site to its left and
    the right bond ``r`` with the site to its right, and the reverse scan hands
    this function an environment on ``r``. The folded form reshapes the bra
    tensor by fusing one bond leg with the physical leg, so a reshaped extent
    taken from the wrong leg is only reusable while the two are equal -- and a
    chain is bond-uniform only in its interior. The rightmost tensor of the scan
    is ``(batch, chi, physical, 1)``, so the square case is the one shape the
    scan never presents first.
    """

    generator = torch.Generator().manual_seed(17)
    environment = torch.randn((1, right, right), generator=generator, dtype=dtype)
    tensor = torch.randn((1, left, physical, right), generator=generator, dtype=dtype)
    operator = torch.randn((physical, physical), generator=generator, dtype=dtype)

    expected = _reference_right_transfer(environment, tensor, operator)
    actual = transfer_mps_operator_right_environment(tensor, operator, environment)

    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def _reference_right_transfer(
    environment: torch.Tensor,
    tensor: torch.Tensor,
    operator: torch.Tensor,
) -> torch.Tensor:
    """The four-operand contraction the right transfer is a reassociation of."""

    return torch.einsum(
        "bipr,pq,bjqs,brs->bij",
        tensor.conj(),
        operator,
        tensor,
        environment,
    )


@pytest.mark.parametrize(
    ("dtype", "tolerance"),
    [(torch.complex64, 1e-4), (torch.complex128, 1e-10)],
)
@pytest.mark.parametrize(
    ("batch", "bond", "physical"),
    [(1, 64, 2), (1, 4, 2), (3, 8, 2), (2, 16, 3)],
)
def test_right_transfer_reassociation_matches_the_four_operand_form(
    dtype: torch.dtype,
    tolerance: float,
    batch: int,
    bond: int,
    physical: int,
) -> None:
    """The folded right transfer is the same map, not a similar one.

    The tolerance is the arithmetic's own: a complex64 contraction of this shape
    accumulates ``bond`` terms per output element, so float32 rounding alone
    reaches ~1e-5. A wrong reassociation is not near that scale -- the recorded
    mis-derived form differs by O(1) relative -- so the bound still discriminates.
    """

    generator = torch.Generator().manual_seed(11)
    environment = torch.randn((batch, bond, bond), generator=generator, dtype=dtype)
    tensor = torch.randn(
        (batch, bond, physical, bond), generator=generator, dtype=dtype
    )
    operator = torch.randn((physical, physical), generator=generator, dtype=dtype)

    expected = _reference_right_transfer(environment, tensor, operator)
    actual = transfer_mps_operator_right_environment(tensor, operator, environment)

    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def test_right_transfer_reassociation_keeps_gradients_through_both_operands() -> None:
    """The reassociation must preserve the differentiated path, not just values."""

    batch, bond, physical = 1, 8, 2
    environment = torch.randn((batch, bond, bond), dtype=torch.complex128)

    def _loss(folded: bool) -> tuple[torch.Tensor, ...]:
        generator = torch.Generator().manual_seed(23)
        tensor = torch.randn(
            (batch, bond, physical, bond),
            generator=generator,
            dtype=torch.complex128,
            requires_grad=True,
        )
        operator = torch.randn(
            (physical, physical),
            generator=generator,
            dtype=torch.complex128,
            requires_grad=True,
        )
        if folded:
            value = transfer_mps_operator_right_environment(
                tensor, operator, environment
            )
        else:
            value = _reference_right_transfer(environment, tensor, operator)
        torch.real(value.square().sum()).backward()
        return (
            value.detach(),
            tensor.grad.detach(),
            operator.grad.detach(),
        )

    expected_value, expected_tensor_grad, expected_operator_grad = _loss(False)
    actual_value, actual_tensor_grad, actual_operator_grad = _loss(True)

    torch.testing.assert_close(actual_value, expected_value, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(
        actual_tensor_grad, expected_tensor_grad, rtol=1e-10, atol=1e-10
    )
    torch.testing.assert_close(
        actual_operator_grad, expected_operator_grad, rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_left_and_right_transfers_are_adjoint_on_the_same_site(
    dtype: torch.dtype,
) -> None:
    """The two directions act as a map and its transpose on the environment.

    Both scans contract the same site operator into
    ``B[(i, j), (r, s)] = sum_{p, q} conj(T[i, p, r]) O[p, q] T[j, q, s]``; the
    left scan applies that map to the environment and the right scan applies its
    transpose. The inner-product identity below holds only if both directions
    still build the same ``B``, so it fails if an edit changes one and not the
    other -- which a value comparison against a re-typed einsum cannot catch.
    """

    generator = torch.Generator().manual_seed(5)
    tensor = torch.randn((1, 8, 2, 8), generator=generator, dtype=dtype)
    operator = torch.randn((2, 2), generator=generator, dtype=dtype)
    left_environment = torch.randn((1, 8, 8), generator=generator, dtype=dtype)
    right_environment = torch.randn((1, 8, 8), generator=generator, dtype=dtype)

    mapped = transfer_mps_operator_environment(left_environment, tensor, operator)
    transposed = transfer_mps_operator_right_environment(
        tensor, operator, right_environment
    )

    left_inner = torch.sum(mapped * right_environment)
    right_inner = torch.sum(left_environment * transposed)

    # Measured: the identity holds to 1.5e-5 in complex64 (float32 accumulation
    # over this many terms) while a mismatched ``B`` differs by 1.6e1, so this
    # bound sits four orders of magnitude below the failure signal.
    torch.testing.assert_close(left_inner, right_inner, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("wire", [0, 2])
def test_heisenberg_block_transfer_matches_all_channels_and_vjps(
    dtype: torch.dtype, wire: int
) -> None:
    """Check both physical legs on a batched, asymmetric, noncontiguous site."""
    generator = torch.Generator().manual_seed(701)

    def random(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, dtype=dtype, generator=generator, requires_grad=True)

    tensor = random(2, 3, 5, 2).transpose(2, 3)
    inputs = tuple(random(2, 3, 3) for _ in range(5))
    coefficients = tuple(random(4).real for _ in range(4))
    norm, x, y, z, energy = inputs
    field, jx, jy, jz = coefficients
    identity = torch.eye(2, dtype=dtype)
    px = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    py = torch.tensor([[0, -1j], [1j, 0]], dtype=dtype)
    pz = torch.diag(torch.tensor([1, -1], dtype=dtype))

    def transfer(env: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bij,bipr,pq,bjqs->brs", env, tensor.conj(), op, tensor)

    channels = tuple(transfer(norm, op) for op in (identity, px, py, pz))
    total = transfer(energy, identity) + field[wire] * channels[3]
    if wire:
        total = total + jx[wire - 1] * transfer(x, px)
        total = total + jy[wire - 1] * transfer(y, py)
        total = total + jz[wire - 1] * transfer(z, pz)
    expected = (*channels, total)
    actual = mps_heisenberg_local_scan(inputs, (tensor,), (wire,), coefficients)
    seeds = tuple(random(2, 5, 5).detach() for _ in expected)
    variables = (tensor, *inputs, *coefficients)
    reference = torch.autograd.grad(expected, variables, seeds, allow_unused=True)
    gradients = torch.autograd.grad(actual, variables, seeds, allow_unused=True)
    tolerance = 5e-5 if dtype == torch.complex64 else 1e-11
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(gradients, reference, atol=tolerance, rtol=tolerance)


def _coefficient_state(n, dtype):
    return RankOwnedMPSState(
        n,
        1,
        0,
        1,
        MPSConfig(),
        {i: _site(0).to(dtype) for i in range(n)},
        (tuple(range(n)),),
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("n", [1, 2, 7])
def test_heisenberg_packed_scalars_match_tensor_terms(n, dtype):
    state = _coefficient_state(n, dtype)
    terms = [({n - 1: "Z"}, -0.37)]
    if n > 1:
        terms.extend(
            [
                ({n - 1: "X", n - 2: "x"}, 2),
                ({1: "Y", 0: "y"}, -0.4),
                ({0: "z", 1: "z", n: "i"}, 0.13),
            ]
        )
    actual = parse_mps_heisenberg_terms(state, terms)
    expected = parse_mps_heisenberg_terms(
        state, [(ops, torch.tensor(v, dtype=torch.float64)) for ops, v in terms]
    )
    for a, b in zip(actual, expected, strict=True):
        assert a.dtype == b.dtype and torch.equal(a, b)


def test_heisenberg_duplicate_coefficient_accumulation_and_gradients():
    state = _coefficient_state(2, torch.complex64)
    terms = [({0: "z"}, v) for v in (2.0**24, 1.0, -(2.0**24))]
    assert parse_mps_heisenberg_terms(state, terms)[0][0].item() == 0
    value = torch.tensor([0.5], requires_grad=True)
    result = parse_mps_heisenberg_terms(
        state, terms + [({1: "z"}, value), ({0: "y", 1: "y"}, value)]
    )
    (result[0].sum() + 2 * result[2].sum()).backward()
    assert value.grad.item() == 3
    assert parse_mps_heisenberg_terms(state, [({0: "z"}, torch.ones(2))]) is None
    assert parse_mps_heisenberg_terms(state, [({1: "z", 2: "z"}, 1.0)]) is None


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("batch", [1, 3])
def test_two_channel_field_scan_matches_full_mpo_and_vjp(dtype, batch):
    from flagquantum.simulation.mps.observables import (
        mps_z_field_local_scan,
        mps_z_field_pullback,
    )

    rng = torch.Generator().manual_seed(319)

    def leaf(*shape):
        return torch.randn(*shape, generator=rng, dtype=dtype, requires_grad=True)

    norm, energy = leaf(batch, 2, 2), leaf(batch, 2, 2)
    sites = (leaf(batch, 2, 2, 5), leaf(batch, 3, 2, 5).transpose(1, 3))
    field = torch.randn(4, generator=rng, dtype=norm.real.dtype, requires_grad=True)
    zero = torch.zeros_like(norm)
    full = mps_heisenberg_local_scan(
        (norm, zero, zero, zero, energy),
        sites,
        (1, 2),
        (field,) + (field.new_zeros(3),) * 3,
    )
    expected = (full[0], full[-1])
    transfers = []
    actual = mps_z_field_local_scan(
        (norm, energy), sites, (1, 2), field, transfers=transfers
    )
    incoming = tuple(torch.randn(t.shape, dtype=dtype, generator=rng) for t in actual)
    variables = (norm, energy, *sites, field)
    tolerance = 1e-4 if dtype == torch.complex64 else 1e-11
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    reference = torch.autograd.grad(actual, variables, incoming)
    torch.testing.assert_close(
        mps_z_field_pullback(transfers, torch.stack(incoming)),
        reference[:-1],
        atol=tolerance,
        rtol=tolerance,
    )
    torch.testing.assert_close(
        reference,
        torch.autograd.grad(expected, variables, incoming),
        atol=tolerance,
        rtol=tolerance,
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("fits", [True, False])
def test_field_pullback_publishes_channels_with_bounded_storage(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, fits: bool
) -> None:
    from unittest.mock import patch

    from flagquantum.simulation.mps import observables as obs

    rng = torch.Generator().manual_seed(572)
    inputs = tuple(torch.randn(2, 3, 3, dtype=dtype, generator=rng) for _ in range(2))
    tensors = (
        torch.randn(2, 3, 2, 4, dtype=dtype, generator=rng),
        torch.randn(2, 5, 2, 4, dtype=dtype, generator=rng).transpose(1, 3),
    )
    transfers: list[obs.ZFieldTransfer] = []
    obs.mps_z_field_local_scan(
        inputs, tensors, (0, 1), torch.tensor([0.3, -0.7]), transfers=transfers
    )
    seed = torch.randn(2, 2, 5, 5, dtype=dtype, generator=rng)
    reference = obs.mps_z_field_pullback(transfers, seed)
    required = 4 * 2 * (4 * 7 + 5 * 9) * seed.element_size()
    monkeypatch.setattr(
        obs, "_FIELD_DEFERRED_BYTES", required if fits else required - 1
    )
    published: list[torch.Tensor] = []
    with patch.object(
        obs, "_field_site_gradient", wraps=obs._field_site_gradient
    ) as site:

        def record(value: torch.Tensor) -> None:
            assert site.call_count == (0 if fits else len(transfers))
            published.append(value)

        actual = obs.mps_z_field_pullback(transfers, seed, on_channels=record)
        assert site.call_count == len(transfers)
    assert len(published) == 1
    torch.testing.assert_close(published[0], torch.stack(reference[:2]), atol=0, rtol=0)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@pytest.mark.parametrize("selected", [set(), {2}, {0, 2}])
def test_field_pullback_saves_only_requested_operands(selected: set[int]) -> None:
    from flagquantum.simulation.mps import observables as obs

    rng = torch.Generator().manual_seed(140)
    inputs = tuple(
        torch.randn(2, 3, 3, dtype=torch.complex128, generator=rng) for _ in range(2)
    )
    tensors = tuple(
        torch.randn(2, 3, 2, 3, dtype=torch.complex128, generator=rng) for _ in range(3)
    )
    field = torch.tensor([0.3, 0.1, -0.7])
    seed = torch.randn(2, 2, 3, 3, dtype=torch.complex128, generator=rng)
    full: list[obs.ZFieldTransfer] = []
    subset: list[obs.ZFieldTransfer] = []
    order = (2, 1, 0)
    obs.mps_z_field_local_scan(inputs, tensors, order, field, transfers=full)
    obs.mps_z_field_local_scan(
        inputs, tensors, order, field, transfers=subset, adjoint_qubits=selected
    )
    for q, transfer in zip(order, subset, strict=True):
        assert (transfer.channels is not None) == (q in selected)
        assert (transfer.ket is not None) == (q in selected)
    gradients = obs.mps_z_field_pullback(full, seed)
    expected = (
        *gradients[:2],
        *(gradients[i + 2] for i, q in enumerate(order) if q in selected),
    )
    for callback in (None, lambda _: None):
        actual = obs.mps_z_field_pullback(subset, seed, on_channels=callback)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
