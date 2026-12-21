"""Exercise the generic contraction API without a reference optimizer."""

from importlib import import_module

import pytest

from flagquantum.simulation.tensor_network import planning

pytestmark = [pytest.mark.integration, pytest.mark.ftqc_reference]

pytest.importorskip("autoray")
np = pytest.importorskip("numpy")
ops = import_module("flagquantum.simulation.tensor_network.array_interface")


@pytest.mark.parametrize(
    "eq,shapes",
    [
        ("ij,jk,kl->il", [(2, 3), (3, 4), (4, 5)]),
        ("...ij,...jk->...ik", [(5, 2, 3), (1, 3, 4)]),
        ("aba->ba", [(3, 2, 3)]),
        ("...,...ab->ba...", [(), (2, 3, 4, 5)]),
        ("ij,jk,k->i", [(2, 3), (3, 4), (4,)]),
    ],
)
def test_einsum_expression(eq, shapes):
    rng = np.random.default_rng(333)
    arrays = [rng.normal(size=s) for s in shapes]
    expected = np.einsum(eq, *arrays)
    expr = ops.einsum_expression(eq, *shapes)
    assert expr is ops.contract_expression(eq, *shapes)
    assert expr is not ops.einsum_expression(eq, *shapes, cache=False)
    np.testing.assert_allclose(expr(*arrays), expected)
    np.testing.assert_allclose(ops.contract(eq, *arrays), expected)
    m, e = ops.einsum(eq, *arrays, strip_exponent=True)
    np.testing.assert_allclose(m * 10**e, expected)


def test_label_order_and_interleaved():
    x = np.arange(6.0).reshape(2, 3)
    y = np.arange(12.0).reshape(3, 4)
    expected = (x @ y).T
    for result in [
        ops.ncon([x, y], [[-2, 1], [1, -1]], optimize="ncon"),
        ops.einsum(x, [0, 1], y, [1, 2], [2, 0]),
        ops.array_contract([x, y], [[None, 2], [2, "a"]], ["a", None]),
    ]:
        np.testing.assert_allclose(result, expected)


def test_constants_and_conversions():
    x = np.arange(6.0).reshape(2, 3)
    y = np.arange(12.0).reshape(3, 4)
    eq = "ij,jk->ik"
    fixed = ops.einsum_expression(eq, x, y, constants=[0, 1])
    np.testing.assert_allclose(fixed(), x @ y)
    expr = ops.einsum_expression(
        eq, x, y.shape, constants=[0], via=(np.asarray, lambda a: a + 1)
    )
    np.testing.assert_allclose(expr(y), x @ y + 1)
    scaled = ops.einsum_expression(
        eq, x, y.shape, constants=[0], strip_exponent=True, check_zero=True
    )
    m, e = scaled(y)
    np.testing.assert_allclose(m * 10**e, x @ y)
    with pytest.raises(ValueError):
        ops.einsum_expression(eq, x.shape, y.shape, constants=[2])


def test_sliced_expression():
    rng = np.random.default_rng(43)
    arrays = [rng.normal(size=s) for s in [(2, 3), (3, 4), (4, 5)]]
    eq = "ij,jk,kl->il"
    shapes = [a.shape for a in arrays]
    tree = planning.einsum_tree(eq, *shapes).remove_ind("k").remove_ind("i")
    fn = ops.einsum_expression(eq, *shapes, optimize=tree)
    np.testing.assert_allclose(fn(*arrays), np.einsum(eq, *arrays))
