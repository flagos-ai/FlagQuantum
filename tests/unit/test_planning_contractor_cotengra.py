"""Numerical execution of native contraction trees."""

import pytest

from flagquantum.simulation.tensor_network import planning as tn
from flagquantum.simulation.tensor_network.array_examples import make_arrays_from_eq

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]

pytest.importorskip("autoray")
np = pytest.importorskip("numpy")


@pytest.mark.parametrize(
    "eq",
    ["aab,bc,ca->", "ab,bc,bd->dac", "ii->", "abc,dc->dba", ",ab,->ba", "ab,cd->acbd"],
)
@pytest.mark.parametrize("implementation", ["native", "autoray"])
def test_contract(eq, implementation):
    arrays = make_arrays_from_eq(eq, seed=17, dtype="complex128")
    tree = tn.einsum_tree(eq, *(x.shape for x in arrays))
    expected = np.einsum(eq, *arrays)
    for prefer in (False, True):
        result = tree.contract(
            arrays, implementation=implementation, prefer_einsum=prefer
        )
        np.testing.assert_allclose(result, expected)
        m, e = tree.contract(
            arrays,
            strip_exponent=True,
            implementation=implementation,
            prefer_einsum=prefer,
        )
        np.testing.assert_allclose(m * 10**e, expected)


def test_chunks_slices_and_projections():
    eq = "ab,bc,cd->da"
    arrays = make_arrays_from_eq(eq, seed=10)
    tree = tn.einsum_tree(eq, *(x.shape for x in arrays))
    expected = np.einsum(eq, *arrays)
    fn = tree.get_contractor()
    assert fn is tree.get_contractor()
    for ix in "bad":
        tree.remove_ind_(ix)
    assert tree.get_contractor() is not fn
    np.testing.assert_allclose(tree.contract(arrays), expected)
    chunks = list(tree.gen_output_chunks(arrays, with_key=True, strip_exponent=True))
    assert len(chunks) == expected.size
    for (m, e), key in chunks:
        np.testing.assert_allclose(m * 10**e, expected[key["d"], key["a"]])
    projected = tn.einsum_tree(eq, *(x.shape for x in arrays)).remove_ind(
        "d", project=1
    )
    np.testing.assert_allclose(projected.contract(arrays), expected[1:2])


def test_broadcast_slicing_and_zero():
    a = np.ones((2, 1))
    b = np.arange(12.0).reshape(3, 4)
    tree = tn.einsum_tree("ab,bc->ac", a.shape, b.shape)
    for t in (tree, tree.remove_ind("b")):
        np.testing.assert_allclose(t.contract([a, b]), np.einsum("ab,bc->ac", a, b))
        m, e = t.contract([a * 0, b], strip_exponent=True, check_zero=True)
        assert e == 0 and np.all(m == 0)


def test_context_and_benchmark():
    from flagquantum.simulation.tensor_network.array_contractor import (
        default_implementation,
        get_default_implementation,
    )

    tree = tn.einsum_tree("ij,jk->ik", (2, 3), (3, 4))
    old = tree.get_contractor()
    with default_implementation("native"):
        assert get_default_implementation() == "native"
        assert tree.get_contractor() is not old
    assert tree.get_contractor() is old
    assert tree.benchmark(max_time=0, min_reps=2)["time_per_slice"] > 0


def test_torch_gradient():
    torch = pytest.importorskip("torch")
    arrays = [
        torch.randn(*s, dtype=torch.float64, requires_grad=True)
        for s in [(2, 3), (3, 4), (4, 5)]
    ]
    eq = "ab,bc,cd->ad"
    tree = (
        tn.einsum_tree(eq, *(x.shape for x in arrays)).remove_ind("b").remove_ind("d")
    )
    expected = torch.einsum(eq, *arrays)
    result = tree.contract(arrays)
    torch.testing.assert_close(result, expected)
    actual = torch.autograd.grad(result.square().sum(), arrays)
    target = torch.autograd.grad(expected.square().sum(), arrays)
    for x, y in zip(actual, target, strict=True):
        torch.testing.assert_close(x, y)


def test_reuse_contractor_across_array_backends():
    torch = pytest.importorskip("torch")
    tree = tn.einsum_tree("ij,jk->ik", (2, 3), (3, 4))
    contract = tree.get_contractor(implementation="autoray")
    a = np.arange(6.0).reshape(2, 3)
    b = np.arange(12.0).reshape(3, 4)
    x = torch.tensor(a, requires_grad=True)
    y = torch.tensor(b, requires_grad=True)
    np.testing.assert_allclose(contract(a, b), a @ b)
    result = contract(x, y)
    torch.testing.assert_close(result, x @ y)
    actual = torch.autograd.grad(result.sum(), (x, y))
    expected = torch.autograd.grad((x @ y).sum(), (x, y))
    torch.testing.assert_close(actual, expected)
    np.testing.assert_allclose(contract(a, b), a @ b)
