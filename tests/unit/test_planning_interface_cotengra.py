"""Native array and einsum planning against cotengra 0.8.3."""

import pytest

from flagquantum.simulation.tensor_network import planning as tn

pytestmark = pytest.mark.unit

SHAPES = ((2, 3), (3, 4), (4, 5))
INPUTS = ("ab", "bc", "cd")


@pytest.mark.parametrize(
    "optimize",
    ["auto", "auto-hq", "greedy", "dp", "optimal-outer", [(0, 1), (0, 1)], ["b", "c"]],
)
def test_paths(optimize):
    ctg = pytest.importorskip("cotengra")
    opts = dict(shapes=SHAPES, optimize=optimize)
    path = tn.array_contract_path(INPUTS, **opts)
    assert path == ctg.array_contract_path(INPUTS, **opts)
    assert path is tn.array_contract_path(INPUTS, **opts)
    tree = tn.array_contract_tree(INPUTS, **opts)
    reference = ctg.array_contract_tree(INPUTS, **opts)
    assert tree.get_path() == reference.get_path()
    assert tree.total_flops() == reference.total_flops()


@pytest.mark.parametrize(
    "args",
    [
        ("...ij,...jk,kl->...il", (6, 2, 3), (6, 3, 4), (4, 5)),
        ("...ij,...jk", (7, 6, 2, 3), (6, 3, 4)),
        ((2, 3), [8, 3], (3, 4), [3, 1], (4, 5), [1, 12], [12, 8]),
        ("ii->", (5, 5)),
        ("ab,bc->ca", (2, 3), (3, 4)),
    ],
)
def test_einsum_trees(args):
    ctg = pytest.importorskip("cotengra")
    native = tn.einsum_tree(*args, sort_contraction_indices=True)
    other = ctg.einsum_tree(*args, sort_contraction_indices=len(args) > 2)
    assert native.inputs == other.inputs
    assert native.output == other.output
    assert native.size_dict == other.size_dict
    assert native.get_path() == other.get_path()
    assert (
        tn.find_tree(native.inputs, native.output, native.size_dict, native) is native
    )


def test_preset_invalidation_and_tree_dispatch():
    first = ((0, 1), (0, 1))
    second = ((1, 2), (0, 1))
    tn.register_preset(
        ["test-a", "test-b"], lambda *_: first, register_opt_einsum=False
    )

    def path(name):
        return tn.array_contract_path(INPUTS, shapes=SHAPES, optimize=name)

    assert path("test-a") == path("test-b") == first
    tn.register_preset(
        "test-a", lambda *_: second, register_opt_einsum=False, compressed=True
    )
    assert path("test-a") == second
    tree = tn.array_contract_tree(INPUTS, shapes=SHAPES, optimize="test-a")
    assert isinstance(tree, tn.ContractionTreeCompressed)
    assert tree.get_path() == second
    assert path("test-b") == first


def test_preserve_search_result():
    tree = tn.einsum_tree("ab,bc,cd->ad", *SHAPES).remove_ind("b")

    class Search:
        def search(self, *args):
            return tree

    assert tn.array_contract_tree(INPUTS, shapes=SHAPES, optimize=Search()) is tree
    for preset in ("greedy-compressed", "greedy-span"):
        result = tn.array_contract_tree(INPUTS, shapes=SHAPES, optimize=preset)
        assert isinstance(result, tn.ContractionTreeCompressed)


def test_shape_checks():
    assert tn.einsum_tree("...a,...a", (5, 2), (1, 2)).size_dict["b"] == 5
    for args in (
        ("...ij", (2,)),
        ("..a", (2,)),
        ("a,b", (3,)),
        ("ij,jk", (2, 3), (4, 5)),
    ):
        with pytest.raises(ValueError):
            tn.einsum_tree(*args)
