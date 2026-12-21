"""Exercise the mapping, sampling and path-cache protocols."""

import pytest

from flagquantum.simulation.tensor_network import planning as p
from flagquantum.simulation.tensor_network.planning import (
    cost,
    interface,
    reconfigure,
    utils,
)

pytestmark = pytest.mark.unit

ARGS = (("ab", "bc", "cd"), "ad", dict.fromkeys("abcd", 2))


def test_statistics_mapping():
    tree = p.array_contract_tree(*ARGS, optimize="greedy")
    stats = tree.contract_stats()
    assert stats == dict(flops=stats.flops, write=stats.write, size=stats.size)
    assert dict(stats) == {"flops": 16, "write": 8, "size": 4}
    assert stats.get("missing") is None
    with pytest.raises(KeyError):
        stats["__dict__"]
    assert tree.remove_ind("b").contract_stats()["flops"] > stats.flops
    assert tree.remove_ind("b", project=0).contract_stats()["flops"] < stats.flops
    assert stats == tree.contract_stats(force=True)


def test_basic_trial_scoring():
    tree = p.array_contract_tree(*ARGS, optimize="greedy")
    trial = {"tree": tree, "write": 123}
    cost.ensure_basic_quantities_are_computed(trial)
    assert trial == dict(tree=tree, write=123, size=4, flops=16)
    assert cost.parse_minimize("size-compressed:8") == ("size-compressed", "8")
    assert cost.parse_minimize("combo-2.5") == ("combo", "2.5")
    assert cost.parse_minimize("size") == ("size", None)
    assert utils.BadTrial is p.BadTrial


@pytest.mark.parametrize(
    "factory,search",
    [
        (reconfigure.get_auto_optimizer, reconfigure.auto_optimize_tree),
        (reconfigure.get_auto_hq_optimizer, reconfigure.auto_optimize_hq_tree),
    ],
)
def test_auto_tree(factory, search):
    assert factory() is factory()
    assert search(*ARGS).get_path() == factory().search(*ARGS).get_path()


def test_transient_keys():
    key = interface.hash_contraction
    assert key(*ARGS, [[0, 1], [0, 1]]) == key(*ARGS, ((0, 1), (0, 1)))
    assert interface.hash_prepare_optimize([]) == ()
    assert not interface.can_hash_optimize(p.HyperOptimizer)


def test_ordered_bit_members():
    universe = utils.BitSet("cabb")
    x, y = universe("ab"), universe("bc")
    assert list(x | y) == list("cab")
    assert x & y == universe("b")
    assert x - y == universe("a")
    assert x ^ y == universe("ca")
    assert universe.fromint(int(x)) == x
    old = x
    x |= y
    assert x is old and x == universe.supremum
    x &= y
    x ^= universe("b")
    x -= universe("c")
    assert x == universe.infimum
