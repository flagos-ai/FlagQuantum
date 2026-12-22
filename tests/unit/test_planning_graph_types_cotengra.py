"""Large node representations with and without the optional NumPy path."""

import sys

import pytest

from flagquantum.simulation.tensor_network.planning import BitSetInt

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("size", [511, 512, 513, 1025])
@pytest.mark.parametrize("use_numpy", [False, True])
def test_bitset_iterator(size, use_numpy, monkeypatch):
    if use_numpy:
        pytest.importorskip("numpy")
    else:
        monkeypatch.setitem(sys.modules, "numpy", None)
    members = list(range(0, 2 * size, 2))
    node = BitSetInt(members)
    iterator = iter(node)
    assert iter(iterator) is iterator
    result = list(iterator)
    assert sorted(result) == members
    assert all(type(i) is int for i in result)
    assert BitSetInt(node) == BitSetInt(result)
