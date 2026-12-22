from collections import Counter
from itertools import pairwise, permutations

import pytest

from benchmarks.mps_forward_crossover import BURSTS, orders, timing


@pytest.mark.parametrize("count", range(1, 9))
def test_position_and_predecessor_balance(count):
    warm, *measured = orders(tuple(str(i) for i in range(count)))
    repetitions = 1 if count % 2 == 0 else 2
    for column in zip(*measured, strict=True):
        assert Counter(column) == Counter(dict.fromkeys(warm, repetitions))
    assert Counter(p for row in measured for p in pairwise(row)) == Counter(
        dict.fromkeys(permutations(warm, 2), repetitions)
    )


def rows():
    return [
        (i, k, [100, 100] if not i else ([1.4, 0.8] if k == "auto" else [1, 1]))
        for i, order in enumerate(orders(("a", "b")))
        for k in order
    ]


def test_keep_slow_first_calls():
    result = timing(0, ("a", "b"), rows())
    assert result["samples_per_arm"] == 8
    assert result["all_samples"]["ratio"] == pytest.approx(1.1)
    assert result["first"]["ratio"] == 1.4
    assert result["remaining"]["ratio"] == 0.8
    assert not result["within_limit"]
    assert BURSTS.count(2) == BURSTS.count(8) == 4


@pytest.mark.parametrize("bad", [0, True, -1, float("nan"), float("inf")])
def test_invalid_warmup(bad):
    r = rows()
    r[0][2][0] = bad
    with pytest.raises(ValueError):
        timing(0, ("a", "b"), r)


def test_reject_changes():
    r = rows()
    for drivers in [(), ("old",), ("a", "a")]:
        with pytest.raises(ValueError):
            orders(drivers)
    for changed in [r[:-1], r[::-1], r + r]:
        with pytest.raises(ValueError):
            timing(0, ("a", "b"), changed)
    with pytest.raises(ValueError):
        timing(1, ("a", "b"), r)
