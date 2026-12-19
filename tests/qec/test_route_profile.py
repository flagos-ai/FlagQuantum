"""Selection is constrained to verified measurements for the exact workload."""

import pytest

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders._route_profile import RouteSample, Workload, choose_route

pytestmark = pytest.mark.unit


def test_only_consistent_measured_routes() -> None:
    load = Workload("d5-x", 100, 50)
    fast = RouteSample(load, "cpu", 10000, 1, 20, 0)
    choices = [
        fast,
        RouteSample(load, "cuda", 10000, 0, 30, 0),
        RouteSample(load, "bad", 10000, 0, 2, 1),
        RouteSample(Workload("d5-x", 120, 50), "other", 10000, 0, 1, 0),
    ]
    assert choose_route(load, choices) == fast
    with pytest.raises(CapabilityError):
        choose_route(load, choices[2:], allow_overload=True)
    with pytest.raises(ValueError):
        choose_route(load, [fast, fast])


def test_overload_is_explicit() -> None:
    load = Workload("d9-x", 100, 50)
    a = RouteSample(load, "cpu", 1000, 20, 80, 0)
    b = RouteSample(load, "accelerator", 2000, 30, 90, 0)
    with pytest.raises(CapabilityError):
        choose_route(load, [a, b])
    assert choose_route(load, [a, b], allow_overload=True) == b
    assert not b.meets_target
    with pytest.raises(ValueError):
        RouteSample(load, "invalid", 100, 101, 1, 0)
