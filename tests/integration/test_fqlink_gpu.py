"""No host staging in the timed device loop."""

import os

import pytest

from flagquantum.compute.fqlink.gpu import measure

pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu,
    pytest.mark.skipif(
        os.getenv("FQLINK_TEST_CUDA") != "1", reason="requires CUDA GPU"
    ),
]


@pytest.mark.parametrize(
    ("mode", "handler", "depth"),
    [
        ("forward", "echo", 1),
        ("unified", "echo", 1),
        ("unified", "majority_vote", 7),
        ("unified", "echo", 256),
    ],
)
def test_resident_controller(mode: str, handler: str, depth: int) -> None:
    result = measure(mode=mode, handler=handler, samples=1025, depth=depth)
    assert result["samples"] == 1025
    assert result["depth"] == depth
    assert result["gpu_staging"] is False
    assert result["hardware_feedback"] is False
    assert result["handler"] == (handler if mode == "unified" else None)
    assert result["transport"] == "device_memory"
    assert result["elapsed_ns"] > 0
    times = result["latency_ns"]
    assert 0 < times["p50"] <= times["p99"] <= times["p99.9"] <= times["p100"]
