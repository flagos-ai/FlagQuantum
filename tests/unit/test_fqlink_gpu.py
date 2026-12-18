"""Device experiment validation needs neither nvcc nor a visible accelerator."""

import struct
from pathlib import Path

import pytest

from flagquantum.compute.fqlink.gpu import _summarize, measure
from flagquantum.compute.fqlink.transport import Port, rdma_ports

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "settings",
    [
        {"depth": 0},
        {"depth": 257},
        {"samples": 1, "depth": 2},
        {"samples": True},
        {"samples": 1_000_001},
        {"mode": "forward", "handler": "majority_vote"},
        {"mode": "bad"},
        {"handler": "bad"},
    ],
)
def test_configuration_rejected_before_build(settings) -> None:
    with pytest.raises(ValueError):
        measure(**settings)


def test_measurement_integrity() -> None:
    result = _summarize(struct.pack("<5Q", 5, 3, 7, 1, 10), 4)
    assert result["latency_ns"] == {"p50": 3, "p99": 7, "p99.9": 7, "p100": 7}
    assert result["calls_per_second"] == 400_000_000
    for data in (b"", struct.pack("<2Q", 0, 5), struct.pack("<2Q", 10, 9)):
        with pytest.raises(ValueError):
            _summarize(data, 1)


def test_inventory_is_local_only(tmp_path: Path) -> None:
    assert not rdma_ports(tmp_path)
    port = tmp_path / "mlx5_0" / "ports" / "1"
    port.mkdir(parents=True)
    (port / "state").write_text("4: ACTIVE\n")
    assert not rdma_ports(tmp_path)
    (port / "link_layer").write_text("Ethernet\n")
    assert rdma_ports(tmp_path) == [Port("mlx5_0", 1, "4: ACTIVE", "Ethernet")]
