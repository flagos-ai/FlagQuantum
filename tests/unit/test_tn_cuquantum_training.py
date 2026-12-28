"""The optional GPU control must reject mismatched measurements."""

from typing import Any

import pytest
import torch

from benchmarks.runners.tn.cuquantum_training import _check_baseline, measure_cuquantum

pytestmark = pytest.mark.unit


def test_cpu_cannot_produce_cuquantum_evidence() -> None:
    with pytest.raises(ValueError, match="requires CUDA"):
        measure_cuquantum(torch.device("cpu"), {}, "auto")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rank", 1),
        ("gpu_uuid", "another-device"),
        ("world_size", 4),
        ("node_count", 2),
        ("dtype", "complex64"),
        ("rx_readout", True),
        ("cut_selection", "explicit"),
        ("requested_slice_count", 3),
        ("local_real_batches", []),
        ("torch_version", "other"),
        ("local_real_batches", [1, 1, 1, 0, 1, 1, 1]),
    ],
)
def test_controls_require_same_native_trajectory(field: str, value: Any) -> None:
    row: dict[str, Any] = dict(
        method="native",
        qubits=14,
        layers=6,
        rx_readout=False,
        dtype="complex128",
        rank=0,
        world_size=2,
        local_world_size=2,
        node_count=1,
        torch_version=str(torch.__version__),
        gpu_uuid="device",
        cut_selection="automatic",
        requested_slice_count=2,
        warmup_updates=2,
        timed_updates=5,
        local_real_batches=[1] * 7,
    )
    _check_baseline(row, 0, 2, "device", 14, False)
    _check_baseline(dict(row, requested_slice_count=3), 0, 2, "device", 14, False, 3)
    row[field] = value
    with pytest.raises(ValueError):
        _check_baseline(row, 0, 2, "device", 14, False)
