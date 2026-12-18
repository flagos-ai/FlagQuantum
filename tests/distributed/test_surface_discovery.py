"""Two-process CPU reduction reproduces the same frozen policy on both ranks."""

import pytest
import torch.distributed as dist

from examples.qec.twin_predecoder import synthetic_twin
from flagquantum.runtime.distributed import (
    destroy_torch_distributed,
    init_torch_distributed,
)
from flagquantum.runtime.surface_benchmark import surface_study
from tests.distributed.test_sharded_twin_workflow import _launch

pytestmark = [pytest.mark.distributed, pytest.mark.distributed_cpu]


def test_two_ranks() -> None:
    pytest.importorskip("stim")
    assert (
        _launch("tests.distributed.test_surface_discovery").count("surface verified")
        == 2
    )


if __name__ == "__main__":
    context = init_torch_distributed(device="cpu", timeout_seconds=60)
    try:
        report = surface_study(
            synthetic_twin(97), context=context, shots=555, validation=51, training=512
        )
        reports = [None, None]
        dist.all_gather_object(reports, report)
        assert reports[0] == reports[1]
        assert report["shots"] == 555 and report["test_seeds"] == [8103, 8104]
        test = report["test"]
        assert (
            test["baseline_failures"] - test["compressed_failures"]
            == test["wins"] - test["losses"]
        )
        print("surface verified")
    finally:
        destroy_torch_distributed()
