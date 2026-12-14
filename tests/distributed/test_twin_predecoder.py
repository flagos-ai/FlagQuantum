"""Verify a real CPU process group and an uneven evaluation budget."""

import pytest
import torch
import torch.distributed as dist

from examples.qec.twin_predecoder import synthetic_twin
from flagquantum.qec import RepetitionCode
from flagquantum.runtime.distributed import (
    destroy_torch_distributed,
    init_torch_distributed,
)
from flagquantum.runtime.qec_workflow import train_twin_predecoder
from tests.distributed.test_sharded_twin_workflow import _launch

pytestmark = [pytest.mark.distributed, pytest.mark.distributed_cpu]


def test_two_rank_predecoder() -> None:
    pytest.importorskip("stim")
    assert _launch("tests.distributed.test_twin_predecoder").count("rank verified") == 2


if __name__ == "__main__":
    context = init_torch_distributed(device="cpu", timeout_seconds=60)
    try:
        result = train_twin_predecoder(
            synthetic_twin(5),
            RepetitionCode(3),
            round_seconds=2e-6,
            steps=5,
            shots=65,
            validation_shots=17,
            context=context,
        )
        reports = [None, None]
        dist.all_gather_object(reports, result.report)
        assert reports[0] == reports[1]
        assert result.report["shots"] == 65
        assert result.report["training_samples"] == 5 * 128 * 2
        assert result.report["training_seeds"] == [43, 44]
        for key, value in result.model.state_dict().items():
            assert ".module." not in key
            reference = value.clone()
            dist.broadcast(reference, src=0)
            assert torch.equal(reference, value)
        print("rank verified")
    finally:
        destroy_torch_distributed()
