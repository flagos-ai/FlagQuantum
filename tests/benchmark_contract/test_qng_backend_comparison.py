"""Contract for the matched Torch/Triton/JAX QNG comparison campaign."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("numpy")

from benchmarks.qng_hva_ablation import verify
from benchmarks.qng_hva_geometry import Geometry, Workload

pytestmark = [pytest.mark.benchmark_contract, pytest.mark.integration]

PROTOCOL = (
    Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "manifests"
    / "qng_backend_comparison_cuda_v1.json"
)


def test_protocol_covers_three_methods_five_workloads_and_three_seeds() -> None:
    protocol = json.loads(PROTOCOL.read_text())
    assert protocol["methods"] == [
        "reverse_jacobian",
        "fused_forward",
        "jax_forward",
    ]
    assert [(item["qubits"], item["depth"]) for item in protocol["workloads"]] == [
        (4, 1),
        (4, 2),
        (6, 1),
        (6, 2),
        (8, 1),
    ]
    assert protocol["seeds"] == [11, 29, 47]
    assert protocol["steps"] == 30
    assert protocol["precision"] == "complex64"


@pytest.mark.parametrize("qubits,depth", [(4, 1), (4, 2)])
def test_jax_forward_geometry_matches_independent_dense_reference(
    qubits: int, depth: int
) -> None:
    pytest.importorskip("jax")
    workload = Workload(qubits, depth, precision="complex64", device="cpu")
    parameters = (
        0.07
        * torch.randn(
            workload.count,
            generator=torch.Generator().manual_seed(29),
            dtype=torch.float32,
        )
    ).requires_grad_()
    result = verify(Geometry("jax_forward", workload), parameters, 0.001, 0.005)
    assert result["passed"], result
    assert result["tangent_max_absolute_error"] <= 0.005
    assert result["metric_max_absolute_error"] <= 0.005
