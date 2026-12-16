"""Ordered label kernels must preserve all 50 bits and use explicit capabilities."""

import pytest
import torch

from flagquantum.simulation.kernels.catalog import (
    KernelRequest,
    match_kernel_implementations,
)
from flagquantum.simulation.statevector.reversible_support import apply_network
from flagquantum.simulation.statevector.sparse_interference import marginal_rows


@pytest.mark.unit
def test_catalog_scope() -> None:
    for device, dtype, direction, allowed in (
        ("cuda", "int64", "forward", True),
        ("cpu", "int64", "forward", False),
        ("cuda", "float32", "forward", False),
        ("cuda", "int64", "backward", False),
    ):
        match = match_kernel_implementations(
            KernelRequest(
                semantic_id="statevector.permute.sparse_labels.local",
                device=device,
                dtype=dtype,
                layout="basis_labels",
                direction="forward" if direction == "forward" else "backward",
                addressing=("local",),
                providers=("triton",),
            )
        )
        assert bool(match.candidates) is allowed


@pytest.mark.gpu
@pytest.mark.unit
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_matches_ordered_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("triton")
    net = [(0, 1 << 49), (1 << 49, 2), (3, 1 << 48), (1, 4), (6, 1 << 47)] * 23
    for n in (1, 63, 64, 65, 4096, 65536):
        labels = torch.arange(n, dtype=torch.int64)
        expected = apply_network(labels.clone(), net)
        for enabled in ("0", "1"):
            monkeypatch.setenv("FLAGQUANTUM_SPARSE_TRITON", enabled)
            actual = apply_network(labels.cuda(), net)
            assert torch.equal(actual.cpu(), expected)


@pytest.mark.unit
def test_aggregation_high_bits_and_permuted_registers() -> None:
    indices = torch.tensor([1 << 49, (1 << 49) + 2, 1, 3])
    amps = torch.tensor([0.5, 0.5j, -0.5, -0.5j], dtype=torch.complex128)
    assert marginal_rows(indices, amps, ((0,), (49,))) == [[1.0, 0.5], [2.0, 0.5]]
    assert marginal_rows(indices, None, ((49, 0),)) == [[1.0, 0.5], [2.0, 0.5]]
    high = torch.tensor([(1 << 50) - 1])
    assert marginal_rows(high, None, (tuple(reversed(range(50))),)) == [
        [(1 << 50) - 1, 1.0]
    ]
