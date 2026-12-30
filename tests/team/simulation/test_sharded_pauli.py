"""Compare disjoint coordinate tiles with statevectors and exact sparse sums."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.pauli_propagation.sharded import ShardedPauliPlan
from flagquantum.simulation.pauli_propagation.sparse import SparsePauliPlan

pytest.importorskip("numpy")


@pytest.mark.unit
def test_affine_clifford_signs_and_partner_masks() -> None:
    circuit = (
        fq.Circuit(3)
        .x(0)
        .h(1)
        .rz(1, 0.181)
        .ry(0, -0.27)
        .rxx(1, 2, 0.73)
        .cx(2, 1)
        .s(0)
        .iswap(0, 2)
        .ryy(1, 0, 0.6)
        .swap(2, 0)
        .rx(0, 0.4)
        .rzz(1, 0, -0.53)
        .rx(1, 0.3)
        .rz(1, 0.2)
        .rx(0, -0.08)
    )
    ir = circuit.to_ir()
    sparse = SparsePauliPlan(ir)
    for letters in itertools.product("IXZY", repeat=3):
        label = "".join(letters)
        ref = sparse.readout(label, return_terms=True)
        result = ShardedPauliPlan(ir, label, devices=(0,), backend="cpu").readout()
        assert result.term_count == ref.term_count
        assert result.expectation == pytest.approx(ref.expectation, abs=1e-13)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.distributed_accel]),
    ],
)
def test_qaoa_edge_against_statevector(backend: str) -> None:
    if (
        backend == "cuda"
        and pytest.importorskip("cupy").cuda.runtime.getDeviceCount() < 2
    ):
        pytest.skip("Two CUDA devices required")
    n = 7
    c = fq.Circuit(n)
    for q in range(n):
        c.h(q)
    for q in range(1, n):
        c.rzz(0, q, -0.31 * (1 + 0.017 * q))
    for q in range(n):
        c.rx(q, 0.37)
    z = torch.tensor([1.0, -1.0])
    state = c.state().reshape(2, 2, -1)
    expected = (
        (state.abs().square().sum(dim=-1).cpu() * z[:, None] * z[None, :]).sum().item()
    )
    label = "ZZ" + "I" * (n - 2)
    plan = ShardedPauliPlan(c.to_ir(), label, devices=(1, 0), backend=backend)
    result = plan.readout()
    assert result.expectation == pytest.approx(expected, abs=1e-6)
    assert result.term_count == SparsePauliPlan(c.to_ir()).readout(label).term_count
    assert result.distribution_semantics == "sharded_across_ranks"
    assert not result.scalability_claim_allowed
    a, b = result.rank_placement
    assert a.start == 0 and a.stop == b.start and b.stop == plan.size
    assert a.term_count + b.term_count == result.term_count
    assert result.intra_node_communication_bytes == (32 if backend == "cuda" else 0)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=pytest.mark.gpu),
    ],
)
def test_shared_memory_and_warp_pairs(backend: str) -> None:
    if backend == "cuda":
        pytest.importorskip("cupy")
    c = fq.Circuit(12)
    for i in range(12):
        c.h(i)
    for i in range(8):
        c.rz(i, 0.12)
    for i in range(12):
        c.rz(i, 0.19)
    ir = c.to_ir()
    ranks = 2 if backend == "cpu" else 1
    plan = ShardedPauliPlan(ir, "X" * 12, devices=tuple(range(ranks)), backend=backend)
    result = plan.readout()
    assert result.term_count == 4096
    assert result.expectation == pytest.approx(
        math.cos(0.31) ** 8 * math.cos(0.19) ** 4, abs=1e-13
    )
    assert result == plan.readout()


@pytest.mark.unit
def test_refuse_replication_and_nonlocal_merges() -> None:
    ir = fq.Circuit(2).to_ir()
    for devices in ((), (1, 1), (0, 1, 2), (-1,)):
        with pytest.raises(ValidationError):
            ShardedPauliPlan(ir, "II", devices=devices, backend="cpu")
    with pytest.raises(CapabilityError, match="boundaries"):
        ShardedPauliPlan(ir, "II", devices=(0, 1), backend="cpu")
    c = fq.Circuit(10)
    for _ in range(2):
        for q in range(10):
            c.rz(q, 0.3)
    with pytest.raises(CapabilityError, match="eight"):
        ShardedPauliPlan(c.to_ir(), "X" * 10, devices=(0,), backend="cpu")


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.distributed_accel]),
    ],
)
def test_multibit_pair_and_rank_reordering(backend: str) -> None:
    if (
        backend == "cuda"
        and pytest.importorskip("cupy").cuda.runtime.getDeviceCount() < 2
    ):
        pytest.skip("Two CUDA devices required")
    # The Y generator is the XOR of the X and Z generators on qubit 31.
    c = fq.Circuit(32).h(31).ry(31, 0.44).rx(31, 0.27).rz(31, -0.61)
    for i in range(9):
        c.h(i).rz(i, 0.13 + 0.015 * i)
    label = "X" * 9 + "I" * 22 + "X"
    plan = ShardedPauliPlan(c.to_ir(), label, devices=(1, 0), backend=backend)
    ref = SparsePauliPlan(c.to_ir()).readout(label)
    result = plan.readout()
    assert result.term_count == ref.term_count
    assert result.expectation == pytest.approx(ref.expectation, abs=1e-13)
    assert all(r.term_count for r in result.rank_placement)
    assert result == plan.readout()
