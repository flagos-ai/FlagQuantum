"""Packing never bypasses the normal channel and matrix checks."""

import pytest
import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.mps import rank_local as rl

pytestmark = pytest.mark.unit


def test_stack_refresh_and_order() -> None:
    m = torch.randn(2, 2, dtype=torch.complex64)
    gates = [
        Instruction("custom", (2,), matrix=m.mH),
        Instruction("any", (1,), matrix=m),
    ]
    packed = rl._packed_site_matrices(gates, m)
    assert packed is not None
    saved = m.clone()
    m.zero_()
    torch.testing.assert_close(packed, torch.stack([saved.mH, saved]))
    current = rl._packed_site_matrices(gates, m)
    assert current is not None and current.count_nonzero() == 0


@pytest.mark.parametrize(
    "issue", ["channel", "flag", "dtype", "grad", "shape", "none", "pair"]
)
def test_declines_whole_group(issue: str) -> None:
    ref = torch.eye(2, dtype=torch.complex64)
    gate = Instruction("gate", (0,), matrix=ref)
    bad = Instruction(
        {"channel": "depolarizing", "none": "x"}.get(issue, "gate"),
        (1, 2) if issue == "pair" else (1,),
        matrix={
            "dtype": ref.cdouble(),
            "grad": ref.clone().requires_grad_(),
            "shape": ref.flatten(),
            "none": None,
            "pair": torch.eye(4, dtype=ref.dtype),
        }.get(issue, ref),
        metadata={"is_channel": issue == "flag"},
    )
    assert rl._packed_site_matrices([gate, bad], ref) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_shard_guard_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    m = torch.randn(2, 2, dtype=torch.complex64, device="cuda")
    gates = [Instruction("custom", (i,), matrix=m.mH if i else m) for i in range(2)]
    monkeypatch.setenv("FQ_MPS_PACKED_SITES", "0")
    ref = rl._shard_gate_matrices(gates, m, None)
    monkeypatch.setenv("FQ_MPS_PACKED_SITES", "1")
    assert torch.equal(rl._shard_gate_matrices(gates, m, None), ref)
    assert torch.equal(
        rl._shard_gate_matrices(gates, m, m * 2), torch.stack([m * 2, m.mH])
    )
    with pytest.raises(ValueError):
        rl._shard_gate_matrices(
            [gates[0], Instruction("custom", (1,), matrix=m[0])], m, None
        )
