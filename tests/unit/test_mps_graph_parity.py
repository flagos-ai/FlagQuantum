"""Exact gate checks, frame restoration and mutable CUDA graph coverage."""

import pytest
import torch

from benchmarks.mps_forward_parity import Case, dense, flatten, gates_for
from flagquantum.simulation.mps.graph_parity import ParityFrame
from flagquantum.simulation.mps.precision_frames import parity_gates

pytestmark = pytest.mark.unit


def fixture(n, seed):
    return [(w, m.cdouble()) for w, m in gates_for(Case("qaoa", n, 3, 3, seed))]


def pack(gates):
    return torch.cat([m.flatten() for _, m in gates])


@pytest.mark.parametrize("n", [4, 5, 8])
def test_packed_parity_refresh(n):
    gates = fixture(n, 132)
    initial = pack(gates)
    frame = ParityFrame.prepare(n, gates, initial)
    assert frame is not None
    addresses = [x.data_ptr() for x in frame.buffers()]
    for seq in (gates, fixture(n, 133), [(w, m.conj_physical()) for w, m in gates]):
        source = pack(seq)
        frame.refresh(source)
        expected = parity_gates(n, seq)
        assert expected is not None
        torch.testing.assert_close(
            frame.active, pack(expected[:-n]), atol=1e-15, rtol=1e-15
        )
        chunks = frame.active.split([m.numel() for _, m in gates])
        active = [(w, x.view_as(m)) for (w, m), x in zip(gates, chunks, strict=True)]
        active.extend(((i,), frame.restore) for i in range(n))
        torch.testing.assert_close(
            dense(n, active), dense(n, seq), atol=1e-12, rtol=1e-12
        )
        assert torch.equal(source, pack(seq))
        assert addresses == [x.data_ptr() for x in frame.buffers()]


def test_every_structural_constraint_is_rechecked():
    n = 4
    gates = fixture(n, 137)
    packed = pack(gates)
    frame = ParityFrame.prepare(n, gates, packed)
    assert frame is not None
    for i in range(packed.numel()):
        # The second column of each initial product preparation is unoccupied.
        if i < 4 * n and i % 2:
            continue
        changed = packed.clone()
        changed[i] += 0.001j
        frame.refresh(changed)
        assert torch.equal(frame.active, changed)
        assert torch.equal(frame.restore, frame.identity)
    changed = packed.clone()
    changed[4 * n + 1] = 1e-200j
    frame.refresh(changed)
    assert torch.equal(frame.active, changed)
    frame.refresh(packed)
    assert torch.equal(frame.restore, frame.h)
    assert ParityFrame.prepare(n, gates, changed) is None
    assert ParityFrame.prepare(n, gates[1:], pack(gates[1:])) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@pytest.mark.parametrize("early", [False, True])
@torch.no_grad()
def test_replay_can_leave_and_reenter_parity(early):
    import flagquantum as fq
    from flagquantum.simulation.mps.dual_graph import DualGraph

    n = 4

    def circuit(seq):
        c = fq.Circuit(n, device=torch.device("cuda:0"), dtype=torch.complex128)
        for w, m in seq:
            c.any(*w, matrix=m.cuda(), name="prebuilt")
        return c

    # Enough remote gates to exercise lazy suffix capture with a full cap.
    gates = [(w, m.cdouble()) for w, m in gates_for(Case("qaoa", n, 20, 4, 139))]
    plan = DualGraph(circuit(gates), 4, early_check=early)
    assert plan._frame is not None and bool(plan._stop) == early
    changed = gates.copy()
    changed[0] = ((0,), torch.eye(2, dtype=torch.complex128))
    for seq in (gates, changed, gates):
        state, _ = plan(circuit(seq))
        torch.testing.assert_close(
            flatten([x[0].cpu() for x in state.tensors]),
            dense(n, seq),
            atol=1e-10,
            rtol=1e-10,
        )
