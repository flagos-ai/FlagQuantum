"""Independent dense checks for the diagnostic prefix rank bounds."""

import pytest
import torch

from benchmarks.mps_forward_parity import dense, gate_digest
from benchmarks.mps_frame_diagnostic import transform
from benchmarks.mps_mutable_forward import PAIRS, variants
from benchmarks.mps_product_stages import plan
from benchmarks.mps_product_stages_audit import check_input

pytestmark = pytest.mark.unit


def validate_prefixes(n, cap, gates):
    expanded, stages = plan(n, cap, gates)
    assert [r for end, r in stages] == sorted(set(r for end, r in stages))
    assert stages[-1][0] == len(expanded)
    torch.testing.assert_close(dense(n, gates), dense(n, expanded), rtol=0, atol=1e-12)
    state = torch.zeros([2] * n, dtype=torch.complex128)
    state.reshape(-1)[0] = 1
    first = 0
    for stop, r in stages:
        if r == cap:
            break
        for w, m in expanded[first:stop]:
            if len(w) == 2:
                assert w[0] + 1 == w[1]
            position = w[0]
            x = state.reshape(2**position, 2 ** len(w), -1)
            state = (m @ x).reshape([2] * n)
            if len(w) == 2:
                # Only the acted-on cut can increase rank.
                singular = torch.linalg.svdvals(state.reshape(2 ** (position + 1), -1))
                assert torch.all(singular[r:] < 1e-12)
        first = stop
    return stages


@pytest.mark.parametrize("s,c", PAIRS, ids=[c.name for _, c in PAIRS])
def test_bounded_prefix(s, c):
    g = variants(s)[0]
    raw = [(w, m.cdouble()) for w, m in g]
    for seq in (raw, transform(c, g)):
        stages = validate_prefixes(c.wires, c.cap, seq)
        assert stages[-1][1] == c.cap


def test_unrestricted_gate_on_occupied_sites():
    rng = torch.Generator().manual_seed(128)
    gates = []
    for w in [(4, 0), (1, 3), (3, 0), (2, 1)]:
        op = torch.linalg.qr(torch.randn(4, 4, dtype=torch.complex128, generator=rng)).Q
        gates.append((w, op))
    validate_prefixes(5, 8, gates)


def test_reject_altered_preparation_or_stop():
    s, c = PAIRS[0]
    g = variants(s)[0]
    raw = [(w, m.cdouble()) for w, m in g]
    changed = transform(c, g)
    plans = {
        k: plan(c.wires, c.cap, seq)[1]
        for k, seq in (("original", raw), ("schmidt", changed))
    }
    d = dict(name=c.name, v=0, digest=gate_digest(g), changed=changed, plans=plans)
    check_input(c, 0, g, d)
    with pytest.raises(ValueError, match="identity"):
        check_input(c, 1, g, d)
    with pytest.raises(ValueError, match="stages"):
        check_input(c, 0, g, dict(d, plans=dict(plans, original=[])))
    changed[-1] = (changed[-1][0], torch.zeros_like(changed[-1][1]))
    with pytest.raises(ValueError, match="dense parity"):
        check_input(c, 0, g, d)
