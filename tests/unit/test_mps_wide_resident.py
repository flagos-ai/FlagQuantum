"""Independent checks for the frozen wide resident suite."""

from dataclasses import replace

import pytest
import torch

from benchmarks.mps_balanced_reference import capped_sites
from benchmarks.mps_forward_parity import Case, dense, expanded, flatten, gates_for
from benchmarks.mps_mutable_forward import WIDE_PAIRS, capture, variants
from benchmarks.mps_ring_audit import metric

pytestmark = pytest.mark.unit


def test_wide_input_layers():
    assert [(c.wires, c.depth) for _, c in WIDE_PAIRS] == [
        (n, d) for n in (24, 32, 48, 64) for d in (5, 8)
    ] + [(512, 5)]
    for source, c in WIDE_PAIRS:
        gates, other = variants(source, prefix=c)
        assert c.cap == 8
        expected = []
        for layer in range(c.depth):
            expected.extend((i,) for i in range(c.wires))
            expected.extend((i, i + 1) for i in range(layer % 2, c.wires - 1, 2))
        assert [w for w, _ in gates] == expected
        assert all(
            w == v and torch.equal(m.conj(), x)
            for (w, m), (v, x) in zip(gates, other, strict=True)
        )
        with pytest.raises(ValueError, match="prefix"):
            variants(source, prefix=replace(c, depth=7))


@pytest.mark.parametrize("controls,gesvdr", [(False, False), (True, True)])
def test_reject_mixed_wide_protocol(tmp_path, controls, gesvdr):
    with pytest.raises(ValueError, match="four fixed"):
        capture(tmp_path / "run", wide=True, controls=controls, gesvdr=gesvdr)


@pytest.mark.parametrize("cap", [2, 8])
def test_expansion_and_high_precision_consistency(cap):
    pytest.importorskip("mpmath")
    case = Case("brickwork", 6, 5, cap, 777)
    gates = gates_for(case)
    ideal = expanded(case.wires, gates, torch.device("cpu"))
    full = dense(case.wires, gates)
    torch.testing.assert_close(flatten(ideal), full, rtol=1e-12, atol=1e-12)
    ref = capped_sites(case, gates, digits=50)
    x = capped_sites(case, gates)
    m = metric(case, x, ref, ideal, dtype=torch.complex128)
    assert m == pytest.approx(
        metric(case, x, ref, full, dtype=torch.complex128), abs=1e-12
    )
    assert abs(m["capped"] - 1) < 1e-10
    if cap == 8:
        assert abs(m["reference"] - 1) < 1e-10
    else:
        assert m["reference"] < 0.999
