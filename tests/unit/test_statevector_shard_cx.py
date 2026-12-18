"""Prove ownership of in-place amplitude pairs against scalar CX execution."""

from random import Random

import pytest
import torch

from flagquantum.runtime.executors.statevector.sharding.execution.cx import (
    inplace_length,
)
from flagquantum.runtime.executors.statevector.sharding.planning.cost import ShardCost
from flagquantum.runtime.executors.statevector.sharding.planning.partition import (
    interval_cost,
)
from flagquantum.simulation.kernels.triton.statevector.cx_linear import involution
from flagquantum.simulation.kernels.triton.statevector.sharding.control import (
    apply_complex64_local_cx_segment,
)

pytestmark = pytest.mark.unit


def permutation(i, word):
    for c, t in word:
        i ^= ((i >> c) & 1) << t
    return i


def test_involution_matches_cycles():
    rng = Random(713)
    for _ in range(800):
        word = [rng.sample(range(5), 2) for _ in range(rng.randrange(1, 14))]
        proof = involution(*zip(*word, strict=True))
        image = [permutation(i, word) for i in range(32)]
        assert (proof is not None) == all(image[j] == i for i, j in enumerate(image))
        if proof and proof[1]:
            parity, flip = proof
            assert image == [
                i ^ (flip if (i & parity).bit_count() % 2 else 0) for i in range(32)
            ]
    assert involution((29,), (0,)) == (1 << 29, 1)
    assert involution((30,), (0,)) is None


def test_partition_counts_inplace_and_rejects_chain():
    fan = tuple((i, 0) for i in range(1, 18))
    chain = tuple((i, i - 1) for i in range(1, 18))
    for n in (26, 27, 29, 30):
        model = ShardCost(n)
        assert (
            interval_cost(model, fan)
            == model.launch + 2 * model.shard_bytes / model.memory
        )
        assert interval_cost(model, fan) < interval_cost(
            model, fan[:8]
        ) + interval_cost(model, fan[8:])
        if n > 26:
            assert interval_cost(model, chain) > interval_cost(model, fan)
    assert inplace_length(chain, gather=False) == 0
    assert inplace_length(fan[:8] + ((0, 1),), gather=False) == 8
    assert inplace_length(fan[:8] + ((0, 1),), gather=True) == 0


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("aot", [False, True])
@pytest.mark.parametrize(
    "word",
    [
        [(i, 0) for i in range(1, 12)],
        [(0, i) for i in range(1, 12)],
        [(1, 2), (2, 1), (1, 2), (0, 3)],
        [(4, 0), (4, 0), (2, 3), (2, 3)],
        [(0, 1), (2, 3), (4, 5), (6, 7)],
    ],
)
def test_inplace_exact(word, aot, monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_AOT", str(int(aot)))
    state = torch.randn(1, 4096, device="cuda", dtype=torch.complex64)
    ref = state[:, [permutation(i, word) for i in range(4096)]]
    c, t = zip(*word, strict=True)
    result = apply_complex64_local_cx_segment(
        state,
        control_bit_positions=c,
        target_bit_positions=t,
        output=state,
        inplace=True,
    )
    assert result is state
    torch.testing.assert_close(result, ref, atol=0, rtol=0)
    with pytest.raises(ValueError, match="involution"):
        apply_complex64_local_cx_segment(
            state,
            control_bit_positions=(0, 1),
            target_bit_positions=(1, 2),
            output=state,
            inplace=True,
        )
    torch.testing.assert_close(state, ref, atol=0, rtol=0)
