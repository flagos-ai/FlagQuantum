"""Regression checks for the opt-in directional CX chain expansion."""

import itertools
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.execution.chain_cut import (
    directions,
)

pytestmark = pytest.mark.unit


def _circuit(n, pattern):
    c = fq.Circuit(n)
    for layer, forward in enumerate(pattern):
        for w in range(n):
            c.ry(w, (w - 3 * layer) / 7)
        for i in range(n - 1):
            if forward:
                c.cx(i, i + 1)
            else:
                c.cx(n - i - 1, n - i - 2)
    return c


@pytest.mark.parametrize("pattern", list(itertools.product((False, True), repeat=4)))
def test_chain_selector(pattern):
    ir = _circuit(24, pattern).to_ir()
    assert directions(ir) == pattern
    for change in (
        dict(name="rx"),
        dict(params={"theta": float("nan")}),
        dict(params={"theta": torch.tensor(0.5)}),
        dict(matrix=torch.eye(2)),
        dict(metadata={"condition": 1}),
    ):
        attrs = dict(
            name="ry", wires=(0,), params={"theta": 0.5}, matrix=None, metadata={}
        )
        wrong = SimpleNamespace(**{**attrs, **change})
        probe = SimpleNamespace(
            n_wires=24,
            measurements=(),
            observables=(),
            instructions=(wrong, *ir.instructions[1:]),
        )
        assert not directions(probe)
    gates = list(ir.instructions)
    gates[25], gates[26] = gates[26], gates[25]
    assert not directions(replace(ir, instructions=tuple(gates)))


def test_chain_limits():
    assert not directions(_circuit(24, [True] * 5).to_ir())
    assert not directions(_circuit(25, [False]).to_ir())
    assert not directions(_circuit(28, []).to_ir())


@pytest.mark.parametrize("forward", [True, False])
def test_cx_projector_paths(forward):
    # Independently apply every CX to each computational basis vector.
    half = 5
    width = 1 << half
    for start in range(width**2):
        dst = start
        for bit in (range(2 * half - 1, 0, -1) if forward else range(2 * half - 1)):
            dst ^= ((dst >> bit) & 1) << (bit - 1 if forward else bit + 1)
        a, b = divmod(dst, width)
        if forward:
            choice = a & 1
            left, right = a ^ (a >> 1), b ^ (b >> 1) ^ (choice << (half - 1))
        else:
            choice = b >> (half - 1)
            left = a ^ ((a << 1) % width) ^ choice
            right = b ^ ((b << 1) % width)
        assert left * width + right == start


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "pattern", [(True,), (False, False), (True, False, True, False)]
)
@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [(torch.complex64, 1e-4, 1e-6), (torch.complex128, 2e-12, 2e-14)],
)
def test_real_chain_kernels(pattern, dtype, rtol, atol):
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut import (
        execute,
    )

    # The launch dimensions also permit a smaller full-state reference.
    n = 20
    c = fq.Circuit(n, dtype=dtype)
    for layer, forward in enumerate(pattern):
        for w in range(n):
            c.ry(w, (w - 3 * layer) / 7)
        for i in range(n - 1):
            if forward:
                c.cx(i, i + 1)
            else:
                c.cx(n - i - 1, n - i - 2)
    matrices = []
    for g in c.to_ir().instructions:
        if g.name == "ry":
            factor_dtype = (
                torch.float64 if dtype == torch.complex128 else torch.float32
            )
            t = torch.tensor(g.params["theta"] / 2, dtype=factor_dtype)
            co, si = t.cos(), t.sin()
            matrices.append(
                torch.tensor(
                    [[co, -si], [si, co]], device="cuda", dtype=factor_dtype
                )
            )
        else:
            matrices.append(None)
    sweep = SimpleNamespace(
        ir=c.to_ir(),
        matrices=matrices,
        chain_directions=pattern,
        world_size=8,
        layers=SimpleNamespace(chain_coefficients=None),
        shard_state=SimpleNamespace(),
    )
    shards = []
    for rank in range(8):
        sweep.rank = rank
        sweep.shard_state.amplitudes = torch.empty(
            (1, 1 << (n - 3)), device="cuda", dtype=dtype
        )
        execute(sweep)
        shards.append(sweep.shard_state.amplitudes)
    restored = torch.cat(shards).T.contiguous().flatten().cpu()
    torch.testing.assert_close(
        restored,
        c.state(refresh=True).flatten().cpu(),
        rtol=rtol,
        atol=atol,
    )
