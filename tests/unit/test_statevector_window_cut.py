"""Verify noncontiguous factors, path limits and rank-local output order."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
    fuse_steps,
    select,
)

pytestmark = pytest.mark.unit


class _TraceValue:
    def __getattr__(self, _name):
        return self

    def __call__(self, *_args, **_kwargs):
        return self

    def _same(self, *_args):
        return self

    def __getitem__(self, _key):
        return self

    __add__ = __radd__ = __sub__ = __rsub__ = _same
    __mul__ = __rmul__ = __floordiv__ = __rfloordiv__ = _same
    __mod__ = __rmod__ = __lt__ = __ge__ = _same


def _trace_window_sum(monkeypatch, fp64):
    path = (
        Path(__file__).parents[2]
        / "flagquantum/simulation/kernels/triton/statevector/sharding/chain_cut.py"
    )
    output = _TraceValue()
    tl = ModuleType("triton.language")
    tl.__dict__.update(
        tensor=object,
        constexpr=object,
        float32="float32",
        float64="float64",
        int64="int64",
        uint32="uint32",
        uint64="uint64",
        program_id=lambda _axis: 0,
        arange=lambda *_args: _TraceValue(),
        cdiv=lambda value, divisor: (value + divisor - 1) // divisor,
        static_range=range,
        full=MagicMock(return_value=output),
        zeros=MagicMock(return_value=output),
        load=MagicMock(return_value=output),
        store=MagicMock(),
        fma=MagicMock(return_value=output),
        dot=MagicMock(return_value=output),
    )
    triton = ModuleType("triton")
    triton.jit = lambda fn=None, **_kwargs: fn or (lambda wrapped: wrapped)
    triton.language = tl
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", tl)
    spec = importlib.util.spec_from_file_location("_statevector_chain_cut_trace", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._window_sum(
        0,
        0,
        0,
        m=128,
        n=256,
        tail=4,
        paths=8,
        indirect=False,
        fp64=fp64,
    )
    return tl


def test_window_sum_uses_compensated_fp32_dot_and_fp64_fma(monkeypatch):
    tl = _trace_window_sum(monkeypatch, fp64=False)
    tl.full.assert_called_once_with((64, 64), 0.0, "float32")
    tl.dot.assert_called_once()
    assert tl.dot.call_args.kwargs == {"input_precision": "tf32x3"}
    tl.fma.assert_not_called()

    tl = _trace_window_sum(monkeypatch, fp64=True)
    tl.zeros.assert_called_once_with((64, 64), "float64")
    assert tl.fma.call_count == 32
    tl.dot.assert_not_called()
    assert tl.store.call_count == 2


def ladder(n, depth=4):
    circuit = fq.Circuit(n)
    for layer in range(depth):
        for w in range(n):
            circuit.ry(w, 0.21 * (w + layer))
        for w in range(n - 1):
            if w != n // 2 - 2:
                circuit.cx(w, w + 1)
        for w in range(0, n // 2, 3):
            circuit.cx(w, n - 1 - w)
    return circuit


@pytest.mark.parametrize("n", [24, 25, 28, 29])
def test_window_planner(n):
    ir = ladder(n).to_ir()
    assert select(ir) is None
    plan = select(ir, wide=True)
    assert plan.paths == 256
    assert plan.tail >= 4
    assert 10 <= plan.split <= 16
    assert 10 <= n - plan.split <= 16
    # The compact middle factor and the two outer fragments form a bijection.
    order = plan.steps[:n]
    assert len({(side, bit) for side, bit, *_ in order}) == n
    for w, (side, bit, _, _, _) in enumerate(order):
        if w >= n - plan.tail:
            assert side == 1 and bit == 1 << (n - 1 - w)


def test_window_rejects_high_connectivity():
    circuit = fq.Circuit(24)
    circuit.ry(0, 0.4)
    for _ in range(9):
        for w in range(23):
            circuit.cx(w, w + 1)
    assert select(circuit.to_ir(), wide=True) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("world,tail,paths", [(8, 4, 8), (16, 4, 64), (16, 7, 256)])
@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [(torch.float32, 2e-5, 6e-5), (torch.float64, 2e-12, 2e-14)],
)
@pytest.mark.gpu
@pytest.mark.triton
def test_window_output(world, tail, paths, dtype, rtol, atol):
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut import (
        write_product,
    )

    m, n = 128, 1024
    storage = torch.randn(paths * (m + n), device="cuda", dtype=dtype)
    a = storage[: paths * m].reshape(paths, m)
    b = storage[paths * m :].reshape(paths, n)
    expected = a.double().T @ b.double()
    if dtype == torch.float32:
        expected = expected.float()
    logical = expected.view(m, -1, 1 << tail).transpose(0, 1).reshape(-1, world)
    state_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    for rank in (0, 1, world - 1):
        state = torch.empty((1, m * n // world), device="cuda", dtype=state_dtype)
        write_product(storage, state, rank, m, n, world, paths, False, tail=tail)
        torch.testing.assert_close(
            state.real.flatten(), logical[:, rank], rtol=rtol, atol=atol
        )
        assert not state.imag.count_nonzero()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("seed,crossings,world", [(17, 0, 8), (73, 1, 16), (91, 4, 8)])
@pytest.mark.parametrize(
    "dtype,atol",
    [(torch.complex64, 1e-5), (torch.complex128, 2e-12)],
)
@pytest.mark.gpu
@pytest.mark.triton
def test_window_random_rings(seed, crossings, world, dtype, atol):
    import random
    from types import SimpleNamespace

    from flagquantum.runtime.executors.statevector.sharding.execution.product_graph import (
        execute_product,
    )

    rng = random.Random(seed)
    factor_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    c = fq.Circuit(24, device=torch.device("cuda"), dtype=dtype)
    groups = [list(range(5, 17)), [*range(5), *range(17, 24)]]
    matrices = []
    for layer in range(4):
        for w in rng.sample(range(24), 24):
            angle = rng.uniform(-3.0, 3.0)
            c.ry(w, angle)
            half = torch.tensor(angle / 2, dtype=factor_dtype)
            co, si = float(half.cos()), float(half.sin())
            matrices.append(
                torch.tensor([[co, -si], [si, co]], device="cuda", dtype=factor_dtype)
            )
        for group in groups:
            rng.shuffle(group)
            for a, b in zip(group, group[1:] + group[:1], strict=True):
                c.cx(a, b)
                matrices.append(None)
        if layer < crossings:
            c.cx(groups[layer % 2][0], groups[1 - layer % 2][0])
            matrices.append(None)
    ir = c.to_ir()
    assert select(ir) is None
    plan = select(ir, wide=True)
    assert plan.paths == 1 << crossings and plan.tail == 7
    sweep = SimpleNamespace(
        ir=ir,
        matrices=matrices,
        product_plan=plan,
        world_size=world,
        layers=SimpleNamespace(chain_coefficients=None),
        cut_runs=fuse_steps(plan.steps),
        shard_state=SimpleNamespace(),
    )
    shards = torch.empty((world, (1 << 24) // world), device="cuda", dtype=dtype)
    for rank in range(world):
        sweep.rank = rank
        sweep.shard_state.amplitudes = shards[rank : rank + 1]
        execute_product(sweep)
    restored = shards.T.contiguous().flatten()
    reference = c.state(refresh=True).flatten().to(restored)
    assert (restored - reference).abs().max() < atol
    assert torch.linalg.vector_norm(restored - reference) < atol


@pytest.mark.parametrize("n", [24, 25, 28, 29])
@pytest.mark.parametrize("world", [8, 16])
def test_window_sector_support(n, world):
    from dataclasses import replace

    from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
        window_masks,
    )

    plan = select(ladder(n).to_ir(), wide=True)
    row, col = window_masks(plan, world, n)
    assert row == (1 | (1 << (plan.split - 1)) if n < 28 else 1)
    assert col == (1 << plan.tail) // world
    for side, bit in [(0, 1), (1, 1 << plan.tail)]:
        mixed = replace(plan, steps=plan.steps + ((side, bit, 0, "ry", 0),))
        assert window_masks(mixed, world, n) is None
    assert window_masks(replace(plan, paths=64), world, n) is None
    assert window_masks(plan, 4, n) is None
    assert window_masks(plan, 16, plan.split + 10) is None


@pytest.mark.parametrize("world", [8, 16])
@pytest.mark.parametrize("paths", [128, 256])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [(torch.float32, 1e-5, 1e-5), (torch.float64, 2e-12, 2e-14)],
)
@pytest.mark.gpu
@pytest.mark.triton
def test_window_sector_sum(world, paths, dtype, rtol, atol):
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut import (
        write_product,
    )

    m, n = 256, 4096
    storage = torch.randn(paths * (m + n), device="cuda", dtype=dtype)
    a = storage[: paths * m].view(paths, m)
    b = storage[paths * m :].view(paths, n)
    k = torch.arange(paths, device="cuda")[:, None]
    i = torch.arange(m, device="cuda")
    j = torch.arange(n, device="cuda") // world
    a.masked_fill_(((i ^ (i >> 7)) & 1) != k // (paths // 2), 0)
    b.masked_fill_((((j >> 2) ^ (j >> 4)) & 1) != (k // (paths // 4)) % 2, 0)
    state_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    for rank in (0, world - 1):
        ref = torch.empty((1, m * n // world), device="cuda", dtype=state_dtype)
        out = torch.empty_like(ref)
        write_product(storage, ref, rank, m, n, world, paths, False, tail=6)
        write_product(
            storage, out, rank, m, n, world, paths, False, tail=6, sectors=(129, 20)
        )
        torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
