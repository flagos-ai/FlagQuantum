"""Native double-precision rank-local matrix dispatch."""

import pytest
import torch

from flagquantum.runtime.executors.statevector import kernel_dispatch, sharded_fp64
from flagquantum.runtime.executors.statevector.kernel_dispatch import (
    KernelDispatchEvidence,
)

pytestmark = pytest.mark.unit


def test_fp64_policy(monkeypatch):
    monkeypatch.setattr(kernel_dispatch, "triton_available", lambda: True)
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.delenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_TRITON_LOCAL_1Q", raising=False)
    shape = (1, 1 << 23)
    assert not sharded_fp64.decisions((2, shape[1]))
    assert not sharded_fp64.decisions((1, 1 << 16))
    routes = sharded_fp64.decisions(shape)
    assert [d.require_implementation().implementation_id for d in routes.values()] == [
        "FQKI-TRITON-SV-022-B",
        "FQKI-TRITON-SV-023-B",
    ]
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", "0")
    routes = sharded_fp64.decisions(shape)
    assert routes[1].accelerated and not routes[2].accelerated
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_1Q", "0")
    assert not any(d.accelerated for d in sharded_fp64.decisions(shape).values())
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "portable")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", "1")
    assert not any(d.accelerated for d in sharded_fp64.decisions(shape).values())


def test_fp64_declines_unsupported_inputs(monkeypatch):
    monkeypatch.setattr(kernel_dispatch, "triton_available", lambda: True)
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    routes = sharded_fp64.decisions((1, 1 << 23))
    evidence = KernelDispatchEvidence()
    x = torch.empty(1, 16, dtype=torch.complex128)
    m = torch.eye(4, dtype=x.dtype)
    for matrix, bits in (
        (m, (2, 2)),
        (m, (0, 4)),
        (m, (0, -1)),
        (m.T, (1, 2)),
        (m.conj(), (1, 2)),
        (m.to(torch.complex64), (1, 3)),
        (m.clone().requires_grad_(), (1, 2)),
    ):
        assert sharded_fp64.apply_local(x, matrix, bits, routes, evidence) is None
    assert not evidence.decisions


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bits", [(0,), (17,), (2, 18), (18, 2)])
@torch.no_grad()
def test_fp64_native_matrix(bits, monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("FQ_SV_RUNTIME_MODE", "auto")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_1Q", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_TRITON_LOCAL_CX", "1")
    n = 20
    width = 1 << len(bits)
    x = torch.randn((1, 1 << n), device="cuda", dtype=torch.complex128)
    m = torch.randn((width, width), device=x.device, dtype=x.dtype)
    axes = [n - 1 - bit for bit in bits]
    source = x.reshape([2] * n).movedim(axes, list(range(len(bits))))
    expected = (m @ source.reshape(width, -1)).reshape_as(source)
    evidence = KernelDispatchEvidence()
    routes = sharded_fp64.decisions((1, 1 << n))
    y = sharded_fp64.apply_local(x, m, bits, routes, evidence)
    assert y is not None and y.data_ptr() != x.data_ptr()
    actual = y.reshape([2] * n).movedim(axes, list(range(len(bits))))
    torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-13)
    assert evidence.decisions == {routes[len(bits)]: 1}


@pytest.mark.parametrize(
    ("world", "in_place", "grad", "device"),
    [
        (1, True, False, "cuda"),
        (2, False, False, "cuda"),
        (2, True, True, "cuda"),
        (2, True, False, "cpu"),
    ],
)
def test_fp64_sweep_guards(monkeypatch, world, in_place, grad, device):
    from types import SimpleNamespace

    from flagquantum.runtime.executors.statevector.forward_sweep import (
        _ShardedForwardSweep,
    )

    sweep = object.__new__(_ShardedForwardSweep)
    sweep.world_size = world
    sweep.local_output_in_place = in_place
    state = SimpleNamespace(device=torch.device(device), shape=(1, 1 << 23))
    sweep.shard_state = SimpleNamespace(amplitudes=state)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(
        sharded_fp64, "decisions", lambda shape: pytest.fail("unexpected route")
    )
    with torch.set_grad_enabled(grad):
        assert sweep._fp64_routes == {}


def test_local_double_rank_bits_and_new_storage(monkeypatch):
    from types import SimpleNamespace

    from flagquantum.runtime.executors.statevector.forward_sweep import (
        _ShardedForwardSweep,
    )
    from flagquantum.runtime.executors.statevector.models import StatevectorShardState

    sweep = object.__new__(_ShardedForwardSweep)
    sweep.world_size = 8
    sweep.local_output_in_place = True
    sweep.plan = SimpleNamespace(n_qubits=7, sharded_qubits=(4, 5, 6))
    sweep.dtype = torch.complex128
    sweep.local_count = sweep.peak_scratch = 0
    sweep.kernel_dispatch_evidence = KernelDispatchEvidence()
    x = torch.zeros(1, 16, dtype=sweep.dtype)
    sweep.shard_state = StatevectorShardState(2, object(), x, torch.empty(0))
    sweep._fp64_routes = {2: object()}

    def launch(state, matrix, bits, routes, evidence):
        assert state is x and bits == (3, 0)
        return state + 1

    monkeypatch.setattr(sharded_fp64, "apply_local", launch)
    instruction = SimpleNamespace(name="cx", wires=(0, 3))
    assert sweep._local(0, instruction, torch.eye(4, dtype=x.dtype), False)
    assert sweep.local_count == 1 and sweep.peak_scratch == x.nbytes
    assert sweep.shard_state.rank == 2
    assert torch.equal(sweep.shard_state.amplitudes, x + 1)
