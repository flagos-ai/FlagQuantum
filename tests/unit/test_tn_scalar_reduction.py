"""Verify scalar packing, empty owners and real-valued sliced contractions."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.tensor_network import (
    distributed_sliced_reverse as ds,
)
from flagquantum.runtime.executors.tensor_network.distributed_optimizer import (
    plan_tn_parameter_owners,
)
from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
    execute_sliced_tn_explicit_reverse,
)
from flagquantum.runtime.executors.tensor_network.training_cuts import (
    automatic_training_cuts,
)
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("owner_only", [True, False])
@pytest.mark.parametrize("count,world", [(5, 3), (2, 4)])
@pytest.mark.parametrize("packed", [True, False])
def test_scalar_collective(
    packed: bool,
    dtype: torch.dtype,
    owner_only: bool,
    count: int,
    world: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = torch.tensor([[0.25]], dtype=dtype)
    value = torch.complex(real, real * 2).conj()
    grads = torch.arange(count, dtype=dtype).unbind()
    owners = plan_tn_parameter_owners(count, world)
    reduce = Mock(side_effect=lambda buf, **kw: buf.add_(1))
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    for rank in range(world):
        result = ds._reduce_scalars(
            value,
            torch.stack(grads) if packed else grads,
            owners,
            rank,
            None,
            owner_only=owner_only,
        )
        assert result is not None
        output, gradients = result
        torch.testing.assert_close(output, value + (1 + 1j))
        for i, g in enumerate(gradients):
            expected = (
                grads[i] + 1
                if not owner_only or owners[i] == rank
                else torch.zeros_like(grads[i])
            )
            torch.testing.assert_close(g, expected)
    torch.testing.assert_close(value, torch.complex(real, real * 2).conj())
    assert reduce.call_count == world
    torch.testing.assert_close(torch.stack(grads), torch.arange(count, dtype=dtype))


def test_non_scalar_or_mixed_payload_retains_original_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reduce = Mock()
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    scalar = torch.ones((), dtype=torch.float32)
    for value, grads in (
        (scalar, (scalar.double(),)),
        (scalar, (scalar.reshape(1),)),
        (scalar.expand(2), (scalar,)),
        (scalar, (scalar.to(torch.complex64),)),
        (scalar, ()),
    ):
        assert (
            ds._reduce_scalars(
                value, grads, (0,) * len(grads), 0, None, owner_only=True
            )
            is None
        )
    for vector in (scalar.expand(2), scalar.double().view(1), scalar.view(1, 1)):
        assert (
            ds._reduce_scalars(scalar, vector, (0,), 0, None, owner_only=True) is None
        )
    reduce.assert_not_called()


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("deterministic", [False, True])
def test_real_gate_path_checks_fresh_values(
    dtype: torch.dtype, deterministic: bool
) -> None:
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(deterministic)
        _check_real_gate_path(dtype, deterministic)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def _check_real_gate_path(dtype: torch.dtype, deterministic: bool) -> None:
    n = 12
    real = torch.float32 if dtype == torch.complex64 else torch.float64
    angles = [
        torch.tensor(0.08 + i * 0.011, dtype=real, requires_grad=True) for i in range(n)
    ]
    phase = torch.tensor(0.0, dtype=real, requires_grad=True)
    params = [*angles, phase]
    for theta in (0.0, 0.17):
        with torch.no_grad():
            phase.fill_(theta)
        circuit = fq.Circuit(n, device="cpu", dtype=dtype)
        for layer in range(6):
            for i, a in enumerate(angles):
                if layer == 2 and i == 1:
                    circuit.rx(i, theta=phase)
                else:
                    circuit.ry(i, theta=a)
            for i in range(n):
                circuit.cx(i, (i + 1) % n)
        expected = circuit.expectation_ps(z=[0]).real.sum()
        gradients = torch.autograd.grad(expected, params)
        plan = build_tensor_network_expectation(circuit, z=[0])
        slicing = automatic_training_cuts(plan, (13, 14))
        result = execute_sliced_tn_explicit_reverse(
            plan, slicing, params, compiled_reverse=True, slice_batch_size=4
        )
        assert result.value.dtype == dtype
        assert result.real_batches == int(theta == 0.0 and not deterministic)
        torch.testing.assert_close(result.value.real.sum(), expected)
        torch.testing.assert_close(result.parameter_gradients, gradients)
        if theta == 0:
            seeded = execute_sliced_tn_explicit_reverse(
                plan,
                slicing,
                params,
                compiled_reverse=True,
                slice_batch_size=1,
                output_cotangent=torch.ones_like(result.value) * 1j,
            )
            assert seeded.real_batches == 0


def test_matched_pullback_checks_complete_trajectory() -> None:
    pytest.importorskip("cotengra")
    from benchmarks.runners.tn.training_pullback import measure_pullback

    row = measure_pullback(torch.device("cpu"), qubits=10, layers=5)
    assert row["status"] == "verified"
    assert row["tasks_by_rank"] == {0: 4}
    assert row["collective_count"] == 0
    assert row["scalability_claim_allowed"] is False
    assert set(row["samples_ms"]) == {"native", "cotengra_torch"}
    assert all(len(samples) == 7 for samples in row["samples_ms"].values())
    assert max(row["max_abs_error"].values()) < 1e-9


@pytest.mark.parametrize("count,world", [(6, 3), (5, 3), (2, 4)])
@pytest.mark.parametrize(
    "packed,defer,replay",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_scalar_sgd_strips_padding_and_rejects_nonfinite(
    count: int,
    world: int,
    packed: bool,
    defer: bool,
    replay: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.distributed import placement
    from flagquantum.runtime.executors.tensor_network import (
        distributed_optimizer as opt,
    )

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda **kw: world)
    monkeypatch.setattr(placement, "resolve_local_world_size", lambda n: n)
    owners = plan_tn_parameter_owners(count, world)
    width = (count + world - 1) // world
    initial = torch.arange(count, dtype=torch.float64)
    grad = initial + 2
    expected = initial - grad * 0.25
    rows = torch.zeros(world, width, dtype=torch.float64)
    for i in range(world):
        part = expected[[j for j, o in enumerate(owners) if o == i]]
        rows[i, : len(part)] = part

    def check_rank(rank: int) -> None:
        monkeypatch.setattr(torch.distributed, "get_rank", lambda **kw: rank)

        def gather(out: torch.Tensor, chunk: torch.Tensor, **kw: object) -> None:
            out.copy_(rows.flatten())
            out.view_as(rows)[rank].copy_(chunk)

        monkeypatch.setattr(
            torch.distributed, "all_gather_single", gather, raising=False
        )
        params = tuple(x.clone().requires_grad_() for x in initial)
        local = grad.clone()
        local[torch.tensor(owners) != rank] = 0

        updates = (
            opt._ScalarUpdates(replay_parameters=params if replay else None)
            if defer
            else None
        )

        def step() -> None:
            opt.execute_rank_owned_tn_sgd_step(
                params,
                local if packed else local.unbind(),
                learning_rate=0.25,
                gradient_reduction="owner_reduce",
                process_group=object(),
                _updates=updates,
            )

        if replay and updates is not None:
            updates.initial = initial.clone()
            versions = [p._version for p in params]
            saved = local
            local = torch.full_like(local, float("inf"))
            with pytest.raises(ValueError, match="nonfinite"):
                step()
            updates.publish(params)
            assert updates.values is None
            assert [p._version for p in params] == versions
            local = saved
            with monkeypatch.context() as patch:
                patch.setattr(torch, "stack", Mock(side_effect=AssertionError))
                step()
        else:
            step()
        if updates is not None:
            torch.testing.assert_close(torch.stack(params), initial)
            torch.testing.assert_close(updates.values, expected)
            if replay:
                # A cached replay may skip leaf checks only for the exact
                # parameter tuple that supplied the validated gather.
                original = params
                params = (*params[:-1], params[-1].float())
                with pytest.raises(ValueError, match="gradient dtype mismatch"):
                    step()
                params = original
                old = local
                local = old.float()
                with pytest.raises(ValueError, match="gradient dtype mismatch"):
                    step()
                local = old
                torch.testing.assert_close(updates.values, expected)
            # Check a second owner update against the vector from the first.
            # Remote chunks in the fake gather remain unchanged.
            step()
            final = expected.clone()
            mask = torch.tensor(owners) == rank
            final[mask] -= 0.25 * grad[mask]
            torch.testing.assert_close(updates.values, final)
        else:
            final = expected
        torch.testing.assert_close(torch.stack(params), initial if defer else final)
        local[0] = float("inf")
        with pytest.raises(ValueError, match="nonfinite"):
            step()
        if updates is not None:
            updates.publish(params)
            assert updates.values is None
        torch.testing.assert_close(torch.stack(params), final)

    for rank in range(world):
        check_rank(rank)


@pytest.mark.parametrize("reduction", ["owner_reduce", "all_reduce"])
@pytest.mark.parametrize("scalar", [True, False])
def test_trainer_skips_only_redundant_scalar_views(
    monkeypatch: pytest.MonkeyPatch, reduction: str, scalar: bool
) -> None:
    from flagquantum.runtime.distributed import placement
    from flagquantum.runtime.executors.tensor_network.sliced_tasks import (
        plan_distributed_tn_slice_tasks,
    )

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda **kw: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda **kw: 0)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, **kw: None)
    monkeypatch.setattr(placement, "resolve_local_world_size", lambda n: n)
    theta = torch.tensor(0.37, dtype=torch.float64)
    if not scalar:
        theta = theta.view(1)
    theta.requires_grad_()
    circuit = fq.Circuit(2, device="cpu", dtype=torch.complex128)
    circuit.ry(0, theta=theta.reshape(())).cx(0, 1)
    plan = build_tensor_network_expectation(circuit, z=[1])
    slicing = plan.slicing_plan(sliced_labels=())
    tasks = plan_distributed_tn_slice_tasks(slicing, world_size=1, local_world_size=1)
    with pytest.raises(ValueError, match="identity does not match"):
        ds.execute_distributed_sliced_tn_explicit_reverse(
            plan, slicing, replace(tasks, identity="invalid"), (theta,)
        )
    args = (plan, slicing, tasks, (theta,))
    public = ds.execute_distributed_sliced_tn_explicit_reverse(
        *args, gradient_reduction=reduction
    )
    packed = ds.execute_distributed_sliced_tn_explicit_reverse(
        *args, gradient_reduction=reduction, _packed_gradients_only=True
    )
    torch.testing.assert_close(public.parameter_gradients, (-theta.sin(),))
    torch.testing.assert_close(public.value, packed.value)
    assert public.collective_count == packed.collective_count
    assert (
        public.collective_payload_bytes_per_rank
        == packed.collective_payload_bytes_per_rank
    )
    if scalar:
        assert packed.parameter_gradients == ()
        assert packed._scalar_gradients is not None
        torch.testing.assert_close(packed._scalar_gradients, -theta.sin().view(1))
    else:
        assert packed._scalar_gradients is None
        torch.testing.assert_close(
            public.parameter_gradients, packed.parameter_gradients
        )
