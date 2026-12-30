"""Public ``fq.distributed`` scope lifecycle, validation and integration.

The scope is the entry point for binding a distributed execution context to a
block of FlagQuantum work. These tests pin the three documented states:
single-rank scopes create no transport and mask an unrelated default process
group, multi-rank scopes use their owned or caller-supplied process group, and
all scope state is removed on exit, including exceptional exit.

Real two-rank transport is exercised by ``distributed_scope_runtime.py`` under
``torchrun``; this module covers everything that is observable in a single
process, including planner, backend-policy and statevector integration.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.runtime import distributed as runtime_distributed
from flagquantum.runtime.distributed.backend_policy import (
    resolve_distributed_backend_policy,
)
from flagquantum.runtime.distributed.context import TorchDistributedContext
from flagquantum.runtime.distributed.scope_state import (
    _bind_active_distributed_context,
    _collective_backend,
    _collective_enabled,
    _collective_rank,
    _collective_world_size,
    _require_new_group_admissible,
    _reset_active_distributed_context,
    active_distributed_context,
    active_process_group,
    active_rank,
    active_world_size,
    has_active_distributed_context,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "contracts" / "distributed-scope-v1-candidate.json"

_LAUNCHER_VARIABLES = (
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "NPROC_PER_NODE",
    "FQ_DISTRIBUTED_PROFILE",
    "FQ_JAX_DISTRIBUTED_BACKEND",
    "FQ_TORCH_DISTRIBUTED_BACKEND",
    "FQ_LOCAL_WORLD_SIZE",
)


@pytest.fixture(autouse=True)
def _isolated_distributed_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Start and end each test without launcher variables or a default group."""

    for name in _LAUNCHER_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    yield
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


@contextmanager
def _default_group() -> Iterator[None]:
    """An initialized world-size-one default group the test owns."""

    created = False
    if not dist.is_initialized():
        dist.init_process_group(
            backend="gloo", store=dist.HashStore(), rank=0, world_size=1
        )
        created = True
    try:
        yield
    finally:
        if created and dist.is_initialized():
            dist.destroy_process_group()


@contextmanager
def _bound_context(
    *, world_size: int, rank: int = 0, initialized: bool = True
) -> Iterator[TorchDistributedContext]:
    """Bind a synthetic context without creating a process group."""

    context = TorchDistributedContext(
        rank=rank,
        world_size=world_size,
        local_rank=rank,
        backend="gloo",
        device=torch.device("cpu"),
        initialized=initialized,
        process_group=None,
    )
    token = _bind_active_distributed_context(context)
    try:
        yield context
    finally:
        _reset_active_distributed_context(token)


def _simple_circuit() -> fq.Circuit:
    return fq.Circuit(2).h(0).cx(0, 1)


def test_public_signature_is_protected() -> None:
    contract = json.loads(CONTRACT.read_text())

    assert fq.distributed is runtime_distributed.distributed
    assert fq.distributed.__module__ == "flagquantum.runtime.distributed.context"
    assert (
        str(inspect.signature(fq.distributed, eval_str=False))
        == contract["signatures"]["distributed"]
    )
    assert contract["root_additions"] == ["distributed"]
    assert contract["root_removals"] == []


def test_single_rank_scope_creates_no_transport() -> None:
    assert not dist.is_initialized()

    with fq.distributed() as context:
        assert context.rank == 0
        assert context.world_size == 1
        assert context.local_rank == 0
        assert context.backend == "gloo"
        assert context.initialized is False
        assert context.initialized_by_flagquantum is False
        assert context.process_group is None

        assert not dist.is_initialized()
        assert active_distributed_context() is context
        assert active_process_group() is None
        assert active_world_size() == 1
        assert active_rank() == 0
        assert has_active_distributed_context() is True

        assert _collective_enabled() is False
        assert _collective_enabled(None) is False
        assert _collective_world_size() == 1
        assert _collective_rank() == 0
        assert _collective_backend() is None

    assert not dist.is_initialized()
    assert active_distributed_context() is None
    assert active_process_group() is None
    assert active_world_size() is None
    assert active_rank() is None
    assert has_active_distributed_context() is False


def test_single_rank_scope_accepts_explicit_launcher_values() -> None:
    with fq.distributed(
        backend="gloo",
        world_size=1,
        rank=0,
        local_rank=0,
        device="cpu",
    ) as context:
        assert context.world_size == 1
        assert context.rank == 0
        assert context.local_rank == 0
        assert context.backend == "gloo"
        assert context.device == torch.device("cpu")
        assert context.initialized is False


def test_single_rank_scope_masks_unrelated_default_group() -> None:
    with _default_group():
        assert dist.is_initialized()

        with fq.distributed() as context:
            assert dist.is_initialized()
            assert context.initialized is False
            assert active_process_group() is None
            assert _collective_enabled() is False
            assert _collective_world_size() == 1
            assert _collective_rank() == 0
            assert _collective_backend() is None

            result = fq.run(_simple_circuit(), outputs=[fq.probabilities()])
            probabilities = result.measurements[0].value.reshape(-1)
            torch.testing.assert_close(
                probabilities,
                torch.tensor([0.5, 0.0, 0.0, 0.5]),
                atol=1e-6,
                rtol=1e-6,
            )

        assert dist.is_initialized()


def test_single_rank_scope_masks_gradient_collectives() -> None:
    with _default_group():
        original_all_reduce = dist.all_reduce

        def refuse(*args: Any, **kwargs: Any) -> None:
            raise AssertionError(
                "single-rank scope must not issue gradient collectives"
            )

        with fq.distributed():
            dist.all_reduce = refuse
            try:
                angle = torch.tensor(0.3, requires_grad=True)
                circuit = fq.Circuit(2).ry(0, angle).cx(0, 1)
                result = fq.run(
                    circuit,
                    options=fq.ExecutionOptions(
                        method="statevector", require_gradients=True
                    ),
                    outputs=[fq.expectation(fq.Z(0))],
                )
                value = result.expectation()
                value.backward()
                torch.testing.assert_close(
                    value.detach(), torch.tensor([0.9553365]), atol=1e-6, rtol=1e-6
                )
                assert angle.grad is not None
            finally:
                dist.all_reduce = original_all_reduce


def test_single_rank_scope_rejects_resident_execution() -> None:
    from flagquantum.runtime.executors.statevector.resident import (
        ResidentCutExecutor,
    )

    with fq.distributed(), pytest.raises(RuntimeError, match="fq.distributed"):
        ResidentCutExecutor(_simple_circuit(), local_world_size=1)


def test_nested_scope_is_rejected_and_outer_scope_survives() -> None:
    with fq.distributed(world_size=1) as outer:
        with (
            pytest.raises(ValidationError, match="cannot be nested"),
            fq.distributed(world_size=1),
        ):
            pytest.fail("nested scope body must not run")
        assert active_distributed_context() is outer
        assert active_world_size() == 1

    assert active_distributed_context() is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"world_size": 0},
        {"world_size": -1},
        {"world_size": True},
        {"rank": -1},
        {"world_size": 2},
        {"rank": 0},
        {"world_size": 2, "rank": 2},
        {"world_size": 2, "rank": 0, "local_rank": 2},
    ],
)
def test_invalid_scope_configuration_is_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError), fq.distributed(**kwargs):
        pytest.fail("invalid scope body must not run")


def test_launcher_environment_conflicts_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")

    with (
        pytest.raises(ValidationError, match="conflicts"),
        fq.distributed(world_size=1),
    ):
        pytest.fail("conflicting world_size must not run")
    with pytest.raises(ValidationError, match="conflicts"), fq.distributed(rank=1):
        pytest.fail("conflicting rank must not run")
    with (
        pytest.raises(ValidationError, match="conflicts"),
        fq.distributed(local_rank=1),
    ):
        pytest.fail("conflicting local_rank must not run")


def test_partial_launcher_environment_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")

    with pytest.raises(ValidationError, match="incomplete"), fq.distributed():
        pytest.fail("partial launcher environment must not run")


def test_unsupported_backend_is_a_capability_error() -> None:
    with (
        pytest.raises(CapabilityError, match="backend"),
        fq.distributed(backend="mpi"),
    ):
        pytest.fail("unsupported backend must not run")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "nccl", "device": "cpu"},
        {"backend": "gloo", "device": "cuda"},
        {"backend": "gloo", "device": "flagos:0"},
    ],
)
def test_incompatible_backend_device_pair_is_rejected(
    kwargs: dict[str, Any],
) -> None:
    with pytest.raises(CapabilityError), fq.distributed(**kwargs):
        pytest.fail("incompatible backend/device pair must not run")


def test_invalid_device_and_local_rank_conflicts_are_rejected() -> None:
    with (
        pytest.raises(ValidationError, match="valid torch device"),
        fq.distributed(device="not-a-device"),
    ):
        pytest.fail("invalid device must not run")

    with (
        pytest.raises(ValidationError, match="local_rank"),
        fq.distributed(device="flagos:3", local_rank=0),
    ):
        pytest.fail("conflicting device must not run")


def test_process_group_requires_initialized_runtime() -> None:
    with (
        pytest.raises(ValidationError, match="requires an initialized"),
        fq.distributed(process_group=object()),
    ):
        pytest.fail("uninitialized runtime must not run")


def test_caller_owned_process_group_is_attached_without_ownership() -> None:
    with _default_group():
        group = dist.new_group(ranks=[0])
        try:
            with fq.distributed(process_group=group) as context:
                assert context.process_group is group
                assert context.initialized is True
                assert context.initialized_by_flagquantum is False
                assert context.world_size == 1
                assert context.rank == 0
                assert context.local_rank == 0
                assert context.backend == "gloo"
                assert active_process_group() is group
                assert _collective_enabled() is True
                assert _collective_enabled(group) is True
                assert _collective_world_size(group) == 1
                assert _collective_rank(group) == 0
                assert _collective_backend(group) == "gloo"

            assert dist.is_initialized()
            probe = torch.tensor([1.0])
            dist.all_reduce(probe, group=group)
            assert float(probe) == 1.0
        finally:
            dist.destroy_process_group(group)


def test_process_group_conflicts_with_explicit_configuration() -> None:
    with _default_group():
        group = dist.new_group(ranks=[0])
        try:
            with fq.distributed(
                process_group=group,
                world_size=1,
                rank=0,
                local_rank=0,
                backend="gloo",
                device="cpu",
            ) as context:
                assert context.process_group is group

            with (
                pytest.raises(ValidationError, match="world_size"),
                fq.distributed(process_group=group, world_size=2),
            ):
                pytest.fail("conflicting world_size must not run")
            with (
                pytest.raises(ValidationError, match="rank"),
                fq.distributed(process_group=group, rank=1),
            ):
                pytest.fail("conflicting rank must not run")
            with (
                pytest.raises(ValidationError, match="backend"),
                fq.distributed(process_group=group, backend="nccl"),
            ):
                pytest.fail("conflicting backend must not run")
            with (
                pytest.raises(ValidationError, match="process_group"),
                fq.distributed(process_group=object()),
            ):
                pytest.fail("invalid process group must not run")
        finally:
            dist.destroy_process_group(group)


def test_exception_in_scope_body_cleans_up_scope_state() -> None:
    with _default_group():
        with (
            pytest.raises(RuntimeError, match="boom"),
            fq.distributed() as context,
        ):
            assert active_distributed_context() is context
            raise RuntimeError("boom")

        assert active_distributed_context() is None
        assert active_process_group() is None
        assert dist.is_initialized()


def test_planner_and_backend_policy_follow_active_scope() -> None:
    circuit = _simple_circuit()
    assert fq.plan(circuit).world_size == 1
    assert resolve_distributed_backend_policy().effective_world_size == 1

    with _bound_context(world_size=2) as context:
        assert active_world_size() == 2
        assert resolve_distributed_backend_policy().effective_world_size == 2
        scoped_plan = fq.plan(circuit)
        assert scoped_plan.world_size == 2

        assert context.world_size == 2

    assert fq.plan(circuit).world_size == 1
    assert resolve_distributed_backend_policy().effective_world_size == 1


def test_execution_plan_world_size_must_match_active_scope() -> None:
    plan = fq.plan(_simple_circuit())
    assert plan.world_size == 1

    with (
        _bound_context(world_size=2),
        pytest.raises(ValidationError, match="world_size"),
    ):
        fq.run(plan)


def test_new_group_paths_fail_closed_in_single_rank_scope() -> None:
    _require_new_group_admissible("outside-scope creation")

    with (
        fq.distributed(),
        pytest.raises(RuntimeError, match="cannot create a process group"),
    ):
        _require_new_group_admissible("scoped creation")


def test_new_group_paths_fail_closed_in_narrow_subgroup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _default_group():
        group = dist.new_group(ranks=[0])
        try:
            with (
                fq.distributed(process_group=group),
                monkeypatch.context() as scoped,
            ):

                def simulated_world_size(candidate: Any = None) -> int:
                    return 1 if candidate is group else 4

                scoped.setattr(dist, "get_world_size", simulated_world_size)
                with pytest.raises(RuntimeError, match="narrower"):
                    _require_new_group_admissible("subgroup creation")
        finally:
            dist.destroy_process_group(group)


def test_training_runs_inside_single_rank_scope() -> None:
    def build(parameters: torch.Tensor) -> fq.Circuit:
        return fq.Circuit(1, dtype=torch.complex128).ry(0, parameters[0])

    with _default_group(), fq.distributed():
        model = fq.Module(
            build,
            1,
            dtype=torch.float64,
            init=torch.tensor([0.2], dtype=torch.float64),
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        def objective(value: torch.Tensor) -> torch.Tensor:
            return value.square().mean()

        result = fq.train(
            model,
            optimizer=optimizer,
            objective=objective,
            steps=2,
        )
        assert result.completed_steps == 2
        assert len(result.losses) == 2


def test_owned_full_group_uses_bound_placement_only_for_its_own_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.distributed.scope_state import _collective_local_world_size

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    group = object()
    context = TorchDistributedContext(
        rank=0,
        world_size=8,
        local_rank=0,
        backend="nccl",
        device=torch.device("cuda", 0),
        initialized=True,
        initialized_by_flagquantum=True,
        local_world_size=4,
        node_count=2,
        process_group=group,
    )
    token = _bind_active_distributed_context(context)
    try:
        assert _collective_local_world_size(8, None) == 4
        assert _collective_local_world_size(8, group) == 4
        assert _collective_local_world_size(8, object()) == 8
    finally:
        _reset_active_distributed_context(token)
    assert _collective_local_world_size(8, group) == 8
    assert _collective_local_world_size(8, None) == 2


def test_collective_cache_release_is_weak_and_precedes_group_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc
    import weakref

    from flagquantum.runtime.distributed import context

    events = []

    class Cache:
        def release_collectives(self) -> None:
            events.append("release")

    def teardown(**kwargs: object) -> None:
        events.append("destroy")

    monkeypatch.setattr(context, "_destroy_scope_groups", teardown)
    retained = Cache()
    with pytest.raises(ValueError, match="scope failure"), fq.distributed(world_size=1):
        temporary = Cache()
        ref = weakref.ref(temporary)
        context._track_collective_cache(temporary)
        del temporary
        gc.collect()
        assert ref() is None
        context._track_collective_cache(retained)
        context._track_collective_cache(retained)
        assert not events
        raise ValueError("scope failure")
    assert events == ["release", "destroy"]
    with fq.distributed(world_size=1):
        pass
    assert events == ["release", "destroy", "destroy"]
