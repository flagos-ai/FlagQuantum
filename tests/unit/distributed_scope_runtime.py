"""Two-rank integration exercise for the public ``fq.distributed`` scope.

Run with:

    python -m torch.distributed.run --standalone --nproc-per-node=2 \
        tests/unit/distributed_scope_runtime.py

The first phase lets the scope initialize and own the default process group.
The second phase attaches caller-owned groups and verifies they survive scope
exit, including the fail-closed behavior of group creation inside a subgroup.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.distributed import destroy_torch_distributed
from flagquantum.runtime.executors.statevector.forward_executor import (
    execute_torch_distributed_statevector,
)
from flagquantum.runtime.distributed.scope_state import (
    _collective_backend,
    _collective_enabled,
    _collective_rank,
    _collective_world_size,
    _require_new_group_admissible,
    active_distributed_context,
    active_process_group,
    active_world_size,
)


def _expect_raises(
    exception: type[BaseException] | tuple[type[BaseException], ...],
    message: str,
    body: Any,
) -> BaseException:
    try:
        body()
    except exception as error:
        assert message in str(error), (message, str(error))
        return error
    expected = (
        exception.__name__
        if isinstance(exception, type)
        else "/".join(item.__name__ for item in exception)
    )
    raise AssertionError(f"expected {expected}: {message}")


@contextmanager
def _single_process_environment() -> Any:
    """Run the reference calculation without torchrun's multi-rank intent."""

    overrides = {
        "FQ_DISTRIBUTED_PROFILE": "development",
        "FQ_LOCAL_WORLD_SIZE": "1",
    }
    saved = {name: os.environ.get(name) for name in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _reference_probabilities() -> torch.Tensor:
    circuit = fq.Circuit(3).h(0).cx(0, 1).ry(1, 0.2)
    with _single_process_environment():
        result = fq.run(circuit, outputs=[fq.probabilities()])
    return result.measurements[0].value.reshape(-1)


def _measurement_circuit() -> fq.Circuit:
    return fq.Circuit(3).ry(0, 0.7).ry(1, 0.4).ry(2, 0.3).cx(1, 2)


_MEASUREMENT_OUTPUTS = (
    fq.probabilities(),
    fq.probabilities((2, 0)),
    fq.expectation(fq.Z(0)),
    fq.expectation(fq.Z(1) @ fq.Z(2)),
    fq.expectation(fq.X(0) @ fq.Z(1)),
    fq.expectation(fq.Y(2)),
)


def _reference_measurements() -> dict[str, Any]:
    circuit = _measurement_circuit()
    with _single_process_environment():
        result = fq.run(circuit, outputs=_MEASUREMENT_OUTPUTS)
        return {
            "outputs": tuple(
                measurement.value.clone() for measurement in result.measurements
            ),
            "z_rows": circuit.expectation_z((0, 2)).clone(),
            "zz": circuit.expectation_ps(z=(0, 2)).clone(),
            "xz": circuit.expectation_ps(x=(0,), z=(1,)).clone(),
        }


def _probabilities_match_scope(expected: torch.Tensor) -> None:
    circuit = fq.Circuit(3).h(0).cx(0, 1).ry(1, 0.2)
    result = fq.run(circuit, outputs=[fq.probabilities()])
    probabilities = result.measurements[0].value.reshape(-1)
    assert probabilities.numel() == 8
    torch.testing.assert_close(
        probabilities,
        expected,
        atol=1e-5,
        rtol=1e-5,
    )


def _measurements_match_scope(expected: dict[str, Any]) -> None:
    circuit = _measurement_circuit()
    result = fq.run(circuit, outputs=_MEASUREMENT_OUTPUTS)
    for actual, reference in zip(
        result.measurements,
        expected["outputs"],
    ):
        torch.testing.assert_close(
            actual.value,
            reference,
            atol=1e-5,
            rtol=1e-5,
        )

    raw = execute_torch_distributed_statevector(
        circuit,
        device=torch.device("cpu"),
        dtype=torch.complex64,
        qubit_layout="communication_aware",
    )
    assert raw.logical_to_physical_qubits != tuple(range(3))
    torch.testing.assert_close(
        raw.probabilities(),
        expected["outputs"][0],
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        raw.marginal_probabilities((2, 0)),
        expected["outputs"][1],
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        raw.expectation_z((0, 2)),
        expected["z_rows"],
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        raw.expectation_ps(z=(0, 2)),
        expected["zz"],
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        raw.expectation_ps(x=(0,), z=(1,)),
        expected["xz"],
        atol=1e-5,
        rtol=1e-5,
    )

    generator = torch.Generator().manual_seed(7)
    samples = raw.sample(8, generator=generator)
    assert samples.shape == (raw.bsz, 8, raw.n_qubits)
    assert bool(((samples >= 0) & (samples <= 1)).all())
    counts = raw.counts(8, generator=torch.Generator().manual_seed(7))
    assert len(counts) == raw.bsz
    assert sum(counts[0].values()) == 8


def _build_module() -> fq.Module:
    def build(parameters: torch.Tensor) -> fq.Circuit:
        return fq.Circuit(3).ry(2, parameters[0]).cx(2, 1).ry(1, parameters[1])

    return fq.Module(
        build,
        2,
        init=torch.tensor([0.23, -0.37]),
        policy=fq.RuntimePolicy(observable_qubits=(1,)),
    )


def _phase_owned_scope(rank: int) -> None:
    """Scope initializes and destroys both the default group and its own group."""

    assert not dist.is_initialized()
    expected = _reference_probabilities()
    expected_measurements = _reference_measurements()

    with fq.distributed(backend="gloo") as context:
        assert context.world_size == 2
        assert context.rank == rank
        assert context.backend == "gloo"
        assert context.initialized is True
        assert context.initialized_by_flagquantum is True
        group = context.process_group
        assert group is not None

        assert active_distributed_context() is context
        assert active_process_group() is group
        assert active_world_size() == 2
        assert _collective_enabled() is True
        assert _collective_world_size() == 2
        assert _collective_rank() == rank
        assert _collective_backend() == "gloo"

        plan = fq.plan(fq.Circuit(3).h(0).cx(0, 1).ry(1, 0.2))
        assert plan.world_size == 2
        _require_new_group_admissible("full-world scope group creation")

        _probabilities_match_scope(expected)
        _measurements_match_scope(expected_measurements)

        module = _build_module()
        result = module.execute()
        assert result.value is not None
        result.value.backward()
        assert module.parameters_tensor.grad is not None

        optimizer = torch.optim.SGD(module.parameters(), lr=0.02)
        training = fq.train(
            module,
            optimizer=optimizer,
            objective=lambda value: value.square().mean(),
            steps=2,
        )
        assert training.completed_steps == 2

        destroy_torch_distributed()
        assert dist.is_initialized()
        assert active_process_group() is group

    assert active_distributed_context() is None
    assert active_process_group() is None
    assert not dist.is_initialized()
    _expect_raises(
        ValueError,
        "not initialized in the world group map",
        lambda: dist.get_backend(group),
    )


def _phase_caller_owned_group(rank: int) -> None:
    """Caller-owned default and subgroup survive scope exit and stay usable."""

    expected = _reference_probabilities()
    dist.init_process_group(backend="gloo", init_method="env://")
    try:
        full_group = dist.new_group(ranks=[0, 1])
        single_zero = dist.new_group(ranks=[0])
        assert full_group is not None

        with fq.distributed(process_group=full_group) as context:
            assert context.world_size == 2
            assert context.rank == rank
            assert context.initialized is True
            assert context.initialized_by_flagquantum is False
            assert context.process_group is full_group
            assert active_process_group() is full_group
            assert _collective_world_size() == 2
            assert _collective_rank() == rank
            _require_new_group_admissible("full caller group creation")

            plan = fq.plan(fq.Circuit(3).h(0).cx(0, 1).ry(1, 0.2))
            assert plan.world_size == 2
            _probabilities_match_scope(expected)

        assert dist.is_initialized()

        probe = torch.tensor([1.0])
        dist.all_reduce(probe, group=full_group)
        assert float(probe) == 2.0

        default_probe = torch.tensor([1.0])
        dist.all_reduce(default_probe)
        assert float(default_probe) == 2.0

        if rank == 0:
            with fq.distributed(process_group=single_zero) as context:
                assert context.world_size == 1
                assert context.rank == 0
                assert context.initialized is True
                assert context.initialized_by_flagquantum is False
                assert active_process_group() is single_zero
                assert active_world_size() == 1
                assert _collective_world_size() == 1
                _expect_raises(
                    RuntimeError,
                    "narrower than the default world group",
                    lambda: _require_new_group_admissible("subgroup creation"),
                )
            assert dist.is_initialized()

        dist.barrier()

        dist.destroy_process_group(full_group)
        if rank == 0:
            dist.destroy_process_group(single_zero)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert world_size == 2, f"expected two ranks, received {world_size}"

    _phase_owned_scope(rank)
    _phase_caller_owned_group(rank)


if __name__ == "__main__":
    main()
