"""Standard torch.nn.Module state protocols, including copy.deepcopy."""

from __future__ import annotations

import copy

import pytest
import torch

import flagquantum as fq

pytestmark = pytest.mark.unit


def _build(theta: torch.Tensor) -> fq.Circuit:
    return fq.Circuit(1).ry(0, theta[0])


@pytest.mark.parametrize("use_first", [False, True])
def test_module_deepcopy_resets_runtime_caches_and_keeps_state_independent(
    use_first: bool,
) -> None:
    module = fq.Module(
        _build,
        1,
        dtype=torch.float32,
        init=torch.tensor([0.2]),
        policy=fq.RuntimePolicy(observable="z", observable_qubits=(0,)),
    )
    if use_first:
        module().sum().backward()

    clone = copy.deepcopy(module)
    assert clone is not module
    assert clone.parameters_tensor is not module.parameters_tensor
    assert clone.parameters_tensor.data_ptr() != module.parameters_tensor.data_ptr()
    assert clone.policy == module.policy
    torch.testing.assert_close(clone().detach(), module().detach())

    clone.parameters_tensor.grad = None
    clone().sum().backward()
    assert clone.parameters_tensor.grad is not None
    clone.parameters_tensor.data.add_(0.1)
    assert not torch.equal(clone.parameters_tensor, module.parameters_tensor)


def test_module_deepcopy_after_jax_execution() -> None:
    pytest.importorskip("jax")
    module = fq.Module(
        _build,
        1,
        dtype=torch.float64,
        init=torch.tensor([0.2], dtype=torch.float64),
        policy=fq.RuntimePolicy(options=fq.ExecutionOptions(backend="jax")),
    )
    original = module().detach().clone()
    clone = copy.deepcopy(module)
    torch.testing.assert_close(clone(), original, atol=1e-10, rtol=1e-10)


def test_module_deepcopy_rebuilds_checkpoint_source_on_next_call(tmp_path) -> None:
    from flagquantum.runtime.checkpointing import TrainingStateError

    module = fq.Module(_build, 1, dtype=torch.float32, init=torch.tensor([0.2]))
    module()
    clone = copy.deepcopy(module)
    optimizer = torch.optim.SGD(clone.parameters(), lr=0.1)
    with pytest.raises(TrainingStateError, match="execute the module once"):
        clone.save_checkpoint(tmp_path / "copy.pt", optimizer=optimizer, seed=3)
    clone()
    clone.save_checkpoint(tmp_path / "copy.pt", optimizer=optimizer, seed=3)
