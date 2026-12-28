"""Initial MPS shape reconciliation without a live process group."""

from unittest.mock import Mock

import pytest
import torch

from flagquantum.runtime.executors.mps.records import MPSReverseContractError
from flagquantum.runtime.executors.mps.state import normalize_rank_owned_initial_tensors

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("right_bond", [3, 4])
def test_initial_tensor_shapes_and_bond_validation(
    monkeypatch: pytest.MonkeyPatch, right_bond: int
) -> None:
    collective = Mock()
    monkeypatch.setattr(torch.distributed, "all_reduce", collective)
    tensors = {
        0: torch.ones((2, 1, 2, 3), dtype=torch.complex128),
        1: torch.ones((2, right_bond, 2, 1), dtype=torch.complex128),
    }

    def normalize() -> (
        tuple[dict[int, torch.Tensor], int, dict[int, tuple[int, int, int, int]]]
    ):
        return normalize_rank_owned_initial_tensors(
            tensors,
            ownership=((0, 1),),
            rank=0,
            world=1,
            n_qubits=2,
            device=torch.device("cpu"),
            dtype=torch.complex128,
        )

    if right_bond != 3:
        with pytest.raises(MPSReverseContractError, match="initial MPS bond 0 differs"):
            normalize()
    else:
        local, batch_size, shapes = normalize()
        assert batch_size == 2
        assert shapes == {0: (2, 1, 2, 3), 1: (2, 3, 2, 1)}
        for wire, tensor in tensors.items():
            torch.testing.assert_close(local[wire], tensor)
            assert local[wire].data_ptr() != tensor.data_ptr()
    collective.assert_called_once()


@pytest.mark.parametrize("share", [True, False])
def test_initial_snapshot_reuses_only_consecutive_identical_objects(
    share: bool,
) -> None:
    from flagquantum.runtime.executors.mps.state import (
        _clone_rank_owned_initial_tensors,
    )

    value = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex128).reshape(1, 1, 2, 1)
    conjugate = value.conj()
    assert conjugate.data_ptr() == value.data_ptr()
    source = {0: value, 1: value, 2: conjugate, 3: conjugate, 4: value}
    local, shapes = _clone_rank_owned_initial_tensors(
        source,
        expected=set(source),
        rank=0,
        device=value.device,
        dtype=value.dtype,
        _share_readonly_runs=share,
    )
    assert shapes == dict.fromkeys(source, tuple(value.shape))
    assert (local[0] is local[1]) == share
    assert (local[2] is local[3]) == share
    assert local[4] is not local[0]
    assert len({v.data_ptr() for v in local.values()}) == (3 if share else 5)
    original = value.clone()
    value.zero_()
    torch.testing.assert_close(local[0], original)
    torch.testing.assert_close(local[2], original.conj())
    local[0] = torch.zeros_like(original)
    torch.testing.assert_close(local[1], original)
    torch.testing.assert_close(local[4], original)


def test_custom_mapping_may_reuse_a_mutable_read_buffer() -> None:
    from flagquantum.runtime.executors.mps.state import (
        _clone_rank_owned_initial_tensors,
    )

    buffer = torch.zeros((1, 1, 2, 1), dtype=torch.complex64)

    class Source(dict[int, torch.Tensor]):
        def __getitem__(self, index: int) -> torch.Tensor:
            return buffer.fill_(index)

    source = Source({0: buffer, 1: buffer})
    local, _ = _clone_rank_owned_initial_tensors(
        source,
        expected=set(source),
        rank=0,
        device=buffer.device,
        dtype=buffer.dtype,
        _share_readonly_runs=True,
    )
    torch.testing.assert_close(local[0], torch.zeros_like(buffer))
    torch.testing.assert_close(local[1], torch.ones_like(buffer))
