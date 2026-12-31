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
    collective.assert_not_called()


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


@pytest.mark.parametrize("runs", [1, 16, 17])
@pytest.mark.parametrize("rank", [0, 1])
def test_shape_frame_boundary_and_collective_fallback(
    monkeypatch: pytest.MonkeyPatch, runs: int, rank: int
) -> None:
    from flagquantum.runtime.executors.mps import state

    # Only the second shard may overflow. The first must reach the same
    # decision even though its own shape fits a single row.
    first = dict.fromkeys(range(181), (3, 1, 2, 1))

    # Increase each bond once, return to one at the final run.
    def bond(q: int) -> int:
        return q - 180 if q < 180 + runs else 1

    last = {q: (3, bond(q), 2, bond(q + 1)) for q in range(181, 256)}
    assert len(set(last.values())) == runs
    frames = state._shape_frame(first) + state._shape_frame(last)
    group = object()
    device = torch.device("cpu")
    local = (first, last)[rank]
    gather = Mock(return_value=frames)
    monkeypatch.setattr(state, "_gather_byte_rows", gather)

    def dense(table: torch.Tensor, **kwargs: object) -> None:
        assert kwargs == {"op": torch.distributed.ReduceOp.SUM, "group": group}
        assert table.dtype == torch.int64
        assert table.tolist() == [list(local.get(q, (0, 0, 0, 0))) for q in range(256)]
        peer = first if local is last else last
        table.add_(torch.tensor([peer.get(q, (0, 0, 0, 0)) for q in range(256)]))

    reduction = Mock(side_effect=dense)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduction)
    assert (
        state._reconcile_initial_mps_shapes(
            local, world=2, n_qubits=256, device=device, process_group=group
        )
        == first | last
    )
    gather.assert_called_once_with(
        state._shape_frame(local), device=device, group=group, world_size=2
    )
    assert reduction.call_count == int(runs > 16)


@pytest.mark.parametrize("start", [127, 129])
def test_shape_frames_reject_overlapping_or_missing_sites(start: int) -> None:
    from flagquantum.runtime.executors.mps import state

    frames = state._shape_frame(dict.fromkeys(range(128), (2, 1, 2, 1)))
    frames += state._shape_frame(dict.fromkeys(range(start, 256), (2, 1, 2, 1)))
    with pytest.raises(MPSReverseContractError, match="cover every qubit"):
        state._expand_shape_frames(frames, 256)


@pytest.mark.parametrize(
    ("batch", "left", "message"), [(1, 3, "batch"), (2, 4, "bond 127")]
)
def test_shape_frames_preserve_remote_validation(
    monkeypatch: pytest.MonkeyPatch, batch: int, left: int, message: str
) -> None:
    from flagquantum.runtime.executors.mps import state

    first = {0: (2, 1, 2, 3), **dict.fromkeys(range(1, 128), (2, 3, 2, 3))}
    last = {
        128: (batch, left, 2, 1),
        **dict.fromkeys(range(129, 256), (batch, 1, 2, 1)),
    }
    frames = state._shape_frame(first) + state._shape_frame(last)
    monkeypatch.setattr(state, "_gather_byte_rows", Mock(return_value=frames))
    tensors = {
        q: torch.zeros(shape, dtype=torch.complex64) for q, shape in first.items()
    }
    with pytest.raises(MPSReverseContractError, match=message):
        normalize_rank_owned_initial_tensors(
            tensors,
            ownership=(tuple(first), tuple(last)),
            rank=0,
            world=2,
            n_qubits=256,
            device=torch.device("cpu"),
            dtype=torch.complex64,
        )


@pytest.mark.parametrize(
    ("start", "stop", "message"),
    [
        (1, 127, "bond 1 differs"),
        (126, 128, "bond 126 differs"),
        (128, 255, "bond 128 differs"),
    ],
)
def test_constant_rectangular_run_reports_first_interior_mismatch(
    start: int, stop: int, message: str
) -> None:
    from flagquantum.runtime.executors.mps import state

    shapes = dict.fromkeys(range(start), (2, 1, 2, 1))
    shapes.update(dict.fromkeys(range(start, stop), (2, 1, 2, 3)))
    shapes[stop] = (2, 3, 2, 1)
    shapes.update(dict.fromkeys(range(stop + 1, 256), (2, 1, 2, 1)))
    frames = state._shape_frame(shapes)
    with pytest.raises(MPSReverseContractError, match=message):
        state._expand_shape_frames(frames, 256)


def test_shape_frames_reject_missing_tail() -> None:
    from flagquantum.runtime.executors.mps import state

    frames = state._shape_frame(dict.fromkeys(range(255), (2, 1, 2, 1)))
    with pytest.raises(MPSReverseContractError, match="cover every qubit"):
        state._expand_shape_frames(frames, 256)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_block_snapshots_are_private_and_ordered(dtype: torch.dtype) -> None:
    _check_block_snapshots("cpu", dtype)


@pytest.mark.gpu
@pytest.mark.distributed_accel
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_cuda_block_snapshots_are_private_and_ordered(dtype: torch.dtype) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    _check_block_snapshots("cuda", dtype)


def _check_block_snapshots(device_name: str, dtype: torch.dtype) -> None:
    from flagquantum.runtime.executors.mps.state import (
        _clone_rank_owned_initial_tensors,
    )

    data = torch.randn(
        48, 2, 4, 2, 4, dtype=dtype, device=device_name, requires_grad=True
    )
    source = {q: data[q].conj() if q % 2 else data[q] for q in reversed(range(48))}
    reference = {q: t.detach().clone() for q, t in source.items()}
    local, shapes = _clone_rank_owned_initial_tensors(
        source,
        expected=set(source),
        rank=0,
        device=data.device,
        dtype=dtype,
        _share_readonly_runs=True,
    )
    assert list(local) == list(range(48))
    assert shapes == dict.fromkeys(source, (2, 4, 2, 4))
    assert len({v.data_ptr() for v in local.values()}) == 48
    assert len({v.untyped_storage().data_ptr() for v in local.values()}) == 2
    with torch.no_grad():
        data.zero_()
    for q, value in local.items():
        assert not value.requires_grad
        torch.testing.assert_close(value, reference[q], atol=0, rtol=0)
    local[0].zero_()
    torch.testing.assert_close(local[1], reference[1], atol=0, rtol=0)


def test_block_snapshots_bound_storage_and_keep_repeated_and_mutable_paths() -> None:
    from flagquantum.runtime.executors.mps.state import (
        _clone_rank_owned_initial_tensors,
    )

    def snapshot(share: bool) -> dict[int, torch.Tensor]:
        return _clone_rank_owned_initial_tensors(
            source,
            expected=set(source),
            rank=0,
            device=torch.device("cpu"),
            dtype=torch.complex64,
            _share_readonly_runs=share,
        )[0]

    source = {q: torch.zeros(2, 64, 2, 64, dtype=torch.complex64) for q in range(35)}
    local = snapshot(True)
    assert max(t.untyped_storage().nbytes() for t in local.values()) == 1 << 20
    assert len({t.untyped_storage().data_ptr() for t in local.values()}) == 7
    assert len({t.untyped_storage().data_ptr() for t in snapshot(False).values()}) == 35
    original = source
    source = {q: torch.zeros_like(original[0]) for q in range(65)}
    assert len({t.untyped_storage().data_ptr() for t in snapshot(True).values()}) == 65
    source = original
    source[33] = source[32]
    local = snapshot(True)
    assert local[32] is local[33]
    source[33] = source[32].transpose(1, 3)
    local = snapshot(True)
    assert local[33].stride() == source[33].stride()
    source[33] = torch.zeros(2, 64, 3, 64, dtype=torch.complex64)
    with pytest.raises(MPSReverseContractError, match="tensor 33"):
        snapshot(True)
