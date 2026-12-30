import ast
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from flagquantum.runtime.executors.mps.factorization import mps_qr_forward
from flagquantum.runtime.executors.mps.records import (
    MPSReverseCheckpointPolicy,
    MPSReverseContractError,
    MPSReverseTape,
    MPSReverseTapeRecord,
    ReverseCheckpointBudget,
    _StaticTapeCache,
    build_mps_reverse_tape_record,
)
from flagquantum.runtime.executors.mps.reverse_planning import (
    cached_mps_reverse_segments,
    clear_mps_reverse_segment_cache,
    mps_reverse_segment_cache_stats,
    plan_mps_canonicalization_bonds,
    plan_mps_reverse_segments,
    validate_mps_svd_gaps,
)
from flagquantum.runtime.executors.mps.reverse_tape import (
    _canonical_qr_shapes,
    _static_exact_qr_record,
)
from flagquantum.runtime.executors.mps.reverse_transport import (
    all_reduce_reverse_layer_records,
    begin_reverse_layer_halo_prefetch,
    decode_reverse_record,
    encode_reverse_record,
    finish_reverse_layer_halo_prefetch,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("shape", [(20,), (22,), (3, 7)])
def test_reverse_metadata_rejects_wrong_schema_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(MPSReverseContractError, match="21 scalar fields"):
        decode_reverse_record(torch.ones(shape, dtype=torch.float64))


@pytest.mark.parametrize("version", [1.5, float("nan")])
def test_reverse_metadata_rejects_noninteger_schema_version(version: float) -> None:
    schema = torch.ones(21, dtype=torch.float64)
    schema[0] = version
    with pytest.raises(MPSReverseContractError, match="schema version"):
        decode_reverse_record(schema)


@pytest.mark.parametrize("index", [1, 16])
@pytest.mark.parametrize("dimension", [0.0, -1.0, 1.5, float("nan"), float("inf")])
def test_reverse_metadata_rejects_invalid_dimensions(
    index: int, dimension: float
) -> None:
    schema = torch.ones(21, dtype=torch.float64)
    schema[index] = dimension
    with pytest.raises(MPSReverseContractError, match="positive integers"):
        decode_reverse_record(schema)


@pytest.mark.parametrize(
    "dimension", [0, -1, 1.5, float("nan"), float("inf"), True, "2"]
)
def test_reverse_metadata_encoder_rejects_invalid_dimensions(dimension: object) -> None:
    payload = {
        "input_shapes": ((1, 1, 2, dimension), (1, 1, 2, 1)),
        "output_shapes": ((1, 1, 2, 1), (1, 1, 2, 1)),
    }
    with pytest.raises(MPSReverseContractError, match="positive integers"):
        encode_reverse_record(payload, torch.zeros((), dtype=torch.complex128))


def test_disjoint_layer_metadata_uses_one_fixed_tensor_collective(monkeypatch):
    calls = 0

    def all_reduce(value, op, group=None):
        nonlocal calls
        calls += 1
        assert value.shape == (2, 21)
        assert op == torch.distributed.ReduceOp.SUM
        assert group is None

    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    reference = torch.zeros((), dtype=torch.complex64)
    payloads = {
        index: {
            "input_shapes": ((1, 2, 2, 4), (1, 4, 2, 2)),
            "output_shapes": ((1, 2, 2, 3), (1, 3, 2, 2)),
            "split_info": {
                "rank": 3,
                "original_rank": 4,
                "discarded_weight": 1e-6,
            },
        }
        for index in (7, 8)
    }
    decoded = all_reduce_reverse_layer_records(payloads, ((7, 0), (8, 0)), reference)
    assert calls == 1
    assert set(decoded) == {7, 8}
    assert all(item["split_info"]["rank"] == 3 for item in decoded.values())
    assert decoded == payloads


def test_layer_metadata_costs_one_host_transfer_per_collective(monkeypatch):
    """A layer's metadata must not synchronise the device once per record.

    The schema matrix already carries every record of the layer in one
    collective; decoding it row by row would move each row to the host
    separately, so a fifteen-record layer costs fifteen device-to-host
    synchronisations per step instead of one.
    """

    transfers = 0
    original_cpu = torch.Tensor.cpu

    def counted_cpu(self, *args, **kwargs):
        nonlocal transfers
        transfers += 1
        return original_cpu(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", counted_cpu)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda value, op, group=None: None
    )
    reference = torch.zeros((), dtype=torch.complex64)
    entries = tuple((index, 0) for index in range(15))
    payloads = {
        index: {
            "input_shapes": ((1, 2, 2, 4), (1, 4, 2, 2)),
            "output_shapes": ((1, 2, 2, 3), (1, 3, 2, 2)),
            "split_info": {"rank": 3, "original_rank": 4, "discarded_weight": 0.0},
        }
        for index, _ in entries
    }

    decoded = all_reduce_reverse_layer_records(payloads, entries, reference)

    assert transfers == 1
    assert set(decoded) == set(payloads)
    assert decoded == payloads


def test_none_canonicalization_policy_skips_final_sweep():
    assert plan_mps_canonicalization_bonds(8, (1, 3, 5), "none") == ()


def test_mps_reverse_observable_functions_are_defined_once() -> None:
    path = (
        Path(__file__).resolve().parents[2]
        / "flagquantum/runtime/executors/mps/reverse_z_observables.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    assert len(names) == len(set(names))


def _record(
    index: int, *, gap: float | None = None, discarded_weight: float = 0.0
) -> MPSReverseTapeRecord:
    return MPSReverseTapeRecord(
        operation_id=f"operation-{index}",
        forward_sequence=index,
        reverse_sequence=0,
        kind="two_site",
        wires=(0, 1),
        compute_owner=0,
        owner_ranks=(0, 1),
        communication_peer=1,
        communication_sequence=index,
        input_shapes=((1, 1, 2, 2), (1, 2, 2, 1)),
        output_shapes=((1, 1, 2, 2), (1, 2, 2, 1)),
        parameter_indices=(0,),
        discarded_weight=discarded_weight,
        kept_rank=1,
        original_rank=2,
        singular_value_gap=gap,
        rematerialize=True,
    )


def test_reverse_tape_identity_and_sequence_are_deterministic():
    policy = MPSReverseCheckpointPolicy(
        max_saved_bytes=1024, rematerialization_interval=1
    )
    first = MPSReverseTape.build(
        [_record(0), _record(1)], saved_tensor_bytes=64, checkpoint_policy=policy
    )
    second = MPSReverseTape.build(
        [_record(0), _record(1)], saved_tensor_bytes=64, checkpoint_policy=policy
    )
    assert first.identity == second.identity
    assert [item.reverse_sequence for item in reversed(first.records)] == [0, 1]
    first.validate_distributed()


def test_reverse_tape_preserves_canonical_digest_and_input_records() -> None:
    records = [_record(0), replace(_record(1), discarded_weight=0.125, kept_rank=2)]
    original = [asdict(record) for record in records]
    expected = [
        {**fields, "reverse_sequence": len(records) - index - 1}
        for index, fields in enumerate(original)
    ]
    encoded = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
    tape = MPSReverseTape.build(
        records, saved_tensor_bytes=64, checkpoint_policy=MPSReverseCheckpointPolicy()
    )
    assert tape.identity == hashlib.sha256(encoded).hexdigest()
    assert [record.summary() for record in tape.records] == expected
    assert [asdict(record) for record in records] == original


def _static_record(
    cache: _StaticTapeCache, index: int, **changes: Any
) -> MPSReverseTapeRecord:
    fields: dict[str, Any] = dict(
        kind="two_site",
        qubits=(0, 1),
        compute_owner=0,
        owner_ranks=(0, 1),
        input_shapes=((1, 1, 2, 1), (1, 1, 2, 1)),
        output_shapes=((1, 1, 2, 2), (1, 2, 2, 1)),
        parameter_indices=(0,),
        split_info={"rank": 2, "original_rank": 2, "method": "qr"},
    )
    fields.update(changes)
    return build_mps_reverse_tape_record(
        index=index, previous_records=cache.records, **fields
    )


def test_static_tape_reuses_only_complete_sequences_and_refreshes_accounting() -> None:
    cache = _StaticTapeCache()
    policy = MPSReverseCheckpointPolicy()
    original = cache.build(
        [_static_record(cache, i) for i in range(2)],
        saved_tensor_bytes=64,
        checkpoint_policy=policy,
    )
    updated = replace(policy, max_saved_bytes=1024)
    hit = cache.build(
        [_static_record(cache, i) for i in range(2)],
        saved_tensor_bytes=32,
        checkpoint_policy=updated,
    )
    assert hit.records is original.records
    assert hit.identity == original.identity
    assert hit.saved_tensor_bytes == 32
    assert hit.checkpoint_policy is updated
    assert original.saved_tensor_bytes == 64
    shorter = cache.build(
        [_static_record(cache, 0)], saved_tensor_bytes=16, checkpoint_policy=updated
    )
    assert shorter.identity != original.identity
    assert shorter.records[0].reverse_sequence == 0
    longer = cache.build(
        [_static_record(cache, i) for i in range(2)],
        saved_tensor_bytes=64,
        checkpoint_policy=policy,
    )
    assert longer == original


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "canonicalize_left"},
        {"qubits": (1, 0)},
        {"compute_owner": 1},
        {"owner_ranks": (0,)},
        {"input_shapes": ((1, 1, 2, 2), (1, 2, 2, 1))},
        {"output_shapes": ((1, 1, 2, 1), (1, 1, 2, 1))},
        {"parameter_indices": (1,)},
        *[
            {"split_info": {"rank": 2, "original_rank": 2, "method": "qr", **field}}
            for field in (
                {"method": "svd"},
                {"rank": 1},
                {"original_rank": 3},
                {"discarded_weight": 1e-12},
                {"singular_value_gap": 0.125},
            )
        ],
    ],
)
def test_static_tape_rebuilds_changed_record_and_digest(change: dict[str, Any]) -> None:
    cache = _StaticTapeCache()
    policy = MPSReverseCheckpointPolicy()
    first = cache.build(
        [_static_record(cache, i) for i in range(2)],
        saved_tensor_bytes=64,
        checkpoint_policy=policy,
    )
    records = [_static_record(cache, 0), _static_record(cache, 1, **change)]
    assert records[0] is first.records[0]
    assert records[1] is not first.records[1]
    current = cache.build(records, saved_tensor_bytes=64, checkpoint_policy=policy)
    fresh = _StaticTapeCache()
    expected = MPSReverseTape.build(
        [_static_record(fresh, 0), _static_record(fresh, 1, **change)],
        saved_tensor_bytes=64,
        checkpoint_policy=policy,
    )
    assert current == expected
    assert current.identity != first.identity


def test_checkpoint_policy_is_bounded_and_versioned():
    with pytest.raises(ValueError):
        MPSReverseCheckpointPolicy(max_saved_bytes=0)
    policy = MPSReverseCheckpointPolicy()
    assert policy.version == "mps_reverse_checkpoint_v3"
    assert policy.save_two_site_factorizations is False
    assert policy.max_saved_bytes > 0
    with pytest.raises(ValueError, match="factorization"):
        MPSReverseCheckpointPolicy(max_saved_factorization_bytes=-1)
    with pytest.raises(ValueError, match="not implemented"):
        MPSReverseCheckpointPolicy(rematerialization_interval=2)


def test_complex_qr_pair_pullback_passes_gradcheck_and_preserves_state():
    generator = torch.Generator().manual_seed(51)
    left = torch.randn(
        1, 2, 2, 3, dtype=torch.complex128, generator=generator
    ).requires_grad_()
    right = torch.randn(
        1, 3, 2, 2, dtype=torch.complex128, generator=generator
    ).requires_grad_()

    assert torch.autograd.gradcheck(
        mps_qr_forward, (left, right), eps=1e-6, atol=2e-5, rtol=2e-4
    )
    output_left, output_right = mps_qr_forward(left, right)
    before = torch.einsum("blsm,bmtr->blstr", left, right)
    after = torch.einsum("blsm,bmtr->blstr", output_left, output_right)
    torch.testing.assert_close(after, before, atol=1e-10, rtol=1e-10)


def test_static_exact_qr_record_derives_shapes_without_owner_metadata():
    record = _static_exact_qr_record(
        (16, 3, 2, 5), (16, 5, 2, 4), max_bond=None, cutoff=0.0
    )
    assert record == {
        "input_shapes": ((16, 3, 2, 5), (16, 5, 2, 4)),
        "output_shapes": ((16, 3, 2, 6), (16, 6, 2, 4)),
        "split_info": {
            "rank": 6,
            "original_rank": 6,
            "discarded_weight": 0.0,
        },
    }


@pytest.mark.parametrize(("max_bond", "cutoff"), ((5, 0.0), (None, 1e-8), (5, 1e-8)))
def test_static_exact_qr_record_preserves_dynamic_truncation_metadata(max_bond, cutoff):
    assert (
        _static_exact_qr_record(
            (16, 3, 2, 5),
            (16, 5, 2, 4),
            max_bond=max_bond,
            cutoff=cutoff,
        )
        is None
    )


def test_thin_qr_pullback_passes_gradcheck_and_rejects_rank_deficiency():
    generator = torch.Generator().manual_seed(510)
    left = torch.randn(
        1, 2, 2, 2, dtype=torch.complex128, generator=generator
    ).requires_grad_()
    right = torch.randn(
        1, 2, 2, 1, dtype=torch.complex128, generator=generator
    ).requires_grad_()
    assert torch.autograd.gradcheck(
        mps_qr_forward, (left, right), eps=1e-6, atol=3e-5, rtol=3e-4
    )
    deficient = torch.zeros_like(left)
    with pytest.raises(MPSReverseContractError, match="rank deficient"):
        mps_qr_forward(deficient, right)


def test_full_state_and_sequence_contracts_fail_closed():
    tape = MPSReverseTape.build(
        [_record(0)],
        saved_tensor_bytes=64,
        checkpoint_policy=MPSReverseCheckpointPolicy(),
    )
    broken = MPSReverseTape(
        records=(
            MPSReverseTapeRecord(
                **{**tape.records[0].summary(), "reverse_sequence": 4}
            ),
        ),
        identity=tape.identity,
        saved_tensor_bytes=tape.saved_tensor_bytes,
        checkpoint_policy=tape.checkpoint_policy,
    )
    with pytest.raises(MPSReverseContractError, match="sequence"):
        broken.validate_distributed()


def test_near_degenerate_truncation_boundary_fails_closed():
    tape = MPSReverseTape.build(
        [_record(0, gap=1e-10, discarded_weight=1e-6)],
        saved_tensor_bytes=64,
        checkpoint_policy=MPSReverseCheckpointPolicy(),
    )
    with pytest.raises(MPSReverseContractError, match="degenerate.*operation-0"):
        validate_mps_svd_gaps(tape, 1e-7)
    validate_mps_svd_gaps(tape, 1e-12)


def test_degenerate_zero_weight_tail_is_not_a_physical_truncation():
    tape = MPSReverseTape.build(
        [_record(0, gap=0.0, discarded_weight=1e-16)],
        saved_tensor_bytes=64,
        checkpoint_policy=MPSReverseCheckpointPolicy(),
    )
    validate_mps_svd_gaps(tape, 1e-7)


def test_owner_local_reverse_segments_stop_at_dependencies_and_boundaries():
    records = []
    for index, (wire, owner, kind, peer) in enumerate(
        (
            (0, 0, "one_site", None),
            (1, 0, "one_site", None),
            (1, 0, "one_site", None),
            (2, 0, "two_site", 1),
            (3, 1, "one_site", None),
            (4, 1, "one_site", None),
        )
    ):
        base = _record(index)
        records.append(
            MPSReverseTapeRecord(
                **{
                    **base.summary(),
                    "kind": kind,
                    "wires": (wire,) if kind == "one_site" else (wire, wire + 1),
                    "compute_owner": owner,
                    "owner_ranks": (owner,) if peer is None else (owner, peer),
                    "communication_peer": peer,
                    "input_shapes": ((2, 1, 2, 1),),
                    "output_shapes": ((2, 1, 2, 1),),
                }
            )
        )
    tape = MPSReverseTape.build(
        records, saved_tensor_bytes=1, checkpoint_policy=MPSReverseCheckpointPolicy()
    )
    segments = plan_mps_reverse_segments(tape, fuse_owner_local=True)
    assert [len(item) for item in segments] == [2, 1, 1, 2]
    assert all(len({record.compute_owner for record in item}) == 1 for item in segments)
    assert len(plan_mps_reverse_segments(tape, fuse_owner_local=False)) == 6


def test_reverse_segment_cache_is_bounded_and_maps_current_tape_records():
    clear_mps_reverse_segment_cache()
    first_tape = MPSReverseTape.build(
        [_record(0), _record(1)],
        saved_tensor_bytes=64,
        checkpoint_policy=MPSReverseCheckpointPolicy(),
    )
    second_tape = MPSReverseTape.build(
        [_record(0), _record(1)],
        saved_tensor_bytes=128,
        checkpoint_policy=MPSReverseCheckpointPolicy(),
    )
    first, first_hit = cached_mps_reverse_segments(first_tape, fuse_owner_local=True)
    second, second_hit = cached_mps_reverse_segments(second_tape, fuse_owner_local=True)
    assert first_hit is False
    assert second_hit is True
    assert first == second
    assert all(
        record is second_tape.records[record.forward_sequence]
        for segment in second
        for record in segment
    )
    assert mps_reverse_segment_cache_stats() == {
        "entries": 1,
        "max_entries": 128,
        "hits": 1,
        "misses": 1,
    }


def test_layer_halo_prefetch_reports_inter_node_payload_and_wait(monkeypatch):
    class CompletedWork:
        def wait(self, *, timeout):
            assert timeout.total_seconds() > 0
            return True

    tensor = torch.zeros(1, 1, 2, 1, dtype=torch.complex64)
    state = SimpleNamespace(
        rank=0,
        world_size=2,
        process_group=None,
        local_tensors={0: tensor},
        owner=lambda wire: wire,
    )
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setattr(torch.distributed, "irecv", object())
    monkeypatch.setattr(
        torch.distributed,
        "P2POp",
        lambda operation, value, peer, group=None: (operation, value, peer),
    )
    monkeypatch.setattr(
        torch.distributed,
        "batch_isend_irecv",
        lambda operations: [CompletedWork() for _ in operations],
    )
    prefetch, indices = begin_reverse_layer_halo_prefetch(
        [(7, None, 0)], state, {1: (1, 1, 2, 1)}
    )
    assert indices == frozenset({7})
    assert prefetch.message_count == 1
    assert prefetch.payload_bytes == tensor.numel() * tensor.element_size()
    assert prefetch.intra_node_payload_bytes == 0
    assert prefetch.inter_node_payload_bytes == prefetch.payload_bytes
    assert finish_reverse_layer_halo_prefetch(prefetch) >= 0.0


def test_one_site_run_checks_one_collective_and_first_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = ReverseCheckpointBudget(
        MPSReverseCheckpointPolicy(max_saved_bytes=100), torch.device("cpu")
    )
    calls: list[int] = []

    def maximum(candidate: int) -> int:
        calls.append(candidate)
        return candidate

    monkeypatch.setattr(budget, "_collective_max", maximum)
    budget.reserve_run((0, 20, 30, 0))
    assert calls == [50]
    assert budget.saved_bytes == 50
    with pytest.raises(
        MPSReverseContractError, match="require 110 bytes, limit is 100"
    ):
        budget.reserve_run((30, 30, 40))
    assert calls == [50, 150, 80, 110]
    assert budget.saved_bytes == 80


@pytest.mark.parametrize("bond", [1, 2, 3, 6, 9])
def test_canonical_qr_plan_matches_actual_thin_qr(bond: int) -> None:
    generator = torch.Generator().manual_seed(922)
    left = torch.randn(2, 3, 2, bond, dtype=torch.complex128, generator=generator)
    right = torch.randn(2, bond, 2, 4, dtype=torch.complex128, generator=generator)
    predicted = _canonical_qr_shapes((2, 3, 2, bond), (2, bond, 2, 4))
    assert predicted == tuple(t.shape for t in mps_qr_forward(left, right))


def test_pair_segments_respect_dependencies_direction_budget_and_cache():
    records = []
    for index, wires in enumerate(
        ((0, 1), (2, 3), (4, 5), (5, 6), (8, 7), (9, 10), (11, 12))
    ):
        records.append(
            MPSReverseTapeRecord(
                **{
                    **_record(index).summary(),
                    "wires": wires,
                    "owner_ranks": (0,),
                    "communication_peer": None,
                    "factorization_method": "svd" if index == 5 else "qr",
                }
            )
        )
    tape = MPSReverseTape.build(
        records, saved_tensor_bytes=1, checkpoint_policy=MPSReverseCheckpointPolicy()
    )
    clear_mps_reverse_segment_cache()

    def sizes(limit):
        segments, hit = cached_mps_reverse_segments(
            tape, fuse_owner_local=True, pair_element_limit=limit
        )
        return [len(segment) for segment in segments], hit

    # 32 elements per pair, including the gate and both pair matrices.
    assert sizes(0) == ([1] * 7, False)
    assert sizes(64) == ([1, 1, 1, 1, 2, 1], False)
    assert sizes(96) == ([1, 1, 1, 1, 3], False)
    assert sizes(64) == ([1, 1, 1, 1, 2, 1], True)


@pytest.mark.parametrize("dims", [(2, 5), (5, 2), (3, 3)])
def test_exact_view_adjoint_matches_autograd(dims):
    from flagquantum.runtime.executors.mps.reverse_replay import _saved_pair_adjoint
    from flagquantum.simulation.mps.models import MPSConfig
    from flagquantum.simulation.mps.reverse import factor_mps_reverse_pair

    left, right = dims
    matrix = torch.randn(3, 2 * left, 2 * right, dtype=torch.complex128)
    leaf, a, b, info = factor_mps_reverse_pair(
        matrix, left_dim=left, right_dim=right, config=MPSConfig()
    )
    assert info["method"] == "exact_autograd"
    incoming = tuple(torch.randn(*t.shape, 2, dtype=t.dtype)[..., 0] for t in (a, b))
    idx = 1 if b.requires_grad else 0
    ref = torch.autograd.grad((a, b)[idx], leaf, incoming[idx])[0]
    payload = SimpleNamespace(exact_view_split=True, factorization_pair=leaf)
    torch.testing.assert_close(
        _saved_pair_adjoint(payload, incoming, "test"), ref, rtol=0, atol=0
    )


def test_segment_finiteness_bounds_packs_and_preserves_precision(monkeypatch):
    from flagquantum.runtime.executors.mps import reverse_replay as replay

    monkeypatch.setattr(replay, "_FINITE_PACK_BYTES", 64)
    original = torch.stack
    packed = []

    def track(items):
        result = original(items)
        if result.dtype != torch.bool:
            packed.append(result.numel() * result.element_size())
        return result

    monkeypatch.setattr(torch, "stack", track)
    values = [torch.full((2, 2), 1e300, dtype=torch.float64).T for _ in range(5)]
    values += [None, torch.ones(20), torch.ones(20), torch.zeros(0)]
    assert replay._segment_is_finite(values)
    assert packed == [64, 64]
    assert replay._segment_is_finite([None, None])
    values[-2][8] = float("inf")
    assert not replay._segment_is_finite(values)


@pytest.mark.parametrize(
    ("count", "bad", "operation"),
    [
        (1, 0, "gate0"),
        (1, 1, "gate0"),
        (2, 0, "gate0"),
        (2, 1, "gate1"),
        (2, 2, "gate0"),
    ],
)
def test_segment_nonfinite_error_keeps_operation(monkeypatch, count, bad, operation):
    from flagquantum.runtime.executors.mps import reverse_replay as replay

    site = torch.ones((1, 1, 2, 1), dtype=torch.complex64)
    records = [
        SimpleNamespace(
            kind="one_site",
            compute_owner=0,
            forward_sequence=i,
            reverse_sequence=count - 1 - i,
            communication_peer=None,
            operation_id=f"gate{i}",
            wires=(i,),
            parameter_indices=(0,),
        )
        for i in range(count)
    ]
    payloads = {
        i: SimpleNamespace(
            kind="one_site", inputs=(site,), instruction=None, factorization_pair=None
        )
        for i in range(count)
    }
    grads = [site.clone() for _ in records] + [torch.ones(())]
    grads[bad].fill_(complex(0, float("nan")) if bad < count else float("inf"))
    monkeypatch.setattr(
        replay, "apply_mps_one_site_bucket", lambda *args, **kwargs: (site,) * count
    )
    monkeypatch.setattr(replay, "mps_vjp", lambda *args: tuple(grads))
    backward = replay.build_mps_reverse_backward(
        state=SimpleNamespace(),
        payloads=payloads,
        payload_factory=SimpleNamespace,
        parameters=[torch.ones((), requires_grad=True)],
        adjoints={0: site, 1: site},
        local_tensors={},
        reverse_segments=[records],
        gradient_buckets=(),
        rank=0,
        batch_size=1,
        device=torch.device("cpu"),
        dtype=site.dtype,
        compile_site_kernels=False,
        reverse_delay_seconds=0,
        gradient_owner_ranks=None,
    )
    with pytest.raises(
        MPSReverseContractError, match=f"non-finite MPS reverse VJP at {operation}"
    ):
        backward(SimpleNamespace())


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_single_vjp_checks_components_and_fallbacks(dtype, monkeypatch):
    from flagquantum.runtime.executors.mps import reverse_replay as replay

    check = replay._single_vjp_is_finite
    site = torch.ones(2, 3, 4, dtype=dtype).transpose(0, 2)
    maximum = torch.finfo(site.real.dtype).max
    site.fill_(complex(maximum, maximum))
    angle = site.real.new_ones(())
    other = torch.zeros(3, 2, dtype=dtype)
    values = [site, None, other, angle]
    assert check(values)
    assert check([None, None])
    assert check([None, angle])
    assert check([site.conj(), angle])
    assert check([site, torch.tensor(1e300, dtype=torch.float64)])
    for limit in (1 << 18, 8):
        monkeypatch.setattr(replay, "_FINITE_PACK_BYTES", limit)
        assert check(values)
        other.imag[0, 1] = float("nan")
        assert not check(values)
        other.zero_()
        angle.fill_(float("-inf"))
        assert not check(values)
        angle.fill_(1.0)


def test_mirrored_sites_respect_budget_and_cache_identity() -> None:
    clear_mps_reverse_segment_cache()
    records = [
        replace(
            _record(i),
            kind="one_site",
            wires=(i,),
            owner_ranks=(0,),
            communication_peer=None,
            input_shapes=(shape,),
            output_shapes=(shape,),
        )
        for i, shape in enumerate(((1, 2, 2, 4), (1, 4, 2, 2), (1, 1, 2, 8)))
    ]
    tape = MPSReverseTape.build(
        records, saved_tensor_bytes=64, checkpoint_policy=MPSReverseCheckpointPolicy()
    )
    for limit, sizes, expected_hit in (
        (0, [1, 1, 1], False),
        (64, [1, 2], False),
        (63, [1, 1, 1], False),
        (64, [1, 2], True),
    ):
        segments, hit = cached_mps_reverse_segments(
            tape, fuse_owner_local=True, site_element_limit=limit
        )
        assert hit is expected_hit
        assert list(map(len, segments)) == sizes


@pytest.mark.parametrize("batch,dtype", [(1, torch.complex64), (3, torch.complex128)])
def test_generated_product_shard_has_independent_sites(
    batch: int, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.core.ir.circuit import CircuitIR
    from flagquantum.runtime.executors.mps.state import initialize_reverse_mps_state

    ownership = ((0, 1), tuple(range(2, 1031)), (1031,))
    calls = []
    zeros = torch.zeros

    def allocate(shape: tuple[int, ...], **kwargs: Any) -> torch.Tensor:
        calls.append(shape)
        return zeros(shape, **kwargs)

    monkeypatch.setattr(torch, "zeros", allocate)
    init = initialize_reverse_mps_state(
        CircuitIR(1032, (), metadata={"batch_size": batch}),
        rank=1,
        world_size=3,
        device="cpu",
        dtype=dtype,
        max_bond=None,
        cutoff=0.0,
        svd_driver=None,
        initial_bond_dimension=1,
        initial_mps_tensors=None,
        site_ownership=ownership,
    )
    shape = (batch, 1, 2, 1)
    assert calls == [(1024, *shape), (5, *shape)]
    assert init.global_shapes == dict.fromkeys(range(1032), shape)
    local = init.state.local_tensors
    assert tuple(local) == ownership[1]
    assert all(t.is_contiguous() and not t.requires_grad for t in local.values())
    local[1025].zero_()
    local[1026].fill_(2)
    expected = torch.tensor([1, 0], dtype=dtype).expand(len(local), batch, 2).clone()
    expected[1023].zero_()
    expected[1024].fill_(2)
    torch.testing.assert_close(
        torch.stack(list(local.values())).reshape_as(expected), expected
    )


@pytest.mark.parametrize("save", [False, True])
def test_capped_forward_bound_charges_input_shapes_before_shrinking(save: bool) -> None:
    from flagquantum.circuit import Circuit
    from flagquantum.core.ir.circuit import ensure_circuit_ir
    from flagquantum.runtime.executors.mps.reverse import _forward_checkpoint_bound
    from flagquantum.runtime.executors.mps.state import RankOwnedMPSState
    from flagquantum.simulation.mps.models import MPSConfig

    shapes = {0: (2, 1, 2, 6), 1: (2, 6, 2, 8), 2: (2, 8, 2, 5), 3: (2, 5, 2, 1)}
    initial = shapes.copy()
    local = {q: torch.zeros(shapes[q], dtype=torch.complex64) for q in (0, 1)}
    state = RankOwnedMPSState(
        4, 2, 0, 2, MPSConfig(max_bond=3, cutoff=0.1), local, ((0, 1), (2, 3))
    )
    theta = torch.tensor(0.2, requires_grad=True)
    circuit = Circuit(4).rxx(1, 2, theta).ry(1, theta).ry(2, theta).rxx(0, 1, theta)
    gates = ensure_circuit_ir(circuit).instructions
    # The first pair straddles the partition. Only its left owner stores
    # both inputs. The next local gate sees a bond of at most three.
    required = 8 * (192 + 160 + 72 + 24 + 72)
    optional = 8 * 4 * 2 * (12 * 10 + 2 * 6)
    limit = required + (optional if save else 0)
    assert (
        _forward_checkpoint_bound(gates, state, shapes, limit, save_factorizations=save)
        == limit
    )
    assert (
        _forward_checkpoint_bound(
            gates, state, shapes, limit - 1, save_factorizations=save
        )
        is None
    )
    assert shapes == initial


@pytest.mark.parametrize("with_activity", [False, True])
def test_tape_digest_mismatch_keeps_rank_order(
    monkeypatch: pytest.MonkeyPatch, with_activity: bool
) -> None:
    from flagquantum.runtime.executors.mps import records

    tape = MPSReverseTape.build(
        [], saved_tensor_bytes=0, checkpoint_policy=MPSReverseCheckpointPolicy()
    )
    monkeypatch.setattr(records.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(records.dist, "get_world_size", lambda group: 3)
    monkeypatch.setattr(records.dist, "get_backend", lambda group: "gloo")
    digest = hashlib.sha256(tape.identity.encode()).digest()
    peer = hashlib.sha256(b"other").digest()

    def gather(output: torch.Tensor, value: torch.Tensor, **kwargs: object) -> None:
        assert bytes(value.tolist()) == digest + (bytes([1]) if with_activity else b"")
        outputs = output.view(3, -1)
        outputs[0].copy_(value)
        outputs[1].copy_(
            torch.frombuffer(
                bytearray(peer) + bytearray(int(with_activity)), dtype=torch.uint8
            )
        )
        outputs[2].copy_(value)

    monkeypatch.setattr(records.dist, "all_gather_single", gather, raising=False)
    with pytest.raises(MPSReverseContractError) as exc:
        if with_activity:
            tape._validate_with_activity(None, True)
        else:
            tape.validate_distributed()
    expected = (digest.hex(), peer.hex(), digest.hex())
    assert str(exc.value) == f"distributed MPS reverse tape mismatch: {expected}"


@pytest.mark.parametrize("batch,dtype", [(1, torch.complex64), (3, torch.complex128)])
def test_readonly_product_shard_shares_only_within_one_call(
    batch: int, dtype: torch.dtype
) -> None:
    from flagquantum.core.ir.circuit import CircuitIR
    from flagquantum.runtime.executors.mps.state import initialize_reverse_mps_state

    def initialize() -> dict[int, torch.Tensor]:
        return initialize_reverse_mps_state(
            CircuitIR(1032, (), metadata={"batch_size": batch}),
            rank=1,
            world_size=3,
            device="cpu",
            dtype=dtype,
            max_bond=None,
            cutoff=0.0,
            svd_driver=None,
            initial_bond_dimension=1,
            initial_mps_tensors=None,
            site_ownership=((0,), tuple(range(1, 1031)), (1031,)),
            _share_readonly_runs=True,
        ).state.local_tensors

    local = initialize()
    seed = local[1]
    assert seed.is_contiguous() and not seed.requires_grad
    assert seed.shape == (batch, 1, 2, 1)
    assert all(value is seed for value in local.values())
    assert initialize()[1].data_ptr() != seed.data_ptr()
    local[1] = torch.zeros_like(seed)
    torch.testing.assert_close(
        local[2].reshape(batch, 2), torch.tensor([1, 0], dtype=dtype).expand(batch, 2)
    )
