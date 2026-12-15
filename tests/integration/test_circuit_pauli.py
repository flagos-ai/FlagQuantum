"""Audit physical fault placement and CSS channel projection."""

import hashlib

import pytest
import torch

from flagquantum.qec.adapters.stim import stim_circuit_to_dem_text
from flagquantum.qec.codes import RotatedSurfaceCode
from flagquantum.qec.decoders._ai.pauli_pairs import compare_channels
from flagquantum.qec.dem.model import DemError, DetectorErrorModel
from flagquantum.qec.execution.circuit_pauli import (
    CircuitPauli,
    _schedule,
    run_circuit_pauli,
)
from flagquantum.runtime.unified import UnifiedRuntime
from tests.integration.test_unified_runtime import request

pytestmark = pytest.mark.integration


def test_joint_uses_second_channel() -> None:
    model = DetectorErrorModel(
        2, 1, (DemError(0.09, (0,), ()), DemError(0.01, (0, 1), (0,)))
    )
    rows = torch.tensor([[1, 0], [1, 1], [0, 1], [0, 0]])
    separate, joint, counts = compare_channels(model, (0,), rows)
    assert separate.tolist() == [False] * 4
    assert joint.tolist() == [False, True, True, False]
    assert sum(counts.values()) == 0


def test_matching_fallback() -> None:
    model = DetectorErrorModel(
        3, 1, tuple(DemError(0.02, (i,), (0,)) for i in range(3))
    )
    separate, joint, counts = compare_channels(model, (0, 1, 2), torch.ones(2, 3))
    assert separate.all() and joint.all()
    assert counts == dict(joint_to_separate=2, separate_to_matching=2, separate_to_bp=0)


@pytest.mark.parametrize("basis", ["x", "z"])
def test_pauli_signatures(basis: str) -> None:
    pytest.importorskip("stim")
    text, keep = _schedule(RotatedSurfaceCode(3), 2, basis, CircuitPauli(0, 0, 0, 0))
    # Inject a single Pauli between the two complete extraction rounds.
    lhs, rhs = text.split("R 16\n", 1)
    signatures = {}
    for op in "XYZ":
        model = DetectorErrorModel.from_stim_text(
            stim_circuit_to_dem_text(lhs + f"R 16\n{op}_ERROR(0.01) 4\n" + rhs)
        )
        (error,) = model.errors
        signatures[op] = set(error.detectors)
    assert signatures["X"] and signatures["Z"]
    assert signatures["X"].isdisjoint(signatures["Z"])
    assert signatures["Y"] == signatures["X"] | signatures["Z"]
    assert (
        signatures["Y"].intersection(keep) == signatures["Z" if basis == "x" else "X"]
    )


def test_zero_noise_and_gate_locations() -> None:
    pytest.importorskip("stim")
    clean = run_circuit_pauli(
        distance=3, rounds=3, shots=127, seed=16, noise=CircuitPauli(0, 0, 0, 0)
    )
    for basis, row in clean["bases"].items():
        assert row["joint_errors"] == row["independent_errors"] == row["raw_flips"] == 0
        text, _ = _schedule(RotatedSurfaceCode(3), 3, basis, CircuitPauli())
        lines = text.splitlines()
        assert text.count("DEPOLARIZE2(") == 72
        for i, line in enumerate(lines):
            if line.startswith("CX "):
                assert lines[i + 1] == "DEPOLARIZE2(0.003) " + line[3:]
            if line.startswith("M "):
                assert lines[i - 1] == "X_ERROR(0.005) " + line[2:]


def test_unified_probe() -> None:
    pytest.importorskip("stim")
    result = UnifiedRuntime("cpu").run(**request(), circuit_pauli=CircuitPauli())
    assert result is not None
    study = result.report["circuit_pauli"]
    assert study["shots_per_basis"] == 67
    assert set(study["bases"]) == {"x", "z"}
    for row in study["bases"].values():
        assert row["mixed_mechanisms"] > 0
        assert (
            row["independent_errors"] - row["joint_errors"]
            == row["rescued"] - row["regressed"]
        )
        assert hashlib.sha256(row["circuit"].encode()).hexdigest() == row["sha256"]


@pytest.mark.parametrize("rate", [-0.01, True, float("nan"), 0.5])
def test_bad_noise(rate: float) -> None:
    with pytest.raises(ValueError, match="probabilities"):
        CircuitPauli(cx=rate)


def test_triple_mass_against_exhaustive_subsets() -> None:
    from itertools import combinations
    from math import prod

    from flagquantum.qec.decoders._ai.pauli_pairs import _triples

    # A pivot may participate in all three faults. Equal detector masks
    # with different logical labels must remain distinct alternatives.
    masks = (3, 5, 9, 2, 4, 8, 3, 16, 32, 65, 129)
    events = tuple(
        DemError(
            0.012 + 0.003 * i,
            tuple(j for j in range(8) if mask >> j & 1),
            (0,) if i in (1, 3, 6, 8) else (),
        )
        for i, mask in enumerate(masks)
    )
    model = DetectorErrorModel(8, 1, events)
    seen = {0, *masks, *(a ^ b for a, b in combinations(masks, 2))}
    missing = set(range(256)) - seen
    masses = {}
    for selected in combinations(range(len(events)), 3):
        a, b, c = selected
        target = masks[a] ^ masks[b] ^ masks[c]
        if target in missing:
            prob = prod(
                e.probability if i in selected else 1 - e.probability
                for i, e in enumerate(events)
            )
            flip = sum(bool(events[i].observables) for i in selected) % 2
            masses.setdefault(target, [0.0, 0.0])[flip] += prob
    assert len(masses) > 10
    assert _triples(model, missing) == {s: v[1] > v[0] for s, v in masses.items()}


def test_extension_preserves_pair_decisions_and_counts_records() -> None:
    from flagquantum.qec.decoders._ai.pauli_pairs import decode_channels

    model = DetectorErrorModel(
        4, 1, tuple(DemError(0.02, (i,), (0,)) for i in range(4))
    )
    rows = torch.tensor(
        [[0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 1]]
    )
    result = decode_channels(model, (0,), rows)
    assert result.fallbacks["joint_to_separate"] == 3
    assert result.triple_hits == 2
    assert torch.equal(result.extended[:2], result.joint[:2])
    assert result.extended[-1] == result.joint[-1]
    assert result.extended[2:4].all()


def test_sweep_intervals_and_audit() -> None:
    pytest.importorskip("stim")
    from examples.qec.pauli_threshold import summarize, wilson

    assert wilson(0, 2048)[0] == 0 and wilson(2048, 2048)[1] == 1
    study = run_circuit_pauli(
        distance=3,
        rounds=3,
        shots=512,
        seed=17,
        noise=CircuitPauli(0.005, 0.015, 0.005, 0.025),
    )
    for basis in ("x", "z"):
        row = summarize(study, basis)
        assert row["remaining_fallbacks"] + row["triple_hits"] == row["pair_fallbacks"]
        assert row["pair_errors"] - row["errors"] == row["rescued"] - row["regressed"]
        assert row["lower95"] <= row["rate"] <= row["upper95"]
        assert row["triple_hits"] > 0
        assert row["joint_osd_shots"] == row["remaining_fallbacks"]
        assert (
            row["errors"] - row["joint_errors"]
            == row["joint_rescued"] - row["joint_regressed"]
        )
        assert row["joint_lower95"] <= row["joint_rate"] <= row["joint_upper95"]


def test_joint_osd_matches_exact_train_and_reference() -> None:
    from flagquantum.qec.decoders._ai.parity_train import compile_train
    from flagquantum.qec.decoders._ai.pauli_pairs import (
        decode_channels,
        decode_correlated,
    )
    from flagquantum.qec.decoders.bposd import BeliefPropagationOsdDecoder

    # The last five detectors are invisible to the projected baseline.
    model = DetectorErrorModel(
        9, 1, tuple(DemError(0.03, (i,), (0,) if i == 8 else ()) for i in range(9))
    )
    rows = ((torch.arange(512)[:, None] >> torch.arange(9)) & 1).bool()
    train = compile_train(model, bond=8, device=torch.device("cpu"))
    assert not train.truncated
    expected = train.contract(rows).argmax(1).bool()
    audit = decode_channels(model, (0, 1, 2, 3), rows)
    assert torch.equal(expected, audit.correlated)
    assert torch.equal(expected, decode_correlated(model, rows))
    assert audit.osd_unique == int((rows.sum(1) > 3).sum())
    assert not audit.extended[-1] and audit.correlated[-1]
    ref = BeliefPropagationOsdDecoder.from_detector_error_model(model)
    assert ref.decode(range(9)).observables == (0,)


def test_joint_osd_mixed_signatures_and_duplicate_records() -> None:
    from flagquantum.qec.decoders._ai.parity_train import compile_train
    from flagquantum.qec.decoders._ai.pauli_pairs import (
        decode_channels,
        decode_correlated,
    )

    model = DetectorErrorModel(
        8,
        1,
        tuple(DemError(0.02, (i, i + 4), (0,) if i == 0 else ()) for i in range(4))
        + (DemError(0.003, (0, 4), ()),),
    )
    rows = torch.tensor([[1] * 8, [0] * 8, [1] * 8])
    result = decode_channels(model, (0, 1, 2, 3), rows)
    assert result.osd_unique == 1
    exact = compile_train(model, bond=64, device=torch.device("cpu"))
    assert not exact.truncated
    assert torch.equal(exact.contract(rows).argmax(1).bool(), result.correlated)
    assert torch.equal(result.correlated, decode_correlated(model, rows))


def test_joint_osd_rejects_impossible_syndrome() -> None:
    from flagquantum.errors import CapabilityError
    from flagquantum.qec.decoders._ai.pauli_pairs import decode_correlated

    model = DetectorErrorModel(2, 1, (DemError(0.1, (0, 1), ()),))
    with pytest.raises(CapabilityError, match="span"):
        decode_correlated(model, torch.tensor([[1, 0]]))


def test_index_matches_pair_enumeration() -> None:
    from itertools import combinations

    from flagquantum.qec.decoders._ai.pauli_pairs import _classes

    events = [
        (bits, 1 if bits == 0 else i % 2, (i + 1) * 0.007)
        for i, bits in enumerate((0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 15, 1))
    ]
    model = DetectorErrorModel(
        4,
        1,
        tuple(
            DemError(p, tuple(i for i in range(4) if b >> i & 1), (0,) if u else ())
            for b, u, p in events
        ),
    )
    for mask in (1, 5, 10, 15):
        expected = {0: [1.0, 0.0]}
        for b, u, p in events:
            expected.setdefault(b & mask, [0.0, 0.0])[u] += p / (1 - p)
        for (a, u, p), (b, v, q) in combinations(events, 2):
            expected.setdefault((a ^ b) & mask, [0.0, 0.0])[u ^ v] += (p / (1 - p)) * (
                q / (1 - q)
            )
        assert _classes(model, set(range(16)), mask) == {
            b: one > zero for b, (zero, one) in expected.items()
        }


def test_cached_sparse_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.qec.decoders._ai.pauli_pairs import CorrelatedDecoder

    def reject_dense(*args: object) -> None:
        raise AssertionError("dense model matrix allocated")

    monkeypatch.setattr(DetectorErrorModel, "detector_error_matrix", reject_dense)
    model = DetectorErrorModel(
        9, 1, tuple(DemError(0.02, (i,), (0,) if i == 8 else ()) for i in range(9))
    )
    rows = ((torch.arange(512)[:, None] >> torch.arange(9)) & 1).bool()
    decoder = CorrelatedDecoder(model, batch_size=7, cache_size=4)
    assert torch.equal(decoder.decode(rows), rows[:, 8])
    assert decoder.cached_records == 4 and decoder.cache_hits == 0
    assert torch.equal(decoder.decode(rows[-3:]), rows[-3:, 8])
    assert decoder.cache_hits == 3
    decoder.decode(rows[:1])
    assert decoder.cached_records == 4 and decoder.cache_hits == 3
    with pytest.raises(ValueError, match="batch_size"):
        CorrelatedDecoder(model, batch_size=0)
    with pytest.raises(ValueError, match="cache_size"):
        CorrelatedDecoder(model, cache_size=-1)
    with pytest.raises(ValueError, match="binary"):
        decoder.decode(torch.full((1, 9), 2))


def test_sparse_cuda_placement() -> None:
    from flagquantum.errors import CapabilityError
    from flagquantum.qec.decoders._ai.pauli_pairs import CorrelatedDecoder

    model = DetectorErrorModel(
        9, 1, tuple(DemError(0.02, (i,), (0,) if i == 8 else ()) for i in range(9))
    )
    if not torch.cuda.is_available():
        with pytest.raises(CapabilityError, match="unavailable"):
            CorrelatedDecoder(model, device="cuda")
        pytest.skip("CUDA unavailable, explicit refusal checked")
    decoder = CorrelatedDecoder(model, device="cuda", batch_size=32)
    rows = ((torch.arange(512)[:, None] >> torch.arange(9)) & 1).bool()
    assert torch.equal(decoder.decode(rows), rows[:, 8])


@pytest.mark.parametrize("distance", [9, 11])
def test_large_rotated_patches(distance: int) -> None:
    pytest.importorskip("stim")
    from examples.qec.sparse_decode import measure

    row = measure(distance, 5, "z", "cpu", 4, 2, 19000)
    assert row["detectors"] == 5 * (distance**2 - 1)
    assert row["shots"] == 8
    assert row["edges"] < row["detectors"] * row["mechanisms"]
    assert 0 < row["batch_median_ms"] <= row["batch_p95_ms"]


def test_prefix_retries_when_cycles_are_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.qec.decoders._ai import joint_osd as osd
    from flagquantum.qec.execution.circuit_pauli import DecoderProfile

    model = DetectorErrorModel(
        1, 1, tuple(DemError(0.02, (0,), (0,) if i % 2 else ()) for i in range(40))
    )
    records = [0, 1, 0, 1, 1]
    expected = osd.SparseOSD(model, batch_size=2).decode(records)
    monkeypatch.setattr(osd, "_PREFIX", 1)
    stats = DecoderProfile()
    assert osd.SparseOSD(model, batch_size=2, profile=stats).decode(records) == expected
    assert stats.retries == stats.records == 5 and stats.batches == 3
    assert stats.upload_bytes == stats.download_bytes == 0


def test_large_order_prefix_matches_full_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.qec.decoders._ai import joint_osd as osd
    from flagquantum.qec.execution.circuit_pauli import DecoderProfile

    model = DetectorErrorModel(
        6,
        1,
        tuple(DemError(0.01, (i % 6,), (0,) if i % 7 == 0 else ()) for i in range(320)),
    )
    records = list(range(64))
    stats = DecoderProfile()
    result = osd.SparseOSD(model, batch_size=15, profile=stats).decode(records)
    # Most rows finish early. A late pivot can still require the tail.
    assert stats.records == 64 and stats.retries < stats.records
    assert stats.batches == 5
    monkeypatch.setattr(osd, "_PREFIX", 320)
    assert result == osd.SparseOSD(model, batch_size=15).decode(records)


def test_prefix_cannot_hide_impossible_syndrome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.errors import CapabilityError
    from flagquantum.qec.decoders._ai import joint_osd as osd

    monkeypatch.setattr(osd, "_PREFIX", 1)
    model = DetectorErrorModel(
        2, 1, (DemError(0.1, (0,), ()), DemError(0.1, (0,), (0,)))
    )
    with pytest.raises(CapabilityError, match="span"):
        osd.SparseOSD(model).decode([0, 2])


def test_coverage_bound_preserves_fault_combinations() -> None:
    from functools import reduce
    from itertools import combinations
    from operator import xor

    from flagquantum.qec.decoders._ai.pauli_pairs import _FaultIndex

    masks = (3, 6, 12, 48, 192, 256, 3)
    events = tuple(
        DemError(0.01, tuple(i for i in range(9) if m >> i & 1), ()) for m in masks
    )
    model = DetectorErrorModel(9, 1, events)
    for projection in (511, 341, 31):
        index = _FaultIndex(model, projection)
        for n in (1, 2, 3):
            for parts in combinations(masks, n):
                assert index._can_cover(reduce(xor, parts) & projection, n)
    index = _FaultIndex(model, 511)
    assert not index._can_cover(1 | 16 | 64 | 256, 3)
    assert not index._can_cover(1 | 8, 1)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_batched_tail_matches_full_order(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    from flagquantum.qec.decoders._ai import joint_osd as osd

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = DetectorErrorModel(
        6,
        1,
        tuple(DemError(0.01, (i % 6,), (0,) if i % 7 == 0 else ()) for i in range(320)),
    )
    rows = list(range(64)) + [63, 0, 5]
    profile = osd.DecoderProfile()
    monkeypatch.setattr(osd, "_PREFIX", 320)
    reference = osd.SparseOSD(
        model, device=device, batch_size=15, profile=profile
    ).decode(rows)
    assert profile.batches == 5
    for prefix in (1, 256, 320):
        monkeypatch.setattr(osd, "_PREFIX", prefix)
        assert (
            osd.SparseOSD(model, device=device, batch_size=15).decode(rows) == reference
        )


def test_native_decoder_missing_and_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.errors import CapabilityError
    from flagquantum.qec.decoders._ai import joint_osd
    from flagquantum.qec.execution.circuit_pauli import CorrelatedDecoder

    def missing(name: str) -> None:
        raise ModuleNotFoundError(name, name=name)

    monkeypatch.setattr(joint_osd, "import_module", missing)
    for width in (4, 1025):
        model = DetectorErrorModel(width, 1, (DemError(0.01, (0,), ()),))
        assert not CorrelatedDecoder(model).native_enabled
        with pytest.raises(CapabilityError, match="native sparse OSD"):
            CorrelatedDecoder(model, native=True)


def test_native_triples_and_osd_match_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_osd")
    from flagquantum.qec.decoders._ai import joint_osd
    from flagquantum.qec.execution.circuit_pauli import CorrelatedDecoder

    # Cross 64-bit words, include duplicate masks and force partial tails.
    positions = [0, 63, 64, 129, 255, 511, 512, 1023]
    model = DetectorErrorModel(
        1024,
        1,
        tuple(
            DemError(
                0.01 + 0.001 * (i % 7), (positions[i % 8],), (0,) if i % 3 == 0 else ()
            )
            for i in range(48)
        ),
    )
    rows = torch.zeros(256, 1024, dtype=torch.bool)
    for i, bit in enumerate(positions):
        rows[:, bit] = (torch.arange(256) >> i) & 1
    original = CorrelatedDecoder(model, native=False, batch_size=13)
    native = CorrelatedDecoder(model, native=True, batch_size=13)
    assert native.native_enabled and not original.native_enabled
    monkeypatch.setattr(joint_osd, "_PREFIX", 5)
    assert torch.equal(native.decode(rows), original.decode(rows))
    assert native.cached_records == 256


def test_native_rank_validation_and_ties() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_osd")
    from flagquantum.errors import CapabilityError
    from flagquantum.qec.decoders._ai.joint_osd import _VERIFY, SparseOSD

    model = DetectorErrorModel(
        2, 1, (DemError(0.1, (0,), ()), DemError(0.1, (0,), (0,)))
    )
    decoder = SparseOSD(model, native=True)
    native = decoder.native
    assert native is not None
    assert native.decode([1], [[0, 1]]) == bytes([_VERIFY])
    assert decoder.decode([1]) == {1: False}
    with pytest.raises(CapabilityError, match="span"):
        decoder.decode([2])
    with pytest.raises(ValueError, match="index outside"):
        native.decode([1], [[0, 2]])
    with pytest.raises(ValueError, match="one order"):
        native.decode([1], [])
    with pytest.raises(ValueError, match="packed"):
        native.module.build(b"bad")


@pytest.mark.parametrize("capacity", [0, 1, 3, 64])
def test_native_batch_cache_matches_python(capacity: int) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_osd")
    from flagquantum.qec.execution.circuit_pauli import CorrelatedDecoder

    # Unobserved mechanisms, duplicate signatures and conflicting labels.
    events = (
        DemError(0.035, (), (0,)),
        DemError(0.02, (0,), ()),
        DemError(0.01, (0,), (0,)),
        DemError(0.08, (1,), (0,)),
        DemError(0.03, (2,), ()),
        DemError(0.01, (0, 1), ()),
    )
    model = DetectorErrorModel(3, 1, events)
    ref = CorrelatedDecoder(model, native=False, cache_size=capacity)
    fast = CorrelatedDecoder(model, native=True, cache_size=capacity)
    for masks in (
        [0, 1, 0, 2, 1],
        [1, 2, 1, 3],
        [0, 3, 4, 3],
        [7, 6, 5, 4, 3, 2, 1, 0],
        [],
        [0, 0, 1, 2],
    ):
        batch = (torch.tensor(masks, dtype=torch.long)[:, None] >> torch.arange(3)) & 1
        assert torch.equal(fast.decode(batch), ref.decode(batch))
        assert fast.cache_hits == ref.cache_hits
        assert fast.cached_records == ref.cached_records <= capacity


def test_native_cache_skips_repeated_search_and_preserves_failed_batch() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_osd")
    from flagquantum.errors import CapabilityError
    from flagquantum.qec.execution.circuit_pauli import CorrelatedDecoder

    model = DetectorErrorModel(
        3, 1, (DemError(0.1, (0,), ()), DemError(0.1, (1,), (0,)))
    )
    decoder = CorrelatedDecoder(model, native=True, cache_size=2)
    rows = torch.tensor([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]])
    assert decoder.decode(rows[:2]).tolist() == [False, True]
    assert "_index" not in vars(decoder)
    with pytest.raises(CapabilityError, match="span"):
        decoder.decode(rows[2:])
    assert decoder.cached_records == 2
    native = decoder._osd.native
    assert native is not None
    assert native.module.search(
        native.handle, b"".join(i.to_bytes(128, "little") for i in (1, 2, 3))
    ) == bytes([5, 6, 1])
    assert decoder.decode(rows[[0, 1, 1, 0]]).tolist() == [False, True, True, False]
    assert decoder.cache_hits == 4
    with pytest.raises(ValueError, match="cache"):
        native.module.commit(native.handle, bytes(128), bytes([2]), 2)


def test_native_pair_tie_uses_reference() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_osd")
    from flagquantum.qec.execution.circuit_pauli import CorrelatedDecoder

    model = DetectorErrorModel(
        2,
        1,
        (DemError(0.1, (0,), ()), DemError(0.1, (0,), (0,)), DemError(0.2, (1,), ())),
    )
    decoder = CorrelatedDecoder(model, native=True)
    assert decoder.decode(torch.tensor([[1, 1]])).tolist() == [False]
    assert "_index" in vars(decoder)


def test_native_batch_sweep() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_osd")
    pytest.importorskip("stim")
    from examples.qec.sparse_batch_sweep import sweep

    result = sweep("cpu", 3, 256, 3)
    assert len(result["trials"]) == 9
    assert {trial["batch_size"] for trial in result["trials"][::3]} == {32, 128, 256}
    assert all(rate > 0 for rate in result["shots_per_second"].values())
    assert not result["scalability_claim_allowed"]
