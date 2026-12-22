"""Byte-exact gate replay and audit validation for the paired MPS suites."""

from dataclasses import replace

import pytest
import torch

from benchmarks.mps_forward_parity import STRESS, SUITES, Case, gate_digest, gates_for
from benchmarks.mps_frozen_inputs import FIXTURE, _decode, frozen_gates

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


def test_archive_covers_fixed_and_held_cases() -> None:
    cases = [c for suite in SUITES.values() for c in suite] + [
        replace(STRESS[-2], seed=s) for s in (124, 125, 126)
    ]
    assert set(_decode(FIXTURE.read_bytes())) == {c.name for c in cases}
    for case in cases:
        frozen = frozen_gates(case)
        assert len(frozen) == len(gates_for(case))
        assert all(
            m.dtype == torch.complex64
            and m.shape == (2 ** len(w),) * 2
            and len(set(w)) == len(w)
            and all(0 <= i < case.wires for i in w)
            for w, m in frozen
        )


def test_archive_rejects_changes_and_unknown_cases() -> None:
    blob = FIXTURE.read_bytes()
    with pytest.raises(ValueError, match="archive"):
        _decode(blob[:-1])
    with pytest.raises(ValueError, match="archive"):
        _decode(blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(ValueError, match="No frozen"):
        frozen_gates(Case("random", 11, 3, 32, 99))


def test_mutation_does_not_contaminate_replay() -> None:
    case = STRESS[-2]
    expected = "33073fb49ed421a15276e711c02aa069ce9d111b6379c1fcc18389bfd8cad030"
    a = frozen_gates(case)
    assert gate_digest(a) == expected
    a[0][1].zero_()
    assert gate_digest(a) != expected
    assert gate_digest(frozen_gates(case)) == expected


def test_frozen_shard_controls() -> None:
    from benchmarks.mps_frozen_inputs import sharded_gates
    from benchmarks.mps_sharded_forward import POLAR_CONTROL, PRECISION_CASES

    for small, large in zip(PRECISION_CASES[::2], PRECISION_CASES[1::2], strict=True):
        assert gate_digest(gates_for(small)) == gate_digest(gates_for(large))
        assert sharded_gates(small)[1] == sharded_gates(large)[1]
    assert (
        sharded_gates(POLAR_CONTROL)[1]["gate_sha256"]
        == "a8f5f15dae0fc56a1d3c2e933bc8263a5b7ca6579b6b6af47402f918680432e1"
    )
    with pytest.raises(ValueError, match="No frozen"):
        sharded_gates(replace(POLAR_CONTROL, cap=64))


@pytest.mark.parametrize(
    "failure", ["digest", "frozen", "case", "error", "local", "auto_overlap", "repeats"]
)
def test_shard_input_disagreement(monkeypatch, failure) -> None:
    from benchmarks import mps_sharded_forward as shard

    def gather(identity):
        return identity, {**identity, failure: "wrong"}

    monkeypatch.setattr(shard, "all_gather_json", gather)
    with pytest.raises(
        ValueError,
        match="input failure" if failure in ("local", "error") else "disagreement",
    ):
        shard._agree_inputs(
            Case("bad", 1, 1, 1, 1) if failure == "local" else shard.SUITE[0], True
        )


def test_dense_sweep_archive() -> None:
    from benchmarks.mps_forward_parity import SWEEP_CASES
    from benchmarks.mps_frozen_inputs import SWEEP_SHA256, trial_gates

    data = FIXTURE.with_name("mps_sweep_v1.zlib").read_bytes()
    assert set(_decode(data, SWEEP_SHA256)) == {c.name for c in SWEEP_CASES}
    with pytest.raises(ValueError, match="archive"):
        _decode(data)
    for case in SWEEP_CASES:
        gates = trial_gates(case)
        assert len(gates) == case.depth * (case.wires - 1)
        for index, (wires, matrix) in enumerate(gates):
            layer, position = divmod(index, case.wires - 1)
            left = position if layer % 2 == 0 else case.wires - 2 - position
            assert wires == (left, left + 1)
            assert torch.count_nonzero(matrix) == 16
            torch.testing.assert_close(
                matrix.mH @ matrix,
                torch.eye(4, dtype=torch.complex64),
                atol=5e-7,
                rtol=0,
            )
        gates[0][1].zero_()
        assert gate_digest(gates) != gate_digest(trial_gates(case))


def test_routing_archive_and_dense_cap() -> None:
    from benchmarks.mps_forward_parity import ROUTING_CASES, requires_unit_fidelity
    from benchmarks.mps_frozen_inputs import ROUTING_SHA256, sharded_gates, trial_gates

    data = FIXTURE.with_name("mps_routing_v1.zlib").read_bytes()
    assert set(_decode(data, ROUTING_SHA256)) == {case.name for case in ROUTING_CASES}
    with pytest.raises(ValueError, match="archive"):
        _decode(data)
    for case in ROUTING_CASES:
        assert requires_unit_fidelity(case)
        assert not requires_unit_fidelity(replace(case, cap=case.cap - 1))
        gates = trial_gates(case)
        assert sharded_gates(case)[1] == dict(
            gate_sha256=gate_digest(gates), input_archive_sha256=ROUTING_SHA256
        )
        assert any(len(w) == 2 and w[0] > w[1] for w, _ in gates)
        gates[0][1].zero_()
        assert gate_digest(gates) != gate_digest(trial_gates(case))


def test_cli_case_uses_archive_key_across_module_identities() -> None:
    import runpy

    from benchmarks.mps_forward_parity import PRECISION_CASES, ROUTING_CASES
    from benchmarks.mps_frozen_inputs import trial_gates

    cli = runpy.run_path(str(FIXTURE.parents[1] / "mps_forward_parity.py"))
    for key, cases in (
        ("ROUTING_CASES", ROUTING_CASES),
        ("PRECISION_CASES", PRECISION_CASES),
    ):
        for entry, imported in zip(cli[key], cases, strict=True):
            assert type(entry) is not type(imported)
            assert gate_digest(trial_gates(entry)) == gate_digest(trial_gates(imported))


@pytest.mark.parametrize("world", [1, 2, 4, 8, 16, 32, 64])
def test_frozen_weak_inputs_cover_connected_chain(world):
    from benchmarks.mps_frozen_inputs import sharded_gates
    from benchmarks.mps_sharded_forward import weak_cases

    for case in weak_cases(world):
        gates, meta = sharded_gates(case)
        n = case.wires
        assert len(gates) == case.depth * n + case.depth // 2 * (n - 1)
        assert [w for w, _ in gates if len(w) == 2] == [
            (i, i + 1)
            for depth in range(case.depth)
            for i in range(depth % 2, n - 1, 2)
        ]
        assert all(g.dtype == torch.complex64 for _, g in gates)
        assert (
            len(meta["gate_sha256"]) == 64 and len(meta["input_archive_sha256"]) == 64
        )
        if world in (8, 16) and case.seed == 302:
            assert meta["gate_sha256"] == gate_digest(frozen_gates(case))


@pytest.mark.parametrize("index", [0, 1])
def test_weak_inputs_are_owned_and_authenticated(index, tmp_path, monkeypatch):
    import benchmarks.mps_frozen_inputs as frozen
    from benchmarks.mps_sharded_forward import weak_cases

    case = weak_cases(1)[index]
    gates, meta = frozen.sharded_gates(case)
    gates[0][1].zero_()
    assert frozen.sharded_gates(case)[1] == meta
    monkeypatch.setattr(frozen, "FIXTURE", tmp_path / "unused")
    (tmp_path / f"mps_weak_{case.seed}_v1.zlib").write_bytes(b"unknown")
    with pytest.raises(ValueError, match="rotation archive"):
        frozen.sharded_gates(case)


def test_double_archive_and_native_gate_precision() -> None:
    from benchmarks.mps_frozen_inputs import DOUBLE_SHA256, double_gates

    packed = FIXTURE.with_name("mps_double_v1.zlib").read_bytes()
    cases = [c for suite in SUITES.values() for c in suite]
    assert set(_decode(packed, DOUBLE_SHA256, double=True)) == {c.name for c in cases}
    with pytest.raises(ValueError, match="version"):
        _decode(packed, DOUBLE_SHA256)
    with pytest.raises(ValueError, match="archive"):
        _decode(packed[:-1], DOUBLE_SHA256, double=True)
    for case in cases:
        gates = double_gates(case)
        assert all(
            m.dtype == torch.complex128
            and m.shape == (2 ** len(w),) * 2
            and len(set(w)) == len(w)
            and all(0 <= i < case.wires for i in w)
            for w, m in gates
        )
        for group in (gates, gates_for(case, double=True)):
            assert any(not torch.equal(m, m.cfloat().cdouble()) for _, m in group)
        with pytest.raises(ValueError, match="complex64"):
            gate_digest(gates)
    sample = double_gates(cases[0])
    sample[0][1].zero_()
    assert double_gates(cases[0])[0][1].abs().sum() > 0
