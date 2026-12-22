"""Validate the boundary between sharded CPU execution and GPU replay."""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks import mps_sharded_forward as bench
from benchmarks.mps_forward_parity import STRESS, SUITE, dense, gate_digest, inner
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_shard_snapshot import load_sites, replay, save_sites
from benchmarks.mps_strong_scaling import _check_cuquantum, cycle_parity

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


def test_staged_snapshot_is_bound_to_gates_and_report(tmp_path: Path) -> None:
    case = SUITE[1]
    gates = trial_gates(case)
    digest = gate_digest(gates)
    sites = [torch.tensor([1, 0], dtype=torch.complex64).view(1, 2, 1)] * case.wires
    capped = [x.to(torch.complex128) for x in sites]
    checksum = save_sites(tmp_path, case, digest, sites, capped)
    row = dict(
        case=asdict(case),
        snapshot_sha256=checksum,
        gate_sha256=digest,
        backend="gloo",
        cycle_rank=True,
    )
    actual, expected = load_sites(tmp_path, case, row)
    torch.testing.assert_close(actual, sites)
    torch.testing.assert_close(expected, capped)
    with pytest.raises(FileExistsError):
        save_sites(tmp_path, case, digest, sites, capped)
    with pytest.raises(ValueError, match="input"):
        load_sites(tmp_path, case, dict(row, gate_sha256="0" * 64))
    with pytest.raises(ValueError, match="reported norm2"):
        replay(tmp_path, case, dict(row, norm2=0.9))
    with (tmp_path / (case.name + ".pt")).open("ab") as stream:
        stream.write(b"extra")
    with pytest.raises(ValueError, match="hash"):
        load_sites(tmp_path, case, row)


def test_reject_incompatible_snapshot_shapes(tmp_path: Path) -> None:
    case = STRESS[-2]
    digest = gate_digest(trial_gates(case))
    bad = [torch.zeros(1, 2, 2, dtype=torch.complex64)] * case.wires
    checksum = save_sites(tmp_path, case, digest, bad, bad)
    with pytest.raises(ValueError, match="tensor"):
        load_sites(
            tmp_path,
            case,
            dict(case=asdict(case), snapshot_sha256=checksum, gate_sha256=digest),
        )


def test_cycle_comparison_preserves_control_and_gate_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = STRESS[-2]
    gates = trial_gates(case)
    actual = [torch.tensor([1, 0], dtype=torch.complex64).view(1, 2, 1)] * case.wires
    ref = dense(case.wires, gates)
    norm = inner(actual, actual).real
    ref_norm = float(torch.vdot(ref, ref).real)
    score = bench._reference_score(actual, ref, norm, ref_norm)
    calls = []

    def run(spec, ops, driver, check, *, initial=None):
        assert check and driver == "gesvd"
        calls.append((spec.cap, len(ops), initial is actual))
        return 0.0, actual

    monkeypatch.setitem(sys.modules, "cuquantum", SimpleNamespace(__version__="test"))
    monkeypatch.setattr(bench, "run_cuquantum", run)
    monkeypatch.setattr(
        bench,
        "_rank_identity",
        lambda device: dict(
            host_token="a" * 64,
            device_token="b" * 64,
            device_model="A800",
            torch_version="test",
        ),
    )
    original = torch.Tensor.to

    def move(tensor, device, *args, **kwargs):
        return original(
            tensor, "cpu" if device == "cuda:0" else device, *args, **kwargs
        )

    monkeypatch.setattr(torch.Tensor, "to", move)
    result = bench._cuquantum_check(
        case, gates, actual, ref, norm, score, ref_norm, actual, cuq_cycle=True
    )
    assert calls == [(8, 132, False), (4, 24, False), (8, 108, True)]
    assert result["cycle_stop"] == 24 and result["fixed_gesvd"]["balanced"] == 1
    row = dict(
        cuquantum_mps=result,
        cuq_cycle=True,
        cycle_rank=True,
        gate_sha256=gate_digest(gates),
        norm2=norm,
        fidelity_vs_untruncated=score,
        balanced_reference_fidelity=1.0,
        torch_version="test",
    )
    _check_cuquantum(row, case, "test")
    with pytest.raises(ValueError, match="rank-bounded"):
        _check_cuquantum(dict(row, gate_sha256="0" * 64), case, "test")
    for key, value in (("cycle_stop", 23), ("cycle_stop", 24.0), ("fixed_gesvd", {})):
        with pytest.raises(ValueError, match="rank-bounded|fixed GESVD"):
            _check_cuquantum(
                dict(row, cuquantum_mps=dict(result, **{key: value})), case, "test"
            )
    del result["fixed_gesvd"]
    with pytest.raises(ValueError, match="rank-bounded"):
        _check_cuquantum(row, case, "test")
    with pytest.raises(ValueError, match="complete"):
        cycle_parity([row])


@pytest.mark.parametrize("wires,cap", [(512, 32), (1024, 16)])
def test_secondary_exchange_snapshot_uses_sharded_archive(tmp_path, wires, cap):
    from benchmarks.mps_forward_parity import Case
    from benchmarks.mps_frozen_inputs import sharded_gates

    case = Case("brickwork", wires, 10, cap, 303)
    gates, metadata = sharded_gates(case)
    sites = [torch.tensor([1, 0], dtype=torch.complex64).view(1, 2, 1)] * wires
    checksum = save_sites(
        tmp_path, case, gate_digest(gates), sites, [x.cdouble() for x in sites]
    )
    row = dict(case=asdict(case), snapshot_sha256=checksum, **metadata)
    actual, _ = load_sites(tmp_path, case, row)
    assert len(actual) == wires
    with pytest.raises(ValueError, match="input"):
        load_sites(tmp_path, case, dict(row, input_archive_sha256="0" * 64))
    row.update(
        cycle_rank=True,
        cuq_cycle=True,
        balanced_reference_fidelity=1.0,
        norm2=1.0,
        fidelity_vs_untruncated=1.0,
        torch_version="test",
        cuquantum_mps=dict(
            version="test",
            passed=True,
            cycle_stop=None,
            reference_gpu=dict(
                device_model="A800",
                torch_version="test",
                host_token="a" * 64,
                device_token="b" * 64,
            ),
            metrics=dict(
                gesvd=dict(norm2=1.0, reference=1.0, strict=1.0, balanced=1.0),
                sharded=dict(norm2=1.0, reference=1.0, strict=1.0),
            ),
        ),
    )
    _check_cuquantum(row, case, "test")
    with pytest.raises(ValueError, match="rank-bounded"):
        _check_cuquantum(dict(row, input_archive_sha256="0" * 64), case, "test")


def test_double_validation_promotes_frozen_operands_only(monkeypatch):
    case = SUITE[1]
    gates = trial_gates(case)
    zero = torch.tensor([1, 0], dtype=torch.complex64).view(1, 2, 1)
    sites = [zero] * case.wires
    target = [x.cdouble() for x in sites]
    monkeypatch.setitem(sys.modules, "cuquantum", SimpleNamespace(__version__="test"))
    original = torch.Tensor.to

    def move(tensor, device, *args, **kwargs):
        return original(
            tensor, "cpu" if device == "cuda:0" else device, *args, **kwargs
        )

    def solve(spec, operands, driver, check, *, double):
        assert spec == case and double and check and driver == "gesvd"
        for (w, operator), (wires, matrix) in zip(operands, gates, strict=True):
            assert w == list(wires)
            assert operator.dtype == torch.complex128
            assert torch.equal(operator.reshape_as(matrix), matrix.cdouble())
        return 0.0, target

    monkeypatch.setattr(torch.Tensor, "to", move)
    monkeypatch.setattr(bench, "run_cuquantum", solve)
    args = case, gates, sites, target, 1.0, 1.0, 1.0, target
    result = bench._cuquantum_check(*args, cuq_double=True)
    assert result["passed"] and result["double"]
    row = dict(cuquantum_mps=result, norm2=1.0, fidelity_vs_untruncated=1.0)
    _check_cuquantum(row, case, "test", double=True)
    with pytest.raises(ValueError, match="cuQuantum"):
        _check_cuquantum(row, case, "test")
    assert not bench._cuquantum_check(*args, cuq_double=True, cuq_cycle=True)["passed"]
    monkeypatch.setattr(bench, "run_cuquantum", lambda *a, **kw: (0.0, sites))
    assert not bench._cuquantum_check(*args, cuq_double=True)["passed"]
