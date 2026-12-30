import importlib.util
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.benchmark_contract

SCRIPT = Path("benchmarks/statevector_strong_scaling.py")
SPEC = importlib.util.spec_from_file_location("statevector_strong_scaling", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _payload() -> dict:
    return {
        "schema_version": MODULE.SCHEMA,
        "artifact_class": "measured_development_run",
        "scalability_claim_allowed": False,
        "release_gate_allowed": False,
        "world_size": 2,
        "node_count": 2,
        "rank_timings": [{"rank": 0}, {"rank": 1}],
        "rank_placement": [
            {"rank": 0, "hostname": "node-a"},
            {"rank": 1, "hostname": "node-b"},
        ],
        "rank_peak_memory_bytes": [100, 100],
        "communication_tiers": {
            "route_classification": "inter_node_collective",
            "inter_node_logical_bytes_per_rank_max": 100,
        },
        "timing": {"sample_count": 3},
        "correctness": {"passed": True},
    }


def test_workload_is_deterministic_and_world_size_independent():
    first = MODULE.build_workload(8, 3, torch.device("cpu")).to_ir().to_dict()
    second = MODULE.build_workload(8, 3, torch.device("cpu")).to_ir().to_dict()

    assert first == second
    assert len(first["instructions"]) == 24


def test_random_workload_seed_is_reproducible(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cpu")
    monkeypatch.setattr("sys.argv", [str(SCRIPT), "--family", "random", "--seed", "29"])
    args = MODULE.parse_args()
    default = MODULE.build_workload(8, 3, device, family="random")
    seeded = MODULE.build_workload(8, 3, device, family=args.family, seed=args.seed)
    assert MODULE._workload_id(default) == MODULE._workload_id(
        MODULE.build_workload(8, 3, device, family="random", seed=618)
    )
    assert MODULE._workload_id(seeded) == MODULE._workload_id(
        MODULE.build_workload(8, 3, device, family="random", seed=29)
    )
    assert MODULE._workload_id(seeded) != MODULE._workload_id(default)


@pytest.mark.parametrize(
    "family, gates", [("random-h", ["h"]), ("random-x-ry", ["x", "ry"])]
)
def test_preparation_preserves_random_suffix(family, gates):
    def instructions(name):
        return (
            MODULE.build_workload(9, 3, torch.device("cpu"), family=name, seed=29)
            .to_ir()
            .instructions
        )

    program = instructions(family)
    stop = 9 * len(gates)
    assert [g.name for g in program[:stop]] == gates * 9
    assert program[stop:] == instructions("random")[9:]


def test_contract_accepts_complete_development_payload():
    assert MODULE.validate_payload(_payload()) == ()


def test_contract_fails_closed_for_claims_and_incomplete_rank_evidence():
    payload = _payload()
    payload["scalability_claim_allowed"] = True
    payload["release_gate_allowed"] = True
    payload["rank_timings"] = [{"rank": 0}]
    payload["correctness"] = {"passed": False}

    blockers = MODULE.validate_payload(payload)

    assert "development_artifact_must_reject_scalability_claim" in blockers
    assert "development_artifact_must_reject_release" in blockers
    assert "incomplete_rank_timings" in blockers
    assert "correctness_invariants_failed" in blockers


def test_contract_rejects_missing_multinode_placement_and_traffic() -> None:
    payload = _payload()
    payload["rank_placement"] = []
    payload["communication_tiers"] = {}

    blockers = MODULE.validate_payload(payload)

    assert "incomplete_rank_placement" in blockers
    assert "missing_inter_node_communication_evidence" in blockers


@pytest.mark.parametrize("compact", [True, False])
def test_invariants_follow_logical_wires_after_placement(monkeypatch, compact):
    from types import SimpleNamespace

    monkeypatch.setattr(MODULE.dist, "get_world_size", lambda: 1)
    # Rank one owns odd physical indices. Physical |001> is logical |100>.
    result = SimpleNamespace(
        plan=SimpleNamespace(
            n_qubits=3, distribution="qubit_address_sharded", sharded_qubits=(2,)
        ),
        logical_to_physical_qubits=(2, 0, 1),
        shard_state=SimpleNamespace(
            rank=1,
            amplitudes=torch.tensor([[1, 0, 0, 0]], dtype=torch.complex64),
            global_indices=torch.arange(0) if compact else torch.arange(1, 8, 2),
            shard=SimpleNamespace(local_amplitudes=4),
        ),
    )
    values = MODULE._invariants(result, torch.device("cpu"))
    assert values["norm"] == 1.0
    assert values["z_expectations"] == {"0": -1.0, "1": 1.0, "2": 1.0}


def test_cross_host_bytes_exclude_local_transfers_and_detect_missing_counters():
    rows = [
        {
            "communication_bytes": 100,
            "intra_node_communication_bytes": 80,
            "inter_node_communication_bytes": 20,
        },
        {
            "communication_bytes": 90,
            "intra_node_communication_bytes": 50,
            "inter_node_communication_bytes": 40,
        },
    ]
    tiers = MODULE._communication_tiers(rows)
    assert tiers["inter_node_logical_bytes_per_rank_max"] == 40
    assert tiers["intra_node_logical_bytes_per_rank_max"] == 80
    rows[0]["communication_bytes"] += 1
    payload = _payload()
    payload["communication_tiers"] = MODULE._communication_tiers(rows)
    assert "incomplete_peer_communication_accounting" in MODULE.validate_payload(
        payload
    )


@pytest.mark.parametrize("family", MODULE.FAMILIES)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_native_workload_matches_dense_and_is_stable(monkeypatch, family, dtype):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "production")
    device = torch.device("cpu")
    circuit = MODULE.build_workload(9, 3, device, family=family, dtype=dtype)
    other = MODULE.build_workload(9, 3, device, family=family, dtype=dtype)
    assert MODULE._workload_id(circuit) == MODULE._workload_id(other)
    result = MODULE.fqr.run_native(
        circuit, mode="distributed_statevector", device=device, world_size=1
    )
    assert result.shard_state.amplitudes.dtype == dtype
    assert MODULE._dense_error(result, circuit.state()) < (
        2e-6 if dtype == torch.complex64 else 1e-13
    )


def test_reference_detects_phase_and_tracks_logical_permutation(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(MODULE.dist, "get_world_size", lambda: 1)

    def result(state, mapping):
        return SimpleNamespace(
            plan=SimpleNamespace(n_qubits=3),
            logical_to_physical_qubits=mapping,
            shard_state=SimpleNamespace(
                amplitudes=state,
                global_indices=torch.arange(8),
                shard=SimpleNamespace(local_amplitudes=8),
            ),
        )

    cpu = torch.device("cpu")
    dense = torch.tensor([[0, 0, 0, 0, 1j, 0, 0, 0]], dtype=torch.complex64)
    physical = dense.flip(1).roll(-2, 1)
    permuted = result(physical, (2, 0, 1))
    assert MODULE._dense_error(permuted, dense) == 0
    actual = MODULE._invariants(permuted, cpu)
    expected = MODULE._invariants(result(dense, (0, 1, 2)), cpu)
    assert MODULE._reference_error(actual, expected) == 0
    flipped = MODULE._invariants(result(-dense, (0, 1, 2)), cpu)
    assert flipped["z_expectations"] == expected["z_expectations"]
    assert MODULE._reference_error(flipped, expected) > 0


def test_native_measurements_verify_shard_sizes_and_slowest_rank():
    payload = _payload()
    payload.update(
        local_world_size=1,
        workload={"dtype": "complex64", "n_wires": 6},
        distribution_semantics="sharded_across_ranks",
        workload_sha256="same",
        execution={},
    )
    for key in ("timing", "device_timing"):
        payload[key] = {"sample_count": 3, "samples_seconds": [2, 3, 4]}
    for r in payload["rank_timings"]:
        rank = r["rank"]
        r.update(
            hostname=f"node-{rank}",
            node_rank=rank,
            local_rank=0,
            workload_sha256="same",
            logical_to_physical_qubits=list(range(6)),
            distribution_semantics="sharded_across_ranks",
            local_state_bytes=256,
            peak_memory_bytes=512,
            device="cuda:0",
            rank_ownership=dict(
                rank=rank, local_amplitudes=32, dtype="torch.complex64", device="cuda:0"
            ),
            host_samples_seconds=[1 + rank, 3 - rank, 4 - rank],
            device_samples_seconds=[1 + rank, 3 - rank, 4 - rank],
        )
    assert MODULE.validate_payload(payload) == ()
    payload["rank_timings"][0].update(
        local_state_bytes=512,
        workload_sha256="other",
        host_samples_seconds=[float("nan"), 3, 4],
        logical_to_physical_qubits=list(reversed(range(6))),
    )
    payload["device_timing"]["samples_seconds"][0] = 1
    assert set(MODULE.validate_payload(payload)) == {
        "invalid_rank_ownership",
        "rank_workload_mismatch",
        "invalid_host_samples_seconds",
        "invalid_device_samples_seconds",
        "rank_layout_mismatch",
    }


def test_first_party_default_has_no_explicit_tuning_options(monkeypatch):
    from types import SimpleNamespace

    calls = []
    sentinel = object()
    circuit = MODULE.build_workload(6, 1, torch.device("cpu"))

    def native(program, **options):
        assert program is circuit
        calls.append(options)
        return sentinel

    monkeypatch.setattr(MODULE.fqr, "run_native", native)
    monkeypatch.setattr(MODULE.dist, "barrier", lambda: None)
    monkeypatch.setattr(
        MODULE.torch.cuda,
        "Event",
        lambda **kwargs: SimpleNamespace(
            record=lambda: None, elapsed_time=lambda end: 25.0
        ),
    )
    device = torch.device("cpu")
    result, _, seconds = MODULE._run_once(
        circuit, device=device, options=MODULE.PROFILES["default"]
    )
    assert result is sentinel
    assert calls == [{"mode": "distributed_statevector", "device": device}]
    assert seconds == 0.025


def test_malformed_native_rank_data_blocks_validation():
    payload = _payload()
    payload["execution"] = {"profile": "default"}
    assert "malformed_native_measurements" in MODULE.validate_payload(payload)


@pytest.mark.parametrize("rank", [0, 1])
def test_rank_reports_collect_variable_json_without_numpy(monkeypatch, rank):
    rows = [
        {"rank": 0, "hostname": "node-café", "values": [0.1, 0.0]},
        {"rank": 1, "hostname": "node-1", "values": [1e-9] * 70, "extra": None},
    ]
    payloads = [
        MODULE.json.dumps(row, separators=(",", ":")).encode("utf-8") for row in rows
    ]

    def maximum(size, op):
        assert op == MODULE.dist.ReduceOp.MAX
        assert size.item() == len(payloads[rank])
        size.fill_(max(map(len, payloads)))

    def gather(outputs, buffer):
        assert buffer.dtype == torch.uint8 and len(outputs) == 2
        assert bytes(buffer.tolist()).rstrip(b"\x00") == payloads[rank]
        for out, payload in zip(outputs, payloads, strict=True):
            out.zero_()
            out[: len(payload)].copy_(torch.tensor(list(payload), dtype=torch.uint8))

    monkeypatch.setattr(MODULE.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(MODULE.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(MODULE.dist, "all_reduce", maximum)
    monkeypatch.setattr(MODULE.dist, "all_gather", gather)
    monkeypatch.setattr(torch.Tensor, "numpy", lambda *_: pytest.fail("requires numpy"))
    actual = MODULE._gather_rank_rows(rows[rank], torch.device("cpu"))
    assert actual == (rows if rank == 0 else [])


@pytest.fixture
def installed_wheel(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from zipfile import ZipFile

    monkeypatch.delenv("FQ_TRITON_AOT_DIRECTORY", raising=False)
    root = tmp_path / "site-packages"
    package = root / "flagquantum"
    package.mkdir(parents=True)
    wheel = tmp_path / "flagquantum.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(
            "flagquantum-1.dist-info/METADATA", "Name: flagquantum\nVersion: 1\n"
        )
        for name in ("__init__.py", "lib.so", "kernel.cubin", "index.json"):
            (package / name).write_bytes(b"original")
            archive.writestr("flagquantum/" + name, b"original")
    monkeypatch.setattr(
        MODULE,
        "sys",
        SimpleNamespace(prefix=str(tmp_path), flags=SimpleNamespace(isolated=True)),
    )
    monkeypatch.setattr(
        MODULE, "fq", SimpleNamespace(__file__=str(package / "__init__.py"))
    )
    dist = SimpleNamespace(locate_file=lambda _: root, version="1")
    monkeypatch.setattr(MODULE.metadata, "distribution", lambda _: dist)
    return wheel, package


def test_installed_wheel_records_package_identity(installed_wheel):
    import hashlib

    wheel, package = installed_wheel
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "generated.pyc").touch()
    build = MODULE._wheel_identity(wheel)
    assert build["sha256"] == hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert build["cuda_binaries"] == 1
    assert build["package_files"] == 4


@pytest.mark.parametrize(
    "name", ["__init__.py", "lib.so", "kernel.cubin", "index.json", "extra.py"]
)
def test_installed_wheel_rejects_changed_files(installed_wheel, name):
    wheel, package = installed_wheel
    (package / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from wheel"):
        MODULE._wheel_identity(wheel)


def test_installed_wheel_rejects_shadowing(installed_wheel, monkeypatch):
    wheel, _ = installed_wheel
    monkeypatch.setattr(
        MODULE.fq, "__file__", str(MODULE.REPO_ROOT / "flagquantum" / "__init__.py")
    )
    with pytest.raises(ValueError, match="non-editable"):
        MODULE._wheel_identity(wheel)
    monkeypatch.setenv("FQ_TRITON_AOT_DIRECTORY", "external")
    with pytest.raises(ValueError, match="FQ_TRITON_AOT_DIRECTORY"):
        MODULE._wheel_identity(wheel)
    MODULE.sys.flags.isolated = False
    with pytest.raises(ValueError, match="python -I"):
        MODULE._wheel_identity(wheel)


def test_worker_build_rejects_mixed_artifacts(monkeypatch):
    def gather(outputs, local):
        for out in outputs:
            out.copy_(local)
        outputs[1][0] ^= 1

    monkeypatch.setattr(MODULE.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(MODULE.dist, "all_gather", gather)
    with pytest.raises(ValueError, match="Workers disagree"):
        MODULE._check_worker_build({"version": "1"}, torch.device("cpu"))


def test_cache_snapshot_counts_distinct_cubins_only(tmp_path):
    for subdir in ("first", "second"):
        directory = tmp_path / subdir
        directory.mkdir()
        (directory / "control.cubin").touch()
        (directory / "control.json").touch()
    assert MODULE._cache_files(tmp_path) == {
        tmp_path / "first/control.cubin",
        tmp_path / "second/control.cubin",
    }


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("depth,expected", [(7, False), (20, True), (80, True)])
def test_transport_preflight_separates_local_and_remote_work(world, depth, expected):
    from flagquantum.runtime.executors.statevector.sharding.communication.socket_policy import (
        _requires_exchange,
    )

    circuit = MODULE.build_workload(26, depth, torch.device("cpu"), family="random")
    assert _requires_exchange(circuit.to_ir(), world.bit_length() - 1) is expected
