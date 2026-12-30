"""Socket preflight must be rank-consistent and scoped to a fresh worker."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import CircuitIR, MeasurementNode
from flagquantum.runtime.executors.statevector.sharding.communication import (
    socket_policy as policy,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def program(monkeypatch):
    for key in tuple(os.environ):
        if (
            key.startswith("FQ_STATEVECTOR_")
            or key in policy._SETTINGS
            or key.startswith("NCCL_")
        ):
            monkeypatch.delenv(key)
    return _chain(26)


def _chain(n: int) -> CircuitIR:
    circuit = fq.Circuit(n, device="cpu", dtype=torch.complex64)
    for _ in range(3):
        for q in range(n):
            circuit.ry(q, 0.2)
        for q in range(1, n):
            circuit.cx(q - 1, q).rx(q, 0.4)
        for q in reversed(range(1, n)):
            circuit.cx(q, q - 1).rx(q - 1, 0.4)
    return circuit.to_ir()


@pytest.mark.parametrize("world", [4, 8])
def test_socket_selection_uses_dependencies(program, world, monkeypatch):
    monkeypatch.setattr(policy, "_roce_ports", lambda: False)

    def vote(ir, confirmed=True):
        return policy._vote(ir, world, world // 2, "NVIDIA A800", socket_job=confirmed)

    assert vote(program) == "socket"
    assert vote(program, False) == "unconfirmed"
    assert (
        vote(replace(program, instructions=program.instructions[:26]))
        == "local_possible"
    )
    assert vote(replace(program, dtype="complex128")) == "program"
    assert (
        vote(replace(program, measurements=(MeasurementNode("sample", (0,)),)))
        == "program"
    )
    gate = replace(program.instructions[0], params={"theta": torch.tensor(0.2)})
    assert (
        vote(replace(program, instructions=(gate, *program.instructions[1:])))
        == "program"
    )
    monkeypatch.setenv("NCCL_NET", "Socket")
    assert vote(program, False) == "socket"
    monkeypatch.setenv("NCCL_NET", "IB")
    assert vote(program) == "network"


@pytest.mark.parametrize("key", [*policy._SETTINGS, "FQ_STATEVECTOR_SHARD_COST"])
def test_preserve_transport_overrides(program, monkeypatch, key):
    monkeypatch.setenv(key, "custom")
    assert policy._vote(program, 8, 4, "A800", socket_job=True) == "override"
    assert os.environ[key] == "custom"


@pytest.mark.parametrize(
    "world,local,gpu", [(8, 8, "A800"), (8, 2, "A800"), (8, 4, "H100"), (16, 8, "A800")]
)
def test_unmeasured_topology_stays_standard(program, world, local, gpu):
    assert policy._vote(program, world, local, gpu, socket_job=True) == "topology"


@pytest.mark.parametrize("last,expected", [("socket", "socket"), ("network", "mixed")])
def test_all_ranks_take_the_same_path(last, expected):
    store = torch.distributed.HashStore()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [
            pool.submit(policy._agree, store, i, 4, vote)
            for i, vote in enumerate(["socket"] * 3 + [last])
        ]
        assert [r.result(timeout=5) for r in results] == [expected] * 4


@pytest.mark.parametrize("failure", ["init", "body", "destroy"])
def test_exception_restores_worker_environment(program, monkeypatch, failure):
    dist = policy.dist
    store = dist.HashStore()
    events = []
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "A800")
    monkeypatch.setattr(policy, "rendezvous", lambda *a, **kw: iter([(store, 0, 4)]))
    monkeypatch.setattr(policy, "_agree", lambda store, rank, world, vote: vote)

    def event(name):
        assert all(os.environ[k] == v for k, v in policy._SETTINGS.items())
        events.append(name)
        if failure == name:
            raise RuntimeError(name)

    def initialize(backend, **kwargs):
        assert backend == "nccl" and kwargs["store"] is store
        event("init")

    monkeypatch.setattr(dist, "init_process_group", initialize)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: event("destroy"))
    with (
        pytest.raises(RuntimeError, match=failure),
        policy.forward_group(program, torch.device("cuda"), socket_job=True) as choice,
    ):
        assert choice == "socket"
        event("body")
    assert not policy._SETTINGS.keys() & os.environ.keys()
    assert events == (["init"] if failure == "init" else ["init", "body", "destroy"])


def test_existing_group_is_not_reconfigured(program, monkeypatch):
    monkeypatch.setattr(policy.dist, "is_initialized", lambda: True)
    with (
        pytest.raises(RuntimeError, match="fresh"),
        policy.forward_group(program, torch.device("cuda"), socket_job=True),
    ):
        pytest.fail("entered an existing group")


@pytest.mark.parametrize(
    "lines, expected",
    [
        (b"NCCL INFO Using network Socket\n", "socket_detected"),
        (b"NCCL INFO Using network IB\n", "network"),
        (b"NCCL INFO Using network Socket\nNCCL INFO Using network IB\n", "network"),
        (b"NCCL INFO NET/Socket : Using eth0\n", "unconfirmed"),
        (b"NCCL INFO Using network SocketPlugin\n", "network"),
    ],
)
def test_probe_requires_unambiguous_selection(tmp_path, lines, expected):
    log = tmp_path / "network.log"
    assert policy._network(log) == "unconfirmed"
    log.write_bytes(lines)
    assert policy._network(log) == expected


def test_probe_only_for_eligible_unknown_networks(program, monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("NCCL_DEBUG"):
            monkeypatch.delenv(key)

    def vote(ir):
        return policy._vote(ir, 8, 4, "A800", socket_job=False, detect=True)

    assert vote(program) == "probe"
    assert (
        vote(replace(program, instructions=program.instructions[:26]))
        == "local_possible"
    )
    monkeypatch.setenv("NCCL_DEBUG_FILE", "/tmp/existing")
    assert vote(program) == "unconfirmed"
    monkeypatch.setenv("NCCL_NET", "IB")
    assert vote(program) == "network"


def test_detection_votes_do_not_read_stale_preflight_keys():
    store = torch.distributed.HashStore()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for phase, votes, expected in (
            ("policy", ["probe"] * 4, "probe"),
            ("network", ["socket_detected"] * 3 + ["probe_failed"], "mixed"),
        ):
            futures = [
                pool.submit(policy._agree, store, i, 4, vote, phase)
                for i, vote in enumerate(votes)
            ]
            assert [f.result(timeout=5) for f in futures] == [expected] * 4


@pytest.mark.parametrize(
    "network,expected",
    [("Socket", "socket_detected"), ("IB", "network"), ("", "unconfirmed")],
)
def test_live_detection_uses_one_group(program, monkeypatch, network, expected, capsys):
    dist = policy.dist
    store = dist.HashStore()
    events = []
    for key in tuple(os.environ):
        if key.startswith("NCCL_DEBUG"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "A800")
    monkeypatch.setattr(policy, "rendezvous", lambda *a, **kw: iter([(store, 0, 4)]))
    monkeypatch.setattr(policy, "_agree", lambda store, rank, world, vote, *args: vote)

    def initialize(backend, **kwargs):
        events.append(backend)
        assert "FQ_STATEVECTOR_JOINT_EXCHANGE" not in os.environ
        assert os.environ["NCCL_SOCKET_NTHREADS"] == "2"
        log = policy.Path(os.environ["NCCL_DEBUG_FILE"])
        log.write_text(f"NCCL INFO Using network {network}\nNCCL WARN example\n")

    monkeypatch.setattr(dist, "init_process_group", initialize)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: events.append("destroy"))
    with policy.forward_group(program, torch.device("cuda"), detect=True) as choice:
        assert choice == expected
        assert ("FQ_STATEVECTOR_JOINT_EXCHANGE" in os.environ) == (network == "Socket")
        log = policy.Path(os.environ["NCCL_DEBUG_FILE"])
    assert events == ["nccl", "destroy"]
    assert not log.exists()
    assert "NCCL WARN example" in capsys.readouterr().err
    assert not policy._SETTINGS.keys() & os.environ.keys()
    assert not any(k.startswith("NCCL_DEBUG") for k in os.environ)


def test_roce_preflight_counts_distinct_active_hcas(tmp_path):
    dev = tmp_path / "dev"
    dev.mkdir()
    for i in range(5):
        node = f"uverbs{i}"
        (dev / node).touch()
        verbs = tmp_path / "infiniband_verbs" / node
        verbs.mkdir(parents=True)
        name = f"mlx5_{i}"
        (verbs / "ibdev").write_text(name)
        port = tmp_path / "infiniband" / name / "ports" / "1"
        port.mkdir(parents=True)
        (port / "state").write_text("4: ACTIVE\n" if i else "1: DOWN")
        (port / "link_layer").write_text("Ethernet\n")
    assert policy._roce_ports(dev, tmp_path)
    (verbs / "ibdev").write_text("mlx5_3")
    assert not policy._roce_ports(dev, tmp_path)
    (verbs / "ibdev").write_text(name)
    (port / "link_layer").write_text("InfiniBand")
    assert not policy._roce_ports(dev, tmp_path)
    (port / "link_layer").unlink()
    assert not policy._roce_ports(dev, tmp_path)


def test_peer_channels_require_measured_topology(program, monkeypatch):
    monkeypatch.setattr(policy, "_roce_ports", lambda: True)

    def vote(ir, world=8):
        return policy._vote(ir, world, world // 2, "A800", socket_job=False)

    assert vote(program) == "roce_channels"
    assert vote(program, 4) == "unconfirmed"
    assert (
        vote(replace(program, instructions=program.instructions[:26]))
        == "local_possible"
    )
    monkeypatch.setenv("NCCL_IB_DISABLE", "1")
    assert vote(program) == "unconfirmed"
    monkeypatch.setenv(policy._PEER_CHANNELS, "7")
    assert vote(program) == "override"


@pytest.mark.parametrize("consensus", ["roce_channels", "mixed"])
def test_channels_are_scoped_to_a_unanimous_group(program, monkeypatch, consensus):
    dist = policy.dist
    store = dist.HashStore()
    monkeypatch.setattr(policy, "_roce_ports", lambda: True)
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "A800")
    monkeypatch.setattr(policy, "rendezvous", lambda *a, **kw: iter([(store, 0, 8)]))
    monkeypatch.setattr(policy, "_agree", lambda *args: consensus)
    expected = "4" if consensus == "roce_channels" else None

    def initialize(*args, **kwargs):
        assert os.getenv(policy._PEER_CHANNELS) == expected
        assert not policy._SETTINGS.keys() & os.environ.keys()
        assert "NCCL_NET" not in os.environ

    monkeypatch.setattr(dist, "init_process_group", initialize)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)
    with policy.forward_group(program, torch.device("cuda")) as choice:
        assert choice == consensus
        assert os.getenv(policy._PEER_CHANNELS) == expected
    assert policy._PEER_CHANNELS not in os.environ


def test_allocator_vote_requires_local_exchange_and_no_override(
    program: CircuitIR, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(policy, "_allocator_configured", lambda: False)
    ir = _chain(32)

    def vote(circuit: CircuitIR, *, gpu: str = "A800", detect: bool = False) -> str:
        return policy._vote(circuit, 8, 8, gpu, socket_job=False, detect=detect)

    assert vote(ir) == "cuda_malloc"
    assert vote(program) == "topology"
    assert vote(ir, gpu="H100") == "topology"
    assert vote(ir, detect=True) == "topology"
    assert vote(replace(ir, instructions=ir.instructions[:32])) == "local_possible"
    assert vote(replace(ir, dtype="complex128")) == "program"
    monkeypatch.setattr(policy, "_allocator_configured", lambda: True)
    assert vote(ir) == "override"


def test_allocator_respects_environment_and_config_files(
    program: CircuitIR, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    original = Path.stat

    def stat(path: Path) -> os.stat_result:
        if path == Path("/etc/nccl.conf"):
            raise FileNotFoundError
        return original(path)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setenv("NCCL_VERSION", "2.28.3")
    assert not policy._allocator_configured()
    for key in (
        "NCCL_CUMEM_ENABLE",
        "NCCL_CONF_FILE",
        "NCCL_NET",
        "FQ_STATEVECTOR_SHARD_COST",
    ):
        monkeypatch.setenv(key, "1")
        assert policy._allocator_configured()
        monkeypatch.delenv(key)
    (tmp_path / ".nccl.conf").touch()
    assert policy._allocator_configured()


@pytest.mark.parametrize("consensus", ["cuda_malloc", "mixed", "standard"])
def test_allocator_scoped_to_unanimous_fresh_worker(
    program: CircuitIR, monkeypatch: pytest.MonkeyPatch, consensus: str
) -> None:
    dist = policy.dist
    store = dist.HashStore()
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "A800")
    monkeypatch.setattr(policy, "_allocator_configured", lambda: False)
    monkeypatch.setattr(policy, "rendezvous", lambda *a, **kw: iter([(store, 0, 8)]))

    def agree(store: object, rank: int, world: int, vote: str) -> str:
        assert vote == ("standard" if consensus == "standard" else "cuda_malloc")
        return consensus

    monkeypatch.setattr(policy, "_agree", agree)
    expected = "0" if consensus == "cuda_malloc" else None

    def check(*args: object, **kwargs: object) -> None:
        assert os.getenv("NCCL_CUMEM_ENABLE") == expected
        assert not policy._SETTINGS.keys() & os.environ.keys()

    monkeypatch.setattr(dist, "init_process_group", check)
    monkeypatch.setattr(dist, "destroy_process_group", check)
    with policy.forward_group(
        _chain(32), torch.device("cuda"), automatic=consensus != "standard"
    ) as choice:
        assert choice == consensus
        check()
    assert "NCCL_CUMEM_ENABLE" not in os.environ
