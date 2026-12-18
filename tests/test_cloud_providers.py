"""Tests for generic cloud providers and Quafu's retained read-only bridge."""

from types import SimpleNamespace
from urllib.error import URLError

import pytest
from flagquantum_validation import InMemoryRemoteTarget

import flagquantum as fq
import flagquantum.runtime.planner.deployment as fqd_deployment
from flagquantum.compute.remote import (
    HttpQuantumProvider,
    ProviderCredentials,
    QuafuProvider,
)
from flagquantum.compute.remote.qpu import _quafu_sdk

pytestmark = pytest.mark.integration


class FakeTransport:
    def __init__(self) -> None:
        self.posts: list[tuple[object, ...]] = []
        self.gets: list[tuple[object, ...]] = []

    def post_json(self, url, payload, headers, timeout):
        self.posts.append((url, payload, headers, timeout))
        return {"task_id": "job-1", "status": "submitted"}

    def get_json(self, url, headers, timeout):
        self.gets.append((url, headers, timeout))
        if url.endswith("/backends"):
            return {
                "backends": [
                    {
                        "name": "fake_chip",
                        "n_wires": 5,
                        "basis_gates": ["rx", "ry", "rz", "cx"],
                    }
                ]
            }
        if url.endswith("/status"):
            return {"status": "Finished"}
        if url.endswith("/result"):
            return {"counts": {"00": 3, "11": 5}}
        return {}


class StaticGetTransport(FakeTransport):
    def __init__(self, payload: object) -> None:
        super().__init__()
        self.payload = payload

    def get_json(self, url, headers, timeout):
        self.gets.append((url, headers, timeout))
        return self.payload


class QuafuSdkReadClient:
    def devices(self):
        return [{"name": "Baihua", "kind": "real", "n_qubits": 156}]

    def metadata(self, target):
        return {
            "n_qubits": 156,
            "basis_gates": ["h", "rx", "ry", "rz", "cz"],
            "limits": {"max_shots": 8192},
            "calibration_id": "cal-1",
        }

    def device_calibration(self, device):
        return SimpleNamespace(raw=self._calibration(device))

    def calibration(self, calibration_id):
        payload = self._calibration("Baihua")
        payload["id"] = calibration_id
        return SimpleNamespace(raw=payload)

    @staticmethod
    def _calibration(device):
        return {
            "id": "cal-1",
            "chip": device,
            "calibrated_at": "2026-10-25T10:00:00+08:00",
            "qubits": [{"index": 0}, {"index": 1}],
            "couplers": [{"qubits": [0, 1], "cz_fidelity": 0.99}],
        }


def test_http_provider_submit_status_and_result() -> None:
    transport = FakeTransport()
    provider = HttpQuantumProvider(
        provider="fake",
        base_url="https://example.test",
        credentials=ProviderCredentials(token="secret"),
        transport=transport,
    )
    circuit = fq.Circuit(2).h(0).cx(0, 1)
    backend = provider.list_devices(n_qubits=2)[0]
    package = fqd_deployment.create_deployment_package(
        circuit, backend=backend, shots=8
    )

    result = provider.run(package)

    assert result.handle.provider == "fake"
    assert result.counts == {"00": 3, "11": 5}
    submit_payload = transport.posts[0][1]
    assert submit_payload["qasm"].startswith("OPENQASM")
    assert submit_payload["shots"] == 8
    assert transport.posts[0][2]["Authorization"] == "Bearer secret"


def test_http_provider_discovery_fails_without_network() -> None:
    class FailingTransport:
        def get_json(self, url, headers, timeout):
            raise URLError("offline")

        def post_json(self, url, payload, headers, timeout):
            raise RuntimeError("offline")

    provider = HttpQuantumProvider(
        provider="offline",
        base_url="https://offline.test",
        transport=FailingTransport(),
        default_backend="offline_sim",
    )

    with pytest.raises(RuntimeError, match="offline backend discovery failed") as error:
        provider.list_devices(n_qubits=3)

    assert isinstance(error.value.__cause__, URLError)


def test_http_provider_discovery_reads_data_and_width_aliases() -> None:
    transport = StaticGetTransport(
        {
            "data": [
                {
                    "name": "named_chip",
                    "backend": "ignored_name",
                    "nqubits": 7,
                    "basis_gates": ["rx", "cx"],
                    "is_simulator": True,
                },
                {
                    "backend": "legacy_chip",
                    "qubits": 3,
                },
            ]
        }
    )
    provider = HttpQuantumProvider(
        provider="example",
        base_url="https://example.test",
        transport=transport,
    )

    first, second = provider.list_devices()

    assert (first.name, first.n_qubits) == ("named_chip", 7)
    assert first.basis_gates == ("rx", "cx")
    assert first.is_simulator is True
    assert (second.name, second.n_qubits) == ("legacy_chip", 3)
    assert second.basis_gates == ()
    assert second.is_simulator is False


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        "not-an-object",
        {},
        {"other": []},
        {"backends": None},
        {"backends": "chip"},
        {"backends": []},
        {"data": []},
    ],
)
def test_http_provider_discovery_rejects_malformed_envelopes(payload: object) -> None:
    provider = HttpQuantumProvider(
        provider="strict",
        base_url="https://strict.test",
        transport=StaticGetTransport(payload),
    )

    with pytest.raises(RuntimeError, match="strict"):
        provider.list_devices()


@pytest.mark.parametrize(
    "row",
    [
        "not-an-object",
        {"name": "", "backend": "valid", "n_wires": 4},
        {"name": None, "backend": "valid", "n_wires": 4},
        {"name": "   ", "n_wires": 4},
        {"backend": 12, "n_wires": 4},
        {"name": "bad_width", "n_wires": True},
        {"name": "bad_width", "n_wires": 0},
        {"name": "bad_width", "nqubits": -2},
        {"name": "bad_width", "qubits": 4.0},
        {"name": "bad_gates", "n_wires": 4, "basis_gates": "rx"},
        {"name": "bad_gates", "n_wires": 4, "basis_gates": ["rx", 1]},
        {"name": "bad_simulator", "n_wires": 4, "is_simulator": 1},
        {"name": "bad_simulator", "n_wires": 4, "is_simulator": None},
    ],
)
def test_http_provider_discovery_rejects_malformed_rows(row: object) -> None:
    provider = HttpQuantumProvider(
        provider="strict",
        base_url="https://strict.test",
        transport=StaticGetTransport({"backends": [row]}),
    )

    with pytest.raises(RuntimeError, match="strict"):
        provider.list_devices()


def test_http_provider_discovery_rejects_empty_filtered_result() -> None:
    provider = HttpQuantumProvider(
        provider="strict",
        base_url="https://strict.test",
        transport=StaticGetTransport(
            {"backends": [{"name": "small_chip", "n_wires": 2}]}
        ),
    )

    with pytest.raises(RuntimeError, match="at least 3 qubits"):
        provider.list_devices(n_qubits=3)


def test_discover_backends_remains_a_list_devices_alias() -> None:
    class Provider(InMemoryRemoteTarget):
        def list_devices(self, *, n_qubits=None):
            self.requested_width = n_qubits
            return super().list_devices(n_qubits=n_qubits)

    provider = Provider()
    backends = provider.discover_backends(n_qubits=3)

    assert backends[0].n_qubits == 3


def test_list_devices_supports_legacy_provider_implementations() -> None:
    devices = InMemoryRemoteTarget().list_devices(n_qubits=3)
    assert len(devices) == 1 and devices[0].n_qubits == 3


def test_quafu_injected_transport_cannot_replace_sdk_read_paths() -> None:
    transport = FakeTransport()
    adapter = _quafu_sdk._QuafuSdkAdapter.for_discovery(client=QuafuSdkReadClient())
    provider = QuafuProvider(transport=transport, _sdk_adapter=adapter)

    backends = provider.list_devices(n_qubits=5)
    calibration = provider.fetch_calibration("Baihua")
    topology = provider._qsteed_chip_info("Baihua")

    assert [(backend.name, backend.n_qubits) for backend in backends] == [
        ("Baihua", 156)
    ]
    assert calibration["id"] == "cal-1"
    assert topology["couplers_info"]["C0"]["fidelity"] == 0.99
    assert transport.gets == []


def test_quafu_provider_fetches_verbatim_legacy_chip_info() -> None:
    class ChipInfoTransport(FakeTransport):
        def get_json(self, url, headers, timeout):
            self.gets.append((url, headers, timeout))
            if url.endswith("/task/backendtest/Baihua1"):
                return {
                    "calibration_time": "2026-08-07 08:32:27",
                    "qubits_info": {"Q1": {}},
                    "couplers_info": {"C0": {}},
                }
            raise AssertionError(url)

    transport = ChipInfoTransport()
    provider = QuafuProvider(
        base_url="https://quafu.test", token="secret", transport=transport
    )

    info = provider.fetch_chip_info("Baihua")

    assert info["calibration_time"] == "2026-08-07 08:32:27"
    assert transport.gets[0][1] == {"token": "secret"}
