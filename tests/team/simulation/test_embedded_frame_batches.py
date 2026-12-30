"""Exercise the actual embedded extension, including non-aligned final blocks."""

from __future__ import annotations

import pytest
import torch

from flagquantum.simulation.stabilizer._embedded_sampler import (
    _EmbeddedDetectorSampler,
    _EmbeddedSampler,
)

pytestmark = pytest.mark.integration
native = pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("width", [1, 7, 16, 33, 129])
def test_parallel_records_preserve_stream_and_padding(
    monkeypatch: pytest.MonkeyPatch, threads: int, width: int
) -> None:
    monkeypatch.setenv("FQ_STABILIZER_THREADS", str(threads))
    wires = tuple(range(width))
    ops = (("H", wires, None), ("M", wires, None))
    dense = _EmbeddedSampler(ops, 77, width)
    packed = _EmbeddedSampler(ops, 77, width)
    for shots in (1, 63, 64, 4095, 4096, 8199, 8199):
        bits = dense.sample(shots)
        data = packed.sample(shots, bit_packed=True)
        expanded = (
            (data.unsqueeze(-1) >> torch.arange(8, dtype=torch.uint8)) & 1
        ).flatten(1)
        assert torch.equal(bits, expanded[:, :width].bool())
        assert not expanded[:, width:].any()
        if shots >= 4096:
            assert not torch.equal(bits[:2048], bits[2048:4096])
            assert 0.45 < bits.float().mean().item() < 0.55


@pytest.mark.parametrize("rate", [0.0, 0.0001, 0.2])
def test_parallel_detector_rows(monkeypatch: pytest.MonkeyPatch, rate: float) -> None:
    stim = pytest.importorskip("stim")
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=rate,
    )

    def stream(threads: int) -> _EmbeddedDetectorSampler:
        monkeypatch.setenv("FQ_STABILIZER_THREADS", str(threads))
        return _EmbeddedDetectorSampler(str(circuit), 53, circuit.num_detectors, 1)

    serial, left, right = stream(1), stream(4), stream(4)
    sdk = circuit.compile_detector_sampler(seed=53)
    for shots in (17, 8199, 8199):
        reference = sdk.sample(shots, separate_observables=True)
        for actual, expected in zip(serial.sample(shots), reference, strict=True):
            assert torch.equal(actual, torch.from_numpy(expected))
        pair = left.sample(shots)
        for a, b in zip(pair, right.sample(shots), strict=True):
            assert torch.equal(a, b)
        if rate == 0:
            assert not any(t.any() for t in pair)
        elif shots > 4096:
            assert not torch.equal(pair[0][:2048], pair[0][2048:4096])


def test_parallel_noise_and_record_feedback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_STABILIZER_THREADS", "4")
    sampler = _EmbeddedSampler(
        (
            ("H", (0,), None),
            ("M", (0,), None),
            ("CX", (-1, 1), None),
            ("E", ((1, "X"), (2, "Y")), 0.25),
            ("ELSE_CORRELATED_ERROR", ((2, "Z"),), 0.5),
            ("M", (1, 2), None),
        ),
        123,
        3,
    )
    a, b, c = sampler.sample(8201).T
    assert torch.equal(a ^ b, c)
    assert 0.22 < c.float().mean().item() < 0.28


@pytest.mark.parametrize("value", ["0", "33", "1x", "-1"])
def test_invalid_threads(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("FQ_STABILIZER_THREADS", value)
    with pytest.raises(RuntimeError, match="FQ_STABILIZER_THREADS"):
        native.prepare_operations((("M", (0,), None),), 1)


def test_dem_exact_joint_distribution_and_repeat_offsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_STABILIZER_DETECTORS", "dem")
    monkeypatch.setenv("FQ_STABILIZER_THREADS", "4")
    text = """REPEAT 8 {
        R 0 1
        E(0.2) X0 X1
        X_ERROR(0.1) 1
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2]
    }"""
    a = _EmbeddedDetectorSampler(text, 739, 16, 1)
    b = _EmbeddedDetectorSampler(text, 739, 16, 1)
    for shots in (16389, 16389):
        det, obs = a.sample(shots)
        other, logical = b.sample(shots)
        assert torch.equal(det, other) and torch.equal(obs, logical)
        even, odd = det[:, ::2], det[:, 1::2]
        assert torch.equal((even.sum(1) % 2).bool(), obs[:, 0])
        assert torch.all((even.float().mean(0) - 0.2).abs() < 0.02)
        assert torch.all((odd.float().mean(0) - 0.26).abs() < 0.02)
        assert abs(float((even ^ odd).float().mean()) - 0.1) < 0.01


def test_direct_dem_refuses_approximation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_STABILIZER_DETECTORS", "dem")
    text = "E(0.1) X0\nELSE_CORRELATED_ERROR(0.3) X1\nM 0 1\nDETECTOR rec[-1]"
    with pytest.raises(RuntimeError, match="approximate_disjoint_errors"):
        _EmbeddedDetectorSampler(text, 4, 1, 0)


def test_dem_certain_fault_cancellation_and_empty_observables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_STABILIZER_DETECTORS", "dem")
    text = "X_ERROR(1) 0 1\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-1] rec[-2]"
    det, obs = _EmbeddedDetectorSampler(text, 72, 2, 0).sample(33)
    assert det[:, 0].all() and not det[:, 1].any()
    assert obs.shape == (33, 0)


def test_sparse_x_support_propagation_and_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_STABILIZER_SPARSE", "1")
    ops = (
        ("X", (1,), None),
        ("PAULI_CHANNEL_1", (0,), (0.004, 0.005, 0.1)),
        ("CX", (0, 1), None),
        ("CY", (1, 2), None),
        ("M", (0, 1, 2), None),
        ("SWAP", (0, 2), None),
        ("R", (1,), None),
        ("M", (0, 1, 2), None),
    )
    result = _EmbeddedSampler(ops, 975, 6).sample(65539)
    a, b, c, d, e, f = result.T
    assert torch.equal(a, ~b) and torch.equal(b, c)
    assert torch.equal(c, d) and not e.any() and torch.equal(a, f)
    assert abs(float(a.float().mean()) - 0.009) < 0.002
    packed = _EmbeddedSampler(ops, 975, 6).sample(65539, bit_packed=True)
    assert torch.equal(packed.flatten(), (result.long() << torch.arange(6)).sum(1))


def test_inverse_cancellation_keeps_seed_and_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_STABILIZER_THREADS", "1")
    ops = (
        ("H", (7,), None),
        ("H", (7,), None),
        ("S", (0,), None),
        ("S_DAG", (0,), None),
        ("CX", (0, 1), None),
        ("CX", (0, 1), None),
        ("H", (0,), None),
        ("M", (0,), None),
        ("H", (0,), None),
        ("M", (0,), None),
    )
    ref = native.prepare("H 7 7\nS 0\nS_DAG 0\nCX 0 1 0 1\nH 0\nM 0\nH 0\nM 0", 9)
    handle = native.prepare_operations(ops, 9)
    for n in (27, 257):
        assert native.sample(handle, n, False) == native.sample(ref, n, False)


def test_cached_templates_never_share_random_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.stabilizer._embedded_sampler import _operation_template

    monkeypatch.setenv("FQ_STABILIZER_THREADS", "1")
    ops = (("H", (0,), None), ("M", (0,), None)) * 17
    first = _EmbeddedSampler(ops, 12, 17)
    expected = first.sample(32)
    before = _operation_template.cache_info().hits
    second = _EmbeddedSampler(ops, 12, 17)
    assert _operation_template.cache_info().hits == before + 1
    assert torch.equal(expected, second.sample(32))
    assert not torch.equal(expected, first.sample(32))
    assert not torch.equal(expected, _EmbeddedSampler(ops, 99, 17).sample(32))


def test_dem_public_compilation_keeps_map_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.qec.execution.context import MeasurementMap
    from flagquantum.simulation.stabilizer import _embedded_sampler

    if (
        not Path(_embedded_sampler.__file__)
        .with_name("_embedded_stim_profile.txt")
        .is_file()
    ):
        pytest.skip("requires the embedded profile marker")
    monkeypatch.setenv("FQ_STABILIZER_DETECTORS", "dem")
    program = (
        DynamicCircuit(2)
        .bit_flip(0, torch.tensor(0.25, dtype=torch.float64))
        .cx(0, 1)
        .measure(0, classical_bit=0)
        .measure(1, classical_bit=1)
    )
    stream = program.compile_detector_sampler(
        detector_map=MeasurementMap(2, ((0, 1), (1,))),
        observable_map=MeasurementMap(2, ((0,),)),
        seed=72,
    )
    det, obs = stream.sample(8192, separate_observables=True)
    assert not det[:, 0].any()
    assert torch.equal(det[:, 1], obs[:, 0])
    assert abs(float(obs.float().mean()) - 0.25) < 0.03


def test_direct_cache_respects_mode_and_new_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.stabilizer._embedded_sampler import _detector_template

    source = "X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\n" + "TICK\n" * 64
    monkeypatch.setenv("FQ_STABILIZER_DETECTORS", "frame")
    frame = _EmbeddedDetectorSampler(source, 99, 1, 0)
    monkeypatch.setenv("FQ_STABILIZER_DETECTORS", "dem")
    first = _EmbeddedDetectorSampler(source, 99, 1, 0)
    hits = _detector_template.cache_info().hits
    again = _EmbeddedDetectorSampler(source, 99, 1, 0)
    assert _detector_template.cache_info().hits == hits + 1
    data = first.sample(1024)[0]
    assert torch.equal(data, again.sample(1024)[0])
    assert not torch.equal(data, frame.sample(1024)[0])
    assert not torch.equal(
        data, _EmbeddedDetectorSampler(source, 73, 1, 0).sample(1024)[0]
    )


def test_direct_text_experiment_and_measurement_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.stabilizer._embedded_sampler import (
        _prepare_text_experiment,
    )

    monkeypatch.setenv("FQ_STABILIZER_DETECTORS", "dem")
    text = "X_ERROR(1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    stream, d, o = _prepare_text_experiment(text, 19)
    assert (d, o) == (1, 1)
    assert stream.sample(shots=19).all()
    with pytest.raises(RuntimeError, match="no measurement reference"):
        native.sample(native.prepare_detector(text, 19, True), 5, False)


def test_sparse_mode_keeps_dense_kernel_for_basis_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops = (("H", (0,), None), ("CX", (0, 1), None), ("M", (0, 1), None))
    monkeypatch.setenv("FQ_STABILIZER_SPARSE", "0")
    dense = _EmbeddedSampler(ops, 127, 2)
    monkeypatch.setenv("FQ_STABILIZER_SPARSE", "1")
    sparse = _EmbeddedSampler(ops, 127, 2)
    assert torch.equal(dense.sample(2053), sparse.sample(2053))
