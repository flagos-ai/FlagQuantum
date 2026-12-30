"""Compare signed Clifford propagation on one CPU process and one CUDA device."""

import json
import random
import statistics
import time
from collections.abc import Callable

import cupy as cp
import numpy as np

import flagquantum as fq
from flagquantum.simulation.pauli_propagation.batch import PauliBatch
from flagquantum.simulation.stabilizer import _embedded_stim as native
from flagquantum.simulation.stabilizer import engine


def measure(fn: Callable[[], object], repeats: int = 7) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(1000 * (time.perf_counter() - start))
    return round(statistics.median(times), 4)


def make_ir(n: int) -> fq.CircuitIR:
    rng = random.Random(1783)
    circuit = fq.Circuit(n)
    for _ in range(4096):
        a, b = rng.sample(range(n), 2)
        name = rng.choice(("h", "s", "x", "cx", "cz", "swap"))
        getattr(circuit, name)(*((a, b) if name in ("cx", "cz", "swap") else (a,)))
    return circuit.to_ir()


def main() -> None:
    print(
        json.dumps(
            dict(
                gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                cupy=cp.__version__,
                stim=native.upstream_commit,
            )
        ),
        flush=True,
    )
    for n in (32, 256, 1024):
        ir = make_ir(n)
        steps = engine._clifford_instructions(ir)
        stim = native.prepare_pauli(steps)
        rng = np.random.default_rng(1783)
        cpu = PauliBatch(ir)
        gpu = PauliBatch(ir, device="cuda")
        for count in (64, 1024, 16384):
            data = rng.integers(0, 4, size=(count, n), dtype=np.uint8)
            benchmark_batch(ir, cpu, gpu, stim, len(steps), data)


def benchmark_batch(
    ir: fq.CircuitIR,
    cpu: PauliBatch,
    gpu: PauliBatch,
    stim: object,
    gate_count: int,
    data: np.ndarray,
) -> None:
    count, n = data.shape
    labels = (
        np.frombuffer(b"IXZY", dtype="S1")[data]
        .view(f"S{n}")
        .ravel()
        .astype(str)
        .tolist()
    )
    labels[0] = "I" * n
    data[0] = 0
    resident = cp.asarray(data)

    def device_codes():
        output = gpu.readout_codes(resident)
        cp.cuda.get_current_stream().synchronize()
        return output

    def transfer_codes():
        return tuple(a.get() for a in gpu.readout_codes(cp.asarray(data)))

    def scalar():
        return [native.pauli_before(stim, row) for row in labels]

    def warm():
        return gpu.readout(labels)

    def cold():
        return PauliBatch(ir, device="cuda").readout(labels)

    result = warm()
    assert result == cpu.readout(labels)
    assert [(r.letters, r.phase) for r in result] == scalar()
    numeric = transfer_codes()
    for first, second in zip(numeric, cpu.readout_codes(data), strict=True):
        np.testing.assert_array_equal(first, second)
    assert numeric[1].tolist() == [r.phase for r in result]
    assert numeric[2].tolist() == [r.expectation for r in result]
    assert (
        numeric[0].tobytes().translate(bytes.maketrans(bytes(range(4)), b"IXZY"))
        == "".join(r.letters for r in result).encode()
    )
    stats = dict(
        wires=n,
        rows=count,
        gates=gate_count,
        cuda_resident_ms=measure(device_codes),
        cuda_roundtrip_ms=measure(transfer_codes),
        cpu_codes_ms=measure(lambda: cpu.readout_codes(data)),
        cpu_ms=measure(lambda: cpu.readout(labels)),
        cuda_ms=measure(warm),
        cuda_prepare_and_run_ms=measure(cold),
        stim_loop_ms=measure(scalar, 3),
    )
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
