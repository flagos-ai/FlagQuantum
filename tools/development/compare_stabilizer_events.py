"""Compare prepared CPU, GPU and Stim samplers including CPU result transfer."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections.abc import Callable

try:
    import stim
except ModuleNotFoundError as error:
    raise SystemExit(
        "this development script requires the optional development dependencies"
    ) from error
import torch

from flagquantum.simulation.stabilizer._dem_sampling import _EmbeddedStream
from flagquantum.simulation.stabilizer._embedded_sampler import (
    _EmbeddedDetectorSampler,
    _EmbeddedSampler,
)


def measure(label: str, draws: dict[str, Callable[[], tuple]], shots: int) -> None:
    names = list(draws)
    times = {k: [] for k in names}
    hits = dict.fromkeys(names, 0)
    shape = None
    for i in range(len(names) + 7):
        for k in names:
            start = time.perf_counter_ns()
            d, o, *_ = draws[k]()
            elapsed = (time.perf_counter_ns() - start) * 1e-6
            if i >= len(names):
                times[k].append(elapsed)
            current = (d.shape, None if o is None else o.shape)
            if shape is None:
                shape = current
            if shape != current or len(d) != shots:
                raise ValueError("inconsistent result shapes")
            hits[k] += int(torch.as_tensor(d).count_nonzero())
        names = names[1:] + names[:1]
    if max(hits.values()) > 1.1 * min(hits.values()):
        raise ValueError(f"hit count mismatch {hits}")
    print(
        json.dumps(
            dict(
                case=label,
                shots=shots,
                ms={k: round(statistics.median(v), 4) for k, v in times.items()},
                hits=hits,
                raw_ms=times,
            )
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "mps"], required=True)
    device = parser.parse_args().device
    torch.set_num_threads(1)
    os.environ["FQ_STABILIZER_DETECTORS"] = "dem"
    for distance, n in ((3, 65536), (5, 32768), (9, 16384)):
        for p in (0.0001, 0.003):
            circuit = stim.Circuit.generated(
                "surface_code:rotated_memory_z",
                distance=distance,
                rounds=distance,
                after_clifford_depolarization=p,
                before_measure_flip_probability=p,
                after_reset_flip_probability=p,
            )
            model = circuit.detector_error_model().flattened()
            sdk = circuit.compile_detector_sampler(seed=71)
            dem = model.compile_sampler(seed=71)
            draws = {
                "stim_frame": lambda sdk=sdk, n=n: sdk.sample(
                    n, separate_observables=True
                ),
                "stim_dem": lambda dem=dem, n=n: dem.sample(n),
            }
            for dev, threads in (("cpu", 1), ("cpu", 4), (device, 1)):
                os.environ.update(
                    FQ_STABILIZER_DEVICE=dev, FQ_STABILIZER_THREADS=str(threads)
                )
                sampler = _EmbeddedDetectorSampler(
                    str(circuit), 71, circuit.num_detectors, circuit.num_observables
                )
                draws[f"{dev}{threads}"] = lambda s=sampler, n=n: s.sample(n)
                if dev == device:
                    direct = _EmbeddedStream(
                        str(model),
                        71,
                        (model.num_detectors, model.num_observables, model.num_errors),
                    )
                    draws["gpu_model"] = lambda direct=direct, n=n: direct.sample(
                        n, packed=False, errors=None, return_errors=False
                    )
            measure(f"d{distance}-p{p}", draws, n)
    wires = tuple(range(128))
    operations = (("PAULI_CHANNEL_1", wires, (0.001, 0.0, 0.0)), ("M", wires, None))
    draws = {}
    for dev in ("cpu", device):
        os.environ.update(FQ_STABILIZER_DEVICE=dev, FQ_STABILIZER_THREADS="1")
        records = _EmbeddedSampler(operations, 71, len(wires))
        draws[dev] = lambda s=records: (s.sample(65536, bit_packed=True), None)
    measure("packed-x-noise-128", draws, 65536)


if __name__ == "__main__":
    main()
