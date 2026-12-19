"""Generate paired Stim cases on CPU and replay them on each BP backend."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.dem import DetectorErrorModel

Bits = NDArray[np.bool_]


def failures(pred: Bits, truth: Bits) -> Bits:
    """Count each failed shot once across all observables."""
    if pred.shape != truth.shape or truth.ndim != 2 or not truth.size:
        raise ValueError("expected matching nonempty shot by observable arrays")
    return np.any(pred != truth, axis=1)


def generate(path: Path, p: float = 0.005, seed: int = 6700) -> None:
    import pymatching
    import stim

    data: dict[str, np.ndarray] = {}
    for d in (3, 5):
        for basis in "xz":
            tag = f"d{d}{basis}"
            c = stim.Circuit.generated(
                "surface_code:rotated_memory_" + basis,
                distance=d,
                rounds=d,
                after_clifford_depolarization=p,
                before_measure_flip_probability=p,
                after_reset_flip_probability=p,
            )
            sampler = c.compile_detector_sampler(seed=seed + len(data))
            bits, truth = sampler.sample(shots=2048, separate_observables=True)
            matching = pymatching.Matching.from_detector_error_model(
                c.detector_error_model(decompose_errors=True)
            )
            data[tag] = bits
            data[tag + "_truth"] = truth
            data[tag + "_mwpm"] = matching.decode_batch(bits).astype(bool)
            data[tag + "_dem"] = np.array(str(c.detector_error_model()))
    np.savez_compressed(path, **data)


def measure(
    plan: bp.BPPlan, bits: Bits, requests: int
) -> tuple[Bits, dict[str, object]]:
    device = torch.device(plan.requested_device)
    host = torch.from_numpy(np.ascontiguousarray(bits))

    def run(rows: torch.Tensor) -> bp.BPResult:
        if device.type == "cuda":
            return bp.decode(plan, rows.to(device), fallback="hybrid_osd")
        if device.type == "mps":
            return bp.decode(plan, rows.to(device), fallback="cpu_retry")
        return bp.decode(plan, rows, fallback="cpu_osd")

    batch = run(host)
    predictions = batch.predictions.cpu().numpy()
    if not batch.valid.all().item():
        raise RuntimeError("invalid batch prediction")
    times = []
    retries = []
    single = []
    for i in range(-8, requests):
        rows = host[abs(i) : abs(i) + 1]
        start = time.perf_counter_ns()
        result = run(rows)
        out = result.predictions.cpu().numpy()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if not result.valid.item():
            raise RuntimeError("invalid single prediction")
        if i >= 0:
            times.append(elapsed)
            retries.append(bool(result.retried.item()))
            single.append(out)
    stats: dict[str, object] = dict(
        actual_device=batch.actual_device,
        fallback=batch.fallback,
        retries=int(batch.retried.sum().item()),
        cuda_osd=batch.cuda_osd_count,
        requests=requests,
        single_retries=sum(retries),
        batch_single_diff=int(
            failures(np.concatenate(single), predictions[:requests]).sum()
        ),
        p50_ms=float(np.median(times)),
        p99_ms=float(np.percentile(times, 99, method="higher")),
        max_ms=max(times),
        samples_ms=times,
        retry_mask=retries,
    )
    return predictions, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--requests", type=int, default=256)
    parser.add_argument(
        "--osd-order",
        choices=["most_reliable_first", "least_reliable_first"],
        default="most_reliable_first",
    )
    args = parser.parse_args()
    if args.generate:
        generate(args.cases)
    torch.set_num_threads(1)
    with np.load(args.cases, allow_pickle=False) as data:
        for tag in sorted(key for key in data.files if "_" not in key):
            bits, truth, mwpm = data[tag], data[tag + "_truth"], data[tag + "_mwpm"]
            if not 1 <= args.requests <= len(bits) or len(bits) < 9:
                parser.error("invalid request count or insufficient warmup rows")
            model = DetectorErrorModel.from_stim_text(
                str(data[tag + "_dem"]), use_decomp_suggestions=False
            )
            mps = args.device == "mps"
            precision = torch.float32 if mps else torch.float64
            plan = bp.prepare_bp(
                model,
                device=args.device,
                kernel="reference" if args.device == "cpu" else "native",
                precision=precision,
                fuse_checks=args.device == "cuda",
                osd_workers=0 if mps else 1,
                max_iterations=8,
                osd_order=args.osd_order,
            )
            pred, stats = measure(plan, bits, args.requests)
            ours, other = failures(pred, truth), failures(mwpm, truth)
            print(
                json.dumps(
                    dict(
                        case=tag,
                        osd_order=plan._osd_order,
                        torch=torch.__version__,
                        shots=len(bits),
                        precision=str(precision),
                        bp_errors=int(ours.sum()),
                        mwpm_errors=int(other.sum()),
                        bp_only_errors=int((ours & ~other).sum()),
                        mwpm_only_errors=int((other & ~ours).sum()),
                        pred_hex=np.packbits(pred).tobytes().hex(),
                        **stats,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
