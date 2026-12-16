"""Schedule a homogeneous CUDA batch before creating a torchrun group."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, replace
from importlib.machinery import PathFinder
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import flagquantum
from examples.training._placement_recovery import (
    assess_recovery,
    is_recovery_trial,
    recovered_samples,
)
from examples.training._probe_history import (
    Transfer,
    gain_ratios,
    pair_costs,
    transfer_gain,
)
from examples.training._unified_args import arguments
from flagquantum.experimental.workflows import (
    PROBE_SHOTS,
    DeviceLoad,
    Placement,
    Workload,
    calibrated_times,
    choose_placement,
    probe_budget,
    probe_reason,
)
from flagquantum.version import __version__

# Fraction of the objective assigned to GPU occupancy rather than elapsed time.
OBJECTIVES = {"latency": 0.0, "balanced": 0.25, "cost": 1.0}


def objective_score(objective: str, elapsed: float, card_seconds: float) -> float:
    weight = OBJECTIVES[objective]
    return (1 - weight) * elapsed + weight * card_seconds


def prefer_dual(objective: str, one: float, two: float) -> bool:
    return two <= 0.92 * one and objective_score(objective, two, 2 * two) < one


def _previous_width(outcomes: list[dict], key: str) -> int | None:
    """Use only verified automatic hysteresis decisions for this exact profile."""
    rows = (
        row
        for row in outcomes
        if row["key"] == key
        and row.get("objective") == "balanced"
        and row.get("hysteresis") is True
        and isinstance(row.get("decision"), dict)
        and row["decision"].get("reason")
        in (
            "balanced_single",
            "measured_dual_advantage",
            "insufficient_dual_advantage",
            "hysteresis_single",
            "hysteresis_dual",
        )
    )
    latest = max(rows, key=lambda row: row["finished"], default=None)
    return latest["width"] if latest else None


def _apply_objective(
    plan: Placement, objective: str, previous: int | None = None
) -> Placement:
    one, two = plan.single_seconds, plan.dual_seconds
    if (
        objective == "balanced"
        and previous in (1, 2)
        and plan.reason == "measured_dual_advantage"
        and len(plan.devices) == 2
        and one is not None
        and two is not None
        and 0.78 * one <= two <= 0.82 * one
    ):
        return replace(
            plan,
            devices=plan.devices[:previous],
            reason="hysteresis_single" if previous == 1 else "hysteresis_dual",
        )
    if (
        objective != "latency"
        and len(plan.devices) == 2
        and plan.reason != "explicit_trial"
        and plan.single_seconds is not None
        and plan.dual_seconds is not None
        and not prefer_dual(objective, plan.single_seconds, plan.dual_seconds)
    ):
        return replace(plan, devices=plan.devices[:1], reason=f"{objective}_single")
    return plan


def inventory() -> list[DeviceLoad]:
    """Query only the caller's explicit UUID allowlist. Never expand a mask."""
    pool = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not 1 <= len(pool) <= 2 or any(
        not re.fullmatch(
            r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", item
        )
        for item in pool
    ):
        raise ValueError("set CUDA_VISIBLE_DEVICES to one or two full GPU UUIDs")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=" + ",".join(pool),
            "--query-gpu=uuid,name,driver_version,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    devices = []
    for line in text.splitlines():
        uid, model, driver, free, load = map(str.strip, line.split(","))
        devices.append(DeviceLoad(uid, model, driver, int(free), int(load)))
    if sorted(d.uuid for d in devices) != sorted(pool):
        raise ValueError("device inventory disagrees with the GPU allowlist")
    return devices


def fingerprint(profile: dict) -> str:
    return hashlib.sha256(
        json.dumps(profile, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def workload(workflow: dict) -> Workload | None:
    """Only compare explicit BP sizes with predictable workspace behavior."""
    if (
        workflow.get("sparse_batch_size") is None
        or workflow.get("sparse_autotune")
        or workflow.get("sparse_adaptive")
    ):
        return None
    return Workload(
        workflow["sparse_distance"],
        5 if workflow["sparse_rounds"] is None else workflow["sparse_rounds"],
        workflow["sparse_batch_size"],
        (
            64
            if workflow["sparse_workspace_mib"] is None
            else workflow["sparse_workspace_mib"]
        ),
    )


def _family(profile: dict, fixed: bool) -> str:
    options = profile["workflow"].copy()
    options.pop("sparse_shots")
    if fixed:
        for field in ("distance", "rounds", "batch_size", "workspace_mib"):
            options.pop("sparse_" + field)
    return fingerprint(dict(profile, workflow=options))


def history(
    folder: Path,
    profile: dict,
    now: float,
    *,
    probes: list[dict] | None = None,
    costs: list[tuple[float, float]] | None = None,
    outcomes: list[dict] | None = None,
    donors: dict[Workload, list[dict]] | None = None,
) -> dict[Workload | None, dict[int, tuple[list[float], list[float]]]]:
    """Group verified timings by workload, shot count and launch width."""
    times: list[tuple[float, int, int, float, Workload | None]] = []
    target = workload(profile["workflow"])
    fixed = target is not None
    family = _family(profile, fixed)
    for path in folder.glob("*/receipt.json"):
        try:
            with path.open("rb") as f:
                r = json.loads(f.read(16384))
            if r["status"] != "verified":
                continue
            source = r["profile"]
            size = source["workflow"]["sparse_shots"]
            if size is not None and (type(size) is not int or not 1 <= size <= 65536):
                continue
            if r["key"] != fingerprint(source) or _family(source, fixed) != family:
                continue
            shape = workload(source["workflow"])
            if (shape is not None) != fixed:
                continue
            stamp, width, seconds = r["finished"], r["width"], r["seconds"]
            if (
                type(width) is int
                and width in (1, 2)
                and type(stamp) in (int, float)
                and 0 <= now - stamp < 7 * 86400
                and type(seconds) in (int, float)
                and 0 < seconds <= 86400
            ):
                if outcomes is not None and shape == target:
                    outcomes.append(r)
                if donors is not None and shape is not None and shape != target:
                    donors.setdefault(shape, []).append(r)
                pilot = r.get("probe")
                if (
                    costs is not None
                    and fixed
                    and shape == target
                    and isinstance(pilot, dict)
                    and pilot.get("status") == "measured"
                    and pilot.get("shots_per_basis") == PROBE_SHOTS
                    and type(pilot.get("seconds")) in (float, int)
                    and 0 < pilot["seconds"] <= 86400
                ):
                    costs.append((stamp, pilot["seconds"]))
                if (
                    probes is not None
                    and isinstance(pilot, dict)
                    and r["key"] == fingerprint(profile)
                    and pilot.get("status") == "measured"
                    and now - stamp < 86400
                ):
                    probes.append(dict(pilot, finished=stamp))
                times.append(
                    (stamp, 1024 if size is None else size, width, seconds, shape)
                )
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            RecursionError,
        ):
            continue
    buckets: dict[Workload | None, dict[int, tuple[list[float], list[float]]]] = {}
    for _, shots, width, seconds, shape in sorted(times, key=lambda item: item[0]):
        samples = buckets.setdefault(shape, {}).setdefault(shots, ([], []))[width - 1]
        samples.append(seconds)
        del samples[:-5]
    return buckets


def verify(folder: Path, repeat: int, width: int, shots: int) -> float | None:
    sparse_seconds = None
    for index in range(repeat):
        p = folder / str(index) if repeat > 1 else folder
        report = json.loads((p / "report.json").read_text())
        sparse = report["sparse_memory"]
        if repeat == 1:
            sparse_seconds = sparse.get("elapsed_seconds")
        if not (
            report["placement"]["world_size"] == sparse["world_size"] == width
            and report["training"]["sharded"] is (width == 2)
            and report["placement"]["training_and_decoder"].startswith("cuda")
            and abs(report["verification"]["fidelity"] - 1) < 1e-6
            and hashlib.sha256((p / "verified.qasm").read_bytes()).hexdigest()
            == report["deployment"]["qasm_sha256"]
            and all(sparse["bases"][b]["shots"] == shots for b in ("x", "z"))
        ):
            raise ValueError("worker report disagrees with the launch request")

    return sparse_seconds


def _measure(device: str, target: Workload, reference: Workload) -> list:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.training._placement_probe",
            json.dumps([asdict(target), asdict(reference)]),
        ],
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
        capture_output=True,
        text=True,
        timeout=60,
    )
    return json.loads(result.stdout)


def _calibrate(
    plan: Placement,
    target: Workload,
    shots: int,
    cached: list[dict],
    *,
    allow_new: bool = True,
) -> tuple[dict, tuple[float, float] | None]:
    reference = plan.neighbors[0].workload
    tag = fingerprint(dict(version=1, reference=asdict(reference), shots=PROBE_SHOTS))
    evidence = dict(
        tag=tag,
        reference=asdict(reference),
        shots_per_basis=PROBE_SHOTS,
        original_devices=plan.devices,
        original_single=plan.single_seconds,
        original_dual=plan.dual_seconds,
    )
    for row in sorted(cached, key=lambda r: r["finished"], reverse=True):
        if row.get("tag") != tag:
            continue
        try:
            estimate = calibrated_times(plan, shots, row["pairs"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        return (
            dict(
                evidence,
                status="cached",
                seconds=0.0,
                pairs=row["pairs"],
                measured_at=row["finished"],
            ),
            estimate,
        )
    if not allow_new:
        return dict(status="skipped", seconds=0.0), None
    start = time.perf_counter()
    try:
        pairs = _measure(plan.devices[0], target, reference)
        estimate = calibrated_times(plan, shots, pairs)
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        TypeError,
        OverflowError,
    ) as exc:
        return (
            dict(
                evidence,
                status="rejected",
                seconds=time.perf_counter() - start,
                error=type(exc).__name__,
            ),
            None,
        )
    return (
        dict(
            evidence,
            status="measured",
            seconds=time.perf_counter() - start,
            pairs=pairs,
        ),
        estimate,
    )


def _sparse_share(outcomes: list[dict], key: str) -> float | None:
    rows = sorted(
        (r for r in outcomes if r["key"] == key and r["width"] == 1),
        key=lambda r: r["finished"],
    )
    if len(rows) < 2:
        return None
    fractions = []
    for row in rows[-2:]:
        sparse = row.get("sparse_seconds")
        if type(sparse) not in (int, float) or not 0 < sparse <= row["seconds"]:
            return None
        fractions.append(sparse / row["seconds"])
    return max(fractions)


def _dual_trial(
    plan: Placement,
    single: list[float],
    dual: list[float],
    expected_runs: int,
    sparse_share: float | None,
) -> dict | None:
    """Price up to two productive dual launches without a transfer estimate."""
    baseline = plan.single_seconds
    if (
        plan.reason != "insufficient_history"
        or baseline is None
        or len(single) < 2
        or len(dual) >= 2
    ):
        return None
    # No reliable dual prediction exists. Reserve half a single-worker
    # runtime per missing measurement, even after a fast first trial.
    needed = 2 - len(dual)
    exposure = 0.5 * needed * baseline
    budget = 0.10 * expected_runs * baseline
    if sparse_share is not None and sparse_share < 0.5:
        reason = "low_sparse_share"
    elif exposure > budget:
        reason = "short_horizon"
    elif any(abs(t - baseline) > 0.10 * baseline for t in single[-2:]):
        reason = "unstable_single"
    elif dual and dual[0] >= baseline:
        reason = "slow_dual"
    else:
        reason = "within_budget"
    return dict(
        allowed=reason == "within_budget",
        reason=reason,
        remaining_samples=needed,
        expected_runs=expected_runs,
        estimated_extra_seconds=exposure,
        budget_seconds=budget,
        observed_single_seconds=baseline,
        max_sparse_share=sparse_share,
    )


def _single_trial(
    plan: Placement,
    prior: Placement,
    single: list[float],
    dual: list[float],
    expected_runs: int,
) -> dict | None:
    """Bound the estimated cost of obtaining a local one-worker median."""
    a, b = prior.single_seconds, prior.dual_seconds
    measured = dual[0] if len(dual) == 1 else plan.dual_seconds
    if (
        plan.reason != "predicted_dual_advantage"
        or not plan.neighbors
        or len(single) >= 2
        or not dual
        or len(prior.devices) != 2
        or a is None
        or b is None
        or measured is None
        or measured > (0.84 if len(dual) == 1 else 0.92) * b
        or any(t > 0.92 * b for t in dual[-2:])
        or (single and measured <= 0.92 * single[0])
    ):
        return None
    needed = 2 - len(single)
    # Price the outstanding trials at the original estimate, even after
    # a fast first observation. Reserve two later runs to use the result.
    exposure = needed * max(0.0, a - measured)
    budget = 0.10 * expected_runs * measured
    return dict(
        allowed=expected_runs >= needed + 2 and exposure <= budget,
        remaining_samples=needed,
        expected_runs=expected_runs,
        estimated_extra_seconds=exposure,
        budget_seconds=budget,
        prior_dual_seconds=b,
        observed_dual_seconds=measured,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--objective", choices=tuple(OBJECTIVES), default="latency")
    parser.add_argument(
        "--hysteresis",
        action="store_true",
        help="Keep the previous balanced width for 18-22%% measured savings",
    )
    parser.add_argument(
        "--adaptive-recovery",
        action="store_true",
        help="Budget a recheck after a sustained slowdown in balanced mode",
    )
    parser.add_argument("--cards", choices=("auto", "1", "2"), default="auto")
    parser.add_argument("--probe", choices=("auto", "off"), default="auto")
    parser.add_argument(
        "--expected-runs",
        type=int,
        default=1,
        help="Matching independent launches within 24 hours, including this one",
    )
    parser.add_argument(
        "--probe-cost-seconds",
        type=float,
        help="Override the estimated cost of a fresh probe",
    )
    parser.add_argument("workflow", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    if opts.adaptive_recovery and opts.objective != "balanced":
        parser.error("--adaptive-recovery requires --objective balanced")
    if opts.hysteresis and opts.objective != "balanced":
        parser.error("--hysteresis requires --objective balanced")
    if not 1 <= opts.expected_runs <= 1_000_000:
        parser.error("--expected-runs must be in 1..1000000")
    if opts.probe_cost_seconds is not None and not 0 < opts.probe_cost_seconds <= 86400:
        parser.error("--probe-cost-seconds must be finite and in (0,86400]")
    if "RANK" in os.environ or "WORLD_SIZE" in os.environ:
        parser.error("run the scheduler outside torchrun")
    if opts.workflow[:1] != ["--"]:
        parser.error("pass unified workflow options after --")
    argv = opts.workflow[1:]
    args = arguments().parse_args(argv)
    if (
        args.output
        or args.device != "auto"
        or args.sparse_distance is None
        or args.repeat < 1
    ):
        parser.error(
            "supply a sparse plan and positive repeat count, leaving output and device to the scheduler"
        )
    shots = 1024 if args.sparse_shots is None else args.sparse_shots
    budget = 64 if args.sparse_workspace_mib is None else args.sparse_workspace_mib
    devices = inventory()
    # Resolving the full dotted name would import the decoder stack and Torch.
    decoder_path = Path(flagquantum.__file__).parent / "qec" / "decoders"
    native = PathFinder.find_spec("_sparse_osd", [str(decoder_path)])
    profile = dict(
        native=(
            hashlib.sha256(Path(native.origin).read_bytes()).hexdigest()
            if native and native.origin
            else None
        ),
        schema=1,
        workflow=vars(args),
        pool=sorted((d.uuid, d.model, d.driver) for d in devices),
        python=sys.version,
        torch=version("torch"),
        stim=version("stim"),
        framework=__version__,
        threads=os.environ.get("OMP_NUM_THREADS"),
        cwd=str(Path.cwd()),
    )
    key = fingerprint(profile)
    cached = []
    costs = []
    outcomes: list[dict] = []
    donors = {}
    profiles = history(
        opts.runs,
        profile,
        time.time(),
        probes=cached,
        costs=costs,
        outcomes=outcomes,
        donors=donors,
    )
    shape = workload(profile["workflow"])
    samples = profiles.get(shape, {})
    single, dual = samples.get(shots, ([], []))
    recovery = None
    exact: list[dict] = []
    if (
        opts.adaptive_recovery
        and opts.cards == "auto"
        and args.repeat == 1
        and shape is not None
        and shots > 64
        and min(len(single), len(dual)) >= 2
    ):
        exact = sorted(
            (r for r in outcomes if r["key"] == key), key=lambda r: r["finished"]
        )
        single, reset_one = recovered_samples(exact, 1)
        dual, reset_two = recovered_samples(exact, 2)
        recovery = reset_one or reset_two
    settings = dict(
        workspace_mib=budget,
        shots=shots,
        single=single,
        dual=dual,
        cards=opts.cards,
        history=samples,
        workload=shape,
        profiles={k: v for k, v in profiles.items() if k is not None},
    )
    plan = choose_placement(devices, **settings)
    risk = probe_reason(plan, shape, shots)
    economics = None
    probe = dict(status="skipped", seconds=0.0)
    if (
        opts.objective == "latency"
        and opts.probe == "auto"
        and args.repeat == 1
        and shape is not None
        and plan.neighbors
        and opts.cards == "auto"
        and risk != "no_eligible_pair"
        and (cached or risk == "uncertain_transfer")
    ):
        budget_args = dict(
            expected_runs=opts.expected_runs,
            single=single,
            dual=dual,
            costs=[t for _, t in sorted(costs)],
            cost_hint=opts.probe_cost_seconds,
            matched_costs=pair_costs(outcomes, plan),
        )
        proposal = probe_budget(plan, shots, **budget_args)
        transfer = Transfer("local_history" if outcomes else "no_opportunity")
        if not single and not dual and proposal.raw_opportunity_per_run > 0:
            ratios = gain_ratios(outcomes, plan, shots, proposal.feedback_limits)
            if ratios:
                proposal = probe_budget(plan, shots, ratios=ratios, **budget_args)
            elif not outcomes:
                transfer = transfer_gain(
                    shape, donors, plan, shots, proposal.feedback_limits
                )
                if transfer.reason == "applied":
                    proposal = probe_budget(
                        plan, shots, transfer_factor=transfer.multiplier, **budget_args
                    )
        probe, estimate = _calibrate(
            plan,
            shape,
            shots,
            cached,
            allow_new=risk == "uncertain_transfer" and proposal.allow_new,
        )
        if probe["status"] == "cached":
            economics = dict(
                action="reuse",
                expected_runs=opts.expected_runs,
                incremental_cost_seconds=0.0,
            )
        elif risk == "uncertain_transfer":
            economics = dict(
                action="probe" if proposal.allow_new else "skip_cost",
                transfer=asdict(transfer),
                **asdict(proposal),
            )
        if probe["status"] in ("measured", "rejected"):
            fresh = inventory()
            if sorted((d.uuid, d.model, d.driver) for d in fresh) != profile["pool"]:
                raise ValueError("GPU pool changed during sparse probe")
            devices = fresh
        plan = choose_placement(devices, **settings, calibration=estimate)
    sampling = None
    can_sample = (
        opts.objective == "latency"
        and opts.probe == "auto"
        and opts.cards == "auto"
        and args.repeat == 1
        and shape is not None
        and shots >= 32 * PROBE_SHOTS
        and probe["status"] == "skipped"
    )
    if can_sample and plan.reason == "insufficient_history":
        sampling = _dual_trial(
            plan, single, dual, opts.expected_runs, _sparse_share(outcomes, key)
        )
        if sampling and sampling["allowed"]:
            trial = choose_placement(devices, **{**settings, "cards": "2"})
            plan = replace(trial, reason="sample_dual")
    elif (
        can_sample
        and plan.neighbors
        and len(plan.devices) == 2
        and dual
        and len(single) < 2
    ):
        prior = choose_placement(devices, **{**settings, "single": (), "dual": ()})
        if probe_reason(prior, shape, shots) == "uncertain_transfer":
            sampling = _single_trial(plan, prior, single, dual, opts.expected_runs)
            if sampling and sampling["allowed"]:
                plan = replace(plan, devices=plan.devices[:1], reason="sample_single")
    previous = _previous_width(outcomes, key) if opts.hysteresis else None
    if recovery and is_recovery_trial(exact[-1]):
        previous = None
    plan = _apply_objective(plan, opts.objective, previous)
    if (
        exact
        and opts.probe == "auto"
        and plan.reason != "no_eligible_pair"
        and not recovery
    ):
        recovery = assess_recovery(exact, len(plan.devices), opts.expected_runs)
        if recovery and recovery.action == "trial":
            trial = choose_placement(
                devices, **{**settings, "cards": str(recovery.width)}
            )
            plan = replace(trial, reason="recovery_trial")
    width = len(plan.devices)
    folder = opts.runs / uuid4().hex
    folder.mkdir(parents=True)
    cmd = [sys.executable]
    if width == 2:
        cmd += [
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc-per-node=2",
            "--rdzv-backend=c10d",
            "--rdzv-endpoint=127.0.0.1:0",
            "--local-addr=127.0.0.1",
        ]
    cmd += [
        "-m",
        "examples.training.unified_runtime",
        *argv,
        "--device",
        "cuda",
        "--output",
        str(folder),
    ]
    with (folder / "stdout.log").open("w") as log:
        start = time.perf_counter()
        subprocess.run(
            cmd,
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(plan.devices)},
            stdout=log,
        )
        seconds = time.perf_counter() - start
    sparse_seconds = verify(folder, args.repeat, width, shots)
    predicted = plan.single_seconds if width == 1 else plan.dual_seconds
    receipt = dict(
        objective=opts.objective,
        hysteresis=opts.hysteresis,
        adaptive_recovery=opts.adaptive_recovery,
        previous_width=previous,
        recovery=asdict(recovery) if recovery else None,
        worker_card_seconds=seconds * width,
        sparse_seconds=sparse_seconds,
        sampling=sampling,
        economics=economics,
        assessment=risk,
        probe=probe,
        prediction_error_seconds=None if predicted is None else seconds - predicted,
        status="verified",
        key=key,
        finished=time.time(),
        width=width,
        seconds=seconds,
        decision=asdict(plan),
        load=[asdict(d) for d in devices],
        profile=profile,
        single=single,
        dual=dual,
    )
    temp = folder / "receipt.tmp"
    temp.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    temp.replace(folder / "receipt.json")
    print(folder, width, plan.reason, round(seconds, 3), flush=True)


if __name__ == "__main__":
    main()
