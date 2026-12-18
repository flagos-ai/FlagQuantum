"""Build public sampling reports after workers have drained."""

from __future__ import annotations

import math

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.accelerators.multi_device import _DeviceGroup
from flagquantum.qec._surgery.certification.four_anchor import _Anchor
from flagquantum.qec._surgery.estimation.config import _Options
from flagquantum.qec._surgery.estimation.records import (
    _Devices,
    _Laws,
    _Outcome,
    _Problem,
)
from flagquantum.qec._surgery.sampling.directed_sampling import _STREAM


def _device_info(
    options: _Options,
    problem: _Problem,
    laws: _Laws,
    devices: _Devices,
    group: _DeviceGroup | None,
    effect_info: _Row,
) -> _Row:
    device_info = group.summary(devices.device_samplers) if group is not None else {}
    if problem.layout.accelerators is not None:
        device_info = dict(
            decoder_device=options.decoder_device,
            **({"decoder_pipeline": True} if options.decoder_pipeline else {}),
            decoder_records=sum(
                m.records for m in problem.layout.accelerators.values()
            ),
            decoder_fallback_records=sum(
                m.fallback for m in problem.layout.accelerators.values()
            ),
        )
        if effect_info or (
            laws.wide is not None and devices.device_sampler is not None
        ):
            effect_info.update(
                device_counted_records=sum(
                    m.device_counted for m in problem.layout.accelerators.values()
                ),
                resident_detector_records=sum(
                    m.resident for m in problem.layout.accelerators.values()
                ),
                resident_retry_records=sum(
                    m.resident_retries for m in problem.layout.accelerators.values()
                ),
            )
    if devices.device_sampler is not None or devices.device_samplers:
        if options.sampling_kernel == "triton":
            device_info["sampling_kernel"] = options.sampling_kernel
        device_info.update(
            sampling_device="cuda",
            sampling_stream=(
                "torch-cuda-batch-v1"
                if devices.device_samplers
                else "torch-cuda-group-v1"
            ),
            sampling_records=(
                devices.device_sampler.records
                if devices.device_sampler is not None
                else sum(s.records for s in devices.device_samplers.values())
            ),
        )
    if problem.layout.route is not None:
        device_info.update(
            decoder_device=options.decoder_device,
            decoder_auto_reason=problem.layout.route.reason,
            decoder_auto_cpu_records=problem.layout.route.cpu_rows,
        )

    return device_info


def _report(
    plan: _Row,
    options: _Options,
    problem: _Problem,
    laws: _Laws,
    devices: _Devices,
    outcome: _Outcome,
    group: _DeviceGroup | None,
    effect_info: _Row,
    certificate: _Row | None,
    alpha: float,
    sampled: int,
    eight_active: bool,
) -> _Row:
    device_info = _device_info(options, problem, laws, devices, group, effect_info)
    return dict(
        **(
            {"sampling_workers": options.sampling_workers, "sampling_stream": _STREAM}
            if options.sampling_workers
            else {}
        ),
        **device_info,
        **effect_info,
        strata=outcome.strata,
        **(
            {
                "adaptive": bool(outcome.allocation),
                "allocation": outcome.allocation,
                "pilot_shots": outcome.pilot_shots,
            }
            if options.adaptive and options.target_width is None
            else {}
        ),
        **outcome.sequential,
        **(
            {
                "cutoff": dict(
                    initial=problem.initial,
                    final=len(problem.masses) - 1,
                    initial_tail=problem.initial_tail,
                    sampled_budget=outcome.pool,
                )
            }
            if options.auto_extend
            else {}
        ),
        **(
            {"conditional_four": laws.conditional_four} if options.direct_refine else {}
        ),
        **(
            {
                "paired_four": laws.four is not None
                and isinstance(laws.four.support, _Anchor)
                and laws.four.support.paired
            }
            if options.pair_refine
            else {}
        ),
        **(
            {
                "refine_four": laws.four is not None
                and isinstance(laws.four.support, _Anchor)
            }
            if options.refine_four
            else {}
        ),
        **(
            {
                "bound_eight": laws.four is not None
                and laws.four.eight is not None
                and laws.four.eight.residual is not None
            }
            if options.bound_eight
            else {}
        ),
        **(
            {
                "directed_six": laws.six is not None
                or (laws.wide is not None and laws.leading == 6)
            }
            if options.direct_six
            else {}
        ),
        **(
            {
                "directed_five": laws.five is not None
                or (laws.wide is not None and laws.leading == 5)
            }
            if options.direct_five
            else {}
        ),
        **(
            {"bound_four": laws.four is not None and laws.four.support is not None}
            if options.bound_four
            else {}
        ),
        **({"split_eight": eight_active} if options.split_eight else {}),
        **({"directed_four": laws.four is not None} if options.direct_four else {}),
        **({"triple_certificate": certificate} if options.certify_triples else {}),
        mechanisms=len(problem.ids),
        lanes=len(problem.layout.models),
        tail_mass=problem.tail,
        covered_failure_rate=math.fsum(x["contribution"] for x in outcome.strata),
        lower=min(1.0, math.fsum(x["lower"] for x in outcome.strata)),
        upper=min(
            1.0, math.fsum([problem.tail, *(x["upper"] for x in outcome.strata)])
        ),
        total_shots=outcome.pilot_shots + sum(x["shots"] for x in outcome.strata),
        shots_by_order=list(options.shots_by_order),
        confidence=options.confidence,
        stratum_confidence=1 - alpha if sampled else None,
        seed=options.seed,
        noise=options.noise,
        distance=plan["distance"],
        expected=options.expected,
        matching_backend=options.matching_backend,
        **(
            {"decoder_workers": options.decoder_workers}
            if options.decoder_workers > 1
            else {}
        ),
        window=options.window,
        commit=options.commit,
        batch_shots=options.batch_shots,
    )
