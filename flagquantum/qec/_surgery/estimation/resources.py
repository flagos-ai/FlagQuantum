"""Device selection, sampler preparation and checkpoint compatibility."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Literal, cast

import torch

from flagquantum.compute.local.pytorch import cuda_device
from flagquantum.compute.local.registry import get_platform_runtime
from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.accelerators.device_sampling import _DeviceSampler
from flagquantum.qec._surgery.accelerators.scheduling import _select
from flagquantum.qec._surgery.estimation.checkpoint import _Checkpoint
from flagquantum.qec._surgery.estimation.config import _Options
from flagquantum.qec._surgery.estimation.records import _Devices, _Laws, _Problem
from flagquantum.qec._surgery.sampling.adaptive import _validate_budget
from flagquantum.qec._surgery.sampling.directed_sampling import _STREAM


def _samplers(
    problem: _Problem, options: _Options, laws: _Laws, certified: int
) -> _Devices:
    device_sampler = None
    device_samplers: dict[torch.device, _DeviceSampler] = {}
    count_order = laws.leading + 1 if laws.wide is not None else 6
    if options.sampling_device == "cuda":
        proposal = laws.wide if laws.wide is not None else laws.four
        if (
            proposal is None
            or laws.effects is None
            or problem.layout.models[0][1].num_observables != 2
            or (certified > 3 and laws.wide is None)
            or (laws.wide is not None and len(problem.budgets) > laws.leading + 2)
            or (laws.wide is None and len(problem.budgets) > 7)
            or (laws.wide is None and len(problem.budgets) >= 6 and laws.five is None)
            or (len(problem.budgets) == count_order + 1 and problem.exact[-1])
        ):
            raise ValueError(
                "CUDA sampling_device requires certified directed orders and at most one additional sampled order"
            )
        if not get_platform_runtime("cuda").is_available():
            from flagquantum.errors import CapabilityError

            raise CapabilityError(
                "CUDA sampling_device requires an available CUDA device"
            )
        # The suffix sampler covers all mechanisms, including hidden faults.
        count_rates = (
            problem.p
            if len(problem.budgets) == count_order + 1 and laws.six is None
            else None
        )
        sampler_type = _DeviceSampler
        if options.sampling_kernel == "triton":
            from flagquantum.qec._surgery.accelerators.triton_sampling import (
                _TritonSampler,
            )

            sampler_type = _TritonSampler
        if options.decoder_devices is None:
            device_sampler = sampler_type(
                proposal,
                laws.five,
                laws.effects,
                torch.device("cuda"),
                partition_key=laws.partition_key,
                count_rates=count_rates,
                six=laws.six,
            )
        else:
            for index in options.decoder_devices:
                device = torch.device("cuda", index)
                with cuda_device(device):
                    device_samplers[device] = sampler_type(
                        proposal,
                        laws.five,
                        laws.effects,
                        device,
                        partition_key=laws.partition_key,
                        count_rates=count_rates,
                        six=laws.six,
                    )

    return _Devices(device_sampler, device_samplers, count_order)


def _resume(
    plan: _Row,
    options: _Options,
    problem: _Problem,
    laws: _Laws,
    proved: bool,
    sampled: int,
    pool: int,
) -> _Checkpoint | None:
    saved = None
    if options.checkpoint is not None:
        config = dict(
            plan=plan,
            expected=options.expected,
            noise=options.noise,
            budgets=options.shots_by_order,
            seed=options.seed,
            batch=options.batch_shots,
            confidence=options.confidence,
            backend=options.matching_backend,
            window=options.window,
            commit=options.commit,
            target=options.target_width,
            tilted=options.tilted,
            auto_extend=options.auto_extend,
            options=(
                options.certify_triples,
                options.direct_four,
                options.split_eight,
                options.bound_four,
                options.refine_four,
                options.bound_eight,
                options.direct_five,
            ),
            probabilities=hashlib.sha256(problem.p.tobytes()).hexdigest(),
            exact=problem.exact,
            proved=proved,
            masses=problem.masses,
            tail=problem.tail,
            sampled=sampled,
            pool=pool,
            four=laws.four.shares.tolist() if laws.four is not None else None,
            five=laws.five.shares.tolist() if laws.five is not None else None,
        )
        if laws.six is not None:
            config["six"] = laws.six.shares.tolist()
        if options.direct_refine:
            config["conditional_four"] = laws.conditional_four
        if options.sampling_workers:
            config["sampling_stream"] = _STREAM
        saved = _Checkpoint(options.checkpoint, config, options.extra_shots)
        _validate_budget(
            sum(options.shots_by_order) + saved.extra,
            options.batch_shots,
            options.seed,
            options.confidence,
        )

    return saved


def _configure_decoder(problem: _Problem, options: _Options, laws: _Laws) -> _Options:
    decoder_device = options.decoder_device
    decoder_pipeline = options.decoder_pipeline
    if decoder_device == "auto":
        # Sequential stopping and adaptive reallocation can spend much less
        # on directed groups than their advertised maximum.
        eligible = (
            laws.four is not None
            and not options.adaptive
            and options.target_width is None
        )
        rows = (
            problem.budgets[4] + (problem.budgets[5] if laws.five is not None else 0)
            if eligible
            else 0
        )
        route = problem.layout.route = _select(
            laws.directed_graph if eligible else None,
            problem.layout.models[0][0].detector_widths if eligible else (),
            options.window,
            options.commit,
            rows,
            options.batch_shots,
        )
        decoder_device = cast(
            Literal["cpu", "mps", "cuda", "flagos", "auto"],
            route.matcher.device.type if route.matcher is not None else "cpu",
        )
        decoder_pipeline = decoder_pipeline and route.matcher is not None
    problem.layout.pipeline = decoder_pipeline and options.decoder_devices is None
    problem.layout.decoder_workers = options.decoder_workers
    problem.layout.decoder_device = decoder_device
    problem.layout.accelerators = (
        {} if decoder_device != "cpu" and options.decoder_devices is None else None
    )
    if problem.layout.route is not None and problem.layout.route.matcher is not None:
        problem.layout.accelerators = {
            problem.layout.models[0][0]: problem.layout.route.matcher
        }

    return replace(
        options, decoder_device=decoder_device, decoder_pipeline=decoder_pipeline
    )
