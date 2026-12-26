"""Schedule bounded sparse decoding across the training process group."""

from __future__ import annotations

import hashlib
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.compute.local import get_platform_runtime
from flagquantum.compute.local._memory import _peak_allocated_memory
from flagquantum.errors import ValidationError
from flagquantum.qec.adapters.stim import stim_block_factory
from flagquantum.qec.codes import RotatedSurfaceCode
from flagquantum.qec.dem.model import DetectorErrorModel
from flagquantum.qec.execution.circuit_pauli import (
    CircuitPauli,
    CorrelatedDecoder,
    compile_pauli_memory,
)

from . import _sparse_cache
from ._sparse_balance import MIN_BLOCKS, PREFIX, Balance, Interval
from ._workflow_training import _local_stage
from .distributed.context import TorchDistributedContext

_BLOCK = 64
_MAX_BATCH = 256


@dataclass(frozen=True)
class SparsePlan:
    """The workspace budget applies to BP tensors per rank, not process RSS."""

    distance: int = 9
    rounds: int = 5
    shots: int = 1024
    seed: int = 200000
    workspace_mib: int = 64
    batch_size: int | None = None
    noise: CircuitPauli = field(default_factory=CircuitPauli)
    autotune: bool = False
    tuning_cache: str | None = None
    adaptive: bool = False
    balance: bool = False
    balance_interval: Interval = None

    def validate(self) -> None:
        if (
            any(
                type(i) is not int
                for i in (
                    self.distance,
                    self.rounds,
                    self.shots,
                    self.seed,
                    self.workspace_mib,
                )
            )
            or (
                self.tuning_cache is not None
                and (
                    not self.autotune
                    or not isinstance(self.tuning_cache, str)
                    or not self.tuning_cache.strip()
                    or "\x00" in self.tuning_cache
                )
            )
            or type(self.balance) is not bool
            or (
                self.balance_interval is not None
                and (
                    not self.balance
                    or not (
                        (
                            type(self.balance_interval) is int
                            and 8 <= self.balance_interval <= 64
                        )
                        or (
                            type(self.balance_interval) is str
                            and self.balance_interval == "auto"
                        )
                    )
                )
            )
            or type(self.adaptive) is not bool
            or (self.adaptive and not self.autotune)
            or type(self.autotune) is not bool
            or (self.autotune and self.batch_size is not None)
            or self.distance not in (3, 5, 7, 9, 11)
            or not 2 <= self.rounds <= 7
            or not 1 <= self.shots <= 65536
            or not 0 <= self.seed <= 2**31 - 2 * self.blocks
            or not 1 <= self.workspace_mib <= 2**20
            or not isinstance(self.noise, CircuitPauli)
            or (
                self.batch_size is not None
                and (
                    type(self.batch_size) is not int
                    or not 1 <= self.batch_size <= _MAX_BATCH
                )
            )
        ):
            raise ValidationError("invalid sparse memory plan")

    @property
    def blocks(self) -> int:
        return (self.shots + _BLOCK - 1) // _BLOCK


def _workspace(model: DetectorErrorModel) -> tuple[int, int]:
    # int64 edge indices and float64 priors, then message, reduction,
    # posterior and ranking temporaries with room for intermediate tensors.
    edges = sum(len(e.detectors) for e in model.errors)
    fixed = 16 * edges + 8 * len(model.errors)
    per_shot = 96 * edges + 64 * len(model.errors) + 32 * model.num_detectors
    return fixed, per_shot


def _free_bytes(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    return get_platform_runtime(device.type).memory_snapshot(device).free_bytes


@dataclass
class _Feedback:
    """Per-basis controller. Temporary pressure must not poison calibration."""

    target: int
    active: int
    minimum: int
    low_budget: int
    shrinks: int = 0
    recoveries: int = 0
    stable: int = 0
    slow: int = 0
    refresh_ns: int = 0
    write_failed: bool = False

    def constrain(self, budget: int, fixed: int, per_shot: int, peak: int) -> int:
        self.low_budget = min(self.low_budget, budget)
        cap = min(self.target, (budget - fixed) // max(1, per_shot))
        if peak > budget:
            cap = min(cap, self.target * budget // peak)
        if cap < 1:
            raise ValidationError("insufficient live workspace for sparse BP")
        if cap < self.active:
            self.active = cap
            self.shrinks += 1
        self.stable = self.stable + 1 if cap == self.target else 0
        if self.active < self.target and self.stable >= 3:
            self.active = self.target
            self.recoveries += 1
        if self.active != self.target:
            self.slow = 0
        self.minimum = min(self.minimum, self.active)
        return self.active

    def observe(self, ns: int, count: int, probe_ns: int, probe_count: int) -> None:
        # Four consecutive full groups at >1.5 times the calibrated cost per shot.
        if self.active == self.target and 2 * ns * probe_count > 3 * probe_ns * count:
            self.slow += 1
        else:
            self.slow = 0


def _batch(
    plan: SparsePlan,
    model: DetectorErrorModel,
    free: int | None,
    *,
    local_shots: int | None = None,
) -> tuple[int, int, int]:
    fixed, per_shot = _workspace(model)
    budget = plan.workspace_mib * 2**20
    if free is not None:
        budget = min(budget, free // 2)
    limit = min(_MAX_BATCH, (budget - fixed) // max(1, per_shot))
    if limit < 1 or (plan.batch_size is not None and plan.batch_size > limit):
        raise ValidationError("sparse BP batch exceeds the per-rank workspace budget")
    # The explicit limit is a contract, even for a short tail. Automatic
    # sizing accounts for the actual work owned by this rank in this basis.
    available = plan.shots if local_shots is None else max(1, local_shots)
    size = plan.batch_size or min(limit, available)
    return size, fixed + size * per_shot, budget


# Each trial stores the BP limit, median nanoseconds and peak extra CUDA bytes.
_Trial = _sparse_cache.Trial
_TuningCache = dict[tuple[int, int, int, str, int], _sparse_cache.Calibration]
_SOURCES = ("none", "probe", "memory", "disk", "write_failed")


def _candidates(limit: int) -> list[int]:
    return [*range(_BLOCK, limit, _BLOCK), limit]


def _select_batch(trials: list[_Trial], budget: int) -> int:
    eligible = [trial for trial in trials if trial[2] <= budget]
    if not eligible:
        raise ValidationError("all measured peaks exceed the workspace budget")
    fastest = min(ns for _, ns, _ in eligible)
    # Prefer a smaller footprint at >= 95% of the best measured throughput.
    choices = [(peak, size) for size, ns, peak in eligible if 95 * ns <= 100 * fastest]
    return min(choices)[1]


def _probe(
    model: DetectorErrorModel, device: torch.device, data: torch.Tensor, limit: int
) -> list[_Trial]:
    platform = get_platform_runtime(device.type)
    cuda = device.type == "cuda"
    reference = None
    trials = []
    for size in _candidates(limit):
        base = 0
        if cuda:
            _peak_allocated_memory(device, reset=True, platform=platform)
            allocated = platform.memory_snapshot(device).allocated_bytes
            if allocated is None:
                raise RuntimeError("CUDA allocator counters are unavailable")
            base = allocated
        decoder = CorrelatedDecoder(
            model, device=str(device), batch_size=size, cache_size=0
        )
        width = ((size + _BLOCK - 1) // _BLOCK) * _BLOCK
        chunks = torch.split(data, width)
        times = []
        for repeat in range(4):
            start = time.perf_counter_ns()
            result = torch.cat([decoder.decode(chunk) for chunk in chunks])
            if cuda:
                platform.synchronize(device)
            if repeat:
                times.append(time.perf_counter_ns() - start)
            if reference is None:
                reference = result
            elif not torch.equal(reference, result):
                raise ArithmeticError("batch tuning changed sparse predictions")
        peak = (
            _peak_allocated_memory(device, reset=False, platform=platform) - base
            if cuda
            else -1
        )
        trials.append((size, int(statistics.median(times)), peak))
        del decoder
    return trials


def _local_blocks(
    plan: SparsePlan,
    ctx: TorchDistributedContext,
    model: DetectorErrorModel,
    text: str,
    offset: int,
    rows: torch.Tensor,
    cache: _TuningCache,
    balance: Balance | None,
) -> list[int]:
    free = _free_bytes(ctx.device)
    owned = list(
        range((ctx.rank - offset) % ctx.world_size, plan.blocks, ctx.world_size)
    )
    local = sum(min(_BLOCK, plan.shots - i * _BLOCK) for i in owned)
    size, estimated, budget = _batch(plan, model, free, local_shots=local)
    start = time.perf_counter()
    open_block = stim_block_factory(text)
    sampling = time.perf_counter() - start
    trials: list[_Trial] = []
    tune_ns = 0
    source = "none"
    limit = size
    key = (offset, ctx.rank, ctx.world_size, str(ctx.device), limit)
    path = None

    def calibrate() -> _sparse_cache.Calibration:
        started = time.perf_counter_ns()
        records = []
        for block in owned[:12]:
            with open_block(plan.seed + 2 * block + offset) as sampler:
                records.append(
                    sampler.sample(
                        shots=min(_BLOCK, plan.shots - block * _BLOCK)
                    ).detectors
                )
        measured = _probe(model, ctx.device, torch.cat(records), limit)
        return time.perf_counter_ns() - started, measured

    if plan.autotune and limit > _BLOCK:
        source = "memory"
        if (key not in cache or plan.adaptive) and plan.tuning_cache is not None:
            # Adaptive monitoring does not change the calibration workload.
            settings = asdict(replace(plan, tuning_cache=None))
            settings.pop("adaptive")
            settings.pop("balance")
            settings.pop("balance_interval")
            workload = (settings, key, hashlib.sha256(text.encode()).hexdigest())
            path = _sparse_cache.cache_path(plan.tuning_cache, ctx.device, workload)
        if key not in cache and path is not None:
            entry = _sparse_cache.load(
                path, _candidates(limit), ctx.device.type == "cuda"
            )
            if entry is not None and any(peak <= budget for _, _, peak in entry[1]):
                cache[key] = entry
                source = "disk"
        if key not in cache:
            entry = calibrate()
            _select_batch(entry[1], budget)
            cache[key] = entry
            tune_ns = entry[0]
            source = "probe"
            if path is not None and not _sparse_cache.save(path, entry):
                source = "write_failed"
        _, trials = cache[key]
        size = _select_batch(trials, budget)
        _, estimated, _ = _batch(replace(plan, batch_size=size), model, free)
    initial = size
    feedback = _Feedback(size, size, size, budget)
    costs = _workspace(model) if plan.adaptive else (0, 0)
    probe_count = min(local, 12 * _BLOCK)
    decoder = CorrelatedDecoder(model, device=str(ctx.device), batch_size=size)
    # Sampling and receipts stay block-based. BP internally splits a group
    # at the selected limit, including nonmultiples of the sampling block.
    elapsed = 0.0
    calls = peak = begin = hits = 0
    window_blocks = window_ns = 0
    if balance is not None:
        del owned[PREFIX:]
    while begin < len(owned) or (balance is not None and balance.pending):
        if balance is not None and begin == len(owned):
            balance.redistribute(max(1, window_ns // max(1, window_blocks)), owned)
            window_blocks = window_ns = 0
            continue
        if plan.adaptive:
            current = _free_bytes(ctx.device)
            live = min(budget, current // 2) if current is not None else budget
            target_peak = next((m for n, _, m in trials if n == feedback.target), -1)
            chosen = feedback.constrain(live, *costs, target_peak)
            if live < budget:
                feedback.slow = 0
            if feedback.slow >= 4 and len(owned) - begin >= 4:
                refreshed = calibrate()
                chosen = _select_batch(refreshed[1], budget)
                cache[key] = refreshed
                feedback.refresh_ns, trials = refreshed
                feedback.slow = 0
                feedback.target = feedback.active = chosen
                feedback.minimum = min(feedback.minimum, chosen)
                if path is not None:
                    feedback.write_failed = not _sparse_cache.save(path, refreshed)
                # Recheck available memory after the probe.
                continue
            if chosen != size:
                hits += decoder.cache_hits
                del decoder
                size = chosen
                decoder = CorrelatedDecoder(
                    model, device=str(ctx.device), batch_size=size
                )
        group_blocks = (size + _BLOCK - 1) // _BLOCK
        blocks = owned[begin : begin + group_blocks]
        begin += len(blocks)
        inputs = []
        labels = []
        start = time.perf_counter()
        for block in blocks:
            count = min(_BLOCK, plan.shots - block * _BLOCK)
            with open_block(plan.seed + 2 * block + offset) as sampler:
                batch = sampler.sample(shots=count)
                inputs.append(batch.detectors)
                labels.append(batch.observables.flatten().bool())
        data = inputs[0] if len(inputs) == 1 else torch.cat(inputs)
        start_decode = time.perf_counter()
        sampling += start_decode - start
        predictions = decoder.decode(data)
        duration = time.perf_counter() - start_decode
        elapsed += duration
        # Exclude first-call initialization, calibration and communication.
        if balance is not None and balance.pending and calls:
            window_ns += round((start_decode - start + duration) * 1e9)
            window_blocks += len(blocks)
        if (
            plan.adaptive
            and source in ("disk", "memory")
            and not feedback.refresh_ns
            and calls
            and len(data) == group_blocks * _BLOCK
            and size == feedback.target
        ):
            probe_ns = next(ns for n, ns, _ in trials if n == size)
            feedback.observe(round(duration * 1e9), len(data), probe_ns, probe_count)
        calls += 1
        peak = max(peak, len(data))
        for block, detectors, actual, prediction in zip(
            blocks, inputs, labels, torch.split(predictions, _BLOCK), strict=True
        ):
            input_digest = hashlib.sha256(
                bytes(detectors.flatten().tolist()) + bytes(actual.tolist())
            ).digest()
            output_digest = hashlib.sha256(bytes(prediction.tolist())).digest()
            rows[block] = torch.tensor(
                [
                    1,
                    len(actual),
                    int((prediction != actual).sum()),
                    int(actual.sum()),
                    *input_digest,
                    *output_digest,
                ]
            )
    local = sum(min(_BLOCK, plan.shots - i * _BLOCK) for i in owned)
    return [
        ctx.rank,
        ctx.local_rank,
        ctx.node_rank,
        ctx.device.index if ctx.device.index is not None else -1,
        size,
        costs[0] + costs[1] * size if plan.adaptive else estimated,
        budget,
        local,
        hits + decoder.cache_hits,
        round(elapsed * 1e9),
        round(sampling * 1e9),
        int(decoder.native_enabled),
        calls,
        peak,
        -1 if free is None else free,
        initial,
        feedback.minimum,
        feedback.low_budget,
        feedback.shrinks,
        feedback.recoveries,
        feedback.refresh_ns,
        int(feedback.write_failed),
        _SOURCES.index(source),
        tune_ns,
        cache[key][0] if trials else 0,
        *(value for trial in trials for value in trial),
        *([0] * (3 * (_MAX_BATCH // _BLOCK - len(trials)))),
    ]


def _summarize(rows: torch.Tensor, plan: SparsePlan) -> dict[str, Any]:
    expected = [min(_BLOCK, plan.shots - i * _BLOCK) for i in range(plan.blocks)]
    if not bool((rows[:, 0] == 1).all()) or rows[:, 1].tolist() != expected:
        raise ArithmeticError("missing, duplicated or truncated sparse blocks")
    errors = int(rows[:, 2].sum())
    return dict(
        shots=plan.shots,
        errors=errors,
        logical_error_rate=errors / plan.shots,
        raw_flips=int(rows[:, 3].sum()),
        input_sha256=hashlib.sha256(
            bytes(rows[:, 4:36].flatten().tolist())
        ).hexdigest(),
        prediction_sha256=hashlib.sha256(
            bytes(rows[:, 36:].flatten().tolist())
        ).hexdigest(),
    )


_Basis = tuple[str, DetectorErrorModel, str]


def _compile_basis(plan: SparsePlan, code: RotatedSurfaceCode, basis: str) -> _Basis:
    text, model, _ = compile_pauli_memory(code, plan.rounds, basis, plan.noise)
    return text, model, hashlib.sha256(text.encode()).hexdigest()


def prepare_sparse(
    plan: SparsePlan,
) -> Callable[[TorchDistributedContext], dict[str, Any]]:
    """Compile both bases once. Each call starts fresh samplers and decoders."""
    plan.validate()
    code = RotatedSurfaceCode(plan.distance)
    compiled = {basis: _compile_basis(plan, code, basis) for basis in ("z", "x")}
    cache: _TuningCache = {}
    return lambda ctx: _run_sparse(plan, ctx, compiled, cache)


def run_sparse(plan: SparsePlan, ctx: TorchDistributedContext) -> dict[str, Any]:
    """Each block is sampled and decoded on exactly one rank in each basis."""
    return _run_sparse(plan, ctx, None, {})


def _run_sparse(
    plan: SparsePlan,
    ctx: TorchDistributedContext,
    compiled: dict[str, _Basis] | None,
    cache: _TuningCache,
) -> dict[str, Any]:
    start = time.perf_counter()
    code = None
    bases = {}
    gathers: dict[str, int] = {}
    for offset, basis in enumerate(("z", "x")):
        with _local_stage(ctx, f"sparse {basis} preparation") as facts:
            if compiled is None:
                if code is None:
                    plan.validate()
                    code = RotatedSurfaceCode(plan.distance)
                phase = time.perf_counter()
                text, model, digest = _compile_basis(plan, code, basis)
                compile_seconds = time.perf_counter() - phase
            else:
                text, model, digest = compiled[basis]
                compile_seconds = 0.0
            phase = time.perf_counter()
            if ctx.world_size > 1:
                facts.update(plan=asdict(plan), circuit=digest)
        agreement = time.perf_counter() - phase
        balancing = (
            plan.balance
            and ctx.world_size > 1
            and plan.blocks >= MIN_BLOCKS * ctx.world_size
        )
        rows = torch.zeros((plan.blocks, 68), dtype=torch.int32)
        balance = (
            Balance(ctx, plan.blocks, offset, plan.balance_interval)
            if balancing
            else None
        )
        failure = None
        status = torch.zeros(1, dtype=torch.int32, device=ctx.device)
        try:
            local = _local_blocks(plan, ctx, model, text, offset, rows, cache, balance)
        except Exception as exc:
            failure = exc
            # Peers must complete the next scheduled exchange before the final
            # failure reduction even when this rank failed during setup.
            if balance is not None and balance.pending:
                balance.exchange(-1)
            status.fill_(1)
        phase = time.perf_counter()
        if ctx.world_size > 1:
            dist.all_reduce(
                status,
                op=dist.ReduceOp.MAX,
                group=ctx.process_group,
            )
        if status.item():
            if failure is not None:
                raise failure
            raise RuntimeError("sparse memory failed on another rank")
        stats = torch.tensor(local, dtype=torch.int64, device=ctx.device)
        if ctx.world_size > 1:
            combined = rows.to(ctx.device)
            dist.all_reduce(combined, group=ctx.process_group)
            rows = combined.cpu()
            gathered = [torch.empty_like(stats) for _ in range(ctx.world_size)]
            dist.all_gather(gathered, stats, group=ctx.process_group)
            gathered = [tensor.cpu() for tensor in gathered]
        else:
            gathered = [stats]
        communication = (
            agreement
            + time.perf_counter()
            - phase
            + (balance.seconds if balance else 0.0)
            if ctx.world_size > 1
            else 0.0
        )
        placements = []
        for tensor in gathered:
            (
                rank,
                local_rank,
                node,
                index,
                size,
                estimate,
                budget,
                shots,
                hits,
                ns,
                sample_ns,
                native,
                calls,
                peak,
                free,
                initial,
                minimum,
                low_budget,
                shrinks,
                recoveries,
                refresh_ns,
                write_failed,
                source_id,
                tune_ns,
                calibration_ns,
                *records,
            ) = tensor.tolist()
            placements.append(
                dict(
                    rank=rank,
                    local_rank=local_rank,
                    node=node,
                    bp_device="cpu" if index < 0 else f"cuda:{index}",
                    batch_size=size,
                    initial_batch_size=initial,
                    minimum_batch_size=minimum,
                    minimum_budget_bytes=low_budget,
                    pressure_reductions=shrinks,
                    pressure_recoveries=recoveries,
                    refresh_seconds=refresh_ns / 1e9,
                    refresh_write_failed=bool(write_failed),
                    tuning_source=_SOURCES[source_id],
                    tuning_seconds=(tune_ns + refresh_ns) / 1e9,
                    calibration_seconds=calibration_ns / 1e9,
                    tuning_trials=[
                        dict(
                            batch_size=batch,
                            median_seconds=duration / 1e9,
                            peak_extra_bytes=memory if memory >= 0 else None,
                        )
                        for batch, duration, memory in zip(
                            records[::3], records[1::3], records[2::3], strict=True
                        )
                        if batch
                    ],
                    batch_mode=(
                        "tuned"
                        if calibration_ns
                        else "automatic" if plan.batch_size is None else "explicit"
                    ),
                    decoder_calls=calls,
                    largest_input_batch=peak,
                    free_device_bytes=None if free < 0 else free,
                    estimated_workspace_bytes=estimate,
                    budget_bytes=budget,
                    shots=shots,
                    cache_hits=hits,
                    native_enabled=bool(native),
                    sampling_seconds=sample_ns / 1e9,
                    decode_seconds=ns / 1e9,
                )
            )
        gathers[basis] = 1 + (len(balance.windows) if balance else 0)
        summary = _summarize(rows, plan)
        if sum(p["shots"] for p in placements) != plan.shots:
            raise ArithmeticError("rank shot counts disagree")
        bases[basis] = dict(
            **summary,
            placements=placements,
            balance=balance.report() if balance else None,
            compile_seconds=compile_seconds,
            communication_and_wait_seconds=communication,
            circuit=text,
            sha256=digest,
            detectors=model.num_detectors,
            mechanisms=len(model.errors),
        )
    modes = {p["native_enabled"] for data in bases.values() for p in data["placements"]}
    if len(modes) != 1:
        raise RuntimeError(
            "inconsistent native decoder availability across ranks or bases"
        )
    return dict(
        native_enabled=modes.pop(),
        plan=asdict(plan),
        reuse_circuits=compiled is not None,
        world_size=ctx.world_size,
        local_world_size=ctx.local_world_size,
        node_count=ctx.node_count,
        rank_ownership=(
            "round-robin prefix, then balance.tail_owners"
            if balancing
            else "(block + basis_offset) % world_size, z=0, x=1"
        ),
        communication_per_basis=(
            dict(
                broadcast=1,
                all_reduce=3,
                all_gather=gathers if plan.balance_interval == "auto" else gathers["z"],
            )
            if ctx.world_size > 1
            else {}
        ),
        scalability_claim_allowed=False,
        blockers=["No scaling baseline or measured peak memory"],
        block_size=_BLOCK,
        blocks_per_basis=plan.blocks,
        distribution_semantics=(
            "sharded_across_ranks" if ctx.world_size > 1 else "local"
        ),
        bases=bases,
        elapsed_seconds=time.perf_counter() - start,
    )
