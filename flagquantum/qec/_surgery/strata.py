"""Budgeted fault-count strata for branch-free surgery executions."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from itertools import combinations, islice
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.compute.local.pytorch import cuda_device
from flagquantum.compute.local.registry import get_platform_runtime
from flagquantum.qec._surgery.allocation import _plan_allocation
from flagquantum.qec._surgery.checkpoint import _Checkpoint
from flagquantum.qec._surgery.device_sampling import _DeviceSampler
from flagquantum.qec._surgery.directed_sampling import _STREAM
from flagquantum.qec._surgery.effect_lookup import _Batch, _effect_lookup
from flagquantum.qec._surgery.execution import (
    _emit_instructions,
    validate_surgery_execution,
)
from flagquantum.qec._surgery.five import _build_five, _Five
from flagquantum.qec._surgery.four import _build_four, _Four
from flagquantum.qec._surgery.four_anchor import _Anchor
from flagquantum.qec._surgery.graph_cache import _NativeGraph
from flagquantum.qec._surgery.multi_device import (
    _device_group,
    _validate_devices,
)
from flagquantum.qec._surgery.paths import _Count
from flagquantum.qec._surgery.preparation import _prepare
from flagquantum.qec._surgery.probe import _Program
from flagquantum.qec._surgery.sampling import _check_expected, _validate_budget
from flagquantum.qec._surgery.scheduling import _select
from flagquantum.qec._surgery.sequential import _stages
from flagquantum.qec._surgery.six import _Six
from flagquantum.qec._surgery.strata_execution import (
    _count_packed,
    _directed_groups,
    _interval,
    _Layout,
    _sample_directed,
    _stratum,
)
from flagquantum.qec._surgery.triples import _certify
from flagquantum.qec._surgery.vm import _Row, _validate_decoder
from flagquantum.qec._surgery.wide_sampling import (
    _build_wide,
    _certified_order,
    _WideLaw,
)

if TYPE_CHECKING:
    import stim


_Bits = NDArray[np.uint8]
_Floats = NDArray[np.float64]


class _CudaTailError(ValueError):
    """The omitted tail leaves no width for CUDA sampling uncertainty."""


def _masses(p: _Floats, stop: int) -> tuple[list[float], float]:
    """Poisson-binomial recurrence with an absorbing overflow bin."""
    mass = [1.0] + [0.0] * stop
    tail = 0.0
    for i, prob in enumerate(p.tolist()):
        tail += prob * mass[-1]
        for k in range(min(i + 1, stop), 0, -1):
            mass[k] = mass[k] * (1 - prob) + mass[k - 1] * prob
        mass[0] *= 1 - prob
    return mass, tail


def _extend_cutoff(
    p: _Floats, cutoff: int, target: float, limit: int
) -> tuple[list[float], float]:
    """Find the first sufficient cutoff without subtracting from unity.

    Grow the overflow recurrence geometrically. Sum backwards from the
    overflow bin so very small omitted masses retain their precision.
    Re-evaluate at the chosen order to match an explicit cutoff.
    """
    stop = cutoff
    while stop < limit:
        stop = min(limit, 2 * stop + 1)
        masses, tail = _masses(p, stop)
        if tail >= target:
            continue
        while stop > cutoff + 1 and tail + masses[stop] < target:
            tail += masses[stop]
            stop -= 1
        masses, tail = _masses(p, stop)
        if tail < target:
            return masses, tail
    raise ValueError("auto_extend requires more shots to cover the omitted tail")


# Bound the optional packed lookup table independently of the shot budget.
_EFFECT_LIMIT = 32 * 1024**2


def _effects(
    models: list[tuple[_Program, stim.DetectorErrorModel]], width: int
) -> _Bits | None:
    """Map byte-aligned mechanism IDs to packed detector and observable flips."""
    stride = sum(
        (m.num_detectors + 7) // 8 + (m.num_observables + 7) // 8 for _, m in models
    )
    if width * stride > _EFFECT_LIMIT:
        return None
    table = np.zeros((width, stride), dtype=np.uint8)
    base = offset = 0
    for _, model in models:
        observables = offset + (model.num_detectors + 7) // 8
        row = base
        for op in model:
            if op.type != "error":
                continue
            for target in op.targets_copy():
                if target.is_separator():
                    continue
                start = observables if target.is_logical_observable_id() else offset
                table[row, start + target.val // 8] ^= 1 << (target.val % 8)
            row += 1
        base += 8 * ((model.num_errors + 7) // 8)
        offset = observables + (model.num_observables + 7) // 8
    return table


def _pair_starts(size: int) -> NDArray[np.int64]:
    """First pair rank for each left index, ending with the total pair count."""
    rows = np.arange(size, dtype=np.int64)
    return rows * (2 * size - rows - 1) // 2


def _pair_indices(
    starts: NDArray[np.int64], start: int, count: int
) -> NDArray[np.int64]:
    """Unrank a contiguous range of the strict upper triangle in row order."""
    rank = np.arange(start, start + count, dtype=np.int64)
    left = np.searchsorted(starts, rank, side="right") - 1
    right = left + 1 + (rank - starts[left])
    return np.column_stack((left, right))


def estimate_surgery_stratified(
    plan: _Row,
    *,
    expected: str,
    noise: float,
    shots_by_order: tuple[int, ...],
    certify_triples: bool = False,
    direct_four: bool = False,
    split_eight: bool = False,
    bound_four: bool = False,
    refine_four: bool | Literal["pair", "direct"] = False,
    bound_eight: bool = False,
    direct_five: bool = False,
    direct_six: bool = False,
    adaptive: bool = False,
    target_width: float | None = None,
    checkpoint: str | Path | None = None,
    extra_shots: int | None = None,
    auto_extend: bool = False,
    tilted: bool | Literal["multiscale"] = False,
    batch_shots: int = 512,
    seed: int = 2026,
    confidence: float = 0.95,
    matching_backend: str = "pymatching",
    decoder_workers: int = 1,
    decoder_device: Literal["cpu", "mps", "cuda", "flagos", "auto"] = "cpu",
    decoder_pipeline: bool = False,
    sampling_kernel: Literal["torch", "triton"] = "torch",
    sampling_device: Literal["cpu", "cuda"] = "cpu",
    sampling_workers: int = 0,
    decoder_devices: tuple[int, ...] | None = None,
    effect_backend: Literal["numpy", "flaggems"] = "numpy",
    window: int = 9,
    commit: int = 3,
) -> _Row:
    """Estimate output mismatch by total active detector error mechanisms.

    Args:
        plan: Static H, CX and Pauli execution without resource injection.
        expected: Z output in qubit order with optional '*' wildcards.
        noise: Physical rate used for the target DEM and decoder.
        shots_by_order: Positive budgets from zero faults through the cutoff.
            Enumerate affordable strata when checked ideal outputs are certain.
        certify_triples: Attempt a sufficient graph and window proof for orders
            one through three. Fall back to the supplied budgets if inconclusive.
        direct_four: Try exact shortest-path weighting and residual sampling at order
            four for a single-qubit, single-lane plan. Also requests the triple
            certificate. Ineligible plans retain ordinary fourth-order draws.
        split_eight: Request direct_four and reserve one in 32 fourth-order
            draws (at least one) for eight-edge paths outside the shortest
            class when eligible. Otherwise retain the direct_four estimator.
        bound_four: Request split_eight and try a per-window correction cost
            bound. On success reserve one quarter of order four for length
            eight and sample only the remaining possible failures elsewhere.
        refine_four: Request bound_four and try a window-local path and
            committed-syndrome test with direct conditional proposals.
            "pair" also checks compatibility with the second edge and
            reports whether the stronger cover was used in paired_four.
            "direct" requests conditional draws on that cover and reports
            actual use in conditional_four. CUDA supports True and "pair".
        bound_eight: Request bound_four and try to certify corrections
            on eight-edge paths by triangle contraction and strict costs.
            Enumerates up to 16 million projected selections before sampling.
            Reuses successful certificates in a bounded process cache.
            Set FQ_SURGERY_CACHE_DIR for cross-process reuse. Inspect
            eight_proofs and eight_proofs_disk in surgery_cache_info().
        direct_five: Request bound_four and condition order five on the
            residual after projection and short-path certification. Retain
            ordinary fifth-order draws if the proof is unavailable.
            With fixed budgets at distance nine, try to certify four
            faults and partition fifth-order shortest paths.
        direct_six: Request direct_five and condition order six on the
            residual after projecting invisible mechanisms. Requires a
            certified fifth-order partition when order six is sampled.
            At distance eleven, fixed budgets may instead use a
            proof through five faults and a length-eleven partition.
            A fixed single-GPU budget may include one additional ordinary
            order after either certified wide partition.
        adaptive: Without target_width, pool sampled budgets across orders and subgroups. Spend
            up to 1/32 on an independent pilot and use the rest for inference.
            Exact rows retain their original costs. Combine with direct_five
            to include the directed fourth- and fifth-order samplers.
        target_width: Positive absolute full width at most one. Enables staged
            allocation with time-uniform confidence sequences in place of
            a separate pilot. Stop at the target or the sampled budget cap.
        checkpoint: With target_width, atomically save each completed stage
            to this JSON file. Resume automatically when the file exists.
        extra_shots: Cumulative additional sampled budget above the original
            cap for an exhausted checkpoint. Omit to keep the saved cap.
        auto_extend: With target_width, extend the cutoff before sampling
            if the omitted tail exceeds the target. CUDA can extend through order six
            and rejects a sixth-order tail at or above the target. Share the original
            budget across all sampled orders, including the new ones.
        tilted: With target_width, True selects a fixed odds-ratio grid.
            "multiscale" reserves error for finer scales on future draws.
            Both use the original grid size for allocation. False uses
            beta-mixture confidence sequences.
        batch_shots: Maximum trajectories per decoder batch.
        seed: Root for independent per-order random streams.
        confidence: Joint coverage across all reported contributions.
        matching_backend: Either pymatching or native.
        decoder_workers: Maximum native decoding threads (1 through 10).
            Sampling and logical frame updates stay on the calling thread.
            May change on resume without changing the random streams.
        decoder_device: Use "cpu" by default, or experimental "mps" (Metal)
            "cuda" (Triton on CUDA or ROCm), or "flagos" (Torch-FL and Triton) for
            byte-aligned native windows. decoder_workers limits CPU retries.
            Ambiguous and oversized syndromes replay on native CPU.
            "auto" selects CPU, CUDA or Metal for fixed directed budgets
            based on batch size, table reuse and observed native retries.
            It requires native matching and keeps other workloads on CPU.
        decoder_pipeline: Overlap native retries with the next accelerator batch
            within a sampling group. Requires an accelerator.
        sampling_kernel: Select fused "triton" proposals for CUDA sampling
            or use the default "torch" tensor operations. For certified wide
            orders Triton fuses packing only.
        sampling_device: Use "cuda" to sample and pack directed batches
            on each selected CUDA device alongside its decoder. Uses a separate
            device random stream. Adaptive runs require explicit decoder_devices.
            The default "cpu" preserves existing draws.
        sampling_workers: CPU threads for directed draws (1 to 32). Positive
            values use independent batch streams, with one running inline.
            Zero preserves the original per-group random stream.
        decoder_devices: Optional local CUDA indices for parallel directed
            sampling with native matching and NumPy effects. Other orders
            stay on the CPU. Each worker owns its matching tables.
        effect_backend: Select NumPy or strict FlagGems index_select for packed
            exact and directed fault effects, independently of matching.
        window: Decoder window in rounds.
        commit: Committed rounds per decision.

    Returns:
        Per-order conditional rates and weighted contributions, their partial
        sum and simultaneous bounds including all unexamined tail mass.
        Each row reports whether it used packed_effects for exact replay.
        With adaptive=True, allocation reports pilot and inference counts
        per sampled group. total_shots includes pilots, whereas strata
        report inference counts only. With target_width, stages records
        cumulative looks and target_met reports success including the tail.
        With auto_extend, cutoff reports the initial and final orders and
        the initial tail. shots_by_order preserves the original request.
        After an extension, extra_shots reports the cumulative increase.
        total_shots and the stage history include all restored work.
        On accelerators, decoder_records and decoder_fallback_records count lane
        records processed in this invocation, excluding restored work.
    """
    import stim

    validate_surgery_execution(plan)
    if type(certify_triples) is not bool:
        raise ValueError("certify_triples must be boolean")
    if type(direct_four) is not bool:
        raise ValueError("direct_four must be boolean")
    if type(split_eight) is not bool:
        raise ValueError("split_eight must be boolean")
    if type(bound_four) is not bool:
        raise ValueError("bound_four must be boolean")
    if type(direct_five) is not bool:
        raise ValueError("direct_five must be boolean")
    if type(direct_six) is not bool:
        raise ValueError("direct_six must be boolean")
    direct_five = direct_five or direct_six
    if type(adaptive) is not bool:
        raise ValueError("adaptive must be boolean")
    if target_width is not None and (
        type(target_width) not in (int, float) or not 0 < target_width <= 1
    ):
        raise ValueError("target_width must be in (0, 1]")
    if checkpoint is not None:
        if not isinstance(checkpoint, (str, Path)) or not checkpoint:
            raise ValueError("checkpoint must be a file path")
        if target_width is None:
            raise ValueError("checkpoint requires target_width")
    if extra_shots is not None:
        if type(extra_shots) is not int or extra_shots < 0:
            raise ValueError("extra_shots must be a nonnegative integer")
        if checkpoint is None:
            raise ValueError("extra_shots requires a checkpoint")
    if type(auto_extend) is not bool:
        raise ValueError("auto_extend must be boolean")
    if auto_extend and target_width is None:
        raise ValueError("auto_extend requires target_width")
    if type(tilted) is not bool and not (
        type(tilted) is str and tilted == "multiscale"
    ):
        raise ValueError("tilted must be boolean or 'multiscale'")
    if tilted and target_width is None:
        raise ValueError("tilted requires target_width")
    if type(refine_four) is not bool and not (
        type(refine_four) is str and refine_four in ("pair", "direct")
    ):
        raise ValueError("refine_four must be boolean, 'pair' or 'direct'")
    direct_refine = isinstance(refine_four, str) and refine_four == "direct"
    pair_refine = isinstance(refine_four, str) and refine_four in ("pair", "direct")
    if type(bound_eight) is not bool:
        raise ValueError("bound_eight must be boolean")
    bound_four = bound_four or direct_five or bool(refine_four) or bound_eight
    split_eight = split_eight or bound_four
    direct_four = direct_four or split_eight
    certify_triples = certify_triples or direct_four
    _check_expected(expected, plan["logical_qubits"])
    if (
        not isinstance(shots_by_order, tuple)
        or not shots_by_order
        or any(type(x) is not int or x < 1 for x in shots_by_order)
    ):
        raise ValueError("shots_by_order must be a nonempty tuple of positive budgets")
    _validate_budget(sum(shots_by_order), batch_shots, seed, confidence)
    _validate_decoder(
        plan, "hybrid", matching_backend, batch_shots, seed, window, commit, noise
    )
    if matching_backend == "fused":
        raise ValueError("stratification requires pymatching or native matching")
    if type(decoder_workers) is not int or not 1 <= decoder_workers <= 10:
        raise ValueError("decoder_workers must be between 1 and 10")
    if decoder_workers > 1 and matching_backend != "native":
        raise ValueError("multiple decoder_workers require native matching")
    if decoder_device not in ("cpu", "mps", "cuda", "flagos", "auto"):
        raise ValueError("decoder_device must be cpu, mps, cuda, flagos or auto")
    if effect_backend not in ("numpy", "flaggems"):
        raise ValueError("effect_backend must be numpy or flaggems")
    if decoder_device != "cpu" and matching_backend != "native":
        raise ValueError(f"{decoder_device} requires native matching")
    if type(decoder_pipeline) is not bool or (
        decoder_pipeline and decoder_device == "cpu"
    ):
        raise ValueError(
            "decoder_pipeline must be boolean and requires mps, cuda, flagos or auto when enabled"
        )
    if type(sampling_workers) is not int or not 0 <= sampling_workers <= 32:
        raise ValueError("sampling_workers must be an integer from 0 to 32")
    if sampling_kernel not in ("torch", "triton") or (
        sampling_kernel == "triton" and sampling_device != "cuda"
    ):
        raise ValueError("sampling_kernel must be torch or triton with CUDA sampling")
    if sampling_device not in ("cpu", "cuda"):
        raise ValueError("sampling_device must be cpu or cuda")
    if sampling_device == "cuda" and (
        decoder_device != "cuda"
        or sampling_workers
        or effect_backend != "numpy"
        or not direct_four
        or ((adaptive or target_width is not None) and decoder_devices is None)
        or checkpoint is not None
        or direct_refine
    ):
        raise ValueError(
            "CUDA sampling_device requires CUDA decoding, directed budgets, default effects and no CPU sampling workers, direct anchor indices or checkpoints. Adaptive sampling requires decoder_devices"
        )
    if sampling_workers and not direct_four:
        raise ValueError("sampling_workers requires directed sampling")
    if decoder_devices is not None:
        if decoder_device != "cuda" or effect_backend != "numpy" or not direct_four:
            raise ValueError(
                "decoder_devices requires cuda, NumPy effects and directed sampling"
            )
        _validate_devices(decoder_devices)
    events = list(_emit_instructions(plan))
    if any(
        e["guard"]
        or e["op"] in ("prepare_y", "take_magic", "feedback")
        or (e["op"] == "read_z" and e["patch"] == "resource")
        for e in events
    ):
        raise ValueError(
            "stratification requires a fixed schedule without injection or feedback"
        )
    layout = _Layout(plan, 2, seed, noise, window, commit, True, faults=(), trace=False)
    layout.matching_backend = matching_backend
    layout.ideal = stim.Circuit()
    layout.lane_programs = []
    layout.replay_caches = {}
    for event in events:
        layout.dispatch(event)
    layout._finish_plan()

    reuse_lane = direct_four and layout.n == 1 and len(layout.lane_programs) == 1
    p = layout.prepare_models(reuse_lane)
    ids = np.flatnonzero(p)
    budgets = shots_by_order[: len(ids) + 1]
    initial = len(budgets) - 1
    cap = sum(budgets)

    def masses_at(order: int) -> tuple[list[float], float]:
        if not reuse_lane:
            return _masses(p[ids], order)
        token = layout.models[0][0].preparation_token
        masses, tail = _prepare(
            ("masses", token, order), lambda: _masses(p[ids], order)
        )
        return masses.copy(), tail

    masses, tail = masses_at(initial)
    initial_tail = tail
    if auto_extend and target_width is not None:
        if sampling_device == "cuda":
            if initial not in (4, 5, 6):
                raise ValueError("CUDA auto_extend requires order four through six")
            while len(masses) <= 6 and tail >= target_width:
                masses, tail = masses_at(len(masses))
            if tail >= target_width:
                raise _CudaTailError(
                    f"CUDA order-six tail_mass={tail!r} leaves no room for "
                    f"sampling uncertainty at target_width={target_width!r}. "
                    "Use CPU sampling with auto_extend or increase target_width."
                )
            if len(masses) >= 6:
                direct_five = bound_four = split_eight = True
        elif tail > target_width:
            # At most three positive orders can cost zero via the certificate.
            limit = min(len(ids), cap - 1 + (3 if certify_triples else 0))
            masses, tail = _extend_cutoff(p[ids], initial, target_width, limit)
    added = len(masses) - len(budgets)
    # A placeholder reserves one draw for each new order. It never
    # increases the replay cap, even when a singleton is enumerated.
    budgets += (1,) * added
    checked = [i for i, x in enumerate(expected) if x != "*"]
    target = np.array([int(expected[i]) for i in checked], dtype=np.uint8)
    sim = stim.TableauSimulator(seed=seed)
    sim.set_num_qubits(layout.n)
    sim.do(layout.ideal)
    signs = np.array([sim.peek_z(i) for i in checked])
    certain = bool(signs.all())
    layout.ideal.append("M", checked)
    sizes = [math.comb(len(ids), k) for k in range(len(masses))]
    exact = [
        certain and size <= budget for size, budget in zip(sizes, budgets, strict=True)
    ]
    # A compiled program fixes its circuit and graph. Only cache directed
    # single-lane inputs, never per-run samples, mutable reports or matchers.
    preparation_key = None
    if (
        direct_four
        and certain
        and len(budgets) > 4
        and not exact[4]
        and layout.n == 1
        and len(layout.models) == 1
    ):
        preparation_key = (
            layout.models[0][0].preparation_token,
            matching_backend,
            window,
            commit,
            hashlib.sha256(p.tobytes()).digest(),
        )
    certificate = None
    if certify_triples:
        if not certain or len(budgets) < 4:
            certificate = dict(
                certified=False,
                reason="requires deterministic checked output and a nonempty third order",
            )
        elif preparation_key is not None:
            certificate = deepcopy(
                _prepare(
                    ("certificate", preparation_key),
                    lambda: _certify(layout.models, len(ids), window, commit),
                )
            )
        else:
            certificate = _certify(layout.models, len(ids), window, commit)
    proved = bool(certificate and certificate["certified"])
    certified = 3 if proved else 0
    # The higher-order laws use fixed budgets. Sequential checkpoints and
    # adaptive allocation retain their existing partitions and accounting.
    if (
        proved
        and certificate is not None
        and preparation_key is not None
        and direct_five
        and not adaptive
        and target_width is None
        and decoder_devices is None
        and layout.models[0][1].num_observables == 2
    ):
        maximum = min(len(budgets) - 1, 5 if direct_six else 4)
        certified = _certified_order(cast(list[_Row], certificate["lanes"])[0], maximum)
        if certified > 3:
            certificate["corrected_through"] = certified
    if certified:
        exact[1 : certified + 1] = [True] * certified
    pool = sum(budgets[k] for k in range(initial + 1) if not exact[k])
    if added:
        # An added singleton costs one replay, a certified row costs none.
        pool -= sum(
            sizes[k]
            for k in range(initial + 1, len(budgets))
            if exact[k] and not (proved and 1 <= k <= 3)
        )
        # Preserve the original effective budget when possible. If it
        # cannot fund one draw per order, release unused exact budgets.
        if pool < exact.count(False):
            pool = cap - sum(
                size
                for k, size in enumerate(sizes)
                if exact[k] and not (proved and 1 <= k <= 3)
            )
        if pool < exact.count(False):
            raise ValueError("auto_extend requires more shots for the expanded orders")
    partition_key = None
    four = five = None
    directed_graph = None
    effects = None
    if preparation_key is not None and proved:
        program, model = layout.models[0]
        directed_graph = (
            program.graph.materialize()
            if isinstance(program.graph, _NativeGraph)
            else program.graph
        )
        split = (
            split_eight and (budgets[4] >= 2 or added > 0) and pool > exact.count(False)
        )
        include_five = direct_five and len(budgets) > 5 and not exact[5]
        assert certificate is not None
        lanes = cast(list[_Row], certificate["lanes"])
        windows = lanes[0]["windows"]

        def build_partition() -> tuple[_Bits | None, _Four | None, _Five | None]:
            table = _effects(layout.models, len(p))
            if table is None:
                return None, None, None
            law = _build_four(
                directed_graph,
                model,
                p,
                windows,
                split,
                bound_four,
                refine_four,
            )
            lifted = _build_five(law, p) if include_five and law is not None else None
            return table, law, lifted

        # Cache only the base law. The independent proof cache controls
        # publication, retries and invalidation of residual selections.
        partition_key = (
            "partition",
            preparation_key,
            split,
            bound_four,
            refine_four,
            include_five,
        )
        effects, four, five = _prepare(partition_key, build_partition)
        if bound_eight and four is not None:
            refined = four.with_eight_proof(directed_graph, windows)
            if refined is not four:
                four = refined
                if five is not None:
                    five = five.with_eight_proof(four)
                elif include_five:
                    five = _build_five(four, p)
    wide: _WideLaw | None = None
    leading = certified + 1
    if (
        certified > 3
        and leading < len(budgets)
        and not exact[leading]
        and (leading == 5 or direct_six)
        and effects is not None
        and directed_graph is not None
    ):
        wide = _prepare(
            ("leading", preparation_key, leading),
            lambda: _build_wide(directed_graph, model, p, leading),
        )
    six = None
    if (
        direct_six
        and len(budgets) > 6
        and not exact[6]
        and not (wide is not None and leading == 6)
    ):
        if five is None:
            raise ValueError("direct_six requires a certified fifth-order partition")
        six = _Six(five)
    if decoder_devices is not None and (
        four is None or layout.models[0][1].num_observables != 2
    ):
        raise ValueError(
            "decoder_devices requires a certified single-lane directed partition"
        )
    if sampling_workers and four is None and wide is None:
        raise ValueError("sampling_workers requires a certified directed partition")
    conditional_four = (
        four is not None
        and isinstance(four.support, _Anchor)
        and four.support.direct is not None
    )
    device_sampler = None
    device_samplers: dict[torch.device, _DeviceSampler] = {}
    count_order = leading + 1 if wide is not None else 6
    if sampling_device == "cuda":
        proposal = wide if wide is not None else four
        if (
            proposal is None
            or effects is None
            or layout.models[0][1].num_observables != 2
            or (certified > 3 and wide is None)
            or (wide is not None and len(budgets) > leading + 2)
            or (wide is None and len(budgets) > 7)
            or (wide is None and len(budgets) >= 6 and five is None)
            or (len(budgets) == count_order + 1 and exact[-1])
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
        count_rates = p if len(budgets) == count_order + 1 and six is None else None
        sampler_type = _DeviceSampler
        if sampling_kernel == "triton":
            from flagquantum.qec._surgery.triton_sampling import _TritonSampler

            sampler_type = _TritonSampler
        if decoder_devices is None:
            device_sampler = sampler_type(
                proposal,
                five,
                effects,
                torch.device("cuda"),
                partition_key=partition_key,
                count_rates=count_rates,
                six=six,
            )
        else:
            for index in decoder_devices:
                device = torch.device("cuda", index)
                with cuda_device(device):
                    device_samplers[device] = sampler_type(
                        proposal,
                        five,
                        effects,
                        device,
                        partition_key=partition_key,
                        count_rates=count_rates,
                        six=six,
                    )
    eight_active = four is not None and four.eight is not None
    sampled = exact.count(False) + int(eight_active)
    alpha = (1 - confidence) / max(1, sampled)
    log_empty = float(np.log1p(-p).sum())
    if not proved and any(exact[1:3]):
        effects = _effects(layout.models, len(p))

    queued: dict[tuple[int, ...], Callable[[], int]] = {}

    def run_order(
        k: int,
        budget: int,
        eight_shots: int | None,
        *,
        pilot: bool = False,
        stage: int = 0,
    ) -> _Row:
        directed: _Four | _Five | _Six | _WideLaw | None
        directed = (
            wide
            if k == leading and wide is not None
            else {4: four, 5: five, 6: six}.get(k)
        )
        if directed is not None and lookup is not None:
            return _sample_directed(
                directed,
                layout,
                plan,
                events,
                lookup,
                int((signs[0] < 0) ^ target[0]),
                strata[0]["conditional_rate"],
                masses[k],
                budget,
                batch_shots,
                alpha,
                pilot,
                stage,
                eight_shots,
                sampling_workers,
                sampling_pool,
                device_sampler,
                device_samplers,
                queued,
            )
        n = sizes[k] if exact[k] else budget
        key: tuple[int, ...] = (k, 0) if pilot else (k,)
        if stage:
            key = (k, 2, stage)
        if sampling_device == "cuda" and k == count_order:
            # Sample the entire conditional stratum, including hidden mechanisms.
            reference = strata[0]["conditional_rate"]
            if device_samplers:
                assert layout.group is not None
                hits = layout.group.submit_device(
                    device_samplers, n, batch_shots, seed, key, int(reference)
                )()
            else:
                assert device_sampler is not None
                hits = _count_packed(
                    layout,
                    plan,
                    events,
                    device_sampler.batches(n, batch_shots, seed, key),
                    int((signs[0] < 0) ^ target[0]),
                    reference,
                )
            lo, hi = _interval(hits, n, alpha)
            return _stratum(k, masses[k], n, hits, False, True, hits / n, lo, hi)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))
        sampler = (
            layout.ideal.compile_sampler(seed=int(rng.integers(2**63)))
            if not certain
            else None
        )
        law = _Count(p, k)
        packed = lookup is not None and exact[k] and k in (1, 2)
        if packed and k == 2:
            starts = _pair_starts(len(ids))
        patterns = combinations(ids, k) if exact[k] and not packed else None
        hits = 0
        totals = []

        def draws() -> Iterator[tuple[_Batch, NDArray[np.int64] | None]]:
            for start in range(0, n, batch_shots):
                count = min(batch_shots, n - start)
                chosen = None
                if packed and lookup is not None:
                    if k == 1:
                        chosen = ids[start : start + count, None]
                    else:
                        chosen = ids[_pair_indices(starts, start, count)]
                    bits = lookup(chosen)
                else:
                    bits = np.zeros((count, len(p) // 8), dtype=np.uint8)
                    if patterns is None:
                        law.force(bits, rng)
                    else:
                        chosen = np.array(list(islice(patterns, count)), dtype=np.int64)
                        np.bitwise_or.at(
                            bits,
                            (np.arange(count)[:, None], chosen // 8),
                            (1 << (chosen % 8)).astype(np.uint8),
                        )
                yield bits, chosen

        for flips, chosen in layout._batches(plan, events, draws(), checked, packed):
            count = len(flips)
            ideal = (signs < 0) if sampler is None else sampler.sample(count)
            wrong = np.any((ideal ^ flips) != target, axis=1)
            hits += int(wrong.sum())
            if chosen is not None and wrong.any():
                # Conditional subset weights are proportional to products of odds.
                probs = p[chosen[wrong]]
                logs = (np.log(probs) - np.log1p(-probs)).sum(axis=1)
                totals.append(float(np.exp(logs + (log_empty - law.log_mass)).sum()))
        if exact[k]:
            rate = 1.0 if hits == n else min(1.0, math.fsum(totals))
            lo = hi = rate
        else:
            rate = hits / n
            lo, hi = _interval(hits, n, alpha)
        return _stratum(k, masses[k], n, hits, exact[k], packed, rate, lo, hi)

    # Directed rows, including pilot rows, need the actual zero-fault
    # reference because a static Pauli frame may change the readout.
    saved = None
    if checkpoint is not None:
        config = dict(
            plan=plan,
            expected=expected,
            noise=noise,
            budgets=shots_by_order,
            seed=seed,
            batch=batch_shots,
            confidence=confidence,
            backend=matching_backend,
            window=window,
            commit=commit,
            target=target_width,
            tilted=tilted,
            auto_extend=auto_extend,
            options=(
                certify_triples,
                direct_four,
                split_eight,
                bound_four,
                refine_four,
                bound_eight,
                direct_five,
            ),
            probabilities=hashlib.sha256(p.tobytes()).hexdigest(),
            exact=exact,
            proved=proved,
            masses=masses,
            tail=tail,
            sampled=sampled,
            pool=pool,
            four=four.shares.tolist() if four is not None else None,
            five=five.shares.tolist() if five is not None else None,
        )
        if six is not None:
            config["six"] = six.shares.tolist()
        if direct_refine:
            config["conditional_four"] = conditional_four
        if sampling_workers:
            config["sampling_stream"] = _STREAM
        saved = _Checkpoint(checkpoint, config, extra_shots)
        _validate_budget(
            sum(shots_by_order) + saved.extra, batch_shots, seed, confidence
        )
    strata: list[_Row] = saved.strata if saved is not None else []
    if decoder_device == "auto":
        # Sequential stopping and adaptive reallocation can spend much less
        # on directed groups than their advertised maximum.
        eligible = four is not None and not adaptive and target_width is None
        rows = budgets[4] + (budgets[5] if five is not None else 0) if eligible else 0
        route = layout.route = _select(
            directed_graph if eligible else None,
            layout.models[0][0].detector_widths if eligible else (),
            window,
            commit,
            rows,
            batch_shots,
        )
        decoder_device = cast(
            Literal["cpu", "mps", "cuda", "flagos", "auto"],
            route.matcher.device.type if route.matcher is not None else "cpu",
        )
        decoder_pipeline = decoder_pipeline and route.matcher is not None
    layout.pipeline = decoder_pipeline and decoder_devices is None
    layout.decoder_workers = decoder_workers
    layout.decoder_device = decoder_device
    layout.accelerators = (
        {} if decoder_device != "cpu" and decoder_devices is None else None
    )
    if layout.route is not None and layout.route.matcher is not None:
        layout.accelerators = {layout.models[0][0]: layout.route.matcher}
    effect_info: _Row = {}
    with (
        _effect_lookup(effects, effect_backend, effect_info, decoder_device) as lookup,
        (
            ThreadPoolExecutor(
                max_workers=decoder_workers, thread_name_prefix="surgery-decode"
            )
            if decoder_workers > 1 or decoder_pipeline or decoder_devices is not None
            else nullcontext()
        ) as decoder_pool,
        (
            ThreadPoolExecutor(sampling_workers, thread_name_prefix="surgery-sample")
            if sampling_workers > 1
            else nullcontext()
        ) as sampling_pool,
        _device_group(
            decoder_devices,
            directed_graph,
            layout.models[0][0] if decoder_devices else None,
            window,
            commit,
            decoder_pool,
            decoder_workers,
            decoder_pipeline,
        ) as group,
    ):
        layout.group = group
        layout.decoder_pool = decoder_pool
        if not strata and exact[0]:
            strata.append(run_order(0, budgets[0], None))
        allocation: list[_Row] = []
        if adaptive and target_width is None:
            allocation = _plan_allocation(
                budgets,
                exact,
                eight_active,
                alpha,
                lambda k, n, extra: run_order(k, n, extra, pilot=True),
            )
        pilot_shots = sum(r["pilot_shots"] for r in allocation)
        assigned: dict[int, int] = {}
        eight_count = None
        for row in allocation:
            k = row["order"]
            assigned[k] = assigned.get(k, 0) + row["shots"]
            if row["subgroup"] == "length_eight":
                eight_count = row["shots"]

        first_stage = 0
        if target_width is not None and sampled:
            first_stage = 1
            count = min(2048, max(1, pool // (16 * sampled)))
            if eight_active:
                eight_count = count
            assigned = {
                k: count * (2 if k == 4 and eight_active else 1)
                for k in range(len(budgets))
                if not exact[k]
            }
            # Spend a final partial group here when no further full look fits.
            if pool - count * sampled < sampled:
                assigned[min(assigned)] += pool - count * sampled
        # Only fixed budgets are known before the first observation.
        # Each lane executes its own queue in order, so it can cross a subgroup
        # boundary while another lane is still processing the previous group.
        if (
            not adaptive
            and target_width is None
            and device_samplers
            and group is not None
            and group.pipeline
            and group.width > 1
        ):
            reference = strata[0]["conditional_rate"]
            for order, law in ((4, four), (5, five), (6, six)):
                if law is None:
                    continue
                groups = _directed_groups(law, reference, budgets[order], None)
                for i, (_, shots, _) in enumerate(groups):
                    if shots:
                        key = (order, i)
                        queued[key] = group.submit_device(
                            device_samplers,
                            shots,
                            batch_shots,
                            seed,
                            key,
                            int(reference),
                        )
        for k in range(len(strata), len(budgets)):
            budget = budgets[k]
            if 1 <= k <= certified:
                # A corrected trajectory has the same output as the zero-fault
                # reference, which may itself disagree with the user's expectation.
                rate = strata[0]["conditional_rate"]
                mass = masses[k]
                strata.append(
                    dict(
                        order=k,
                        mass=mass,
                        shots=0,
                        failures=0,
                        exact=True,
                        certified_patterns=sizes[k],
                        packed_effects=False,
                        conditional_rate=rate,
                        conditional_lower=rate,
                        conditional_upper=rate,
                        contribution=mass * rate,
                        lower=mass * rate,
                        upper=mass * rate,
                    )
                )
                continue
            strata.append(
                run_order(k, assigned.get(k, budget), eight_count, stage=first_stage)
            )
        sequential = {}
        if target_width is not None:
            sequential = _stages(
                strata,
                pool,
                tail,
                alpha,
                target_width,
                lambda k, n, extra, stage: run_order(k, n, extra, stage=stage),
                tilted=tilted,
                checkpoint=saved,
            )
            if saved is not None and saved.extra:
                pool += saved.extra
                sequential["extra_shots"] = saved.extra
    device_info = group.summary(device_samplers) if group is not None else {}
    if layout.accelerators is not None:
        device_info = dict(
            decoder_device=decoder_device,
            **({"decoder_pipeline": True} if decoder_pipeline else {}),
            decoder_records=sum(m.records for m in layout.accelerators.values()),
            decoder_fallback_records=sum(
                m.fallback for m in layout.accelerators.values()
            ),
        )
        if effect_info or (wide is not None and device_sampler is not None):
            effect_info.update(
                device_counted_records=sum(
                    m.device_counted for m in layout.accelerators.values()
                ),
                resident_detector_records=sum(
                    m.resident for m in layout.accelerators.values()
                ),
                resident_retry_records=sum(
                    m.resident_retries for m in layout.accelerators.values()
                ),
            )
    if device_sampler is not None or device_samplers:
        if sampling_kernel == "triton":
            device_info["sampling_kernel"] = sampling_kernel
        device_info.update(
            sampling_device="cuda",
            sampling_stream=(
                "torch-cuda-batch-v1" if device_samplers else "torch-cuda-group-v1"
            ),
            sampling_records=(
                device_sampler.records
                if device_sampler is not None
                else sum(s.records for s in device_samplers.values())
            ),
        )
    if layout.route is not None:
        device_info.update(
            decoder_device=decoder_device,
            decoder_auto_reason=layout.route.reason,
            decoder_auto_cpu_records=layout.route.cpu_rows,
        )
    return dict(
        **(
            {"sampling_workers": sampling_workers, "sampling_stream": _STREAM}
            if sampling_workers
            else {}
        ),
        **device_info,
        **effect_info,
        strata=strata,
        **(
            {
                "adaptive": bool(allocation),
                "allocation": allocation,
                "pilot_shots": pilot_shots,
            }
            if adaptive and target_width is None
            else {}
        ),
        **sequential,
        **(
            {
                "cutoff": dict(
                    initial=initial,
                    final=len(masses) - 1,
                    initial_tail=initial_tail,
                    sampled_budget=pool,
                )
            }
            if auto_extend
            else {}
        ),
        **({"conditional_four": conditional_four} if direct_refine else {}),
        **(
            {
                "paired_four": four is not None
                and isinstance(four.support, _Anchor)
                and four.support.paired
            }
            if pair_refine
            else {}
        ),
        **(
            {"refine_four": four is not None and isinstance(four.support, _Anchor)}
            if refine_four
            else {}
        ),
        **(
            {
                "bound_eight": four is not None
                and four.eight is not None
                and four.eight.residual is not None
            }
            if bound_eight
            else {}
        ),
        **(
            {"directed_six": six is not None or (wide is not None and leading == 6)}
            if direct_six
            else {}
        ),
        **(
            {"directed_five": five is not None or (wide is not None and leading == 5)}
            if direct_five
            else {}
        ),
        **(
            {"bound_four": four is not None and four.support is not None}
            if bound_four
            else {}
        ),
        **({"split_eight": eight_active} if split_eight else {}),
        **({"directed_four": four is not None} if direct_four else {}),
        **({"triple_certificate": certificate} if certify_triples else {}),
        mechanisms=len(ids),
        lanes=len(layout.models),
        tail_mass=tail,
        covered_failure_rate=math.fsum(x["contribution"] for x in strata),
        lower=min(1.0, math.fsum(x["lower"] for x in strata)),
        upper=min(1.0, math.fsum([tail, *(x["upper"] for x in strata)])),
        total_shots=pilot_shots + sum(x["shots"] for x in strata),
        shots_by_order=list(shots_by_order),
        confidence=confidence,
        stratum_confidence=1 - alpha if sampled else None,
        seed=seed,
        noise=noise,
        distance=plan["distance"],
        expected=expected,
        matching_backend=matching_backend,
        **({"decoder_workers": decoder_workers} if decoder_workers > 1 else {}),
        window=window,
        commit=commit,
        batch_shots=batch_shots,
    )
