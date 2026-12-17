"""Budgeted fault-count strata for branch-free surgery executions."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Hashable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.accelerators.effect_lookup import _effect_lookup
from flagquantum.qec._surgery.accelerators.multi_device import _device_group
from flagquantum.qec._surgery.cache.graph_cache import _NativeGraph
from flagquantum.qec._surgery.cache.preparation import _prepare
from flagquantum.qec._surgery.certification.fifth_order import _build_five, _Five
from flagquantum.qec._surgery.certification.four_anchor import _Anchor
from flagquantum.qec._surgery.certification.fourth_order import _build_four, _Four
from flagquantum.qec._surgery.certification.sixth_order import _Six
from flagquantum.qec._surgery.certification.triples import _certify
from flagquantum.qec._surgery.decoding.probe import _Program
from flagquantum.qec._surgery.estimation.config import _Options
from flagquantum.qec._surgery.estimation.orders import _Orders
from flagquantum.qec._surgery.estimation.records import _Laws, _Problem
from flagquantum.qec._surgery.estimation.replay import _Layout
from flagquantum.qec._surgery.estimation.report import _report
from flagquantum.qec._surgery.estimation.resources import (
    _configure_decoder,
    _resume,
    _samplers,
)
from flagquantum.qec._surgery.planning.schedule import _emit_instructions
from flagquantum.qec._surgery.sampling.wide_sampling import (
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


def _prepare_problem(plan: _Row, options: _Options) -> tuple[_Problem, _Options]:
    import stim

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
    layout = _Layout(
        plan,
        2,
        options.seed,
        options.noise,
        options.window,
        options.commit,
        True,
        faults=(),
        trace=False,
    )
    layout.matching_backend = options.matching_backend
    layout.ideal = stim.Circuit()
    layout.lane_programs = []
    layout.replay_caches = {}
    for event in events:
        layout.dispatch(event)
    layout._finish_plan()

    reuse_lane = (
        options.direct_four and layout.n == 1 and len(layout.lane_programs) == 1
    )
    p = layout.prepare_models(reuse_lane)
    ids = np.flatnonzero(p)
    budgets = options.shots_by_order[: len(ids) + 1]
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
    target_width = options.target_width
    if options.auto_extend and target_width is not None:
        if options.sampling_device == "cuda":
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
                options = replace(
                    options, direct_five=True, bound_four=True, split_eight=True
                )
        elif tail > target_width:
            # At most three positive orders can cost zero via the certificate.
            limit = min(len(ids), cap - 1 + (3 if options.certify_triples else 0))
            masses, tail = _extend_cutoff(p[ids], initial, target_width, limit)
    added = len(masses) - len(budgets)
    # A placeholder reserves one draw for each new order. It never
    # increases the replay cap, even when a singleton is enumerated.
    budgets += (1,) * added
    checked = [i for i, x in enumerate(options.expected) if x != "*"]
    target = np.array([int(options.expected[i]) for i in checked], dtype=np.uint8)
    sim = stim.TableauSimulator(seed=options.seed)
    sim.set_num_qubits(layout.n)
    sim.do(layout.ideal)
    signs = np.array([sim.peek_z(i) for i in checked])
    certain = bool(signs.all())
    layout.ideal.append("M", checked)
    sizes = [math.comb(len(ids), k) for k in range(len(masses))]
    exact = [
        certain and size <= budget for size, budget in zip(sizes, budgets, strict=True)
    ]

    return (
        _Problem(
            layout=layout,
            events=events,
            p=p,
            ids=ids,
            budgets=budgets,
            initial=initial,
            cap=cap,
            masses=masses,
            tail=tail,
            initial_tail=initial_tail,
            added=added,
            checked=checked,
            target=target,
            signs=signs,
            certain=certain,
            sizes=sizes,
            exact=exact,
        ),
        options,
    )


def _certify_orders(
    problem: _Problem, options: _Options
) -> tuple[Hashable | None, _Row | None, int]:
    # A compiled program fixes its circuit and graph. Only cache directed
    # single-lane inputs, never per-run samples, mutable reports or matchers.
    preparation_key = None
    if (
        options.direct_four
        and problem.certain
        and len(problem.budgets) > 4
        and not problem.exact[4]
        and problem.layout.n == 1
        and len(problem.layout.models) == 1
    ):
        preparation_key = (
            problem.layout.models[0][0].preparation_token,
            options.matching_backend,
            options.window,
            options.commit,
            hashlib.sha256(problem.p.tobytes()).digest(),
        )
    certificate = None
    if options.certify_triples:
        if not problem.certain or len(problem.budgets) < 4:
            certificate = dict(
                certified=False,
                reason="requires deterministic checked output and a nonempty third order",
            )
        elif preparation_key is not None:
            certificate = deepcopy(
                _prepare(
                    ("certificate", preparation_key),
                    lambda: _certify(
                        problem.layout.models,
                        len(problem.ids),
                        options.window,
                        options.commit,
                    ),
                )
            )
        else:
            certificate = _certify(
                problem.layout.models, len(problem.ids), options.window, options.commit
            )
    proved = bool(certificate and certificate["certified"])
    certified = 3 if proved else 0
    # The higher-order laws use fixed budgets. Sequential checkpoints and
    # adaptive allocation retain their existing partitions and accounting.
    if (
        proved
        and certificate is not None
        and preparation_key is not None
        and options.direct_five
        and not options.adaptive
        and options.target_width is None
        and options.decoder_devices is None
        and problem.layout.models[0][1].num_observables == 2
    ):
        maximum = min(len(problem.budgets) - 1, 5 if options.direct_six else 4)
        certified = _certified_order(cast(list[_Row], certificate["lanes"])[0], maximum)
        if certified > 3:
            certificate["corrected_through"] = certified
    if certified:
        problem.exact[1 : certified + 1] = [True] * certified

    return preparation_key, certificate, certified


def _sample_budget(problem: _Problem, proved: bool) -> int:
    pool = sum(
        problem.budgets[k] for k in range(problem.initial + 1) if not problem.exact[k]
    )
    if problem.added:
        # An added singleton costs one replay, a certified row costs none.
        pool -= sum(
            problem.sizes[k]
            for k in range(problem.initial + 1, len(problem.budgets))
            if problem.exact[k] and not (proved and 1 <= k <= 3)
        )
        # Preserve the original effective budget when possible. If it
        # cannot fund one draw per order, release unused exact budgets.
        if pool < problem.exact.count(False):
            pool = problem.cap - sum(
                size
                for k, size in enumerate(problem.sizes)
                if problem.exact[k] and not (proved and 1 <= k <= 3)
            )
        if pool < problem.exact.count(False):
            raise ValueError("auto_extend requires more shots for the expanded orders")

    return pool


def _partition(
    problem: _Problem,
    options: _Options,
    preparation_key: Hashable | None,
    certificate: _Row | None,
    certified: int,
    pool: int,
) -> _Laws:
    proved = certified >= 3
    partition_key = None
    four = five = None
    directed_graph = None
    effects = None
    if preparation_key is not None and proved:
        program, model = problem.layout.models[0]
        directed_graph = (
            program.graph.materialize()
            if isinstance(program.graph, _NativeGraph)
            else program.graph
        )
        split = (
            options.split_eight
            and (problem.budgets[4] >= 2 or problem.added > 0)
            and pool > problem.exact.count(False)
        )
        include_five = (
            options.direct_five and len(problem.budgets) > 5 and not problem.exact[5]
        )
        assert certificate is not None
        lanes = cast(list[_Row], certificate["lanes"])
        windows = lanes[0]["windows"]

        def build_partition() -> tuple[_Bits | None, _Four | None, _Five | None]:
            table = _effects(problem.layout.models, len(problem.p))
            if table is None:
                return None, None, None
            law = _build_four(
                directed_graph,
                model,
                problem.p,
                windows,
                split,
                options.bound_four,
                options.refine_four,
            )
            lifted = (
                _build_five(law, problem.p)
                if include_five and law is not None
                else None
            )
            return table, law, lifted

        # Cache only the base law. The independent proof cache controls
        # publication, retries and invalidation of residual selections.
        partition_key = (
            "partition",
            preparation_key,
            split,
            options.bound_four,
            options.refine_four,
            include_five,
        )
        effects, four, five = _prepare(partition_key, build_partition)
        if options.bound_eight and four is not None:
            refined = four.with_eight_proof(directed_graph, windows)
            if refined is not four:
                four = refined
                if five is not None:
                    five = five.with_eight_proof(four)
                elif include_five:
                    five = _build_five(four, problem.p)
    wide: _WideLaw | None = None
    leading = certified + 1
    if (
        certified > 3
        and leading < len(problem.budgets)
        and not problem.exact[leading]
        and (leading == 5 or options.direct_six)
        and effects is not None
        and directed_graph is not None
    ):
        wide = _prepare(
            ("leading", preparation_key, leading),
            lambda: _build_wide(directed_graph, model, problem.p, leading),
        )
    six = None
    if (
        options.direct_six
        and len(problem.budgets) > 6
        and not problem.exact[6]
        and not (wide is not None and leading == 6)
    ):
        if five is None:
            raise ValueError("direct_six requires a certified fifth-order partition")
        six = _Six(five)
    if options.decoder_devices is not None and (
        four is None or problem.layout.models[0][1].num_observables != 2
    ):
        raise ValueError(
            "decoder_devices requires a certified single-lane directed partition"
        )
    if options.sampling_workers and four is None and wide is None:
        raise ValueError("sampling_workers requires a certified directed partition")
    conditional_four = (
        four is not None
        and isinstance(four.support, _Anchor)
        and four.support.direct is not None
    )

    return _Laws(
        four=four,
        five=five,
        six=six,
        wide=wide,
        leading=leading,
        conditional_four=conditional_four,
        directed_graph=directed_graph,
        partition_key=partition_key,
        effects=effects,
    )


def _estimate(plan: _Row, options: _Options) -> _Row:
    problem, options = _prepare_problem(plan, options)
    preparation_key, certificate, certified = _certify_orders(problem, options)
    proved = certified >= 3
    pool = _sample_budget(problem, proved)
    laws = _partition(problem, options, preparation_key, certificate, certified, pool)
    devices = _samplers(problem, options, laws, certified)
    eight_active = laws.four is not None and laws.four.eight is not None
    sampled = problem.exact.count(False) + int(eight_active)
    alpha = (1 - options.confidence) / max(1, sampled)
    log_empty = float(np.log1p(-problem.p).sum())

    effects = laws.effects
    if not proved and any(problem.exact[1:3]):
        effects = _effects(problem.layout.models, len(problem.p))

    saved = _resume(plan, options, problem, laws, proved, sampled, pool)
    options = _configure_decoder(problem, options, laws)
    # Directed rows, including pilot rows, need the actual zero-fault
    # reference because a static Pauli frame may change the readout.
    strata: list[_Row] = saved.strata if saved is not None else []
    effect_info: _Row = {}
    with (
        _effect_lookup(
            effects, options.effect_backend, effect_info, options.decoder_device
        ) as lookup,
        (
            ThreadPoolExecutor(
                max_workers=options.decoder_workers, thread_name_prefix="surgery-decode"
            )
            if options.decoder_workers > 1
            or options.decoder_pipeline
            or options.decoder_devices is not None
            else nullcontext()
        ) as decoder_pool,
        (
            ThreadPoolExecutor(
                options.sampling_workers, thread_name_prefix="surgery-sample"
            )
            if options.sampling_workers > 1
            else nullcontext()
        ) as sampling_pool,
        _device_group(
            options.decoder_devices,
            laws.directed_graph,
            problem.layout.models[0][0] if options.decoder_devices else None,
            options.window,
            options.commit,
            decoder_pool,
            options.decoder_workers,
            options.decoder_pipeline,
        ) as group,
    ):
        problem.layout.group = group
        problem.layout.decoder_pool = decoder_pool

        runner = _Orders(
            plan,
            options,
            problem,
            laws,
            devices,
            alpha,
            lookup,
            sampling_pool,
            strata,
            log_empty,
        )
        outcome = runner.evaluate(certified, pool, sampled, eight_active, saved, group)
    return _report(
        plan,
        options,
        problem,
        laws,
        devices,
        outcome,
        group,
        effect_info,
        certificate,
        alpha,
        sampled,
        eight_active,
    )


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

    options = _Options(
        expected=expected,
        noise=noise,
        shots_by_order=shots_by_order,
        certify_triples=certify_triples,
        direct_four=direct_four,
        split_eight=split_eight,
        bound_four=bound_four,
        refine_four=refine_four,
        bound_eight=bound_eight,
        direct_five=direct_five,
        direct_six=direct_six,
        adaptive=adaptive,
        target_width=target_width,
        checkpoint=checkpoint,
        extra_shots=extra_shots,
        auto_extend=auto_extend,
        tilted=tilted,
        batch_shots=batch_shots,
        seed=seed,
        confidence=confidence,
        matching_backend=matching_backend,
        decoder_workers=decoder_workers,
        decoder_device=decoder_device,
        decoder_pipeline=decoder_pipeline,
        sampling_kernel=sampling_kernel,
        sampling_device=sampling_device,
        sampling_workers=sampling_workers,
        decoder_devices=decoder_devices,
        effect_backend=effect_backend,
        window=window,
        commit=commit,
    )
    return _estimate(plan, options.validated(plan))
