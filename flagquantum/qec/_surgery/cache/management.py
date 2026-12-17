"""Manage compilation of static surgery VM plans."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.accelerators.device_sampling import (
    _proof_sampling_tables,
    _sampling_tables,
)
from flagquantum.qec._surgery.cache import cache_state, eight_disk, graph_cache
from flagquantum.qec._surgery.cache.eight_cache import _proofs
from flagquantum.qec._surgery.cache.pair_cache import _decision_tables, _pair_tables
from flagquantum.qec._surgery.cache.preparation import _preparations
from flagquantum.qec._surgery.decoding.probe import _Program, _programs
from flagquantum.qec._surgery.decoding.stream import _Stream
from flagquantum.qec._surgery.execution.continuous import _Continuous
from flagquantum.qec._surgery.execution.parallel import _Parallel
from flagquantum.qec._surgery.execution.vm import _Machine, _validate_decoder
from flagquantum.qec._surgery.planning.schedule import (
    _emit_instructions,
    validate_surgery_execution,
)
from flagquantum.version import __version__


def _usage(root: Path | None, layer: str, suffix: str) -> _Row:
    records = eight_disk if layer == eight_disk._LAYER else graph_cache
    files = size = 0
    if root:
        folder = root / ("surgery-" + layer)
        if not folder.is_symlink():
            for slot in range(records._SLOTS):
                path = folder / f"{slot:02x}.{suffix}"
                try:
                    if path.is_file() and not path.is_symlink():
                        size += path.stat().st_size
                        files += 1
                except OSError:
                    continue
    return dict(
        cache_state.stats(layer),
        files=files,
        bytes=size,
        slots=records._SLOTS,
        max_file_bytes=records._MAX_BYTES,
    )


def surgery_cache_info() -> _Row:
    """Return process lookup statistics and physical cache occupancy.

    Returns:
        JSON-ready counts, capacity limits and hit fractions. Waiters are
        separate from lookups. An unused layer has a null hit fraction.
        The accelerator_tables layer counts retained pair and plan tensor bytes.
        The decision_tables layer counts stream-local native decision tables.
        The sampling_tables layer counts retained CUDA sampling tensor bytes.
        The proof_sampling_tables layer counts CUDA tables with eight-edge proofs.
        The preparations layer counts host certificate and directed law storage.
        The eight_proofs layer counts retained projection and CDF bytes.
        The eight_proofs_disk layer reports persistent projection slots.
    """
    root = cache_state.directory()
    with _programs.lock:
        memory = dict(
            cache_state.stats("memory"),
            policy="greedy_dual_size_frequency",
            evictions=_programs.evictions,
            entries=len(_programs.entries),
            limit=_programs.limit,
            units=_programs.retained,
            budget=_programs.budget,
            pending=len(_programs.pending),
        )
    return dict(
        version=__version__,
        memory=memory,
        accelerator_tables=_pair_tables.info(),
        decision_tables=_decision_tables.info(),
        preparations=_preparations.info(),
        sampling_tables=_sampling_tables.info(),
        proof_sampling_tables=_proof_sampling_tables.info(),
        eight_proofs=_proofs.info(),
        eight_proofs_disk=_usage(root, eight_disk._LAYER, "fqe"),
        directory=str(root) if root else None,
        process_locking=root is not None and os.name == "posix",
        wait_seconds=cache_state.wait_seconds(),
        graphs=_usage(root, "graphs", "fqg"),
        templates=_usage(root, "templates", "fqt"),
    )


def invalidate_surgery_cache(*, version: str) -> _Row:
    """Retire a release's cache generation without deleting disk records.

    Args:
        version: Exact FlagQuantum package version to invalidate.

    Returns:
        Version, total released local programs, accelerator tables, preparations and certificates,
        and disk rotation status.

    Raises:
        ValueError: The version is empty or malformed.
        OSError: The configured directory cannot publish a new generation.
    """
    if not isinstance(version, str) or not version or version.strip() != version:
        raise ValueError("expected a package version")
    root = cache_state.directory()
    if root:
        cache_state.rotate(root, version)
    released = 0
    if version == __version__:
        released = (
            _programs.clear()
            + _proofs.clear()
            + _pair_tables.clear()
            + _decision_tables.clear()
            + _preparations.clear()
            + _sampling_tables.clear()
            + _proof_sampling_tables.clear()
        )
    return dict(version=version, released=released, disk_rotated=root is not None)


def prune_surgery_cache(*, version: str = __version__, dry_run: bool = False) -> _Row:
    """Reclaim verified disk slots retired by version invalidation.

    Args:
        version: Exact FlagQuantum release to inspect.
        dry_run: Count eligible records without removing them.

    Returns:
        Eligible files and bytes by layer and totals actually removed.
        A disabled disk cache returns zero counts.

    Raises:
        ValueError: Invalid version or preview flag.
        OSError: Directory locking, generation verification or removal failed.
        NotImplementedError: Disk pruning requires POSIX directory locks.
    """
    if not isinstance(version, str) or not version or version.strip() != version:
        raise ValueError("expected a package version")
    if type(dry_run) is not bool:
        raise ValueError("dry_run must be boolean")
    root = cache_state.directory()
    result: _Row = dict(version=version, dry_run=dry_run, removed=0, reclaimed_bytes=0)
    for layer, suffix, records in (
        ("graphs", "fqg", graph_cache),
        ("templates", "fqt", graph_cache),
        (eight_disk._LAYER, "fqe", eight_disk),
    ):
        counts = result[layer] = dict(files=0, bytes=0)
        if root is None:
            continue
        folder = root / ("surgery-" + layer)
        if folder.is_symlink() or not folder.is_dir():
            continue
        if os.name != "posix":
            raise NotImplementedError("pruning requires POSIX directory locks")
        with cache_state.publication_lock(folder):
            token = cache_state.generation(root, version, strict=True)
            if not token:
                continue
            current = cache_state.tag(version, token)
            for slot in range(records._SLOTS):
                path = folder / f"{slot:02x}.{suffix}"
                record = records._record(path)
                if record is None:
                    continue
                key, payload, tag = record
                if (
                    key[0] % records._SLOTS != slot
                    or tag[:32] != current[:32]
                    or tag == current
                ):
                    continue
                size = 64 + len(payload) + len(tag)
                counts["files"] += 1
                counts["bytes"] += size
                if not dry_run:
                    path.unlink()
                    result["removed"] += 1
                    result["reclaimed_bytes"] += size
    return result


class _Planner(_Machine):
    """Use two symbolic rows to visit both outcomes of guarded Y surgery."""

    def _feedback(self, e: _Row, ctx: _Row) -> None:
        ctx[e["output"]] = self.rows[:1]
        ctx["ready"][e["output"]] = e["end"]

    def _read(self, e: _Row, ctx: _Row, q: int) -> None:
        pass

    def _syndrome(self, e: _Row, ctx: _Row) -> None:
        if e["stage"] in ("rotate", "prepare"):
            self._gate_program(e)

    def _finish_plan(self) -> None:
        self.counts["requests"] = len(self.programs)

    def _warm(self, program: _Program) -> None:
        self.counts["requests"] += 1
        if program.backend == "fused":
            _ = program.frame_plan
        idle = program.idle
        if idle is None:
            return
        try:
            native = idle.pop()
        except IndexError:
            native = None
        decoder = _Stream(
            program.graph,
            1,
            self.window,
            self.commit,
            cache=program.cache.fork(native),
            backend="native",
        )
        hits, builds = decoder.prewarm(program.detector_widths)
        self.counts["window_hits"] += hits
        self.counts["window_builds"] += builds
        state = decoder.cache.local
        if state.native is not None:
            idle.append(state.native)
            state.native = None


class _SerialPlan(_Continuous, _Planner):
    def _run(self, events: list[_Row], ctx: _Row, wire: int | None = None) -> None:
        if events and len(ctx["rows"]):
            self._warm(self._compile(events, wire, self.n))

    def _finish_plan(self) -> None:
        self._run(self.pending, dict(rows=self.rows))


class _LanePlan(_Parallel, _Planner):
    def _enqueue(
        self, local: list[_Row], wires: tuple[int, ...], rows: Any, inject: bool
    ) -> None:
        self._warm(self._compile(local, 0 if inject else None, len(wires)))

    def _read(self, e: _Row, ctx: _Row, q: int) -> None:
        ctx.pop("injection", None)

    def _finish_plan(self) -> None:
        self._flush_lanes()


def precompile_surgery(
    plan: _Row,
    *,
    mode: str = "statevector",
    noise: float = 0.0,
    matching_backend: str = "pymatching",
    window: int = 9,
    commit: int = 3,
) -> _Row:
    """Compile static VM histories without sampling or advancing a decoder.

    Args:
        plan: Validated surgery execution plan.
        mode: VM execution mode. Control mode needs no programs.
        noise: Physical noise used during circuit generation.
        matching_backend: VM matching implementation.
        window: Decoder window in rounds.
        commit: Number of committed rounds per window.

    Returns:
        Program request count and native window reuse and build counts.
        Retention is subject to the normal VM cache limits.
    """
    validate_surgery_execution(plan)
    _validate_decoder(plan, mode, matching_backend, 1, 0, window, commit, noise)
    result = dict(
        mode=mode,
        matching_backend=matching_backend,
        requests=0,
        window_hits=0,
        window_builds=0,
    )
    if mode == "control":
        return result
    engine: type[_Planner] = _Planner
    if mode in ("parallel", "hybrid") or (
        mode == "continuous" and plan["peak_parallel"] > 1
    ):
        engine = _LanePlan
    elif mode == "continuous":
        engine = _SerialPlan
    machine = engine(plan, 2, 0, noise, window, commit, True, faults=(), trace=False)
    machine.matching_backend = matching_backend
    for event in _emit_instructions(plan):
        machine.dispatch(event)
    machine._finish_plan()
    for name in ("requests", "window_hits", "window_builds"):
        result[name] = machine.counts[name]
    return result
