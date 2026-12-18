"""Manage compilation of static surgery VM plans."""

from __future__ import annotations

import os
from pathlib import Path

from flagquantum.qec._surgery._types import _Row
from flagquantum.qec._surgery.accelerators.device_sampling import (
    _proof_sampling_tables,
    _sampling_tables,
)
from flagquantum.qec._surgery.cache import cache_state, eight_disk, graph_cache
from flagquantum.qec._surgery.cache.eight_cache import _proofs
from flagquantum.qec._surgery.cache.pair_cache import _decision_tables, _pair_tables
from flagquantum.qec._surgery.cache.preparation import _preparations
from flagquantum.qec._surgery.decoding.probe import _programs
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
