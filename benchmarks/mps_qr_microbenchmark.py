#!/usr/bin/env python3
"""Microbenchmark MPS QR grouping strategies on CUDA.

The measured shapes are the exact exact-QR matrix shapes observed in the 12q
prebuilt pure-forward profile.  This benchmark is diagnostic evidence only; it
does not change the production factorization route or claim distributed
scalability.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

SCHEMA = "flagquantum.benchmark.mps_qr_microbenchmark.v1"
PROFILE_SHAPES = (
    (2, 8),
    (8, 2),
    (4, 16),
    (16, 4),
    (8, 32),
    (32, 8),
    (16, 64),
    (64, 16),
    (64, 64),
    (32, 128),
    (128, 32),
)
PROFILE_BUCKET_SHAPES = (
    (2, 2),
    (4, 4),
    (8, 8),
    (16, 16),
    (32, 32),
)
ALL_PROFILE_SHAPES = PROFILE_SHAPES + PROFILE_BUCKET_SHAPES
MIXED_GROUPS = {
    "wide_bond_ladder": ((2, 8), (4, 16), (8, 32), (16, 64), (32, 128)),
    "tall_bond_ladder": ((8, 2), (16, 4), (32, 8), (64, 16), (128, 32)),
    "mixed_orientations": (
        (2, 8),
        (8, 2),
        (4, 16),
        (16, 4),
        (8, 32),
        (32, 8),
    ),
    "saturated_mixed": ((64, 64), (32, 128), (128, 32)),
}


def _source_snapshot() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain=v1"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"source_commit": None, "source_tree_dirty": None}
    return {"source_commit": commit, "source_tree_dirty": bool(status.strip())}


def _summary(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(float(value) for value in values)
    return {
        "min": ordered[0],
        "median": statistics.median(ordered),
        "p90": ordered[min(len(ordered) - 1, max(0, int(0.9 * len(ordered)) - 1))],
        "max": ordered[-1],
    }


def _measure(
    operation: Callable[[], Any],
    *,
    warmups: int,
    samples: int,
) -> dict[str, Any]:
    for _ in range(warmups):
        operation()
        torch.cuda.synchronize()

    gpu_ms: list[float] = []
    wall_ms: list[float] = []
    enqueue_ms: list[float] = []
    peaks: list[int] = []
    for _ in range(samples):
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        t0 = time.perf_counter()
        result = operation()
        t_enqueued = time.perf_counter()
        end.record()
        end.synchronize()
        t1 = time.perf_counter()
        del result
        gpu_ms.append(float(start.elapsed_time(end)))
        wall_ms.append((t1 - t0) * 1e3)
        enqueue_ms.append((t_enqueued - t0) * 1e3)
        peaks.append(int(torch.cuda.max_memory_allocated()))
    return {
        "gpu_ms": _summary(gpu_ms),
        "wall_ms": _summary(wall_ms),
        "host_enqueue_ms": _summary(enqueue_ms),
        "peak_allocated_memory_bytes": max(peaks),
    }


def _make_matrix(rows: int, columns: int, *, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    real = torch.randn(
        (1, rows, columns),
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    )
    imag = torch.randn(
        (1, rows, columns),
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    )
    return torch.complex(real, imag)


def _relative_reconstruction_error(
    matrix: torch.Tensor,
    q: torch.Tensor,
    r: torch.Tensor,
) -> float:
    reconstructed = q @ r
    denominator = torch.linalg.vector_norm(matrix)
    return float(
        torch.linalg.vector_norm(reconstructed - matrix) / denominator
    )


def _orthogonality_error(q: torch.Tensor) -> float:
    rank = int(q.shape[-1])
    identity = torch.eye(rank, dtype=q.dtype, device=q.device).expand(
        *q.shape[:-2], rank, rank
    )
    gram = q.mH @ q
    return float(torch.linalg.vector_norm(gram - identity) / rank**0.5)


def _identity_gauge(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch, rows, columns = matrix.shape
    rank = min(rows, columns)
    if rows <= columns:
        eye = torch.eye(rows, dtype=matrix.dtype, device=matrix.device).expand(
            batch, rows, rows
        )
        return (
            eye.reshape(batch, rows // 2, 2, rows),
            matrix.reshape(batch, rank, 2, columns // 2),
        )
    eye = torch.eye(columns, dtype=matrix.dtype, device=matrix.device).expand(
        batch, columns, columns
    )
    return (
        matrix.reshape(batch, rows // 2, 2, rank),
        eye.reshape(batch, rank, 2, columns // 2),
    )


def _padded_qr(
    matrices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, _, rows, columns = matrices.shape
    padded_rows = max(rows, columns)
    padded_columns = padded_rows
    padded = F.pad(
        matrices,
        (0, padded_columns - columns, 0, padded_rows - rows),
    )
    q, r = torch.linalg.qr(padded, mode="reduced")
    rank = min(rows, columns)
    return q[:, :, :rows, :rank], r[:, :, :rank, :columns]


def _validate_shape(rows: int, columns: int, *, seed: int) -> dict[str, float]:
    matrix = _make_matrix(rows, columns, seed=seed)
    q, r = torch.linalg.qr(matrix, mode="reduced")
    direct_error = _relative_reconstruction_error(matrix, q, r)
    direct_orthogonality = _orthogonality_error(q)

    stacked = matrix.unsqueeze(0)
    q_pad, r_pad = _padded_qr(stacked)
    pad_error = _relative_reconstruction_error(matrix, q_pad[0], r_pad[0])
    pad_orthogonality = _orthogonality_error(q_pad[0])

    identity_left, identity_right = _identity_gauge(matrix)
    identity_matrix = identity_left.reshape(1, rows, -1)
    identity_matrix_other = identity_right.reshape(1, -1, columns)
    identity_error = _relative_reconstruction_error(
        matrix, identity_matrix, identity_matrix_other
    )
    return {
        "direct_qr_relative_reconstruction_error": direct_error,
        "direct_qr_orthogonality_error": direct_orthogonality,
        "padded_qr_relative_reconstruction_error": pad_error,
        "padded_qr_orthogonality_error": pad_orthogonality,
        "identity_gauge_relative_reconstruction_error": identity_error,
    }


def _benchmark_shape(
    rows: int,
    columns: int,
    *,
    batch_sizes: Sequence[int],
    warmups: int,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    single = _make_matrix(rows, columns, seed=seed)
    padded_rows = max(rows, columns)
    records: dict[str, dict[str, Any]] = {
        "single_sync": _measure(
            lambda: torch.linalg.qr(single, mode="reduced"),
            warmups=warmups,
            samples=samples,
        ),
    }
    for count in batch_sizes:
        bank = torch.cat(
            [
                _make_matrix(rows, columns, seed=seed + index + 1)
                for index in range(count)
            ],
            dim=0,
        )
        batched = bank.unsqueeze(1)
        records[f"sequential_{count}"] = _measure(
            lambda bank=bank: [
                torch.linalg.qr(bank[index], mode="reduced")
                for index in range(count)
            ],
            warmups=warmups,
            samples=samples,
        )
        records[f"batched_{count}"] = _measure(
            lambda batched=batched: torch.linalg.qr(batched, mode="reduced"),
            warmups=warmups,
            samples=samples,
        )
        records[f"padded_batched_{count}"] = _measure(
            lambda batched=batched: _padded_qr(batched),
            warmups=warmups,
            samples=samples,
        )
        records[f"identity_gauge_{count}"] = _measure(
            lambda bank=bank: [
                _identity_gauge(bank[index : index + 1])
                for index in range(count)
            ],
            warmups=warmups,
            samples=samples,
        )
    return {
        "rows": rows,
        "columns": columns,
        "padded_rows": padded_rows,
        "padded_columns": padded_rows,
        "validation": _validate_shape(rows, columns, seed=seed),
        "cases": records,
    }


def _benchmark_mixed_group(
    name: str,
    shapes: Sequence[tuple[int, int]],
    *,
    warmups: int,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    matrices = [
        _make_matrix(rows, columns, seed=seed + index + 1)
        for index, (rows, columns) in enumerate(shapes)
    ]
    padded_rows = max(max(rows, columns) for rows, columns in shapes)
    padded_columns = padded_rows
    padded_items = []
    for matrix, (rows, columns) in zip(matrices, shapes, strict=True):
        padded_items.append(
            F.pad(
                matrix,
                (
                    0,
                    padded_columns - columns,
                    0,
                    padded_rows - rows,
                ),
            )
        )
    padded_batch = torch.stack(padded_items, dim=0)

    def sequential() -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            torch.linalg.qr(matrix, mode="reduced") for matrix in matrices
        ]

    results = {
        "sequential": _measure(
            sequential,
            warmups=warmups,
            samples=samples,
        ),
        "padded_batched": _measure(
            lambda: _padded_qr(padded_batch),
            warmups=warmups,
            samples=samples,
        ),
        "identity_gauge": _measure(
            lambda: [_identity_gauge(matrix) for matrix in matrices],
            warmups=warmups,
            samples=samples,
        ),
    }
    sequential_median = results["sequential"]["gpu_ms"]["median"]
    padded_median = results["padded_batched"]["gpu_ms"]["median"]
    identity_median = results["identity_gauge"]["gpu_ms"]["median"]
    return {
        "shapes": [list(shape) for shape in shapes],
        "padded_rows": padded_rows,
        "padded_columns": padded_columns,
        "results": results,
        "padded_gpu_speedup_vs_sequential": (
            sequential_median / padded_median
            if padded_median > 0.0
            else None
        ),
        "identity_gpu_speedup_vs_sequential": (
            sequential_median / identity_median
            if identity_median > 0.0
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=(2, 4, 8, 16, 32),
    )
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=15)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    shapes = []
    for index, (rows, columns) in enumerate(ALL_PROFILE_SHAPES):
        shapes.append(
            _benchmark_shape(
                rows,
                columns,
                batch_sizes=args.batch_sizes,
                warmups=args.warmups,
                samples=args.samples,
                seed=7000 + index * 100,
            )
        )
    mixed_groups = {
        name: _benchmark_mixed_group(
            name,
            group_shapes,
            warmups=args.warmups,
            samples=args.samples,
            seed=9000 + index * 100,
        )
        for index, (name, group_shapes) in enumerate(MIXED_GROUPS.items())
    }
    payload = {
        "schema": SCHEMA,
        "dtype": "complex64",
        "device": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "batch_sizes": list(args.batch_sizes),
        "warmups": args.warmups,
        "samples": args.samples,
        **_source_snapshot(),
        "profile_single_shapes": [list(shape) for shape in PROFILE_SHAPES],
        "profile_bucket_shapes": [list(shape) for shape in PROFILE_BUCKET_SHAPES],
        "shapes": shapes,
        "mixed_groups": mixed_groups,
        "performance_claim_allowed": False,
        "scalability_claim_allowed": False,
        "training_claim_allowed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "shape_count": len(shapes),
                "mixed_group_count": len(mixed_groups),
            }
        )
    )


if __name__ == "__main__":
    main()
