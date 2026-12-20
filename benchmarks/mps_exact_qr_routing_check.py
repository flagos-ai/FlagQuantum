#!/usr/bin/env python3
"""Validate exact-QR bucket routing and numerics on CUDA."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from flagquantum.simulation.mps.factorization import (  # noqa: E402
    _should_batch_exact_qr,
    _split_pair_matrix_bucket,
    mps_svd_fallback_stats,
)
from flagquantum.simulation.mps.models import MPSConfig  # noqa: E402

SCHEMA = "flagquantum.mps_exact_qr_routing_check.v1"

ROUTE_CASES = (
    (8, 8, 1, True, False),
    (8, 8, 2, True, True),
    (16, 16, 1, True, False),
    (16, 16, 2, True, False),
    (16, 16, 3, True, True),
    (32, 32, 5, True, False),
    (32, 32, 6, True, True),
    (64, 64, 15, True, False),
    (64, 64, 16, True, True),
    (128, 128, 1, True, True),
    (32, 32, 1, False, True),
)

SPLIT_CASES = (
    (16, 16, 2, 1, False),
    (16, 16, 1, 3, True),
    (32, 32, 2, 1, False),
    (32, 32, 2, 2, False),
    (32, 32, 1, 6, True),
    (64, 64, 2, 3, False),
    (64, 64, 2, 8, True),
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _environment() -> dict[str, Any]:
    repo = _REPO_ROOT
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain=v1"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None
        status = ""
    return {
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "source_commit": commit,
        "source_tree_dirty": bool(status.strip()),
        "torch": torch.__version__,
    }


def _make_matrices(
    bonds: int,
    batch: int,
    rows: int,
    columns: int,
    *,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    real = torch.randn(
        (bonds, batch, rows, columns),
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    )
    imag = torch.randn(
        (bonds, batch, rows, columns),
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    )
    return torch.complex(real, imag)


def _relative_error(matrix: torch.Tensor, result: tuple[torch.Tensor, torch.Tensor, Any]) -> float:
    left, right, _ = result
    batch, rows, columns = matrix.shape
    left_matrix = left.reshape(batch, rows, -1)
    right_matrix = right.reshape(batch, -1, columns)
    reconstructed = left_matrix @ right_matrix
    return float(
        torch.linalg.vector_norm(reconstructed - matrix)
        / torch.linalg.vector_norm(matrix)
    )


def _left_orthogonality_error(left: torch.Tensor) -> float:
    rank = int(left.shape[-1])
    matrix = left.reshape(-1, int(left.shape[1]) * 2, rank)
    identity = torch.eye(
        rank,
        dtype=left.dtype,
        device=left.device,
    ).expand(matrix.shape[0], rank, rank)
    gram = matrix.mH @ matrix
    return float(torch.linalg.vector_norm(gram - identity) / rank**0.5)


def _check_routes() -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    failures = 0
    for rows, columns, items, is_cuda, expected in ROUTE_CASES:
        actual = _should_batch_exact_qr(
            rows,
            columns,
            items,
            is_cuda=is_cuda,
        )
        passed = actual is expected
        failures += int(not passed)
        records.append(
            {
                "columns": columns,
                "expected_batched": expected,
                "is_cuda": is_cuda,
                "items": items,
                "passed": passed,
                "rows": rows,
                "selected_batched": actual,
            }
        )
    return records, failures


def _check_splits() -> tuple[list[dict[str, Any]], int]:
    config = MPSConfig(max_bond=64, cutoff=0.0, svd_driver="auto")
    records: list[dict[str, Any]] = []
    failures = 0
    for case_index, (rows, columns, bonds, batch, expected_batched) in enumerate(
        SPLIT_CASES
    ):
        matrices = _make_matrices(
            bonds,
            batch,
            rows,
            columns,
            seed=1000 + case_index,
        )
        results = _split_pair_matrix_bucket(
            matrices,
            left_dim=rows // 2,
            right_dim=columns // 2,
            config=config,
        )
        reconstruction_errors = [
            _relative_error(matrices[bond], results[bond])
            for bond in range(bonds)
        ]
        orthogonality_errors = [
            _left_orthogonality_error(results[bond][0])
            for bond in range(bonds)
        ]
        metadata_passed = all(
            info["method"] == "qr"
            and int(info["rank"]) == min(rows, columns)
            and float(info["discarded_weight"]) == 0.0
            for _, _, info in results
        )
        expected_batched_actual = _should_batch_exact_qr(
            rows,
            columns,
            bonds * batch,
            is_cuda=True,
        )
        passed = (
            expected_batched_actual is expected_batched
            and max(reconstruction_errors) < 2e-5
            and max(orthogonality_errors) < 2e-5
            and metadata_passed
        )
        failures += int(not passed)
        records.append(
            {
                "batch": batch,
                "bonds": bonds,
                "columns": columns,
                "expected_batched": expected_batched,
                "left_orthogonality_error": max(orthogonality_errors),
                "metadata_passed": metadata_passed,
                "passed": passed,
                "reconstruction_relative": max(reconstruction_errors),
                "rows": rows,
                "selected_batched": expected_batched_actual,
            }
        )
    return records, failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/mps-exact-qr-routing-check.json"),
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the exact-QR routing check")

    route_records, route_failures = _check_routes()
    split_records, split_failures = _check_splits()
    payload = {
        "environment": _environment(),
        "fallback_stats": mps_svd_fallback_stats(),
        "route_records": route_records,
        "schema": SCHEMA,
        "split_records": split_records,
        "summary": {
            "route_failures": route_failures,
            "split_failures": split_failures,
        },
    }
    _write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 1 if route_failures or split_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
