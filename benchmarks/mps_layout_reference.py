"""Generate one fixed-cap cuTensorNet reference per layout trial outside timing."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from benchmarks.mps_balanced_reference import checked_sites
from benchmarks.mps_forward_parity import run_cuquantum
from benchmarks.mps_frozen_inputs import sharded_gates
from benchmarks.mps_layout_trial import CASES
from benchmarks.mps_shard_snapshot import save_sites
from benchmarks.mps_sharded_forward import _rank_identity


@torch.no_grad()
def main() -> None:
    import cuquantum

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    with (directory / "reference.jsonl").open("x", encoding="utf-8") as out:
        for case in CASES:
            gates, metadata = sharded_gates(case)
            capped = checked_sites(case, gates)
            operands = [
                (list(w), g.to(device).contiguous().reshape([2] * (2 * len(w))))
                for w, g in gates
            ]
            _, sites = run_cuquantum(case, operands, "gesvd", True)
            digest = save_sites(directory, case, metadata["gate_sha256"], sites, capped)
            row = dict(
                case=asdict(case),
                **metadata,
                **_rank_identity(device),
                driver="gesvd",
                version=cuquantum.__version__,
                snapshot_sha256=digest,
            )
            out.write(json.dumps(row, allow_nan=False) + "\n")
            print(case.name, flush=True)


if __name__ == "__main__":
    main()
