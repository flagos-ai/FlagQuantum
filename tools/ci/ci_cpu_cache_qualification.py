"""Refuse pooled CPU work when the actual runner is not cache-qualified."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

DEFAULT_PROOF = Path("docs/development/migration/ci-cpu-cache-qualification.json")


def require_qualification(
    *, proof_path: Path, profile: str, runner: str | None
) -> None:
    """Validate the selected image profile and the actual pool recipient."""
    if not runner:
        raise ValueError("RUNNER_NAME is required for pooled CPU work")
    proof = json.loads(proof_path.read_text())
    profiles = proof.get("profiles")
    slots = proof.get("qualified_slots")
    if not isinstance(profiles, list) or not isinstance(slots, list):
        raise ValueError("Malformed locked-image qualification record")
    if profile not in profiles:
        raise ValueError(f"Missing locked CPU profile qualification: {profile}")
    qualified_runners = {
        row["runner"]
        for row in slots
        if isinstance(row, dict) and isinstance(row.get("runner"), str)
    }
    if runner not in qualified_runners:
        raise ValueError(
            "CPU pool recipient has no recorded locked-image qualification"
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--proof", type=Path, default=DEFAULT_PROOF)
    parser.add_argument("--runner", default=os.environ.get("RUNNER_NAME"))
    args = parser.parse_args(argv)
    try:
        require_qualification(
            proof_path=args.proof,
            profile=args.profile,
            runner=args.runner,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"CPU cache qualification failed: {error}\n")
    print(f"Qualified CPU pool recipient: {args.runner} ({args.profile})")


if __name__ == "__main__":
    main()
