"""Train, route and verify a VQE package alongside a calibrated memory study."""

import argparse
from pathlib import Path


def _sparse_shots(value: str) -> int:
    shots = int(value)
    if not 1 <= shots <= 65536:
        raise argparse.ArgumentTypeError("expected 1..65536 shots per basis")
    return shots


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--bond", type=int, default=32)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--pilot-shots", type=int, default=1024)
    parser.add_argument("--max-discarded-mass", type=float, default=0.0)
    parser.add_argument(
        "--logical",
        action="store_true",
        help="Replay the trained parity circuit on three CSS patches",
    )
    parser.add_argument(
        "--circuit-pauli",
        action="store_true",
        help="Compare Pauli memory decoders in both bases",
    )
    parser.add_argument(
        "--sparse-distance",
        type=int,
        choices=(3, 5, 7, 9, 11),
        help="Enable a separate sharded circuit-level memory study",
    )
    parser.add_argument("--sparse-rounds", type=int)
    parser.add_argument(
        "--sparse-shots", type=_sparse_shots, help="Shots per basis (1..65536)"
    )
    parser.add_argument(
        "--sparse-autotune",
        action="store_true",
        default=None,
        help="Probe safe BP sizes before decoding",
    )
    parser.add_argument(
        "--sparse-tuning-cache",
        help="Directory for reusing autotune measurements across runs",
    )
    parser.add_argument(
        "--sparse-adaptive",
        action="store_true",
        default=None,
        help="Monitor live workspace and refresh stale autotune measurements",
    )
    parser.add_argument(
        "--sparse-balance",
        action="store_true",
        default=None,
        help="Reassign remaining sparse blocks using measured rank speeds",
    )
    parser.add_argument(
        "--sparse-balance-interval",
        type=lambda value: value if value == "auto" else int(value),
        metavar="N|auto",
        help="Repeat balancing every 8 to 64 blocks per rank or choose auto (requires --sparse-balance)",
    )
    parser.add_argument("--sparse-workspace-mib", type=int)
    parser.add_argument(
        "--sparse-batch-size",
        type=int,
        help="BP limit 1 to 256, automatic per rank when omitted",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--repeat", type=int, default=1, help="Run sequential requests in one session"
    )
    return parser
