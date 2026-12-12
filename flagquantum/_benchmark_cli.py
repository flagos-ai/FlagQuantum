"""Compatibility entry point for the optional benchmark distribution."""

import sys
from typing import cast


def main() -> int:
    """Run the installed benchmark command through its authoritative owner."""
    try:
        from flagquantum_benchmarks.__main__ import main as run
    except ModuleNotFoundError as error:
        if error.name != "flagquantum_benchmarks":
            raise
        print(
            "Benchmark tools are not installed. From a FlagQuantum checkout, run "
            "python -m pip install -e benchmarks.",
            file=sys.stderr,
        )
        return 2
    return cast(int, run())
