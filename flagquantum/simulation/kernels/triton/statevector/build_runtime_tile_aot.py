"""Build offline statevector kernels on an SM80 CUDA device."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--kind",
        choices=(
            "all",
            "shard",
            "runtime",
            "dense",
            "small-matrices",
            "inplace",
            "product-prefix",
            "product-expansion",
            "wide-matrices",
        ),
        default="runtime",
    )
    parser.add_argument("--include-sm90", action="store_true")
    args = parser.parse_args()
    if args.include_sm90 and args.kind not in ("all", "shard"):
        parser.error("--include-sm90 requires --kind all or shard")
    from .aot.compiler import build

    build(
        args.directory,
        include_sm90=args.include_sm90,
        all_kernels=args.kind == "all",
        shard=args.kind == "shard",
        dense=args.kind == "dense",
        small_matrices=args.kind == "small-matrices",
        inplace=args.kind == "inplace",
        product_prefix=args.kind == "product-prefix",
        product_expansion=args.kind == "product-expansion",
        wide_matrices=args.kind == "wide-matrices",
    )


if __name__ == "__main__":
    main()
