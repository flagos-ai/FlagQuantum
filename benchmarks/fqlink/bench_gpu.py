"""Device-only round trips between two resident warps on one GPU."""

import argparse
import json

from flagquantum.compute.fqlink.gpu import measure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("forward", "unified"), default="unified")
    parser.add_argument("--handler", choices=("echo", "majority_vote"), default="echo")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--depth", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(measure(**vars(args)), sort_keys=True))


if __name__ == "__main__":
    main()
