"""Convert pinned KMX and KMB files or standard streams."""

import argparse
import sys
from pathlib import Path

from flagquantum.compiler.formats._shared.binary_streams import write_binary_result
from flagquantum.compiler.formats.kmb import decode_kmb, encode_kmb


def main(argv: list[str] | None = None) -> int:
    """Convert a complete payload before opening the output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=("kmx2kmb", "kmb2kmx"))
    parser.add_argument("--in", dest="input", type=Path, help="default: stdin")
    parser.add_argument("--out", dest="output", type=Path, help="default: stdout")
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.buffer.read() if args.input is None else args.input.read_bytes()
        if args.direction == "kmx2kmb":
            result = encode_kmb(raw.decode(), file_text=True)
        else:
            text = decode_kmb(raw)
            result = (text + "\n").encode() if text else b""
        write_binary_result(result, args.output, sys.stdout.buffer)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
