"""Recompress a repaired wheel while preserving its installed files and RECORD."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel_directory", type=Path)
    wheels = list(parser.parse_args().wheel_directory.glob("*.whl"))
    if len(wheels) != 1:
        parser.error("the repair directory must contain one wheel")
    (wheel,) = wheels
    with TemporaryDirectory(dir=wheel.parent) as temporary:
        output = Path(temporary) / wheel.name
        with ZipFile(wheel) as original, ZipFile(output, "w") as compressed:
            for member in original.infolist():
                if not member.is_dir():
                    compressed.writestr(
                        member,
                        original.read(member),
                        compress_type=ZIP_DEFLATED,
                        compresslevel=9,
                    )
        output.replace(wheel)


if __name__ == "__main__":
    main()
