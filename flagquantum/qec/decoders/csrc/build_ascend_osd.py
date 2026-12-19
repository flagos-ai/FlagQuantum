"""Build the optional Ascend C shared library in a CANN environment."""

import subprocess
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    subprocess.run(
        [
            "bisheng",
            "-xasc",
            "--npu-arch=dav-2201",
            "-fPIC",
            "-O2",
            "-shared",
            str(root / "ascend_osd.asc"),
            "-o",
            str(root.parent / "_ascend_osd_kernel.so"),
            "-lascendcl",
        ],
        check=True,
    )
