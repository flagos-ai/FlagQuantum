"""Build only the private OSD extension in a checkout with PyTorch installed."""

import os
from pathlib import Path

import torch
from setuptools import Extension, setup

if __name__ == "__main__":
    windows = os.name == "nt"
    setup(
        name="flagquantum-osd",
        packages=[],
        ext_modules=[
            Extension(
                "flagquantum.qec.decoders._native_osd",
                ["flagquantum/qec/decoders/csrc/osd.cpp"],
                include_dirs=[str(Path(torch.__file__).parent / "include")],
                language="c++",
                extra_compile_args=(
                    ["/std:c++20", "/O2", "/EHsc"]
                    if windows
                    else ["-std=c++20", "-O3", "-g0", "-pthread"]
                ),
                extra_link_args=[] if windows else ["-pthread"],
            )
        ],
    )
