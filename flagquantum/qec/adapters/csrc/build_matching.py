"""Build the optional CPU extension from unpacked PyPI source distributions."""

import argparse
import os
import subprocess
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--library-only", action="store_true")
    parser.add_argument("--link-only", action="store_true")
    args = parser.parse_args()
    root = args.sources.resolve()
    pm = root / "pymatching-2.4.0/src"
    stim = root / "stim-1.16.0/src"
    build = root / "matching-build"
    build.mkdir(exist_ok=True)
    compiler = os.environ.get("CXX", "c++")
    flags = [
        compiler,
        "-std=c++20",
        "-O3",
        "-g0",
        "-fPIC",
        "-fvisibility=hidden",
        "-fno-strict-aliasing",
        "-pthread",
        "-DNDEBUG",
        "-I" + str(pm),
        "-I" + str(stim),
    ]
    archive = build / "matching.a"
    if not args.link_only:
        blossom = pm / "pymatching/sparse_blossom"
        files = [
            p
            for d in (
                "flooder",
                "flooder_matcher_interop",
                "matcher",
                "tracker",
                "search",
            )
            for p in (blossom / d).glob("*.cc")
        ]
        files.extend(
            [
                blossom / "driver/user_graph.cc",
                blossom / "driver/mwpm_decoding.cc",
                pm / "pymatching/rand/rand_gen.cc",
            ]
        )
        files.extend(stim.rglob("*.cc"))
        sources = sorted(
            p
            for p in files
            if p.name != "main.cc"
            and not p.name.endswith((".test.cc", ".perf.cc", ".pybind.cc"))
        )

        def compile_one(source: Path) -> str:
            obj = build / ("_".join(source.relative_to(root).parts) + ".o")
            subprocess.run(
                [*flags, "-c", str(source), "-o", str(obj)], timeout=240, check=True
            )
            return str(obj)

        with ThreadPoolExecutor(args.jobs) as pool:
            objects = list(pool.map(compile_one, sources))
        subprocess.run(["ar", "rcs", str(archive), *objects], timeout=60, check=True)
    if not args.library_only:
        import torch

        here = Path(__file__).resolve().parent
        target = here.parent / (
            "_native_matching" + sysconfig.get_config_var("EXT_SUFFIX")
        )
        shared = (
            ["-bundle", "-undefined", "dynamic_lookup"]
            if sysconfig.get_platform().startswith("macosx")
            else ["-shared"]
        )
        subprocess.run(
            [
                *flags,
                *shared,
                "-I" + sysconfig.get_path("include"),
                "-I" + str(Path(torch.__file__).parent / "include"),
                str(here / "matching.cpp"),
                str(archive),
                "-o",
                str(target),
            ],
            timeout=180,
            check=True,
        )


if __name__ == "__main__":
    main()
