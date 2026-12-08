"""Build a mixed FlagQuantum wheel using profiles from the native compiler."""

from __future__ import annotations

import argparse
import os
import random
import shlex
import shutil
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

CRATE = Path(__file__).resolve().parents[1]
CHECKOUT = CRATE.parents[2]


def _train(binary: Path) -> None:
    spec = spec_from_file_location("_upstream_compiler", binary)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the instrumented compiler at {binary}")
    native = module_from_spec(spec)
    spec.loader.exec_module(native)
    schemas = {"u3": ("theta", "phi", "lbd"), "cx": ()}
    rng = random.Random(61583)
    for width in (4, 6, 8, 10, 12):
        for seed in range(5):
            edges = [(wire, wire + 1) for wire in range(width - 1)]
            if seed % 2:
                edges.extend((wire, wire + 2) for wire in range(0, width - 2, 3))
            for directed in (False, True):
                basis: tuple[str, ...]
                if directed:
                    basis = ("rz", "sx", "x", "cx")
                    coupling = [
                        (b, a) if i % 2 else (a, b) for i, (a, b) in enumerate(edges)
                    ]
                else:
                    basis = ("rx", "rz", "cz")
                    coupling = [edge for a, b in edges for edge in ((a, b), (b, a))]
                gates: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = []
                for _ in range(width * (seed + 1)):
                    left, right = rng.sample(range(width), 2)
                    angles = tuple(rng.uniform(-3, 3) for _ in range(3))
                    gates.extend((("u3", (left,), angles), ("cx", (left, right), ())))
                source = SimpleNamespace(
                    n_wires=width,
                    observables=(),
                    instructions=tuple(
                        SimpleNamespace(
                            name=opcode,
                            wires=wires,
                            matrix=None,
                            metadata={},
                            params=dict(zip(schemas[opcode], angles, strict=True)),
                        )
                        for opcode, wires, angles in gates
                    ),
                )
                prepared = native.PreparedTarget(width, coupling, basis)
                prepared.compile_device_circuit(source, schemas, float, seed, None)
                feedback = native.PreparedTarget(width, coupling, basis, True)
                feedback.compile_feedback(
                    [
                        (None, [(("h", [0], []), None), (("measure", [0], []), 0)]),
                        ((((0, True),),), [(("cx", [0, width - 1], []), None)]),
                        (None, [(gate, None) for gate in gates]),
                    ],
                    width,
                    1,
                    seed,
                )


def _cargo_environment() -> tuple[dict[str, str], list[str]]:
    environment = os.environ.copy()
    if "CARGO_ENCODED_RUSTFLAGS" in environment:
        flags = environment["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
        flags = [flag for flag in flags if flag]
    else:
        flags = shlex.split(environment.get("RUSTFLAGS", ""))
    if any("profile-generate" in flag or "profile-use" in flag for flag in flags):
        raise ValueError("remove existing Rust PGO flags before profiling the wheel")
    environment.pop("RUSTFLAGS", None)
    environment["PYO3_PYTHON"] = sys.executable
    for target in ("aarch64-apple-darwin", "x86_64-apple-darwin"):
        key = f"CFLAGS_{target}"
        existing = environment.get(key, "").strip()
        if not existing.endswith("-DMI_HAS_TLS_SLOT=0"):
            environment[key] = f"{existing} -DMI_HAS_TLS_SLOT=0".strip()
    return environment, flags


def _build_wheel(output: Path, profdata: Path, scratch: Path | None) -> None:
    environment, flags = _cargo_environment()
    subprocess.run([str(profdata), "--version"], check=True, timeout=15)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="flagquantum-pgo-", dir=scratch) as temporary:
        work = Path(temporary)
        cargo_target = work / "cargo"
        profiles = work / "profiles"
        profiles.mkdir()
        environment["CARGO_TARGET_DIR"] = str(cargo_target)
        environment["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(
            [*flags, f"-Cprofile-generate={profiles}"]
        )
        if sys.platform == "darwin":
            library = "lib_upstream_compiler.dylib"
            link_flags = (
                "--",
                "-Clink-arg=-undefined",
                "-Clink-arg=dynamic_lookup",
                "-Clink-arg=-Wl,-install_name,@rpath/_upstream_compiler.abi3.so",
            )
        elif sys.platform == "win32":
            library = "_upstream_compiler.dll"
            link_flags = ()
        else:
            library = "lib_upstream_compiler.so"
            link_flags = ()
        print("Building the instrumented Rust compiler", flush=True)
        subprocess.run(
            [
                "cargo",
                "rustc",
                "--lib",
                "--release",
                "--locked",
                "--features",
                "wheel-mimalloc",
                "--manifest-path",
                str(CRATE / "Cargo.toml"),
                *link_flags,
            ],
            env=environment,
            cwd=CHECKOUT,
            check=True,
            timeout=1200,
        )
        binary = work / (
            "_upstream_compiler.pyd"
            if sys.platform == "win32"
            else "_upstream_compiler.abi3.so"
        )
        shutil.copy2(cargo_target / "release" / library, binary)
        print("Training on deterministic static and feedback circuits", flush=True)
        subprocess.run(
            [sys.executable, "-I", __file__, "--train", str(binary)],
            env={
                **environment,
                "LLVM_PROFILE_FILE": str(profiles / "%m-%p.profraw"),
                "RAYON_NUM_THREADS": "1",
            },
            check=True,
            timeout=120,
        )
        raw = sorted(profiles.glob("*.profraw"))
        if not raw:
            raise RuntimeError("the instrumented compiler did not produce profile data")
        merged = work / "compiler.profdata"
        subprocess.run(
            [str(profdata), "merge", "-o", str(merged), *map(str, raw)],
            check=True,
            timeout=60,
        )

        # Generation and use have distinct Cargo fingerprints. Release the
        # instrumented object files before producing the distribution build.
        shutil.rmtree(cargo_target)
        environment["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(
            [*flags, f"-Cprofile-use={merged}"]
        )
        environment.update(FQ_BUILD_RUST_COMPILER="1", FQ_BUILD_UPSTREAM_COMPILER="1")
        print("Building the profiled mixed wheel", flush=True)
        subprocess.run(
            [
                "uv",
                "build",
                "--wheel",
                "--no-build-isolation",
                "--python",
                sys.executable,
                "--out-dir",
                str(output),
                str(CHECKOUT),
            ],
            env=environment,
            cwd=CHECKOUT,
            check=True,
            timeout=1200,
        )


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--train":
        _train(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--llvm-profdata", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    _build_wheel(args.out_dir.resolve(), args.llvm_profdata.resolve(), args.scratch)


if __name__ == "__main__":
    main()
