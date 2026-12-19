"""Exercise the installed Linux wheel on the release A100 with a fresh JIT cache."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import flagquantum as fq
from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot as aot
from flagquantum.simulation.kernels.triton.statevector.aot import catalog, validation
from flagquantum.simulation.kernels.triton.statevector.aot import launch as cuda_launch
from flagquantum.simulation.kernels.triton.statevector.sharding import aot as shard_aot


def check_fusion(options: fq.ExecutionOptions) -> None:
    circuit = fq.Circuit(28, dtype="complex64")
    for layer in range(18):
        for wire in range(28):
            circuit.u3(wire, 0.1 * (wire + 1), 0.2, -0.3)
        entangle = circuit.cz if layer % 2 else circuit.cx
        for wire in range(layer % 2, 27, 2):
            entangle(wire, wire + 1)

    # Count launches without retaining references to intermediate statevectors.
    launch = cuda_launch.launch_wide_matrix_aot
    families = set()

    def record(function, kind, state, matrices, bits):
        families.add(kind)
        return launch(function, kind, state, matrices, bits)

    with torch.no_grad(), patch.object(cuda_launch, "launch_wide_matrix_aot", record):
        state = fq.run(fq.plan(circuit, options=options)).statevector()
        norm = torch.linalg.vector_norm(state).item()
    if not any(kind.startswith("factor-") for kind in families):
        raise RuntimeError(f"Expected automatic factor fusion, got {families}")
    if not abs(norm - 1.0) < 1e-4:
        raise RuntimeError(f"Unexpected fused state norm: {norm}")
    print(f"28 wires, bundled kernels: {sorted(families)}")


def main() -> None:
    if not Path(fq.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()):
        raise RuntimeError("Expected FlagQuantum from the newly installed wheel")
    cache = Path(os.environ["TRITON_CACHE_DIR"])
    if os.getenv("FQ_TRITON_AOT_DIRECTORY") or any(cache.rglob("*.cubin")):
        raise RuntimeError("Expected bundled kernels and an empty Triton cache")
    device = torch.device("cuda:0")
    options = fq.ExecutionOptions(backend="triton", device=str(device))
    for n in (2, 21, 22):
        circuit = fq.Circuit(n, dtype="complex64").h(0).cx(0, n - 1)
        start = perf_counter()
        plan = fq.plan(circuit, options=options)
        state = fq.run(plan).statevector().reshape(-1)
        torch.cuda.synchronize(device)
        print(
            f"{n} wires, plan and first execution: {1000 * (perf_counter() - start):.2f} ms"
        )
        expected = torch.zeros_like(state)
        expected[0] = expected[(1 << (n - 1)) + 1] = 2**-0.5
        torch.testing.assert_close(state, expected)
    if any(cache.rglob("*.cubin")):
        raise RuntimeError("Short matrix schedule required JIT compilation")

    check_fusion(options)
    if any(cache.rglob("*.cubin")):
        raise RuntimeError("Fused schedule required JIT compilation")

    # Cross-compiled binaries cannot execute on the build host. Verify that
    # both targets package the same kernel sources and the expected ABI.
    directory = Path(aot.__file__).with_name("_cuda_aot")
    index = validation._bundled_index(directory)
    if not index:
        raise RuntimeError("Missing packaged CUDA manifest index")
    for kind in catalog._ARTIFACTS:
        for target in (90,) if kind in catalog._HOPPER_ONLY else (80, 90):
            name = validation._artifact_name(kind, target)
            if index.get(name) != json.loads((directory / f"{name}.json").read_bytes()):
                raise RuntimeError(f"Stale packaged CUDA manifest for {name}")
        if kind in catalog._HOPPER_ONLY:
            if not validation._source_binary(directory, kind, 90):
                raise RuntimeError(f"Missing or invalid SM90 artifact for {kind}")
            continue
        manifest = json.loads(
            (directory / f"{validation._artifact_name(kind, 80)}.json").read_text()
        )
        source_file = "source_sha256" in manifest
        source = manifest["source_sha256" if source_file else "source_key"]
        if not validation._read_binary(
            directory, source, kind=kind, source_file=source_file, arch=90
        ):
            raise RuntimeError(f"Missing or invalid SM90 artifact for {kind}")

    # Exercise the runtime's source, ABI, digest and driver checks for every family.
    arch = aot._device_arch(device)
    if arch is None:
        raise RuntimeError("Unsupported CUDA wheel test device")
    wide = catalog.wide_artifact_kinds(arch)
    if aot.wide_matrix_aot_functions(device, wide) is None:
        raise RuntimeError("Cannot load packaged matrix and factor kernels")
    for kind, (_, _, _, width) in catalog._ARTIFACTS.items():
        if kind in wide or kind in catalog._HOPPER_ONLY:
            continue
        if kind in catalog.SHARD_ABI:
            function = shard_aot.function(device, kind)
        elif kind in ("product-prefix", "wide-product-prefix"):
            function = aot.indexed_product_aot_function(
                device, wide=kind.startswith("wide")
            )
        elif kind == "product-expansion":
            function = aot.product_expansion_aot_function(device)
        else:
            function = aot.runtime_tile_aot_function(device, width, kind=kind)
        if function is None:
            raise RuntimeError(f"Cannot load packaged {kind} kernel")


if __name__ == "__main__":
    main()
