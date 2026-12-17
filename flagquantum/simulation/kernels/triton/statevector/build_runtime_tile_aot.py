"""Build the optional offline three-wire Triton CUDA kernel on an A100."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
import triton

from .amplitude_tile import _apply_runtime_amplitude_tile
from .runtime_tile_aot import (
    ARTIFACT_NAME,
    BLOCK,
    KERNEL_NAME,
    TRITON_VERSION,
    _identity,
)


def build(directory: Path) -> None:
    if (
        triton.__version__ != TRITON_VERSION
        or torch.cuda.get_device_capability() != (8, 0)
        or triton.knobs.runtime.debug
        or triton.knobs.compilation.instrumentation_mode
        or triton.knobs.runtime.add_stages_inspection_hook is not None
    ):
        raise RuntimeError("build on SM80 with standard Triton 3.7.1 settings")

    kernel = _apply_runtime_amplitude_tile
    compiled = kernel.warmup(
        torch.float32,
        torch.float32,
        torch.int32,
        torch.float32,
        0,
        1,
        2,
        1,
        width=3,
        block=BLOCK,
        grid=(1,),
    )
    meta = compiled.metadata
    ptx = compiled.asm["ptx"]
    signature = ptx.split(f".entry {KERNEL_NAME}(", 1)[1].split(")", 1)[0]
    if (
        not (
            meta.target.backend == "cuda"
            and meta.target.arch == 80
            and meta.warp_size == 32
            and meta.num_warps == 4
            and meta.num_ctas == 1
            and not (
                meta.shared or meta.global_scratch_size or meta.profile_scratch_size
            )
        )
        or re.findall(r"\.param\s+\.(u32|u64)", signature)
        != ["u64"] * 4 + ["u32"] * 4 + ["u64"] * 2
    ):
        raise RuntimeError("unexpected offline Triton CUDA tile ABI")

    binary = compiled.asm["cubin"]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{ARTIFACT_NAME}.cubin").write_bytes(binary)
    manifest = {
        **_identity(kernel.cache_key),
        "sha256": hashlib.sha256(binary).hexdigest(),
    }
    (directory / f"{ARTIFACT_NAME}.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)


if __name__ == "__main__":
    main()
