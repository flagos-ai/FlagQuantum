"""Compile offline Triton kernels and write artifact metadata."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import triton

from ..tiles.amplitude import (
    _apply_precomposed_matrix3,
    _apply_runtime_amplitude_tile,
    _apply_strided_matrix3,
)
from .catalog import (
    _ARTIFACTS,
    _FACTOR_SHARED,
    _HOPPER_ONLY,
    _SOURCE_FILES,
    BLOCK,
    EXPANSION_BLOCK,
    FACTOR_QUAD_BLOCK,
    FACTOR_TRIPLE_BLOCK,
    ORIENTED_BRIDGES,
    PRODUCT_BLOCK,
    SHARD_ABI,
    TRITON_VERSION,
    WIDE_MATRIX_BLOCK,
    ArtifactKind,
)
from .launch import (
    pack_factor_bits,
    pack_quad_bits,
)
from .validation import (
    _artifact_name,
    _identity,
    _source_digest,
)

if TYPE_CHECKING:
    from triton.compiler.compiler import CompiledKernel

    from ..._jit import Kernel


def _shard_kernel(
    kind: ArtifactKind,
) -> tuple[Kernel, tuple[torch.dtype | int | tuple[torch.Tensor, ...], ...]]:
    from ..sharding import precompiled as pre
    from ..sharding.jit import _tile

    symbol, width, block, _, pointers, scalars = SHARD_ABI[kind]
    if symbol.startswith("_shard_codec_"):
        from ..sharding import codec

        kernel = getattr(codec, symbol)
        if symbol in (
            "_shard_codec_int8_encode",
            "_shard_codec_int8_encode_24_23",
        ):
            return kernel, (
                torch.uint64,
                torch.int8,
                torch.float32,
                *([3] * scalars),
            )
        if symbol in (
            "_shard_codec_fused_encode",
            "_shard_codec_fused_encode_24_23",
        ):
            return kernel, (
                torch.uint64,
                torch.int8,
                torch.float32,
                torch.float16,
                *([3] * scalars),
            )
        if symbol in (
            "_shard_codec_int8_decode",
            "_shard_codec_int8_decode_24_23",
        ):
            return kernel, (
                torch.int8,
                torch.float32,
                torch.uint64,
                *([3] * scalars),
            )
        if symbol == "_shard_codec_int8_to_fp16":
            return kernel, (torch.int8, torch.float32, torch.float16)
        if symbol in (
            "_shard_codec_fp16_encode",
            "_shard_codec_fp16_encode_24_23",
        ):
            return kernel, (
                torch.uint64,
                torch.float16,
                *([3] * scalars),
            )
        if symbol in (
            "_shard_codec_fp16_decode",
            "_shard_codec_fp16_decode_24_23",
        ):
            return kernel, (
                torch.float16,
                torch.uint64,
                *([3] * scalars),
            )
    if symbol in ("_joint2", "_joint3"):
        from ..sharding import joint_receive as shard_joint_receive

        return getattr(shard_joint_receive, symbol), (torch.float32,) * pointers + (
            3,
            3,
        )
    if symbol == "controlled_tile":
        from ..sharding.controlled import controlled_tile

        return controlled_tile, (
            torch.uint64,
            *([torch.float32] * 4),
            3,
            3,
            3,
            3,
            width,
            block,
        )
    if symbol == "controlled_bridge":
        from ..sharding.controlled import controlled_bridge

        return controlled_bridge, (
            torch.uint64,
            *([torch.float32] * 6),
            torch.uint64,
            3,
            3,
            3,
            3,
            block,
            ORIENTED_BRIDGES.index(kind) if kind in ORIENTED_BRIDGES else -1,
        )
    if symbol == "_split_receive":
        from ..sharding.split import _split_receive

        return _split_receive, (torch.float32, torch.float32, *([3] * scalars), width)
    if symbol == "_move_sectors":
        from ..sharding.sectors import _move_sectors

        return _move_sectors, (
            torch.uint64,
            torch.uint64,
            13,
            3,
            11,
            9,
            5,
            width,
            kind.startswith("shard-sector-pack"),
        )
    if symbol == "_receive_cx":
        from ..sharding.receive import _receive_cx

        return _receive_cx, (torch.float32, torch.float32, torch.float32, 3, 3, 3)
    if symbol == "_apply_factor_bridge":
        from ..factors.bridge import _apply_factor_bridge

        mask = int(kind.removeprefix("shard-bridge").removesuffix("-low"))
        return _apply_factor_bridge, (
            torch.uint64,
            *([torch.float32] * 6),
            torch.uint64,
            3,
            3,
            3,
            3,
            block,
            mask,
        )
    if symbol == "_tile":
        matrices = tuple(torch.empty(16, device="cuda") for _ in range(pointers - 1))
        return _tile, (torch.uint64, matrices, 3, 3, 3, 3, width, block)
    if symbol == "_rotations":
        return pre._rotations, (
            *([torch.float32] * 6 + [torch.int32] * 2 + [3] * 9),
            width,
            "gather" in kind,
        )
    if symbol in ("_parity", "_involution"):
        from ..sharding.involution import _involution, _parity

        if symbol == "_parity":
            return _parity, (torch.uint64, 3, 3)
        return _involution, (torch.uint64, torch.int32, torch.int32, 3)
    if symbol in ("_x_basis", "_x_shared"):
        from ..sharding.x_basis import _x_basis
        from ..sharding.x_shared import _x_shared

        return (_x_shared if symbol == "_x_shared" else _x_basis), (
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.int32,
            torch.float32,
            3,
            3,
            3,
        )
    if symbol == "_network":
        return pre._network, (torch.uint64, torch.uint64, torch.int32, torch.int32, 3)
    pointer = torch.uint64 if symbol == "_dense_word" else torch.float32
    return getattr(pre, symbol), tuple([pointer] * pointers + [3] * scalars)


def _build_artifact(
    directory: Path, kind: ArtifactKind, *, cross_compile: bool = False
) -> None:
    # These paths only have H800 launch profiles. Avoid shipping unused SM80 binaries.
    hopper_only = kind in _HOPPER_ONLY
    if hopper_only and not cross_compile:
        return
    _, _, threads, width = _ARTIFACTS[kind]
    if kind in SHARD_ABI:
        kernel, args = _shard_kernel(kind)
        compiled = kernel.warmup(*args, grid=(1,), num_warps=threads // 32)
        pointers, scalars = SHARD_ABI[kind][-2:]
        expected = ["u64"] * pointers + ["u32"] * scalars + ["u64"] * 2
    elif kind == "phase-rotation":
        from ..tiles.layers import _phase_rotation

        kernel = _phase_rotation
        compiled = kernel.warmup(
            torch.uint64,
            torch.uint64,
            torch.float32,
            torch.uint64,
            3,
            13,
            block=256,
            grid=(1,),
            num_warps=4,
        )
        expected = ["u64"] * 4 + ["u32"] * 2 + ["u64"] * 2
    elif kind == "parity-phases":
        from ..tiles.layers import _parity_phases

        kernel = _parity_phases
        compiled = kernel.warmup(
            torch.uint64, torch.float32, torch.uint64, block=256, grid=(1,), num_warps=4
        )
        expected = ["u64"] * 5
    elif kind == "staggered":
        from ..tiles.layers import _staggered_factors

        kernel = _staggered_factors
        compiled = kernel.warmup(
            torch.uint64,
            torch.float32,
            torch.uint64,
            3,
            block=FACTOR_QUAD_BLOCK,
            grid=(1,),
            num_warps=4,
        )
        expected = ["u64"] * 3 + ["u32"] + ["u64"] * 2
    elif kind in (
        "factor-bridge",
        "factor-chain",
        "factor-star",
        "factor-mixed",
        "factor-ring",
    ):
        from ..factors.bridge import _apply_factor_bridge
        from ..factors.paths import (
            _apply_factor_mixed,
            _apply_factor_ring,
            _apply_factor_star,
        )
        from ..factors.tile import _apply_factor_chain

        kernel = {
            "factor-bridge": _apply_factor_bridge,
            "factor-chain": _apply_factor_chain,
            "factor-star": _apply_factor_star,
            "factor-mixed": _apply_factor_mixed,
            "factor-ring": _apply_factor_ring,
        }[kind]
        count = 8 if kind == "factor-ring" else 6
        compiled = kernel.warmup(
            torch.uint64,
            *([torch.float32] * count),
            torch.uint64,
            *pack_quad_bits((23, 7, 19, 11, 5, 3, 24, 13)),
            block=FACTOR_QUAD_BLOCK,
            grid=(1,),
            num_warps=threads // 32,
        )
        expected = ["u64"] * (count + 2) + ["u32"] * 4 + ["u64"] * 2
    elif kind == "factor-quad":
        from ..factors.quad import _apply_factor_quad

        kernel = _apply_factor_quad
        quad_args = (
            torch.uint64,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.uint64,
            1 << 23,
            *pack_quad_bits((23, 7, 19, 11, 5, 3, 24, 13)),
        )
        compiled = kernel.warmup(
            *quad_args, block=FACTOR_QUAD_BLOCK, grid=(1,), num_warps=threads // 32
        )
        expected = ["u64"] * 6 + ["u32"] * 5 + ["u64"] * 2
    elif kind == "factor-triple":
        from ..factors.triple import _apply_factor_triple

        kernel = _apply_factor_triple
        factor_bits, ordered_bits = pack_factor_bits((23, 7, 19, 11, 5, 3))
        compiled = kernel.warmup(
            torch.uint64,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.uint64,
            1 << 25,
            factor_bits,
            ordered_bits,
            block=FACTOR_TRIPLE_BLOCK,
            grid=(1,),
            num_warps=threads // 32,
        )
        expected = ["u64"] * 5 + ["u32"] * 3 + ["u64"] * 2
    elif kind == "factor-pair":
        from ..factors.pair import _apply_factor_pair

        kernel = _apply_factor_pair
        compiled = kernel.warmup(
            torch.uint64,
            torch.float32,
            torch.float32,
            torch.uint64,
            1 << 27,
            3,
            5,
            9,
            12,
            block=WIDE_MATRIX_BLOCK,
            grid=(1,),
            num_warps=threads // 32,
        )
        expected = ["u64"] * 4 + ["u32"] * 5 + ["u64"] * 2
    elif kind == "grouped-matrix":
        from ..tiles.grouped import apply_grouped_matrix

        kernel = apply_grouped_matrix
        compiled = kernel.warmup(
            torch.uint64,
            torch.float32,
            torch.uint64,
            1 << 29,
            3,
            9,
            block=WIDE_MATRIX_BLOCK,
            wide=True,
            grid=(1,),
            num_warps=threads // 32,
        )
        expected = ["u64"] * 3 + ["u32"] * 3 + ["u64"] * 2
    elif kind in {"wide-matrix1", "wide-matrix2"}:
        from ..program import _apply_wide_small_matrix

        kernel = _apply_wide_small_matrix
        compiled = kernel.warmup(
            torch.float32,
            torch.float32,
            torch.float32,
            1 << 31,
            3,
            9,
            width=width,
            block=WIDE_MATRIX_BLOCK,
            grid=(1,),
            num_warps=threads // 32,
        )
        expected = ["u64"] * 4 + ["u32"] * 2 + ["u64"] * 2
    elif kind == "product-expansion":
        from ..tiles.product_prefix import _expand_indexed_state

        kernel = _expand_indexed_state
        compiled = kernel.warmup(
            torch.uint64,
            torch.int32,
            torch.uint64,
            12,
            block=EXPANSION_BLOCK,
            grid=(1,),
            num_warps=threads // 32,
        )
        expected = ["u64"] * 3 + ["u32"] + ["u64"] * 2
    elif kind in {"product-prefix", "wide-product-prefix"}:
        from ..tiles.product_prefix import (
            _materialize_indexed_product,
            _materialize_wide_indexed_product,
        )

        kernel = (
            _materialize_wide_indexed_product
            if kind == "wide-product-prefix"
            else _materialize_indexed_product
        )
        compiled = kernel.warmup(
            torch.float32,
            torch.float32,
            torch.int32,
            torch.float32,
            12,
            block=PRODUCT_BLOCK,
            grid=(1,),
            num_warps=threads // 32,
        )
        expected = ["u64"] * 4 + ["u32"] + ["u64"] * 2
    elif width < 3:
        from ..tiles.small import _apply_small_matrix

        kernel = _apply_small_matrix
        compiled = kernel.warmup(
            torch.float32,
            torch.float32,
            torch.float32,
            257,
            3,
            5,
            width=width,
            block=BLOCK,
            grid=(1,),
            num_warps=threads // 32,
        )
        expected = ["u64"] * 3 + ["u32"] * 3 + ["u64"] * 2
    elif kind in {"inplace", "inplace-strided"}:
        from ..tiles.inplace import _apply_inplace_matrix3

        kernel = _apply_inplace_matrix3
        compiled = kernel.warmup(
            torch.float32,
            torch.float32,
            0,
            1,
            2,
            block=BLOCK,
            strided=kind == "inplace-strided",
            grid=(1,),
            num_warps=threads // 32,
        )
        expected = ["u64"] * 2 + ["u32"] * 3 + ["u64"] * 2
    elif kind != "runtime":
        kernel = (
            _apply_strided_matrix3 if kind == "strided" else _apply_precomposed_matrix3
        )
        compiled = kernel.warmup(
            torch.float32,
            torch.float32,
            torch.float32,
            0,
            1,
            2,
            block=BLOCK,
            grid=(1,),
            num_warps=threads // 32,
        )
        expected = ["u64"] * 3 + ["u32"] * 3 + ["u64"] * 2
    else:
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
        expected = ["u64"] * 4 + ["u32"] * 4 + ["u64"] * 2
    if not hopper_only:
        _write_artifact(directory, kind, kernel.cache_key, compiled, expected, 80)
    if cross_compile:
        from triton.backends.compiler import GPUTarget

        if kind == "factor-quad":
            compiled = kernel.warmup(
                *quad_args,
                block=FACTOR_QUAD_BLOCK,
                grid=(1,),
                num_warps=threads // 32,
                hopper_tile=True,
            )
        hopper = triton.compile(
            compiled.src,
            target=GPUTarget("cuda", 90, 32),
            options={"num_warps": threads // 32},
        )
        _write_artifact(directory, kind, kernel.cache_key, hopper, expected, 90)


def _write_artifact(
    directory: Path,
    kind: ArtifactKind,
    source_key: str,
    compiled: CompiledKernel,
    expected: list[str],
    arch: int,
) -> None:
    name = _artifact_name(kind, arch)
    _, symbol, threads, _ = _ARTIFACTS[kind]
    meta = compiled.metadata
    ptx = compiled.asm["ptx"]
    signature = ptx.split(f".entry {symbol}(", 1)[1].split(")", 1)[0]
    if (
        not (
            meta.target.backend == "cuda"
            and meta.target.arch == arch
            and meta.warp_size == 32
            and meta.num_warps * 32 == threads
            and meta.num_ctas == 1
            and meta.shared == _FACTOR_SHARED.get(kind, 0)
            and not (meta.global_scratch_size or meta.profile_scratch_size)
        )
        or re.findall(r"\.param\s+\.(u32|u64)", signature) != expected
    ):
        raise RuntimeError(
            f"unexpected offline Triton CUDA tile ABI for {kind}, shared={meta.shared}"
        )

    binary = compiled.asm["cubin"]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.cubin").write_bytes(binary)
    source_file = kind in {"matrix1", "matrix2"} or kind in _SOURCE_FILES
    source = _source_digest(kind) if source_file else source_key
    if source is None:
        raise RuntimeError("offline Triton matrix kernel source is unavailable")
    manifest = {
        **_identity(source, arch=arch, kind=kind, source_file=source_file),
        "sha256": hashlib.sha256(binary).hexdigest(),
    }
    (directory / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _write_index(directory: Path) -> None:
    """Bundle the exact manifests produced by the two-target wheel build."""
    entries = {}
    for arch in (80, 90):
        for kind in _ARTIFACTS:
            if arch == 80 and kind in _HOPPER_ONLY:
                continue
            name = _artifact_name(kind, arch)
            manifest = json.loads((directory / f"{name}.json").read_bytes())
            binary = (directory / f"{name}.cubin").read_bytes()
            if manifest["sha256"] != hashlib.sha256(binary).hexdigest():
                raise ValueError(f"Invalid binary digest for {name}")
            entries[name] = manifest
    temporary = directory / "index-v1.json.tmp"
    temporary.write_text(json.dumps(entries, sort_keys=True, separators=(",", ":")))
    temporary.replace(directory / "index-v1.json")


def build(
    directory: Path,
    *,
    dense: bool = False,
    small_matrices: bool = False,
    inplace: bool = False,
    product_prefix: bool = False,
    product_expansion: bool = False,
    wide_matrices: bool = False,
    all_kernels: bool = False,
    shard: bool = False,
    include_sm90: bool = False,
) -> None:
    if (
        triton.__version__ != TRITON_VERSION
        or torch.get_device_module("cuda").get_device_capability() != (8, 0)
        or triton.knobs.runtime.debug
        or triton.knobs.compilation.instrumentation_mode
        or triton.knobs.runtime.add_stages_inspection_hook is not None
    ):
        raise RuntimeError("build on SM80 with standard Triton 3.7.1 settings")
    (directory / "index-v1.json").unlink(missing_ok=True)
    if all_kernels:
        for kind in _ARTIFACTS:
            _build_artifact(directory, kind, cross_compile=include_sm90)
        if include_sm90:
            _write_index(directory)
    elif shard:
        shard_kinds: tuple[ArtifactKind, ...] = (*SHARD_ABI, "factor-bridge")
        for kind in shard_kinds:
            _build_artifact(directory, kind, cross_compile=include_sm90)
    elif wide_matrices:
        _build_artifact(directory, "wide-product-prefix")
        _build_artifact(directory, "factor-quad")
        _build_artifact(directory, "factor-bridge")
        _build_artifact(directory, "factor-chain")
        _build_artifact(directory, "factor-triple")
        _build_artifact(directory, "factor-pair")
        _build_artifact(directory, "grouped-matrix")
        _build_artifact(directory, "wide-matrix1")
        _build_artifact(directory, "wide-matrix2")
        _build_artifact(directory, "matrix1")
        _build_artifact(directory, "matrix2")
    elif product_expansion:
        _build_artifact(directory, "product-expansion")
    elif product_prefix:
        _build_artifact(directory, "product-prefix")
    elif inplace:
        _build_artifact(directory, "inplace")
        _build_artifact(directory, "inplace-strided")
    elif small_matrices:
        _build_artifact(directory, "matrix1")
        _build_artifact(directory, "matrix2")
    elif dense:
        _build_artifact(directory, "dense")
        _build_artifact(directory, "strided")
    else:
        _build_artifact(directory, "runtime")
