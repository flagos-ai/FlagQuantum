"""Kernel entry points, launch geometry and source dependencies shared by build and load."""

from __future__ import annotations

from typing import Literal, get_args

ARTIFACT_NAME = "runtime_tile_sm80_w3"
KERNEL_NAME = "_apply_runtime_amplitude_tile"
DENSE_ARTIFACT_NAME = "dense_tile_sm80_w3"
DENSE_KERNEL_NAME = "_apply_precomposed_matrix3"
STRIDED_ARTIFACT_NAME = "strided_tile_sm80_w3"
STRIDED_KERNEL_NAME = "_apply_strided_matrix3"
BLOCK = 64
THREADS = 128
PRODUCT_BLOCK = 256
EXPANSION_BLOCK = 512
WIDE_MATRIX_BLOCK = 128
FACTOR_TRIPLE_BLOCK = 16
FACTOR_TRIPLE_SHARED = 8192
FACTOR_QUAD_BLOCK = 8
_FACTOR_SHARED = {
    "staggered": 8192,
    "factor-triple": FACTOR_TRIPLE_SHARED,
    "factor-quad": 8192,
    "factor-bridge": 8192,
    "factor-chain": 8192,
    "factor-star": 8192,
    "factor-mixed": 8192,
    "factor-ring": 8192,
}
TRITON_VERSION = "3.7.1"
ArtifactKind = Literal[
    "shard-bridge1",
    "shard-bridge2",
    "shard-bridge4",
    "shard-bridge5",
    "shard-bridge6",
    "shard-bridge8",
    "shard-bridge9",
    "shard-bridge10",
    "shard-bridge32",
    "shard-bridge33",
    "shard-bridge34",
    "shard-bridge40",
    "shard-bridge41",
    "shard-bridge42",
    "shard-bridge44",
    "shard-bridge45",
    "shard-bridge46",
    "shard-bridge0-low",
    "shard-bridge2-low",
    "shard-bridge4-low",
    "shard-bridge8-low",
    "shard-bridge9-low",
    "shard-bridge10-low",
    "shard-bridge32-low",
    "shard-bridge44-low",
    "shard-tile2",
    "shard-tile3",
    "shard-tile4",
    "shard-tile5",
    "shard-tile6",
    "shard-tile7",
    "shard-tile8",
    "shard-tile8-controlled",
    "shard-bridge-controlled",
    "shard-bridge-oriented0",
    "shard-bridge-oriented1",
    "shard-bridge-oriented2",
    "shard-bridge-oriented3",
    "shard-bridge-oriented4",
    "shard-bridge-oriented5",
    "shard-bridge-oriented6",
    "shard-bridge-oriented7",
    "shard-bridge-oriented8",
    "shard-bridge-oriented9",
    "shard-bridge-oriented10",
    "shard-bridge-oriented11",
    "shard-bridge-oriented12",
    "shard-bridge-oriented13",
    "shard-bridge-oriented14",
    "shard-bridge-oriented15",
    "shard-split2",
    "shard-split3",
    "shard-tile8-low",
    "shard-single",
    "shard-transpose",
    "shard-receive-cx",
    "shard-joint2",
    "shard-joint3",
    "shard-sector-pack2",
    "shard-sector-pack3",
    "shard-sector-unpack2",
    "shard-sector-unpack3",
    "shard-cx",
    "shard-network",
    "shard-x-basis",
    "shard-x-shared",
    "shard-parity",
    "shard-involution",
    "shard-word",
    "shard-rotate2",
    "shard-rotate4",
    "shard-gather2",
    "shard-gather4",
    "shard-codec-int8-encode",
    "shard-codec-int8-encode-24-23",
    "shard-codec-fused-encode",
    "shard-codec-fused-encode-24-23",
    "shard-codec-int8-decode",
    "shard-codec-int8-decode-24-23",
    "shard-codec-int8-to-fp16",
    "shard-codec-fp16-encode",
    "shard-codec-fp16-encode-24-23",
    "shard-codec-fp16-decode",
    "shard-codec-fp16-decode-24-23",
    "runtime",
    "dense",
    "strided",
    "inplace",
    "inplace-strided",
    "matrix1",
    "matrix2",
    "product-prefix",
    "wide-product-prefix",
    "product-expansion",
    "phase-rotation",
    "parity-phases",
    "staggered",
    "factor-pair",
    "factor-triple",
    "factor-quad",
    "factor-bridge",
    "factor-chain",
    "factor-star",
    "factor-mixed",
    "factor-ring",
    "grouped-matrix",
    "wide-matrix1",
    "wide-matrix2",
]
WideArtifactKind = Literal[
    "phase-rotation",
    "parity-phases",
    "staggered",
    "factor-pair",
    "factor-triple",
    "factor-quad",
    "factor-bridge",
    "factor-chain",
    "factor-star",
    "factor-mixed",
    "factor-ring",
    "grouped-matrix",
    "wide-matrix1",
    "wide-matrix2",
    "matrix1",
    "matrix2",
]
_HOPPER_ONLY = frozenset({"factor-star", "factor-mixed", "factor-ring"})


def wide_artifact_kinds(arch: int) -> tuple[WideArtifactKind, ...]:
    """Return the wide kernels packaged for a supported CUDA architecture."""
    return tuple(
        kind
        for kind in get_args(WideArtifactKind)
        if arch == 90 or kind not in _HOPPER_ONLY
    )


_ARTIFACTS: dict[ArtifactKind, tuple[str, str, int, int]] = {
    "runtime": (ARTIFACT_NAME, KERNEL_NAME, THREADS, 3),
    "dense": (DENSE_ARTIFACT_NAME, DENSE_KERNEL_NAME, THREADS, 3),
    "strided": (STRIDED_ARTIFACT_NAME, STRIDED_KERNEL_NAME, 64, 3),
    "inplace": ("inplace_tile_sm80_w3", "_apply_inplace_matrix3", THREADS, 3),
    "inplace-strided": ("inplace_strided_sm80_w3", "_apply_inplace_matrix3", 64, 3),
    "matrix1": ("matrix_sm80_w1", "_apply_small_matrix", 64, 1),
    "matrix2": ("matrix_sm80_w2", "_apply_small_matrix", 64, 2),
    "product-prefix": (
        "product_prefix_sm80",
        "_materialize_indexed_product",
        THREADS,
        0,
    ),
    "wide-product-prefix": (
        "wide_product_prefix_sm80",
        "_materialize_wide_indexed_product",
        THREADS,
        0,
    ),
    "product-expansion": (
        "product_expansion_sm80",
        "_expand_indexed_state",
        THREADS,
        0,
    ),
    "phase-rotation": ("phase_rotation_sm80", "_phase_rotation", THREADS, 1),
    "parity-phases": ("parity_phases_sm80", "_parity_phases", THREADS, 2),
    "staggered": ("staggered_sm80", "_staggered_factors", THREADS, 8),
    "factor-pair": ("factor_pair_sm80", "_apply_factor_pair", THREADS, 4),
    "factor-triple": ("factor_triple_sm80", "_apply_factor_triple", THREADS, 6),
    "factor-quad": ("factor_quad_sm80", "_apply_factor_quad", THREADS, 8),
    "factor-bridge": ("factor_bridge_sm80", "_apply_factor_bridge", THREADS, 8),
    "factor-chain": ("factor_chain_sm80", "_apply_factor_chain", THREADS, 8),
    "factor-star": ("factor_star_sm80", "_apply_factor_star", THREADS, 8),
    "factor-mixed": ("factor_mixed_sm80", "_apply_factor_mixed", THREADS, 8),
    "factor-ring": ("factor_ring_sm80", "_apply_factor_ring", THREADS, 8),
    "grouped-matrix": ("grouped_matrix_sm80", "apply_grouped_matrix", THREADS, 2),
    "wide-matrix1": ("wide_matrix_sm80_w1", "_apply_wide_small_matrix", THREADS, 1),
    "wide-matrix2": ("wide_matrix_sm80_w2", "_apply_wide_small_matrix", THREADS, 2),
}
# Symbol, logical width, block size, dynamic shared bytes, pointer and scalar counts.
# One missing parent per connected path. A disconnected second
# path can also omit its connector and either or both outer slots.
BRIDGE_MASKS = (1, 2, 4, 5, 6, 8, 9, 10, 32, 33, 34, 40, 41, 42, 44, 45, 46)

LOW_BRIDGE_MASKS = (0, 2, 4, 8, 9, 10, 32, 44)

_KINDS: dict[str, ArtifactKind] = {name: name for name in get_args(ArtifactKind)}


def artifact_kind(name: str) -> ArtifactKind:
    """Reject generated names outside the supported artifact set."""
    return _KINDS[name]


ORIENTED_BRIDGES = tuple(artifact_kind(f"shard-bridge-oriented{i}") for i in range(16))

SHARD_ABI: dict[ArtifactKind, tuple[str, int, int, int, int, int]] = {
    **{
        artifact_kind(f"shard-tile{w}"): (
            "_tile",
            w,
            128 if w == 2 else 1 << max(3, 10 - w),
            shared,
            1 + (w + 1) // 2,
            4,
        )
        for w, shared in enumerate((0, 0, 4096, 4096, 4096, 4096, 8192), 2)
    },
    "shard-tile8-controlled": ("controlled_tile", 8, 8, 8192, 5, 4),
    "shard-bridge-controlled": ("controlled_bridge", 8, 8, 8192, 8, 4),
    **dict.fromkeys(ORIENTED_BRIDGES, ("controlled_bridge", 8, 8, 8192, 8, 4)),
    "shard-split2": ("_split_receive", 2, 256, 0, 2, 11),
    "shard-split3": ("_split_receive", 3, 256, 0, 2, 11),
    "shard-tile8-low": ("_tile", 8, 2, 2048, 5, 4),
    "shard-single": ("_single", 1, 256, 0, 2, 2),
    "shard-cx": ("_cx", 2, 256, 0, 1, 3),
    "shard-transpose": ("_transpose", 1, 256, 0, 3, 3),
    "shard-receive-cx": ("_receive_cx", 2, 256, 0, 3, 3),
    "shard-joint2": ("_joint2", 2, 128, 0, 5, 2),
    "shard-joint3": ("_joint3", 3, 128, 0, 6, 2),
    "shard-sector-pack2": ("_move_sectors", 2, 256, 0, 2, 5),
    "shard-sector-pack3": ("_move_sectors", 3, 256, 0, 2, 5),
    "shard-sector-unpack2": ("_move_sectors", 2, 256, 2048, 2, 5),
    "shard-sector-unpack3": ("_move_sectors", 3, 256, 2048, 2, 5),
    "shard-codec-int8-encode": (
        "_shard_codec_int8_encode",
        0,
        256,
        16,
        3,
        9,
    ),
    "shard-codec-int8-encode-24-23": (
        "_shard_codec_int8_encode_24_23",
        0,
        256,
        16,
        3,
        9,
    ),
    "shard-codec-fused-encode": (
        "_shard_codec_fused_encode",
        0,
        256,
        16,
        4,
        9,
    ),
    "shard-codec-fused-encode-24-23": (
        "_shard_codec_fused_encode_24_23",
        0,
        256,
        16,
        4,
        9,
    ),
    "shard-codec-int8-decode": (
        "_shard_codec_int8_decode",
        0,
        256,
        0,
        3,
        9,
    ),
    "shard-codec-int8-decode-24-23": (
        "_shard_codec_int8_decode_24_23",
        0,
        256,
        0,
        3,
        9,
    ),
    "shard-codec-int8-to-fp16": (
        "_shard_codec_int8_to_fp16",
        0,
        256,
        0,
        3,
        0,
    ),
    "shard-codec-fp16-encode": (
        "_shard_codec_fp16_encode",
        0,
        256,
        0,
        2,
        9,
    ),
    "shard-codec-fp16-encode-24-23": (
        "_shard_codec_fp16_encode_24_23",
        0,
        256,
        0,
        2,
        9,
    ),
    "shard-codec-fp16-decode": (
        "_shard_codec_fp16_decode",
        0,
        256,
        0,
        2,
        9,
    ),
    "shard-codec-fp16-decode-24-23": (
        "_shard_codec_fp16_decode_24_23",
        0,
        256,
        0,
        2,
        9,
    ),
    "shard-parity": ("_parity", 0, 256, 0, 1, 2),
    "shard-involution": ("_involution", 0, 256, 2048, 3, 1),
    "shard-network": ("_network", 0, 256, 2048, 4, 1),
    "shard-x-shared": ("_x_shared", 0, 1024, 0, 6, 3),
    "shard-x-basis": ("_x_basis", 0, 256, 0, 6, 3),
    **{
        # Every bridge mixes the low four lane bits, including one-path tiles.
        artifact_kind(f"shard-bridge{mask}"): (
            "_apply_factor_bridge",
            8,
            8,
            8192,
            8,
            4,
        )
        for mask in BRIDGE_MASKS
    },
    **{
        artifact_kind(f"shard-bridge{mask}-low"): (
            "_apply_factor_bridge",
            8,
            2,
            2048,
            8,
            4,
        )
        for mask in LOW_BRIDGE_MASKS
    },
    "shard-word": ("_dense_word", 4, 64, 10240, 2, 2),
    **{
        artifact_kind(f"shard-{op}{w}"): ("_rotations", w, 128, 0, 8, 9)
        for w in (2, 4)
        for op in ("rotate", "gather")
    },
}
for _kind, (_symbol, _width, _block, _shared, _, _) in SHARD_ABI.items():
    _threads = 32 if _kind.endswith("-low") else THREADS
    _ARTIFACTS[_kind] = (_kind.replace("-", "_") + "_sm80", _symbol, _threads, _width)
    _FACTOR_SHARED[_kind] = _shared

# Include local JIT helpers as well as the entry points. A missing file
# disables the fast path, and older cache-key manifests still use Triton.
_SOURCE_FILES: dict[str, tuple[str, ...]] = {
    **{
        k: (
            ("sharding/jit", "factors/quad", "program", "tiles/inplace")
            if k.startswith("shard-tile")
            else (
                "sharding/precompiled",
                "gate_jit",
                "sharding/jit",
                "factors/quad",
                "program",
                "tiles/inplace",
            )
        )
        for k in SHARD_ABI
    },
    **{
        k: (
            "factors/bridge",
            "factors/quad",
            "tiles/inplace",
        )
        for k in SHARD_ABI
        if k.startswith("shard-bridge")
    },
    "shard-parity": ("sharding/involution",),
    "shard-x-basis": ("sharding/x_basis",),
    "shard-x-shared": ("sharding/x_shared", "sharding/x_basis"),
    "shard-involution": ("sharding/involution",),
    "shard-receive-cx": ("sharding/receive", "program", "tiles/inplace"),
    "shard-joint2": ("sharding/joint_receive", "program", "tiles/inplace"),
    "shard-joint3": ("sharding/joint_receive", "program", "tiles/inplace"),
    **dict.fromkeys(
        ("shard-tile8-controlled", "shard-bridge-controlled", *ORIENTED_BRIDGES),
        (
            "sharding/controlled",
            "sharding/jit",
            "factors/quad",
            "program",
            "tiles/inplace",
        ),
    ),
    "shard-split2": ("sharding/split",),
    "shard-split3": ("sharding/split",),
    "shard-sector-pack2": ("sharding/sectors",),
    "shard-sector-pack3": ("sharding/sectors",),
    "shard-sector-unpack2": ("sharding/sectors",),
    "shard-sector-unpack3": ("sharding/sectors",),
    "shard-codec-int8-encode": ("sharding/codec", "tiles/inplace"),
    "shard-codec-int8-encode-24-23": ("sharding/codec", "tiles/inplace"),
    "shard-codec-fused-encode": ("sharding/codec", "tiles/inplace"),
    "shard-codec-fused-encode-24-23": (
        "sharding/codec",
        "tiles/inplace",
    ),
    "shard-codec-int8-decode": ("sharding/codec", "tiles/inplace"),
    "shard-codec-int8-decode-24-23": ("sharding/codec", "tiles/inplace"),
    "shard-codec-int8-to-fp16": ("sharding/codec", "tiles/inplace"),
    "shard-codec-fp16-encode": ("sharding/codec", "tiles/inplace"),
    "shard-codec-fp16-encode-24-23": ("sharding/codec", "tiles/inplace"),
    "shard-codec-fp16-decode": ("sharding/codec", "tiles/inplace"),
    "shard-codec-fp16-decode-24-23": ("sharding/codec", "tiles/inplace"),
    "product-prefix": ("tiles/product_prefix",),
    "wide-product-prefix": ("tiles/product_prefix",),
    "product-expansion": ("tiles/product_prefix",),
    "wide-matrix1": ("program",),
    "wide-matrix2": ("program",),
    "factor-pair": ("factors/pair", "tiles/inplace"),
    "factor-triple": ("factors/triple", "tiles/inplace"),
    "factor-quad": ("factors/quad", "tiles/inplace"),
    "factor-bridge": ("factors/bridge", "factors/quad", "tiles/inplace"),
    "factor-chain": ("factors/tile", "factors/quad", "tiles/inplace"),
    "factor-star": ("factors/paths", "factors/tile", "factors/quad", "tiles/inplace"),
    "factor-mixed": ("factors/paths", "factors/tile", "factors/quad", "tiles/inplace"),
    "factor-ring": ("factors/paths", "factors/tile", "factors/quad", "tiles/inplace"),
    "grouped-matrix": ("tiles/grouped", "tiles/inplace"),
    "phase-rotation": ("tiles/layers", "factors/quad", "tiles/inplace"),
    "parity-phases": ("tiles/layers", "factors/quad", "tiles/inplace"),
    "staggered": ("tiles/layers", "factors/quad", "tiles/inplace"),
}
