"""Offline launch timings for the bounded CUDA statevector schedule search."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch


@dataclass(frozen=True)
class CudaLaunchCosts:
    """Median launch costs in microseconds."""

    # Matrix variants count qubits mapped to the three lowest state-index bits.
    matrix_1q: tuple[float, ...]
    matrix_2q: tuple[float, ...]
    two_local: tuple[float, ...]
    rz_cx_ry_cx: tuple[float, ...]
    # Fused region variants are indexed by the number of gates minus two.
    diagonal_region: tuple[float, ...]
    cx_region: tuple[float, ...]
    matrix_product: float
    # Per active width and count of low index bits, store short, mixed and dense costs.
    runtime_tiles: tuple[tuple[tuple[float, float, float], ...], ...] = ()
    # One precomposed matrix launch by active width and low index-bit count.
    dense_regions: tuple[tuple[float, ...], ...] = ()
    # CUDA matrix multiplication on the lowest two or three qubits.
    dense_matmul: tuple[float, ...] = ()
    # Runtime CUDA two-qubit updates when no offline matrix artifact is used.
    jit_matrix_2q: tuple[float, ...] = ()
    # Four-qubit factor pair by the number of consecutive active low bits.
    factor_pair: tuple[float, ...] = ()
    factor_triple: tuple[float, ...] = ()
    # Eight-qubit factor costs for zero or one active bit among the lowest three.
    factor_quad: tuple[float, ...] = ()
    # Offline layer schedules require separately validated layout coverage.
    phase_layers: bool = False
    staggered_us: float = 0
    independent_tables: bool = False
    full_factors: bool = False
    # Two four-qubit paths. Index by count of active bits among bits 0..2.
    factor_bridge: tuple[float, ...] = ()
    # Ordered paths, worst median across low-bit subsets of each size.
    factor_chain: tuple[float, ...] = ()
    factor_ring: tuple[float, ...] = ()
    factor_mixed: tuple[float, ...] = ()
    factor_star: tuple[float, ...] = ()

    def factor_counts(
        self,
        masks: list[int],
        quads: bool,
        starts: list[int] | None = None,
    ) -> list[int]:
        """Choose adjacent disjoint factors. A zero mask marks a barrier."""
        widths: tuple[tuple[float, ...], ...] = (self.factor_pair, self.factor_triple)
        if quads and self.factor_quad:
            widths += (self.factor_quad,)
        single = [
            self.matrix_2q[(mask & 7).bit_count()] if mask else 0 for mask in masks
        ]
        saving = [0.0] * (len(masks) + 1)
        counts = [1] * len(masks)
        for i in reversed(range(len(masks))):
            saving[i] = saving[i + 1]
            active = masks[i]
            if active.bit_count() != 2:
                continue
            separate = single[i]
            for j, timings in enumerate(widths, i + 1):
                if j == len(masks) or masks[j].bit_count() != 2 or active & masks[j]:
                    break
                if starts is not None and starts[j] != starts[i] + j - i:
                    break
                active |= masks[j]
                separate += single[j]
                # Pair/triple costs use trailing ones. Quads count low qubits.
                low = (
                    (active & 7).bit_count()
                    if j == i + 3
                    else (active ^ (active + 1)).bit_length() - 1
                )
                if low >= len(timings):
                    continue
                gain = separate - timings[low]
                if gain >= 0.05 * separate and gain + saving[j + 1] > saving[i]:
                    saving[i] = gain + saving[j + 1]
                    counts[i] = j - i + 1
        return counts

    def runtime_tile_us(
        self, width: int, low_bits: int, length: int, dense_two_qubit_gates: int
    ) -> float:
        short, mixed, dense = self.runtime_tiles[width - 2][low_bits]
        cost = short + (length - 3) / 5 * max(0.0, mixed - short)
        return cost + dense_two_qubit_gates / 8 * max(0.0, dense - mixed)


# Measured with benchmarks.statevector_triton_cost_calibration on one idle card.
# The reusable tile and precomposed timings use --tiles-only and --dense-only
# with the slower sampled placement.
_A100_SXM4_40GB: dict[int, CudaLaunchCosts] = {
    24: CudaLaunchCosts(
        matrix_1q=(202, 202),
        matrix_2q=(302, 212, 211),
        two_local=(208, 290, 410),
        rz_cx_ry_cx=(201, 201, 201),
        diagonal_region=(224, 224, 218, 219, 220, 221, 225),
        cx_region=(243, 244, 241, 243, 247, 251, 262),
        matrix_product=11,
        runtime_tiles=(
            ((217, 326, 690), (212, 314, 537), (206, 246, 538)),
            ((261, 289, 508), (217, 237, 461), (211, 222, 451), (207, 221, 452)),
        ),
        dense_regions=((209, 205, 201), (280, 216, 210, 205)),
        dense_matmul=(1200, 600),
        jit_matrix_2q=(240, 337, 243),
    ),
    25: CudaLaunchCosts(
        matrix_1q=(397, 393),
        matrix_2q=(596, 413, 410),
        two_local=(407, 510, 785),
        rz_cx_ry_cx=(396, 395, 394),
        diagonal_region=(417, 417, 411, 413, 413, 415, 418),
        cx_region=(515, 515, 547, 552, 557, 562, 574),
        matrix_product=11,
        runtime_tiles=(
            ((410, 498, 1061), (403, 478, 1059), (397, 477, 1059)),
            ((541, 574, 999), (419, 458, 905), (404, 426, 885), (398, 425, 885)),
        ),
        dense_regions=((403, 397, 393), (555, 420, 405, 397)),
        dense_matmul=(2350, 1150),
        jit_matrix_2q=(432, 630, 446),
    ),
    26: CudaLaunchCosts(
        matrix_1q=(783, 778),
        matrix_2q=(1184, 819, 811),
        two_local=(804, 924, 1259),
        rz_cx_ry_cx=(783, 782, 782),
        diagonal_region=(807, 807, 796, 801, 798, 801, 808),
        cx_region=(1004, 1005, 1361, 1362, 1313, 1316, 1321),
        matrix_product=11,
        runtime_tiles=(
            ((802, 978, 2105), (790, 940, 2102), (781, 939, 2101)),
            ((1023, 1135, 1977), (817, 887, 1792), (793, 832, 1753), (785, 832, 1754)),
        ),
        dense_regions=((795, 784, 779), (1078, 826, 796, 784)),
        dense_matmul=(4600, 2250),
        jit_matrix_2q=(819, 1217, 853),
    ),
    27: CudaLaunchCosts(
        matrix_1q=(1558, 1547),
        matrix_2q=(2361, 1630, 1614),
        two_local=(1602, 1836, 2519),
        rz_cx_ry_cx=(1559, 1557, 1557),
        diagonal_region=(1587, 1586, 1565, 1575, 1568, 1573, 1587),
        cx_region=(1982, 1983, 2700, 2702, 2668, 2670, 2759),
        matrix_product=11,
        runtime_tiles=(
            ((1589, 1940, 4198), (1567, 1866, 4192), (1548, 1866, 4191)),
            (
                (1988, 2218, 3940),
                (1622, 1762, 3570),
                (1572, 1650, 3494),
                (1554, 1644, 3493),
            ),
        ),
        dense_regions=((1591, 1560, 1550), (2114, 1651, 1584, 1557)),
        dense_matmul=(7100, 3500),
        jit_matrix_2q=(1589, 2392, 1645),
    ),
}


def available_state_bytes(device: torch.device) -> int:
    """Include cached allocator blocks that can be reused for state buffers."""
    backend = torch.get_device_module(device)
    free, _ = backend.mem_get_info(device)
    return int(
        free + backend.memory_reserved(device) - backend.memory_allocated(device)
    )


def matches_cuda_model(device: torch.device | None, model: str) -> bool:
    """Match hardware independently of the version checks on kernel artifacts."""
    return (
        device is not None
        and device.type == "cuda"
        and torch.get_device_module(device).is_available()
        and torch.get_device_module(device).get_device_name(device) == model
    )


def _matches_profile(device: torch.device | None, model: str) -> bool:
    if (
        device is None
        or device.type != "cuda"
        or torch.__version__ != "2.13.0+cu126"
        or not matches_cuda_model(device, model)
    ):
        return False
    try:
        triton_version = version("triton")
    except PackageNotFoundError:
        return False
    return triton_version == "3.7.1"


@lru_cache(maxsize=16)
def cuda_launch_costs(
    device: torch.device | None, n_qubits: int
) -> CudaLaunchCosts | None:
    if n_qubits not in _A100_SXM4_40GB or not _matches_profile(
        device, "NVIDIA A100-SXM4-40GB"
    ):
        return None
    return _A100_SXM4_40GB[n_qubits]


# Measured with two live state buffers. Only matrix and paired unary launches
# are calibrated here. The wide selector prices other one-pass steps at the
# measured lower bound for a matrix pass and does not search their schedules.
_A100_WIDE_MATRICES = {
    28: CudaLaunchCosts(
        matrix_1q=(3200, 3150),
        matrix_2q=(3125, 3250, 3230),
        two_local=(3160, 3580, 5150),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(3140, 3450, 5450),
        factor_triple=(3375, 3275, 3750, 4650),
        factor_quad=(3500, 3500),
    ),
    29: CudaLaunchCosts(
        matrix_1q=(6310, 6275),
        matrix_2q=(6230, 6480, 6440),
        two_local=(6310, 7150, 10260),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(6250, 7000, 9200),
        factor_triple=(6340, 6900, 6850, 8800),
        factor_quad=(7100, 7750),
    ),
    30: CudaLaunchCosts(
        matrix_1q=(18469, 12377),
        matrix_2q=(12463, 18859, 12867),
        two_local=(12564, 13003, 30960),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(12650, 15100, 19100),
        factor_triple=(14250, 14500, 15100, 17800),
        factor_quad=(15000, 16500),
    ),
    31: CudaLaunchCosts(
        matrix_1q=(37846, 24705),
        matrix_2q=(24854, 37682, 25709),
        two_local=(25054, 25726, 62249),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(25300, 30200, 38200),
        factor_triple=(26900, 28500, 29800, 35300),
        factor_quad=(30300, 33700),
    ),
}


# SM80 scalar factor schedules share the cut planner with Hopper. Keep these
# timings separate from the general matrix and CUDA Graph admission profiles.
# Reproduce with benchmarks.statevector_triton_factor_calibration, widths 22-27.
_A100_FACTORS = {
    22: CudaLaunchCosts(
        matrix_1q=(81, 81),
        matrix_2q=(68, 81, 81),
        two_local=(77, 106, 141),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(73, 80, 125),
        factor_triple=(86, 93, 95, 111),
        factor_quad=(97, 97),
        phase_layers=True,
        full_factors=True,
        independent_tables=False,
    ),
    23: CudaLaunchCosts(
        matrix_1q=(143, 143),
        matrix_2q=(116, 144, 143),
        two_local=(126, 169, 242),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(120, 121, 183),
        factor_triple=(121, 133, 137, 174),
        factor_quad=(136, 146),
        phase_layers=True,
        full_factors=True,
        independent_tables=True,
    ),
    24: CudaLaunchCosts(
        matrix_1q=(215, 214),
        matrix_2q=(212, 218, 218),
        two_local=(223, 263, 357),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(217, 239, 308),
        factor_triple=(219, 222, 239, 296),
        factor_quad=(245, 249),
        phase_layers=True,
        full_factors=True,
        independent_tables=True,
    ),
    25: CudaLaunchCosts(
        matrix_1q=(411, 409),
        matrix_2q=(408, 420, 418),
        two_local=(418, 483, 677),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(410, 428, 630),
        factor_triple=(412, 438, 451, 629),
        factor_quad=(457, 456),
        phase_layers=True,
        full_factors=True,
        independent_tables=True,
    ),
    26: CudaLaunchCosts(
        matrix_1q=(805, 800),
        matrix_2q=(793, 824, 820),
        two_local=(811, 930, 1316),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(800, 897, 1177),
        factor_triple=(808, 864, 874, 1102),
        factor_quad=(897, 909),
        phase_layers=True,
        full_factors=True,
        independent_tables=True,
    ),
    27: CudaLaunchCosts(
        matrix_1q=(1590, 1582),
        matrix_2q=(1572, 1632, 1623),
        two_local=(1597, 1819, 2597),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(1573, 1745, 2220),
        factor_triple=(1600, 1633, 1834, 2184),
        factor_quad=(1808, 1721),
        phase_layers=True,
        full_factors=True,
        independent_tables=True,
    ),
}


@lru_cache(maxsize=16)
def cuda_ampere_factor_costs(
    device: torch.device, n_qubits: int
) -> CudaLaunchCosts | None:
    """Return the static A100 schedule only for its measured runtime."""
    if n_qubits in _A100_FACTORS and _matches_profile(device, "NVIDIA A100-SXM4-40GB"):
        return _A100_FACTORS[n_qubits]
    return None


# Run python -m benchmarks.statevector_triton_factor_calibration N on H800.
# Each entry is the median across three layouts in the same address-bit bucket.
_H800_WIDE_MATRICES = {
    # At 22-24 qubits compact branch launches can cost more than the
    # full-state passes they replace. Enable graph cuts starting at 25.
    22: CudaLaunchCosts(
        full_factors=True,
        phase_layers=True,
        matrix_1q=(52, 51),
        matrix_2q=(35, 52, 51),
        two_local=(44, 53, 72),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(36, 46, 64),
        factor_triple=(41, 44, 46, 52),
        factor_quad=(46, 50),
    ),
    23: CudaLaunchCosts(
        full_factors=True,
        phase_layers=True,
        matrix_1q=(91, 91),
        matrix_2q=(58, 91, 91),
        two_local=(63, 84, 124),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(59, 66, 109),
        factor_triple=(67, 77, 80, 107),
        factor_quad=(70, 78),
    ),
    24: CudaLaunchCosts(
        full_factors=True,
        phase_layers=True,
        matrix_1q=(170, 169),
        matrix_2q=(102, 170, 170),
        two_local=(107, 150, 228),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(103, 140, 197),
        factor_triple=(113, 119, 135, 165),
        factor_quad=(120, 133),
    ),
    25: CudaLaunchCosts(
        factor_star=(278, 299, 308),
        factor_mixed=(274, 294, 302),
        factor_ring=(291, 323, 337),
        factor_chain=(236, 266, 277),
        factor_bridge=(269, 292, 335),
        full_factors=True,
        independent_tables=True,
        phase_layers=True,
        matrix_1q=(327, 327),
        matrix_2q=(190, 327, 327),
        two_local=(197, 281, 438),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(191, 232, 395),
        factor_triple=(209, 244, 255, 396),
        factor_quad=(221, 215),
    ),
    26: CudaLaunchCosts(
        factor_star=(544, 615, 683),
        factor_mixed=(535, 601, 671),
        factor_ring=(568, 662, 757),
        factor_chain=(464, 547, 641),
        factor_bridge=(516, 554, 586),
        full_factors=True,
        independent_tables=True,
        phase_layers=True,
        matrix_1q=(642, 642),
        matrix_2q=(367, 642, 642),
        two_local=(374, 542, 859),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(367, 526, 742),
        factor_triple=(420, 471, 494, 604),
        factor_quad=(417, 468),
    ),
    27: CudaLaunchCosts(
        factor_star=(1074, 1098, 1327),
        factor_mixed=(1056, 1081, 1310),
        factor_ring=(1131, 1174, 1425),
        factor_chain=(911, 939, 1185),
        factor_bridge=(1013, 1088, 1288),
        full_factors=True,
        independent_tables=True,
        phase_layers=True,
        matrix_1q=(1272, 1272),
        matrix_2q=(720, 1278, 1274),
        two_local=(730, 1068, 1692),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(723, 925, 1423),
        factor_triple=(794, 890, 1017, 1200),
        factor_quad=(821, 791),
    ),
    28: CudaLaunchCosts(
        independent_tables=True,
        phase_layers=True,
        staggered_us=3240,
        matrix_1q=(2534, 2545),
        matrix_2q=(1438, 2536, 2536),
        two_local=(1457, 2116, 3364),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=13,
        factor_pair=(1433, 1827, 3532),
        factor_triple=(1640, 1699, 1851, 2812),
        factor_quad=(1576, 1549),
    ),
    29: CudaLaunchCosts(
        independent_tables=True,
        phase_layers=True,
        matrix_1q=(5055, 5056),
        matrix_2q=(2859, 5058, 5058),
        two_local=(2887, 4201, 6707),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(2859, 3760, 5665),
        factor_triple=(3110, 3311, 3748, 4711),
        factor_quad=(3142, 3587),
    ),
    30: CudaLaunchCosts(
        independent_tables=True,
        phase_layers=True,
        matrix_1q=(10102, 10103),
        matrix_2q=(5673, 10103, 10104),
        two_local=(5705, 8381, 13390),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=11,
        factor_pair=(5679, 7106, 11449),
        factor_triple=(6389, 7244, 8122, 9413),
        factor_quad=(6264, 6841),
    ),
    31: CudaLaunchCosts(
        matrix_1q=(11940, 11628),
        matrix_2q=(11334, 12325, 12306),
        two_local=(11364, 17306, 26152),
        rz_cx_ry_cx=(),
        diagonal_region=(),
        cx_region=(),
        matrix_product=13,
        factor_pair=(11400, 15740, 23264),
        factor_triple=(12878, 13559, 14575, 22742),
        factor_quad=(12726, 13565),
    ),
}


@lru_cache(maxsize=16)
def cuda_wide_matrix_costs(
    device: torch.device, n_qubits: int
) -> CudaLaunchCosts | None:
    if n_qubits in _A100_WIDE_MATRICES and _matches_profile(
        device, "NVIDIA A100-SXM4-40GB"
    ):
        return _A100_WIDE_MATRICES[n_qubits]
    if n_qubits in _H800_WIDE_MATRICES and _matches_profile(device, "NVIDIA H800"):
        return _H800_WIDE_MATRICES[n_qubits]
    return None
