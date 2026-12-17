"""Offline launch timings for the bounded CUDA statevector schedule search."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch


@dataclass(frozen=True)
class CudaLaunchCosts:
    """Median launch costs in microseconds."""

    # Matrix variants count wires mapped to the three lowest state-index bits.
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
    # CUDA matrix multiplication on the lowest two or three wires.
    dense_matmul: tuple[float, ...] = ()
    # Runtime CUDA two-wire updates when no offline matrix artifact is used.
    jit_matrix_2q: tuple[float, ...] = ()
    # Four-wire factor pair by the number of consecutive active low bits.
    factor_pair: tuple[float, ...] = ()
    factor_triple: tuple[float, ...] = ()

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


def _matches_a100_profile(device: torch.device | None) -> bool:
    if (
        device is None
        or device.type != "cuda"
        or torch.__version__ != "2.13.0+cu126"
        or torch.cuda.get_device_name(device) != "NVIDIA A100-SXM4-40GB"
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
    if n_qubits not in _A100_SXM4_40GB or not _matches_a100_profile(device):
        return None
    return _A100_SXM4_40GB[n_qubits]


# Measured with two live state buffers. Only matrix and paired unary launches
# are calibrated here. The wide selector prices other one-pass steps at the
# measured lower bound for a matrix pass and does not search their schedules.
_A100_WIDE_MATRICES = {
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
    ),
}


@lru_cache(maxsize=8)
def cuda_wide_matrix_costs(
    device: torch.device, n_qubits: int
) -> CudaLaunchCosts | None:
    if n_qubits not in _A100_WIDE_MATRICES or not _matches_a100_profile(device):
        return None
    return _A100_WIDE_MATRICES[n_qubits]
