"""Compiler identity required by the NVIDIA TLE kernel tests."""

from flagquantum.simulation.kernels.provenance import triton_compiler_provenance


def require_flagtree_provider() -> None:
    distribution, version, integration_path, status = triton_compiler_provenance()
    assert (distribution, integration_path, status) == (
        "flagtree",
        "flagtree",
        "resolved",
    )
    assert version in {"0.7.0", "0.8.0+tileir3.6"}
