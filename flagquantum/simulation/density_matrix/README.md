# Density-matrix simulation

This package owns exact local density-matrix execution and terminal instrument
numerics. The Torch implementation lives in [torch/](torch/README.md); JAX and
Triton retain their reserved implementation locations and do not declare support.
Catalog authorization lives in dispatch.py. Runtime owns execution lifecycle
and results. Published imports retain flagquantum.simulation.density_matrix.

The package entry points are retained as the published numerical replacement
boundary. The reduction.py and repeated_reset.py import adapters are owned by
Simulation for this layout migration; Their target removal is the next approved breaking release.
Removal requires downstream import usage to be checked and the release migration
policy to permit it; until that release is approved they remain in place.
Consumers outside this package retain method-level imports. The Torch
implementation remains an internal owner; moving files does not change the
published numerical replacement boundary.

Run tests/test_noise.py, tests/unit/test_dynamic_density_matrix.py,
tests/unit/test_terminal_instruments.py and
tests/unit/test_density_matrix_catalog_dispatch.py for physical evolution,
measurement and catalog route checks. tests/unit/test_density_reduction.py
protects the compensated reductions used by QEC consumers.
