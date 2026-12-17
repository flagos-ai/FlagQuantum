# Triton statevector kernels

- [tiles](tiles/) contains amplitude, matrix and product kernels.
- [factors](factors/) implements disjoint factor combinations and connected paths.
- [sharding](sharding/) handles rank-local kernels, sector movement and replay batches.
- [aot/catalog.py](aot/catalog.py) lists launch geometry, symbols and the local
  source files that participate in each artifact digest. Update this catalog when
  a kernel starts calling another JIT helper.

[build_runtime_tile_aot.py](build_runtime_tile_aot.py) builds the artifacts.
[runtime_tile_aot.py](runtime_tile_aot.py) checks compatibility and launches
verified kernels. Keep the catalog importable without Triton or CUDA initialization.
The extraction test imports nested kernel modules under the standalone package name.
