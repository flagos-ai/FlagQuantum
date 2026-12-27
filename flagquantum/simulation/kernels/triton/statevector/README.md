# Triton statevector kernels

Start with the operation being changed. The runtime owns communication and
stream lifetimes. These modules implement rank-local computation.

| Operation | Entry point | Implementation |
| --- | --- | --- |
| Local gates and gradients | [gates.py](gates.py) | [Matrix and transpose](sharding/local.py), [CX and control packing](sharding/control.py), [JIT kernels](gate_jit.py) |
| Measurement and gradients | [measurement.py](measurement.py) | Full probabilities in the entry point, [marginals](readout/marginal.py), [Pauli expectations](readout/pauli.py) |
| Matrix fusion | [tiles](tiles/) | Amplitude tiles, in-place updates, grouped matrices and product prefixes |
| Factored gates | [factors](factors/) | Disjoint factor combinations and connected paths |
| Shard transport kernels | [sharding](sharding/) | Sector movement, receive fusion and replay batches |

## FP64 batched matrices

Native complex128 and complex64 with FP64 accumulation share a Triton
kernel across ordered target bit positions for each input type, row size
and gate width. The runtime inserts gaps in increasing bit order and uses
the original operand order for matrix rows and columns. Strides and state
indices are 64-bit. Changing the target alone does not require a new JIT
specialization.

## Offline CUDA artifacts

1. [catalog.py](aot/catalog.py) declares symbols, launch geometry and the
   transitive JIT source dependencies. Add helper files to each affected
   source list. Keep the catalog importable without Triton or a CUDA context.
2. [build_runtime_tile_aot.py](build_runtime_tile_aot.py) parses the build
   command. [compiler.py](aot/compiler.py) compiles variants and writes
   metadata. Run the module with `--help` without importing the compiler.
3. [validation.py](aot/validation.py) checks source digests, manifests and
   binary identity. [runtime_tile_aot.py](runtime_tile_aot.py) selects a
   compatible kernel and loads it into the active context.
4. [launch.py](aot/launch.py) packs operands and submits on the current
   CUDA stream. [sharding/aot.py](sharding/aot.py) owns shard-specific ABIs.

Run the cold AOT, shard AOT and standalone Triton extraction tests after
moving a module. Rebuild the binaries before running the wheel check.
