# FlagTree kernel compatibility lane

This lane proves that the shared sources under `flagquantum/simulation/kernels/triton/`
compile and execute when the `triton` Python namespace is owned by the
`flagtree` distribution. It is a compiler-substitution gate, not a second
implementation catalog.

The pinned image supplies Python 3.12, PyTorch 2.13.0 with CUDA 12.9, and GLIBC
2.39. The build installs `flagtree==0.8.0+tileir3.6` from the FlagOS hosted
index. This wheel includes the native NVIDIA backend. Leave
`FLAGTREE_USE_TILEIR` unset to use the CUDA path tested here.

The image preserves the CUDA assembler and headers from the pinned base
image before uninstalling stock Triton. The native NVIDIA backend uses
`TRITON_PTXAS_PATH` and `CPATH` for these files. For local runs, point them
at the CUDA toolkit's `bin/ptxas` and `include` directory respectively.
Start with an empty `TRITON_CACHE_DIR` to verify launcher compilation.

From the repository root, build and run the lane with:

```bash
docker build \
  --file tests/gpu/flagtree/Dockerfile \
  --tag flagquantum-flagtree-kernels:0.8.0 \
  tests/gpu/flagtree

docker run --rm --gpus all \
  --volume "$PWD:/workspace:ro" \
  --workdir /workspace \
  --env PYTHONPATH=/workspace \
  flagquantum-flagtree-kernels:0.8.0 \
  /usr/bin/python3 -m pytest @tests/gpu/flagtree/suite.txt
```

The identity tests fail closed unless package metadata reports `flagtree` as
the sole owner of the `triton` namespace and the active compiler backend is
CUDA. The remaining suite executes every maintained in-repository Triton kernel
family against its existing correctness, gradient, and fallback contracts.

Record the image digest, FlagTree version, FlagQuantum commit, GPU, driver,
PyTorch version, command, and complete pytest result for each hardware run.

## Experimental statevector variants

`FQ_STATEVECTOR_FLAGTREE_VARIANTS=1` enables cataloged single-device forward
kernels for per-sample dense 1q/2q matrices, packed CX, and tiled SWAP. Use
`backend="pytorch"` with a CUDA-interface device and an environment where
`flagtree` owns the `triton` namespace. The route accepts contiguous complex64
operands and falls back for unsupported shapes or gradient-tracked execution.
The FlagTree tests in this lane set the flag themselves and check the selected
launchers against PyTorch.

The experimental dense route also accepts contiguous complex128 on NVIDIA
CUDA. The standalone `statevector.batched_matrix.apply` entry point supports
explicit FP32 product / FP64 accumulation and Double-Single arithmetic. The
latter accepts normalized high/low complex64 words when a two-word output is
needed. FlagQuantum's opt-in route uses native arithmetic for its tensor dtype.
The standalone CX and SWAP operations check 64-bit, 128-bit and paired
Double-Single payloads without using floating-point arithmetic.
