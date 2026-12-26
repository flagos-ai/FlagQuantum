# Product `QuantumNaturalGradient` vs fully-jitted JAX: cold end-to-end break-even

One A800 GPU, seed 11, one fresh Python process and one fresh
`TRITON_CACHE_DIR` per case. Each case measured with the public product API:

- Triton: `QuantumNaturalGradient(...)` construction, first metric (compile),
  second metric (CUDA graph capture), 20 steady replays, 20 eager calls.
- JAX: `_make_jax_metric(...)` construction, first metric (XLA compile), 20
  steady metric calls. The JAX metric is a single `jax.jit` containing
  `jacfwd` and the Fubini–Study projection (complex128 accumulation for c64).

The JAX side has no CUDA graph capture: `torch.cuda.CUDAGraph` capture of the
jitted JAX metric fails with `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` and this
JAX installation exposes no `jax.experimental.cudagraph`.

## Results

| case | Tri construct s | Tri first s | Tri capture s | Tri steady ms | JAX construct s | JAX first s | JAX steady ms | sustained break-even vs JAX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HVA-B 4×2 c64 | 0.137 | 5.627 | 0.012 | 0.31 | 0.420 | 3.296 | 0.92 | 3385 |
| HVA-S 4×2 c64 | 0.132 | 4.563 | 0.011 | 0.32 | 0.417 | 1.940 | 0.71 | 6056 |
| HEA 4×2 c64 | 0.131 | 2.846 | 0.010 | 0.32 | 0.393 | 2.208 | 0.57 | 1526 |
| QAOA 4×2 c64 | 0.149 | 5.310 | 0.009 | 0.33 | 0.509 | 3.494 | 0.58 | 5975 |
| UCCSD H2 c64 | 0.136 | 2.473 | 0.017 | 0.47 | 0.392 | 3.810 | 0.51 | 1 (sustained) |
| Random 4×3 c64 | 0.149 | 3.546 | 0.012 | 0.31 | 0.436 | 2.625 | 0.71 | 1596 |
| HEA-ring 6×3 c64 | 0.145 | 4.073 | 0.014 | 0.33 | 0.464 | 4.975 | 0.84 | 1 (sustained) |
| HEA 6×4 c64 | 0.147 | 3.977 | 0.016 | 0.35 | 0.474 | 3.562 | 1.64 | 83 |
| HEA 8×2 c64 | 0.157 | 4.543 | 0.013 | 0.33 | 0.462 | 2.900 | 1.08 | 1787 |
| HVA-B 4×2 c128 | 0.135 | 2.535 | 0.025 | 0.90 | 0.410 | 2.902 | 0.82 | none (see below) |
| HEA 4×2 c128 | 0.153 | 2.555 | 0.019 | 0.60 | 0.434 | 2.453 | 0.57 | none (see below) |

`sustained` means Triton's total for N calls
`construction + first + capture + (N-2)*steady` is at or below JAX's
`construction + first + (N-1)*steady` for that N and all larger N (Triton
steady must be faster). For the two complex128 cases Triton is cheaper by first
call (hence the first-crossing value would be 1), but its steady replay is
slightly slower than JAX (0.90 vs 0.82 ms; 0.60 vs 0.57 ms), so there is no
sustained win. Those cells are marked `none`.

Ranges:

- product construction: 0.131–0.157 s; JAX construction: 0.39–0.51 s
- first metric/compile: Triton 2.47–5.63 s; JAX 1.94–4.98 s
- graph capture: 0.009–0.025 s
- steady: Triton 0.307–0.901 ms; JAX 0.51–1.64 ms
- steady Triton is faster in 9/11 cases (the two complex128 cases are slightly slower)
- **sustained end-to-end break-even vs JAX: 83–6056 calls for 7/9 winning c64 cases; 1 call for UCCSD and HEA-ring; none for the two c128 cases**

## Decision

This is enough to keep graph mode **opt-in, not default**:

- For users reusing one plan for a fixed shape many times (typically hundreds
  to thousands of metric calls), the graph path wins end-to-end versus the
  fully-jitted JAX metric.
- For one-off calls or short training horizons, the Triton first compile and
  construction cost often outweighs its steady gain.
- The product API must state the break-even/steady-only scope; it should not go
  into `backend="auto"` based on this evidence.
- The PlatformRuntime `CUDAGraphReplay.replay` path clones its output (unlike
  the earlier benchmark-only graph path), contributing to the small c128
  steady regressions; that is a remaining optimization target.

Data: `product_vs_jax.json`. Per-case raw files: `product_vs_jax_case_*.json`.
