# Fair-baseline check: fully jitted JAX QNG metric vs Triton

## Baseline changes

- JAX metric is now one `jax.jit` function: `jax.jacfwd(state)` plus the
  Fubini–Study metric assembly in JAX, not the earlier JAX-Jacobian-then-Torch
  `block_metric` path.
- For complex64 states the metric accumulation is cast to complex128 under
  `jax_enable_x64=True`, because a float32 JAX reduction gave direction-parity
  errors on ill-conditioned cases. With x64 accumulation parity passes.
- This protocol compares:
  - `triton_batched`: fused kernels + benchmark-level CUDA graph cache;
  - `triton_batched_nograph`: the same fused kernels without the CUDA graph;
  - `jax_jacfwd`: the fully jitted JAX metric baseline above.

We also tried `torch.cuda.CUDAGraph` around the jitted JAX metric. It fails with
`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` (JAX runs on its own stream and the
Python wrapper calls `jax.block_until_ready`). The installed JAX exposes no
`jax.experimental.cudagraph` module. Thus the current JAX baseline has no
equivalent graph cache; this is a remaining asymmetry, not a claim that JAX
cannot be captured by some other JAX-native mechanism.

## Protocol and correctness

11 ansatz cases × 3 seeds. 99 cases ran; 96 completed. Three QAOA seed47 cases
failed the strict direction-parity gate: both Triton variants and JAX
(`qaoa_ring_n4_p2_c64-*-47`). All other parity checks pass. QAOA comparison
rows therefore use two seeds for every method. The failures are the same
ill-conditioned damped-solve point seen in earlier campaigns.

## Results (steady metric, medians over seeds)

| case | Triton fused + graph (ms) | Triton fused no graph (ms) | JAX full jit (ms) | graph/JAX | no-graph/JAX |
| --- | ---: | ---: | ---: | ---: | ---: |
| HVA-B 4×2 c64 | 0.43 | 2.08 | 1.12 | 0.39 | 1.86 |
| HVA-S 4×2 c64 | 0.56 | 1.72 | 1.10 | 0.51 | 1.56 |
| HEA 4×2 c64 | 0.39 | 2.02 | 0.72 | 0.54 | 2.81 |
| QAOA 4×2 c64 | 0.70 | 2.08 | 0.96 | 0.73 | 2.16 |
| UCCSD H2 c64 | 0.41 | 5.17 | 0.88 | 0.47 | 5.87 |
| Random 4×3 c64 | 0.43 | 2.36 | 1.00 | 0.43 | 2.37 |
| HEA-ring 6×3 c64 | 0.45 | 4.85 | 1.20 | 0.37 | 4.03 |
| HEA 6×4 c64 | 0.51 | 8.52 | 2.13 | 0.24 | 4.00 |
| HEA 8×2 c64 | 0.61 | 4.82 | 1.48 | 0.41 | 3.26 |
| HVA-B 4×2 c128 | 0.86 | 7.53 | 1.22 | 0.71 | 6.20 |
| HEA 4×2 c128 | 0.53 | 7.88 | 0.96 | 0.55 | 8.17 |

- **Without CUDA graph, JAX full-jit wins all 11 cases**; Triton is
  **1.56–8.17× slower** (no-graph/JAX ratio 1.56–8.17).
- **With the Triton CUDA graph, Triton wins all 11 cases**; ratio 0.24–0.73,
  i.e. **1.37–4.17× faster** than the fully jitted JAX baseline.
- Therefore the earlier claim must be qualified: the steady-metric win is
  produced by the graph cache, not by kernel fusion alone against a fair JAX
  baseline.
- First QNG step: both Triton variants win 6/11; 10-step total: both win 8/11.
  CUDA-graph capture time remains inside the excluded `oracle_seconds` and is
  not included in first/total; this is still an outstanding fairness gap.

## Conclusion

Current evidence supports only:

> **With specialist fused Triton kernels and a CUDA-graph cached metric,
> Triton is faster than a fully-jitted generic JAX metric in steady state.
> With the same fused kernels but no graph, JAX wins all cases.**

A genuinely equal-effort report still needs a JAX-native graph capture (or an
equivalent captured JAX callable) and capture cost counted in first/total. Until
then, the result is not a framework-level verdict or a production readiness
claim.


Note: QAOA seed47 parity was later restored with damping=5e-3 in
`artifacts/validation/qng_qaoa_damping5e3_cuda_20261226/README.md` (9/9 pass).
The QAOA rows in this artifact remain the 1e-3 protocol and use two seeds.


**Superseded QAOA row:** the per-case damping fix and 3-seed QAOA row are in
`artifacts/validation/qng_jax_fulljit_fair_qaoa_merged_cuda_20261226/README.md`.
All other rows here remain the original 1e-3 fair results.
