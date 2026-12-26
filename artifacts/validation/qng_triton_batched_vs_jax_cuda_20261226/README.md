# Generic batched forward-tangent Triton QNG vs JAX jacfwd

## Implementation

`benchmarks/qng_batched_triton.py` builds a parameter-aware gate plan for HVA
bond/shared parity, hardware-efficient, QAOA, random circuit and UCCSD H2.
`state[0]` is primal and `state[1:]` are tangent lanes.

The complex64 path uses the fused kernels in
`benchmarks/qng_batched_triton_kernels.py`: one Triton launch per parameterized
1q/2q gate computes `U = cos(θ/2) I + sin(θ/2)(−iP)` and adds the derivative
term `scale · (−½ sin I + ½ cos(−iP)) · primal` only in the matching parameter
lane. Static gates (`cx`, `h`, `x`, `z`, UCCSD constant `rx`) use shared-matrix
fused static kernels rather than per-lane `(P+1,w,w)` matrix batches.

`SuiteGeometry.triton_batched` wraps the tangent computation in a cached
`torch.cuda.CUDAGraph` (for both complex64 and complex128): the first call
warms/compiles, the second captures, and later calls copy the current
parameters into the static capture buffer and replay. This removes the
per-gate Python/Triton launch latency from the measured metric time; it is a
benchmark-level graph cache, not yet a public Module runtime route.

## Protocol and correctness

11 ansatz cases × 3 seeds × 10 fixed updates. 66 cases ran; 64 completed.
Two QAOA seed47 cases fail the strict direction-parity gate:
`qaoa_ring_n4_p2_c64-triton_batched-47` and
`qaoa_ring_n4_p2_c64-jax_jacfwd-47` (the same ill-conditioned damped-solve
point; metric errors ~1e-5). They are excluded from comparison rows, so the
QAOA row uses two seeds. All other parity checks pass.

## Results (median over seeds)

| case | Triton steady ms | JAX steady ms | Triton/JAX | Triton first s | JAX first s | Triton total s | JAX total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HVA-B 4×2 c64 | 0.45 | 1.78 | 0.25× | 5.99 | 4.51 | 6.62 | 5.52 |
| HVA-S 4×2 c64 | 0.49 | 1.33 | 0.37× | 4.88 | 2.43 | 5.36 | 3.27 |
| HEA 4×2 c64 | 0.36 | 1.21 | 0.30× | 3.15 | 4.10 | 3.73 | 5.06 |
| QAOA 4×2 c64 | 0.42 | 1.62 | 0.26× | 5.28 | 3.75 | 5.69 | 4.55 |
| UCCSD H2 c64 | 0.47 | 1.38 | 0.34× | 4.21 | 7.29 | 4.95 | 8.42 |
| Random 4×3 c64 | 0.40 | 1.74 | 0.23× | 3.68 | 4.39 | 4.29 | 5.40 |
| HEA-ring 6×3 c64 | 0.49 | 2.14 | 0.23× | 4.21 | 6.68 | 5.11 | 7.94 |
| HEA 6×4 c64 | 0.45 | 2.42 | 0.18× | 4.11 | 5.83 | 5.05 | 7.11 |
| HEA 8×2 c64 | 0.42 | 2.45 | 0.17× | 4.54 | 5.24 | 5.56 | 6.69 |
| HVA-B 4×2 c128 | 0.85 | 1.61 | 0.53× | 2.73 | 3.89 | 3.33 | 4.92 |
| HEA 4×2 c128 | 0.54 | 1.37 | 0.40× | 2.74 | 2.98 | 2.98 | 3.62 |

- **Steady metric: Triton is now faster in 11/11 cases**, by **1.9–5.8×**
  (ratio 0.17–0.53). This is after the fused 1q/2q kernels plus the CUDA-graph
  cached tangent path.
- Triton is faster on first QNG step in 8/11 and on 10-step total in 8/11;
  HVA-B, HVA-S and QAOA still lose those measures because of kernel-compile
  cost in the first call. The CUDA graph is captured during `verify()` in
  `oracle_seconds` (0.1–0.33 s in the checked cases), which is excluded from
  `first_call` and `total_measured`; the reported first-call numbers include
  kernel compile but not graph-capture cost.
- Before the fused/graph work the Triton steady metric was 4.0–13.1× slower
  than JAX; the intermediate fused-only campaign was 1.49–10.94× slower.

## Remaining work

The steady-metric result is for a CUDA-graph-captured, per-workload metric
path with static parameter buffers, not a general transparent `fq.Module`
runtime path. Remaining items:
1. expose graph-safe buffers/capture as a production route rather than a
   benchmark-level `SuiteGeometry` cache;
2. decide the public policy for graph capture and memory pools;
3. retest warm-up/cold-start semantics outside this campaign.

Exact per-case values are in `comparison.json`.

## Figure

`qng_triton_fused_vs_jax.pdf` (vector), `.png` (300 dpi) and `.svg`:
(a) steady metric time, (b) first QNG step, (c) 10-step total, (d) steady-metric
speedup JAX/Triton. See `caption.txt`.
