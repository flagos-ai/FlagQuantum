# QNG on Triton: final product decision (2026-12-26)

Status: **opt-in fast path productized; not a default/auto route**. This record
is the closeout summary for the fused Triton + CUDA-graph QNG work.

## Public surface

```python
from flagquantum.algorithms.optimization import (
    QNG, QNGOptimizer, OptimizationStage, optimize_hybrid, run_hybrid_vqe)
```

- `QNG(circuit_builder, parameters, damping=1e-3, block_size=None, use_cuda_graph=True)`
  derives the gate plan by autograd-tracing gate angles, fuses Triton
  forward-tangent kernels, and caches a per-plan CUDA graph via PlatformRuntime.
  `metric(parameters)` and `direction(parameters, gradient)` are the geometry
  methods. CUDA + Triton + pure-state statevector are required.
- `QNGOptimizer(qng, lr=0.03)` is the objective-driven wrapper:
  `step(objective, parameters)`, `step_and_cost`, `minimize(..., steps=...)`.
  It differentiates the objective, calls `QNG.direction`, and returns
  `parameters - lr * direction`; it never mutates the input.
- `optimize_hybrid(..., qng_plan=qng)` and `run_hybrid_vqe(..., qng_plan=qng)`
  reuse `QNG.metric` for `OptimizationStage(method="qng")`; without `qng_plan`
  the old `state_function` Jacobian fallback is unchanged. The plan path
  currently requires one parameter group and a matching stage `block_size`.
- The legacy one-shot `quantum_natural_gradient(...)` function is unchanged.

## Evidence (all A800, CUDA_VISIBLE_DEVICES=1)

1. **Fair metric comparison (merged, 99/99 completed, 3 seeds per case):**
   Triton graph vs fully-jitted JAX metric is 0.238–0.706× JAX time in 11/11
   cases (median 0.429×; graph 1.4–4.2× faster); Triton no-graph is 1.56–8.17×
   slower. QAOA seed47 parity was restored by the per-case damping 5e-3;
   all other cases use 1e-3.
   [merged README](../qng_jax_fulljit_fair_qaoa_merged_cuda_20261226/README.md)
2. **Metric-level product break-even:** construction ~0.14–0.17 s; first
   metric compile 2.4–5.7 s; graph capture ~6–24 ms; steady graph 0.32–0.90 ms;
   eager 1.22–7.14 ms. Break-even vs eager: **5–18 metric calls**.
   [break-even README](../qng_product_break_even_cold_cuda_20261226/README.md)
3. **End-to-end metric vs JAX (fresh process):** graph needs thousands of calls
   to amortize compile on most c64 cases; c128 has a small steady regression
   from the PlatformRuntime replay clone.
   [end-to-end README](../qng_product_vs_jax_endtoend_cuda_20261226/README.md)
4. **Full QNG step, cold (4 cases × 3 seeds × 100 steps):** shared gradient
   (~37 ms) and validation (~13 ms) dominate; geometry graph ~0.88 ms vs JAX
   ~1.27 ms. 100-step median graph 8.475 s vs eager 9.064 s vs JAX 8.960 s;
   graph beats JAX in 3/4 cases.
   [full-step README](../qng_product_full_step_cuda_20261226/README.md)
5. **Warm persistent-cache full-step, all 11 cases:** graph 11/11 cases faster
   than fully-jitted JAX at seed 11 after QAOA damping alignment; 13/13
   (case,seed) configurations; graph/JAX ratio 0.720–0.956. Warm graph beats
   eager 10/11 (HEA c64 exception). Cold→warm medians: graph 1.754×, eager
   1.711×, JAX 1.337×. [warm README](../qng_product_full_step_warmcache_cuda_20261226/README.md)
6. **User entry validation (100 steps):** manual QNG, `QNGOptimizer.minimize`,
   and `optimize_hybrid(qng_plan)` produce bitwise-identical final parameters
   and matching histories; all capture a graph. Timing differences are
   explained by whether a post-update validation evaluation is done.
   [entry validation README](../qng_optimizer_entry_validation_cuda_20261226/README.md)

## Decision

- Keep CUDA-graph QNG as an **explicit opt-in** product path, not in
  `backend="auto"`.
- Use `QNGOptimizer` / `qng_plan` for repeated fixed-shape workloads with a
  reusable persistent Triton cache; cold, one-shot, or short-horizon use is
  not a clear win.
- Do not add another QNG metric implementation; all public entry paths call
  the same `QNG` geometry.
- Do not further optimize kernels unless new evidence changes the tradeoff.

## Known limits

- `qng_plan` path is single parameter group; stage `block_size` must match.
- QAOA uses per-case damping **5e-3** as a stability control; other cases 1e-3.
- `use_cuda_graph` requires CUDA + Triton; complex64 uses fused kernels,
  complex128 uses a batched-matrix path. Capture failure is not a silent
  fallback in the product plan; optimizer path retains `state_function`
  fallback when no plan is supplied.
- Warm-cache full-step is seed11 for 10 cases (HVA-B c64 has 3 seeds); not a
  3-seed result for all 11.
- Full step remains dominated by shared objective-gradient and validation work.

## Not done / optional future work

- Full 3-seed warm-cache for all 11 cases (costly; would strengthen the claim).
- Multi-group `qng_plan` support.
- Avoid the replay output clone in the PlatformRuntime graph helper (small c128
  regression).
