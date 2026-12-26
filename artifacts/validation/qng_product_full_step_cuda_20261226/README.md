# Full QNG optimizer-step comparison: product graph/eager Triton vs fully-jitted JAX

4 representative cases × 3 seeds × 3 methods, 100 QNG updates each, one fresh
Python process and fresh `TRITON_CACHE_DIR` for every case/method/seed run.
Protocol: `damping=1e-3`, `lr=0.03`, `initial_std=0.02`, shared Torch objective
gradient from the HVA-Heisenberg objective. `graph` = `QuantumNaturalGradient(..., use_cuda_graph=True)`;
`eager` = same product class with `use_cuda_graph=False`; `jax` = the fully
jitted JAX metric (`jacfwd` + Fubini–Study projection) plus Torch solve.

Times below are 3-seed medians and include plan/JAX-metric construction (`setup`).
`10-step` / `100-step` totals also include every step's validation energy.
The final relative energy error is the median over seeds.

| case | graph 10/100 s | eager 10/100 s | JAX 10/100 s | target-time s graph/eager/JAX | final relative error |
| --- | --- | --- | --- | --- | ---: |
| HVA-B 4×2 c64 | 6.29 / 11.02 | 6.29 / 11.28 | 4.24 / 9.22 | 5.94 / 5.90 / 3.97 | ~1.0e-7 |
| HEA 4×2 c64 | 2.49 / 4.29 | 2.47 / 4.34 | 3.27 / 5.10 | none (not reached) | 3.55e-2 |
| UCCSD H2 c64 | 3.17 / 9.15 | 3.16 / 9.55 | 5.84 / 11.99 | 2.72 / 2.75 / 5.41 | 1.22e-6 |
| HVA-B 4×2 c128 | 3.13 / 7.82 | 3.18 / 8.60 | 3.84 / 8.71 | 2.76 / 2.79 / 3.53 | 7.5e-14 |

- `graph` is slightly faster than `eager` at 100 steps in **4/4** cases
  (1.2–9.1%; median 8.475 vs 9.064 s). The gain is modest because the full
  step is dominated by the shared gradient and validation work.
- `graph` beats JAX at 100 steps in **3/4** cases (HEA −16%, UCCSD −24%,
  HVA-B c128 −10%), but **loses on HVA-B c64** (11.02 vs 9.22 s, +20%).
- The same seed reaches the same target step under all three methods; the
  number of steps to target is unchanged (target steps per seed are in
  `full_step_summary.json`). HEA never reaches the 1% relative-energy target in
  100 steps under any method.
- Phase medians across seeds: gradient **37.2 ms**, validation **12.9 ms**,
  geometry **graph 0.88 ms / eager 3.69 ms / JAX 1.27 ms** per step. The
  metric-only speed advantage therefore shrinks in a full step.
- Median CUDA peak allocation in these small cases: ~16 MB.
- Final relative-energy errors agree across methods to the shown precision;
  the direction solve has tiny floating-point differences.

## Conclusion

The metric-level break-even does **not** directly translate to a universal
full-step win: the full step is dominated by objective gradient + validation.
The product `QuantumNaturalGradient` graph path gives a modest, consistent gain
over eager Triton (4/4) but only a mixed advantage over fully-jitted JAX (3/4).
This supports keeping graph mode **opt-in** and not placing it in
`backend="auto"`.

Per-case/per-seed raw data: `full_step_case_*.json`; aggregated medians:
`full_step_summary.json`.
