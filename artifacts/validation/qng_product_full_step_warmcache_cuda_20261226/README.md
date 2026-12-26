# Persistent-cache (cold→warm) full QNG step comparison — all 11 suite cases

Every (case, seed, method) run uses one persistent cache across two fresh
processes: `cold` starts with an empty cache and populates it; `warm` starts a
new process against the same cache. Both Triton and JAX persistent caches were
enabled (JAX: `jax_compilation_cache_dir` with
`jax_persistent_cache_min_compile_time_secs=0.0`).

Coverage: all 11 suite cases at seed 11, plus HVA-B c64 at seeds 29 and 47
→ 13 (case, seed) configurations × 3 methods = **39 runs per phase**. Each run
is 100 full QNG steps on the suite objective (`lr=0.03`, `damping=1e-3`).
Times below are warm 100-step totals including setup, for seed 11. QAOA uses
per-case damping 5e-3 to match the fair protocol; the other cases use 1e-3.

| case | graph s | eager s | JAX s | graph/JAX |
| --- | ---: | ---: | ---: | ---: |
| HEA-ring 6×3 c64 | 3.61 | 3.91 | 5.01 | 0.720 |
| HEA 4×2 c128 | 3.09 | 3.19 | 3.40 | 0.908 |
| HEA 4×2 c64 | 2.50 | 2.22 | 3.01 | 0.832 |
| HEA 6×4 c64 | 4.34 | 4.38 | 5.26 | 0.825 |
| HEA 8×2 c64 | 3.36 | 3.86 | 4.25 | 0.792 |
| HVA-B 4×2 c128 | 6.03 | 7.08 | 7.00 | 0.861 |
| HVA-B 4×2 c64 | 6.38 | 6.51 | 6.68 | 0.956 |
| HVA-S 4×2 c64 | 4.99 | 5.30 | 5.23 | 0.953 |
| QAOA 4×2 c64 (damping 5e-3) | 4.47 | 4.49 | 4.96 | 0.901 |
| Random 4×3 c64 | 2.98 | 3.06 | 3.67 | 0.811 |
| UCCSD H2 c64 | 6.92 | 7.56 | 8.34 | 0.830 |

## Findings

- Warm graph is faster than warm JAX in **11/11 cases at seed 11** (after QAOA
  is aligned to damping 5e-3; graph 4.47 vs JAX 4.96 s).
- Across all **13 (case, seed) configurations**, graph is faster than JAX in
  **13/13**; warm graph/JAX ratios are 0.720–0.956.
- HVA-B c64 at all 3 seeds: graph 6.22–6.38 s vs JAX 6.68–7.01 s.
- Warm graph is faster than eager in 10/11 seed-11 cases; HEA c64 (2.50 vs
  2.22 s) is the remaining exception.
- Cold→warm median speedups over the 39 paired runs: graph **1.754×**,
  eager **1.711×**, JAX **1.337×**. Persistent caches help both sides, not
  only Triton.
- Full-step cost remains dominated by shared gradient and validation work; even
  where graph wins, the margin over eager is modest.

## Conclusion

After aligning QAOA to damping 5e-3, warm persistent-cache graph wins **11/11
cases at seed 11** and **13/13 (case, seed) configurations** against fully-jitted
JAX. The margin over eager is still modest (10/11; HEA c64 is the exception),
and cold-cache JAX often wins. This supports keeping graph as an opt-in fast
path, not a default or universal claim.

Data: `warm_cache_summary.json` and per-run files in `cold/` and `warm/`.
