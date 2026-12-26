# Merged fair JAX comparison with QAOA damping restored

This merges the fair baseline campaign
`qng_jax_fulljit_fair_cuda_20261226` with the QAOA-only per-case damping rerun
`qng_qaoa_percase_damping5e3_cuda_20261226`.

- The 10 non-QAOA cases keep the original fair campaign results (damping 1e-3,
  3 seeds).
- QAOA `qaoa_ring_n4_p2_c64` uses per-case damping **5e-3**; its 3 seeds all
  completed and passed parity (the original 1e-3 seed47 had failed strict
  direction parity).
- The worker-level per-case damping override is in `qng_ansatz_suite._worker`
  (`case["damping"]`); the QAOA case now records `damping: 0.005` in the fair
  protocol.
- `failed` is now empty: 99/99 (11 cases × 3 seeds × 3 methods) completed.

## QAOA row (3 seeds, damping 5e-3)

| method | steady metric ms | first s | total s |
| --- | ---: | ---: | ---: |
| Triton fused + graph | **0.373** | 5.19 | 5.59 |
| Triton fused no graph | 3.036 | 5.23 | 5.66 |
| JAX full jit | 0.953 | 3.21 | 4.00 |

Graph/JAX steady ratio: **0.391** (graph ~2.56× faster); no-graph/JAX 3.19×
slower. Other rows are unchanged from
`qng_jax_fulljit_fair_cuda_20261226/README.md`; QAOA's metric values now replace
the old 2-seed 1e-3 row. The stronger QAOA damping is a stability control and
is recorded per case.

`comparison.json` is the merged comparison table; `qaoa_percase_summary.json`
is the source QAOA summary.
