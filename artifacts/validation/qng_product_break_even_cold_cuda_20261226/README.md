# Productized QuantumNaturalGradient break-even benchmark

Every case ran in a **fresh Python process with a fresh TRITON_CACHE_DIR** on
one A800, using the public `flagquantum.algorithms.optimization.QuantumNaturalGradient`
(automatic gate-plan derivation, fused Triton kernels, PlatformRuntime CUDA
graph capture), seed 11. Per case: 1 construction, first metric (JIT compile),
second metric (capture + replay), 20 sequential steady replays, then 20 eager
(no-graph) steady calls in the same process.

| case | construct s | first metric s | capture s | steady ms | eager ms | break-even calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HVA-B 4×2 c64 | 0.147 | 5.672 | 0.022 | 0.35 | 1.67 | 18 |
| HVA-S 4×2 c64 | 0.147 | 4.618 | 0.012 | 0.32 | 1.33 | 13 |
| HEA 4×2 c64 | 0.145 | 2.941 | 0.012 | 0.33 | 1.22 | 14 |
| QAOA 4×2 c64 | 0.172 | 5.158 | 0.006 | 0.34 | 1.27 | 7 |
| UCCSD H2 c64 | 0.139 | 2.444 | 0.017 | 0.46 | 4.30 | 6 |
| Random 4×3 c64 | 0.141 | 3.412 | 0.011 | 0.32 | 1.50 | 11 |
| HEA-ring 6×3 c64 | 0.150 | 3.976 | 0.015 | 0.32 | 2.32 | 9 |
| HEA 6×4 c64 | 0.152 | 3.811 | 0.020 | 0.35 | 2.80 | 10 |
| HEA 8×2 c64 | 0.145 | 4.326 | 0.013 | 0.33 | 2.04 | 9 |
| HVA-B 4×2 c128 | 0.143 | 2.443 | 0.024 | 0.90 | 7.14 | 5 |
| HEA 4×2 c128 | 0.150 | 2.409 | 0.019 | 0.60 | 4.57 | 6 |

Ranges:

- construction (automatic gate-plan derivation): **0.139–0.172 s**
- first metric (kernel compile, fresh cache): **2.409–5.672 s**
- graph capture: **5.7–24.2 ms**
- steady graph replay: **0.321–0.900 ms**
- eager steady (same fused kernels, no graph): **1.224–7.136 ms**
- break-even versus eager Triton: **5–18 metric calls**

The break-even compares, per case, `first + capture + (N-2)*steady` with
`first + (N-1)*eager`, including the measured compile and capture costs. Graph
capture itself is small (6–24 ms) compared with first-call compile; the graph
amortizes after roughly 5–18 calls for these shapes. Compared with the fair
fully-jitted JAX steady metric from `qng_jax_fulljit_fair_cuda_20261226`, the
productized graph steady metric is **1.35–6.08× faster in 11/11 cases**.

`product_break_even.json` is the combined data; the per-case raw files are
`product_break_even_case_*.json`. Note that JAX compile/first-call was not
measured in this product break-even run (JAX numbers are steady-state values
from the separate fair campaign), so this is a graph-vs-eager break-even, not a
full JAX end-to-end comparison.
