# QAOA warm full-step at damping 5e-3 (seed 11)

Aligned QAOA with the main fair protocol's per-case damping 5e-3. Each method
ran cold→warm 100-step QNG on HVA-style QAOA objective; 100 updates; seed 11.

| method | cold s | warm s |
| --- | ---: | ---: |
| graph | 8.684 | 4.471 |
| eager | 8.808 | 4.492 |
| JAX full jit | 7.123 | 4.961 |

At damping 1e-3 the earlier QAOA warm row was graph 4.67, eager 4.50, JAX 4.52
(graph slightly slower than JAX). With damping 5e-3, warm graph is faster than
JAX (0.901×), and also slightly faster than eager. This removes the QAOA
exception in the warm full-step table: graph is faster than JAX in 11/11 cases
at seed 11 and 13/13 (case, seed) configurations.

The warm-cache summary file has the QAOA rows replaced with these values.
