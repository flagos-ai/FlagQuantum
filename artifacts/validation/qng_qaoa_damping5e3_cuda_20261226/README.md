# QAOA seed47 parity restoration at damping 5e-3

## Problem

At the suite default `damping=1e-3`, QAOA `qaoa_ring_n4_p2_c64` seed 47 failed
the strict direction-parity gate in the fair JAX campaign even though the
metric itself was accurate:

- Triton graph: metric max error 1.77e-05, direction relative L2 error 0.00728
- JAX full-jit: metric max error 1.84e-05, direction relative L2 error 0.00510
- tolerance: 0.005

The reference metric has eigenvalues
`[2.75e-07, 5.70e-05, 1.05e-01, 7.96e+00]`; the solve is ill-conditioned at
damping 1e-3, so a small float32 metric error is amplified.

## Fix

Raise QAOA damping from 1e-3 to **5e-3**. On the same seed47 parameter point:

| damping | direction relative L2 error |
| ---: | ---: |
| 1e-3 | 0.00735 |
| 2e-3 | 0.00366 |
| 5e-3 | 0.00146 |
| 1e-2 | 0.00073 |

This is a stability control, not a change to the main suite protocol (other
cases still use damping 1e-3). The QAOA comparison should be read with the
stronger damping noted.

## Protocol and result

`benchmarks/manifests/qng_qaoa_damping5e3_cuda_v1.json`: QAOA ring 4×2 c64,
seeds 11/29/47, three methods (`triton_batched`, `triton_batched_nograph`,
`jax_jacfwd`), 10 steps. **9/9 completed and all parity checks passed.**

Steady metric medians over the three seeds:

- `triton_batched`: **0.364 ms** (0.352–0.551)
- `triton_batched_nograph`: **2.693 ms** (2.647–2.893)
- `jax_jacfwd`: **0.893 ms** (0.817–0.929)

Graph is ~2.46× faster than fully-jitted JAX on this QAOA point; fused Triton
without graph is ~3.0× slower. This restores the full 3-seed QAOA comparison
that was missing from the fair campaign.


Superseded by the per-case damping rerun:
`artifacts/validation/qng_qaoa_percase_damping5e3_cuda_20261226/` (same
damping, main fair protocol semantics). The measured numbers are equivalent;
the per-case artifact is the one merged into the fair comparison.
