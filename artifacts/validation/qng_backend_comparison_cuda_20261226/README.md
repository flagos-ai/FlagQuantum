# Matched Torch / Triton / JAX QNG comparison

Campaign date: 2026-12-26. Device: NVIDIA A800, GPU 1
(`CUDA_VISIBLE_DEVICES=1`). Precision: complex64. Protocol:
`benchmarks/manifests/qng_backend_comparison_cuda_v1.json`.

## Protocol

Canonical `bond_resolved_phase` / `dimer_singlet` open-chain HVA. Five
workloads: 4×1, 4×2, 6×1, 6×2 and 8×1 (qubits × depth). Three seeds each: 11,
29 and 47. Exactly 30 updates per case; `lr=0.03`, `damping=0.001`,
`initial_std=0.02`; layer-block Fubini–Study metric. Every case is a fresh
process with a fresh private Triton cache. First-call/compile cost is included
in each case's first QNG step; first-call, warmup, validation and the 30-step
trajectory are reported separately.

Three matched geometry routes (same Torch objective gradient, metric projection
and damped solve):

| label | implementation |
| --- | --- |
| Torch (autograd Jacobian) | `reverse_jacobian`: `torch.autograd.functional.jacobian` of real/imag state |
| Triton (fused forward tangent) | `fused_forward`: `heisenberg_hva_forward_tangents` (existing Triton kernel) |
| JAX (jacfwd) | `jax_forward`: jitted JAX state function + `jax.jacfwd`, DLPack conversions |

The JAX route returns `jax.jacfwd(state)` (shape `state_dim × n_params`), transposes
it to row tangents, and uses the same `block_metric` as the other two routes.
The benchmark does not claim a framework-level QNG ranking outside this HVA
adapter: Torch's objective gradient is shared by all three, and the comparison
isolates the geometry construction.

## Correctness

All 45 cases completed. `qng_hva_ablation.verify` passed for every case.
Across all cases: maximum metric absolute error `2.98e-7`, maximum direction
relative L2 error `1.61e-3` (protocol tolerance `5e-3`); state/tangent errors
are of the same float32 order. Final relative energy errors agree across
methods to the displayed precision (e.g. 4×2: 1.43–1.60e-6; 6×2: 1.56e-3).

## Headline results

Steady metric construction (median per step, median over three seeds; excludes
the shared objective-gradient and linear-solve work):

| workload | Torch | Triton | JAX | Triton speedup / JAX speedup vs Torch |
| --- | ---: | ---: | ---: | ---: |
| 4×1 | 63.19 ms | 1.060 ms | 1.081 ms | 59.6× / 58.4× |
| 4×2 | 138.51 ms | 1.119 ms | 1.494 ms | 123.8× / 92.7× |
| 6×1 | 319.09 ms | 0.995 ms | 1.587 ms | 320.7× / 201.1× |
| 6×2 | 630.49 ms | 1.541 ms | 2.124 ms | 409.2× / 296.8× |
| 8×1 | 1567.67 ms | 1.173 ms | 1.941 ms | 1335.9× / 807.5× |

Cold start and fixed-budget total show a different ordering because the
reference Torch Jacobian has no compile latency:

| workload | first QNG step Torch / Triton / JAX (s) | 30-update total Torch / Triton / JAX (s) |
| --- | --- | --- |
| 4×1 | 0.468 / 3.492 / 3.297 | 3.670 / 4.848 / 4.804 |
| 4×2 | 0.542 / 5.864 / 4.312 | 6.683 / 7.824 / 6.681 |
| 6×1 | 0.711 / 5.031 / 3.355 | 12.177 / 6.694 / 5.265 |
| 6×2 | 1.036 / 8.948 / 5.685 | 23.644 / 11.850 / 8.857 |
| 8×1 | 1.901 / 6.435 / 4.308 | 52.846 / 8.604 / 6.894 |

Time to the 1% relative-energy target (total time; only 4×2 and 6×2 reach it
for every method): Torch 1.669 / 5.844 s, Triton 6.418 / 9.689 s, JAX
5.214 / 6.794 s. Torch wins this short-horizon time-to-target metric because
the fused tangential kernels pay a large first-call compile cost; this is why
the figure reports cold start, steady metric and fixed-budget total separately.

Other workloads did not reach 1% within 30 updates and are retained without a
time-to-target value. The figure and `aggregated.csv` are the primary evidence;
`aggregated.md` is the human-readable table.

## Figure

- `qng_torch_triton_jax_performance.pdf` (vector)
- `qng_torch_triton_jax_performance.svg` / `.png` (same layout)
- `caption.txt` (panel definitions)
- `aggregated.csv` / `aggregated.json` / `aggregated.md` (all values)

Panels: (a) steady metric time, (b) cold-start first QNG step, (c) total wall
for fixed 30 updates, (d) time to the 1% target, (e) steady-metric speedup
relative to Torch, (f) final relative energy error. Lines/bars are medians over
three seeds; error bars are min–max. Log scales are used where indicated.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=.:benchmarks/src \
  python -m benchmarks.qng_backend_comparison \
  --output artifacts/validation/qng_backend_comparison_cuda_20261226

PYTHONPATH=.:benchmarks/src \
  python -m benchmarks.qng_backend_figure \
  --artifact artifacts/validation/qng_backend_comparison_cuda_20261226 \
  --output artifacts/validation/qng_backend_comparison_cuda_20261226
```

The A800 worktree is a non-git copy; provenance used
`FQ_BENCHMARK_REVISION=eebc3a608bb9517ac370517e2881830a1eebfc2a` and
`FQ_BENCHMARK_SOURCE_DIRTY=1`, plus SHA-256 hashes of the producer files. The
source was dirty because this campaign and the QNG implementation were
uncommitted; `freeze.json` records that fact.

## Limits

One A800, complex64, canonical HVA only, three seeds, 30 updates, short horizon.
The Torch route is an autograd-Jacobian reference, not a tuned torch.compile
kernel; the JAX route is a jitted generic `jax.jacfwd` adapter, not a bespoke
JAX QNG kernel. The Triton route is the existing fused HVA forward-tangent
kernel. Complex128, other ansätze, larger widths, and memory measurements are
not covered; no general scalability claim is made. The small number of seeds
means the error bars are min–max ranges, not confidence intervals.
