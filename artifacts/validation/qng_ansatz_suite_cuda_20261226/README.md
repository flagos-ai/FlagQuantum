# Multi-ansatz Torch / Triton / JAX QNG comparison

Campaign date: 2026-12-26. Device: NVIDIA A800, GPU 1
(`CUDA_VISIBLE_DEVICES=1`). Protocol:
`benchmarks/manifests/qng_ansatz_suite_cuda_v1.json`.

## Scope

11 ansatz cases × 3 seeds (11, 29, 47) × 3 geometry routes × 10 fixed updates.
The suite uses the **full** Fubini–Study metric (no layer-block masking) so that
all ansatz classes share one metric definition. Parameter initialisation is
`N(0, 0.02^2)`; `lr=0.03`, `damping=1e-3`. Each case is a fresh process with a
fresh private Triton cache. This suite is separate from the earlier layer-block
HVA campaign: its Torch/Triton adapters are also different (below).

| case | family | qubits | depth/layers | params | precision |
| --- | --- | ---: | ---: | ---: | --- |
| HVA-B 4×2 | HVA bond_resolved_phase | 4 | 2 | 26 | complex64 |
| HVA-S 4×2 | HVA shared_parity | 4 | 2 | 12 | complex64 |
| HEA 4×2 | hardware-efficient (RY/RZ + CX ladder) | 4 | 2 | 16 | complex64 |
| QAOA 4×2 | QAOA MaxCut ring | 4 | p=2 | 4 | complex64 |
| UCCSD H2 | UCCSD, H2 STO-3G | 4 | 1 | 3 | complex64 |
| Random 4×3 | random RY/RZ + random CX pairs | 4 | 3 | 24 | complex64 |
| HEA-ring 6×3 | hardware-efficient circular (non-nearest ring CX) | 6 | 3 | 36 | complex64 |
| HEA 6×4 | hardware-efficient linear | 6 | 4 | 48 | complex64 |
| HEA 8×2 | hardware-efficient linear (larger width) | 8 | 2 | 32 | complex64 |
| HVA-B 4×2 c128 | HVA bond_resolved_phase | 4 | 2 | 26 | complex128 |
| HEA 4×2 c128 | hardware-efficient linear | 4 | 2 | 16 | complex128 |

QAOA uses the ring edge list `(0,1),(1,2),...,(n-1,0)` and the matching
`maxcut_hamiltonian` matrix. UCCSD uses the H2 active-space Hamiltonian from
`create_molecular_hamiltonian` (2 orbitals, 2 electrons; dense 16×16 matrix from
its Observable terms; ground energy −1.1372701747). HVA/HEA/random use the
same open Heisenberg chain Hamiltonian already used by the HVA campaign.

## Implementations

- **Torch (autograd Jacobian)**: `torch.autograd.functional.jacobian` of the
  real and imaginary state from `fq.run(..., ExecutionOptions(backend="pytorch"))`,
  `vectorize=False`. `vectorize=True` fails inside the existing Triton
  statevector backward under vmap, so the generic suite uses the non-vectorized
  route. This is a reference implementation, not `torch.compile`.
- **JAX (jacfwd)**: jitted JAX state function + `jax.jacfwd`, DLPack in/out.
  JAX builders are jnp/tracer-compatible copies of the HVA/HEA/QAOA/UCCSD/random
  gate builders.
- **Triton (generic statevector JVP)**: one `fq.jvp` per parameter through the
  generic `fq.run(..., backend="triton")` statevector path, assembling the same
  metric. **This is not the fused HVA forward-tangent kernel**; that kernel is
  HVA-specific and only covers the earlier HVA campaign. This is the available
  Triton route for non-HVA ansätze, and is labelled accordingly.

The same Torch objective gradient and damped solve are shared by every route.

## Correctness

97 of 99 cases completed; every completed case passed `verify`. The two
excluded cases are:
`qaoa_ring_n4_p2_c64-triton_jvp-47` and
`qaoa_ring_n4_p2_c64-jax_jacfwd-47`. They fail the strict direction-parity gate:
direction relative L2 0.00994 / 0.00557 against tolerance 0.005, while their
metric errors are 1.86e-5 / 1.75e-5 and state/tangent errors are <2e-7 / <5e-6.
This is amplified by the damped solve at this QAOA point (conditioning), not a
metric disagreement. They are excluded from plotted aggregates; QAOA's
Triton/JAX cells therefore use 2 seeds (Torch has 3). `failed_cases.json`
records them.

For all parity-passing cases the largest metric absolute error is `3.70e-5`
(QAOA complex64); most are below `1e-6`. The two complex128 cases have
complex64-scale or better errors (HVA c128 `2.8e-12`; HEA c128 `4e-7` because
the public HEA builder casts its angles to float32 internally).

## Headline results (medians over seeds)

Steady metric construction (ms):

| method | range | median |
| --- | ---: | ---: |
| Torch autograd Jacobian (generic) | 195.05–7576.80 | 597.66 |
| Triton generic statevector JVP | 118.67–3064.47 | 754.45 |
| JAX jacfwd | **1.265–3.403** | **1.469** |

- JAX is the fastest steady metric in **all 11** cases; speedup vs Torch is
  **147–3834×**.
- The generic Triton route is **not** uniformly faster than Torch:
  Torch/Triton steady ratios range 0.264–5.53×. It loses on HVA-B c64/c128,
  HEA 4×2 c64/c128 and the random circuit, and wins on the other six cases.
- This is exactly the generality point: the earlier Triton advantage came from
  the HVA fused kernel (e.g. HVA-B 4×2 c64 steady ~1.1 ms there), whereas the
  generic Triton JVP path on the same case is ~1095 ms.

Other metrics:

- **Cold first step**: Torch wins 10/11 cases (no compile); Triton wins 1
  (HEA 8×2, 4.13 s vs Torch 8.19 s); JAX is 2.5–7.4 s.
- **10-step total wall**: JAX wins 6/11, Torch 3/11, Triton 2/11 — the winner
  changes with ansatz and compile cost.
- **Time to 1% energy target**: only 4 cases reach it in 10 updates:
  HVA-B c64 → JAX 5.09 s (Torch 5.72, Triton 8.39);
  HVA-S c64 → JAX 3.11 s (Torch 4.89, Triton 5.05);
  UCCSD H2 → Triton 5.27 s (Torch 6.58, JAX 8.14);
  HVA-B c128 → Torch 4.28 s (JAX 4.61, Triton 8.87).
  HEA, QAOA, random and the larger HEA cases did not reach 1% in 10 updates
  and retain null target times.
- **Peak host RSS**: Torch 938–1092 MiB, Triton 1047–1178 MiB, JAX
  3334–3591 MiB (~3×). These are process RSS, not a GPU-memory measurement.
- **Complex128**: JAX remains fastest in steady metric (1.27–1.39 ms);
  Torch 199–785 ms, Triton 365–1114 ms.

## Figure and data

- `qng_multi_ansatz_comparison.pdf` (vector), `.png` (300 dpi), `.svg`
- `caption.txt`
- `aggregated.csv` / `aggregated.json` / `aggregated.md`
- `failed_cases.json` (2 strict-parity exclusions)

Panels: (a) steady metric time, (b) cold-start first QNG step, (c) total wall
for 10 fixed updates, (d) time to 1% target (reached cases only), (e) peak host
RSS, (f) maximum absolute metric error vs the independent complex128
centered-difference reference.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=.:benchmarks/src \
  python -m benchmarks.qng_ansatz_suite \
  --output artifacts/validation/qng_ansatz_suite_cuda_20261226

PYTHONPATH=.:benchmarks/src \
  python -m benchmarks.qng_ansatz_suite_figure \
  --artifact artifacts/validation/qng_ansatz_suite_cuda_20261226 \
  --output artifacts/validation/qng_ansatz_suite_cuda_20261226
```

The A800 worktree is a non-git copy; provenance uses
`FQ_BENCHMARK_REVISION=eebc3a608bb9517ac370517e2881830a1eebfc2a`,
`FQ_BENCHMARK_SOURCE_DIRTY=1`, protocol sha and producer sha256. The source was
dirty (the QNG implementation and benchmark campaign were uncommitted).

## What this does and does not establish

It establishes a **matched, multi-ansatz, single-A800 complex64/complex128
evidence set** with full metric parity except two strict direction-parity
exclusions. It shows JAX's jitted jacfwd is the fastest generic metric path in
this suite and that a Triton advantage is **implementations-specific**, not
automatically carried by the generic Triton JVP route.

It does not establish a general complexity/ranking claim: the suite is still
only 11 small Hamiltonian/VQE-style workloads, 10 updates, one A800, three
seeds; the Torch path is not `torch.compile`; the JAX baseline is generic
`jacfwd`; and the Triton path is generic rather than the HVA fused kernel for
non-HVA ansätze. The HEA, QAOA and random time-to-target results are mostly
null because the 10-update budget is short at 1% target, so time-to-target
comparisons are limited to the four reached workloads.
