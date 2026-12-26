# Opt-in Module auto selection: CUDA complex64 development matrix

This directory records the A800 follow-up to the CPU auto-selection evidence for
`backend="auto"` on CUDA statevector Modules.
The producer is `benchmarks/module_execution_matrix.py` at revision
`eebc3a608bb9517ac370517e2881830a1eebfc2a` with uncommitted source changes
(`source_dirty: true` in `summary.json`). The producer checksum and environment
versions are in the file itself. Each of the ten declared complex64 CUDA
statevector shapes (widths 2/4/6, depths 1/3, chain/ring families) ran in a
fresh process and all five gradient demands were compared against the same
numerical reference before samples were retained.

The vendor A800 host was used with `CUDA_VISIBLE_DEVICES=0`. This is single-node
development evidence, not a production performance claim or a cross-device
ranking.

Routes: `default_module` (PyTorch), `jax_module` (JAX), `auto_module`,
`triton_module` (Triton Runtime backend), and the internal
`jax_kernel_diagnostic`. The Triton route is supported for CUDA complex64
statevector Module calls; it is included in this development matrix. All ten
cases completed (50 route-demand rows per route).

## Outcomes

- All 10 cases completed; all five derivative demands passed the numerical
  reference check.
- At steady state (`median_seconds`), the `jax_module` route was the fastest
  module route in all 50 case/demand rows. Triton was measured for complex64
  but was not the fastest module route in these small shapes.
- Proposed development budgets (same definitions as the CPU matrix, with the
  fastest eligible module route as denominator): 0/50 passed for public
  overhead, default accessibility and auto accessibility. Short one-call
  horizons remain below many recorded break-evens, so `auto_module` keeps the
  cheaper total-cost PyTorch route there.

## Derived selection evidence

`flagquantum/runtime/training/selection_evidence_cuda.py` is generated from the
`default_module`, `jax_module` and (complex64 only) `triton_module` rows here.
`auto_module` and `jax_kernel_diagnostic` are validation routes and never feed
their own cost table. Costs in that Python table are rounded to six significant
digits; the full medians and samples remain in `summary.json`.

## Limits

- One process per shape and one A800 device; within-process timing blocks reuse
  caches. `first_call_in_context_seconds` includes earlier context reuse in some
  demands and is not a cold-process startup measurement.
- Torch/BLAS is configured to one thread; XLA thread count is not constrained.
- CUDA first-call measurements are noisy; selection follows the same recorded
  cost model as the CPU evidence and does not claim every short horizon is
  optimal.
