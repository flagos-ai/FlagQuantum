# Opt-in Module auto selection: refreshed CPU development matrix

This directory records the first refresh of the Module execution matrix after
the opt-in `backend="auto"` selector was added. It is development evidence, not
a release threshold or a framework ranking.

## Scope

The producer is `benchmarks/module_execution_matrix.py` at revision
`eebc3a608bb9517ac370517e2881830a1eebfc2a` with uncommitted source changes
(`source_dirty: true` in `summary.json`). The producer checksum and the complete
environment versions are in the file itself.

Ten declared CPU statevector shapes (widths 2/4/6, depths 1/3, chain and ring
families) were run in one fresh process per shape. Each shape measured the four
routes `default_module`, `jax_module`, `auto_module` and the internal
`jax_kernel_diagnostic`, across the five gradient demands. Every route and
demand was checked against the same numerical reference before its samples were
retained. All ten cases completed.

`auto_module` is the ordinary public `fq.Module` with
`ExecutionOptions(backend="auto")`. It is an opt-in validation route; the default
remains PyTorch. The rows in `selection_evidence.py` are derived only from the
`default_module` and `jax_module` medians, never from the auto route's own
timings.

## Outcomes at proposed development budgets

These are the existing benchmark's proposed budgets: public overhead
`public <= 1.15 * internal_kernel + 5 us`, default accessibility
`default <= 1.25 * best of default/jax + 5 us`, and the new auto-check
`auto <= 1.25 * best of default/jax + 5 us`.

| Budget | Passed |
| --- | ---: |
| Public-overhead budget | 1 / 50 |
| Default-accessibility budget | 0 / 50 |
| Opt-in auto-accessibility budget | 5 / 50 |

The one public-overhead pass is the `parameters` row of one shape. Three of the
five auto passes are `parameters` and two are `inference`. The rest fail
because the default still pins PyTorch, the public wrapper still has measurable
overhead, or the call horizon in this short matrix is below the recorded
break-even (so auto deliberately keeps the cheaper total-cost route). The
result is not a claim that auto closes the training-performance gap.

## What changed from the previous artifact

- The matrix now includes the opt-in auto route and reports its budget
  separately. It does not replace the existing default-accessibility metric.
- `flagquantum/runtime/training/selection_evidence.py` was regenerated from this
  run's `default_module`/`jax_module` rows. Its previous source was the
  October revision `3b255c383e56f1cf08f1e692c5306e286c66ad85`.
- The hot-path cache was corrected during this refresh: selection now checks a
  cheap value-independent signature before constructing the full cost request.
  The earlier cost lookup ran on every call and added tens of microseconds to
  the auto route.

## Limits

The timings come from one process per shape and one machine with Torch/BLAS
configured to one thread; XLA thread count is not constrained. Within-process
blocks reuse caches, and the first-call field includes earlier-context reuse in
some demands, so it is not a cold-process startup measurement. The ten shapes
are a small synthetic corpus and do not establish a general speedup, GPU,
distributed or external-framework comparison. The source tree was dirty during
the producer run; reproduce only from the recorded producer and versions.

`summary.json` retains every case, route, demand, sample, budget result and
limitation; `case-*.json` retains the unaggregated measurements.
