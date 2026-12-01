# Logical-cat coverage duration investigation

Owner: Integration. Status: implementation under validation; remote duration acceptance open.

CPU run [46363015784](https://github.com/flagos-ai/FlagQuantum/actions/runs/46363015784)
on published PR #1349 head `bf6939e9f00a49dd416ae2e2b84bfaf685ecec32`
contains a successful job that misses the whole-job target of less than 600 seconds.
Job [141664167821](https://github.com/flagos-ai/FlagQuantum/actions/runs/46363015784/job/141664167821)
ran on `a800-171-flagquantum-cpu-6` from 06:11:44 to 06:21:47 UTC
on 2026-11-30: 603 seconds by the jobs API.

Its sole selected test is
`tests/integration/test_synthesis_logical_cat_notebook.py::test_source_rx_study_reports_actual_improvement`.
Pytest reports 497.33 seconds of fixture setup and 500.42 seconds total.
The measured process-and-children CPU time is 5564.69 seconds with twelve
assigned CPUs, or 92.65 percent quota utilization. The pytest step occupies
504 seconds, from 06:12:40 to 06:21:04. The isolated CPU environment takes
38 seconds; the two final artifact uploads take approximately 24 seconds.
The official incremental artifact download succeeds in five seconds; this
job does not exercise HTTP/1 source recovery.

The existing module-scoped `completed` fixture calls the entire original
workflow, including all 105 grid points and 1,070,000 finite-sample draws,
even for the test that only reads `rotation_examples`. The separate complete
grid test also consumes this fixture. Because coverage partitions select
individual node IDs, module-scoped fixtures are repeated across jobs.
This is an investigation finding, not permission to remove scientific
coverage, change sample counts, alter assertions, or replace measured output
with cached or fabricated evidence. Increasing shard count alone cannot
divide this already exclusive single-test partition.

Before implementation, measure a solution that retains the complete grid,
original density oracle, rotation comparisons, RNG preservation checks,
selected-test union, and line coverage. Candidate work should eliminate
unnecessary repeated fixture work or reduce environment and artifact overhead.
Acceptance requires unchanged scientific assertions and full selection,
focused regression tests, exact-head complete CI, and measured whole-job
durations below 600 seconds. The historical 603-second outcome remains
recorded even if a later run meets the target.

## Implemented subtraction

Extract the existing two-rotation loop into example-local `rotation_examples()`.
The complete `run()` invokes that same function and retains its Result fields,
all grid points, samples, channel execution, and state preparation checks.
The rotation test invokes the loop directly with the original error, depth,
gate-count and iteration assertions, plus independent NumPy and Torch global
RNG preservation assertions. The complete-grid test retains its original
fixture and every assertion; no collected test is removed or marked slow.
No duration hints are rewritten based on this local measurement.

An isolated final rotation-test process passes in 0.12 seconds (0.07 seconds
test call) on local macOS/Python 3.12. This is local behavioral and diagnostic
evidence, not a comparison of equivalent CI hosts or proof of whole-job timing.
The preliminary full file run passes all eight tests in 136.10 seconds, including
128.81 seconds of complete-grid fixture setup and the unmerged density oracle.
The final file run after adding independent RNG assertions passes all eight
tests in 132.21 seconds: complete-grid fixture setup 125.40 seconds and the
unmerged density oracle 6.74 seconds. All 1,960 Markdown files pass local link
and anchor validation; the language scan checks 11,986 paths with zero violations.
Exact-head remote CI remains required before closing acceptance.
