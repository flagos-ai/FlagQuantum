# Complete optimizer workloads exceed the ten-minute target

Owner: Integration. Observation on 2026-11-30, 10:19 UTC.

Manual full run `46395058065`, exact head
`40546de9bd80b126c7300e9be8dd38fb14bf2343`, includes the original slow
optimization acceptance cases omitted by the ordinary pull-request marker
selection. Jobs `141768625914` and `141768626888` started at 09:58:37 and
09:58:35 UTC and were still executing their exact coverage partitions at
10:19:29. Both miss the 600-second whole-job target regardless of eventual
outcome. Retain them and their final reports; do not interpret a green
pull-request workflow as qualification of these manual full workloads.

The two indivisible cases execute the minimum-coloring 100-iteration and
induced-coloring 50-iteration notebook workflows. The latter requires all
94 optimizer evaluations, exact original costs, original feasible samples and
the original shot budgets. Both compare complete complex state/probability
outputs at original widths and keep optimizer/refusal/plot assertions together
to avoid repeated module fixtures. Adding matrix partitions alone cannot split
the sequential optimizer dependency.

Current four-CPU/24-GiB recipients are ordinary BW and MC pool routes. Before
changing placement or computation, obtain their terminal reports and profile
source construction, execution, probability readout and repeated classical
domain calculations. Preserve complete optimizer iterations/evaluations,
source/native oracles, tolerances, shots and seeds. No fixture substitution,
precomputed optimizer trace, slow-marker exclusion or timeout reduction can
satisfy the requested ten-minute execution target.

Eight complete older-Python Core partitions already pass in 375–447 seconds
including preparation/upload. Their original 22,804 identities per interpreter
reconcile to 22,814 current identities with only the declared reference and
routing additions. This separate result does not resolve these two full
optimizer duration misses or close architecture acceptance.

Job 141768626888 subsequently succeeds at 11:12:31 UTC after starting at
09:58:35 UTC: 4436 seconds for the complete whole job. This preserves full
induced-coloring correctness while failing the less-than-600-second target.
The original hundred-iteration job subsequently succeeds at 11:31:32 UTC
after starting at 09:58:37 UTC: 5575 seconds for the whole job. Its original
coverage test takes 5468.51 seconds with the complete 100-iteration budget.
Both scientific acceptance cases pass, and both fail the elapsed-job target.
