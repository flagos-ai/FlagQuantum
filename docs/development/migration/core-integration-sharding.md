# Shard complete Core integration selections on older Python

Owner: Integration. This declaration precedes implementation.

## Observed duration miss

PR #1364 head `c23e6f4db368d6f9621a96815d1030d691375c68`, manual Main
run `46387532555`, runs the complete smoke/unit selection on Python 3.10 and
3.11. Jobs `141742445198` and `141742445298` started at 09:11:46 and
09:12:55 UTC on 2026-11-30 and remained in their complete test steps at
09:24:32 UTC. Both have therefore missed the 600-second whole-job target,
regardless of eventual test outcome. Preserve those results and logs.

The four Python 3.12 Core shards passed on qualified BW registrations in
413/369/358/400 seconds. That evidence covers those four jobs only. It does
not qualify either older interpreter or a new partition.

## Required change

Keep pull-request compatibility smoke checks on both older interpreters and
retain their original check names. Move the complete non-pull-request
smoke/unit selection to four deterministic partitions per interpreter, using
the existing ci_tier and pytest_shard implementation. Retain every selected
node, original markers, conditions, assertions, seeds and scientific budgets.
Do not treat the smoke subset as replacement for the complete selection.

Select eight distinct currently online BW recipients from the unchanged
four-profile qualification record. Keep them separate from fixed Runtime,
heavy coverage and the four Python 3.12 recipients. Retain locked image, source
identity, resource admission, dependency isolation and original absence probes.
Use a required aggregation dependency so a failed/missing full partition blocks
CI complete; conditional skips on pull requests must not bypass required smoke.
Fork execution stays hosted and guarded by the existing trust condition.

## Acceptance

Before publication, verify the exact eight recipient registrations and profile
evidence, complete matrix product, unchanged full-tier command apart from
partition arguments, and mandatory dependency/result checks. Run hardware-lane,
routing, hosted-capacity, resource-budget and required-check validation.
Black and Ruff must both pass. Compare collected node unions and outcomes for
each interpreter against its original full selection; retain all original skips
as conditional evidence rather than execution.

The next exact head must pass complete CPU/GPU CI and every executed partition
must take less than 600 seconds including setup and upload. Any indivisible
long test must be investigated without cutting its scientific workload.
No runner administration, public API change, merge, force push or Rust is
authorized by this declaration. Architecture and #1084 acceptance remain open.
