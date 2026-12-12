# Remaining A800 CPU queue: resource and routing audit

Owner: Integration. Observed on 2026-11-30; this is not recipient qualification.

## Verified bottleneck

Run `46392025082` had 17 queued jobs whose complete label sets all required
`flagquantum-a800-cpu`. The corresponding inventory showed 15 busy A800 CPU
registrations, 118 idle BW, 62 idle MC and 17 idle A100 registrations. Counts
describe registrations, not independent physical machines. The two idle A800
registrations were GPU services and cannot satisfy the CPU selector.

The workflow still assigns Runtime shards 0–31 to the A800 CPU pool and 96
remaining shards to named BW registrations. Expensive coverage singletons
without an independently qualified BW mapping also retain the A800 selector.
Existing self-hosted per-job concurrency groups are unique; there is no Runtime
matrix max-parallel setting that explains this queue.

## Why a label-only replacement is insufficient

Actual original Runtime shard 11, job `141738895229`, admits 12 effective CPUs
and 64 GiB on A800. Its serial collection takes 114 seconds and selects one
original complete resiliency-notebook case. The exclusive execution profile
uses one pytest worker and 12 numerical threads; its original call takes
132.71 seconds. A qualified BW service admits four CPUs and 24 GiB. Therefore
existing image qualification alone does not establish equivalent workload
capacity or execution time. Do not copy 32 A800 routes onto BW and claim the
resource profile is unchanged.

The original qualification list contains only nine selectors not already
referenced by current fixed Runtime/Core/coverage routes. One is the known
offline Runtime-35 predecessor. Reusing occupied selectors would serialize
jobs across categories. Generic BW selectors permit utilization of the full
pool but still share that pool with the 96 fixed Runtime recipients and
ordinary coverage; their actual resource and memory outcomes must be measured.

## Required next experiment

Keep every original selected node and scientific input. Extract the complete
0–31 Runtime selection and per-job resource records. Identify indivisible
singletons, their peak memory and numerical-thread requirements. Qualify
candidate workloads on existing BW/MC services under their real four-CPU and
24-GiB limits before declaring a route. Keep full-state scientific oracles
unchanged; any fixture reuse must retain every original assertion and budget.

Commit a recipient/workload declaration before changing protected routing.
Retain the locked image, source identity, fork guards, original admission
checks and required aggregation. Compare original and new selection unions,
call outcomes, memory events and whole-job times. Every executed job must be
below 600 seconds including setup/upload. Historical timing misses remain
failures of that target. No runner administration or resource-quota change is
authorized by this audit.
