# Move Core CI to existing qualified BW CPU slots

Owner: Integration. This declaration precedes the protected routing change.

## Observed queue and admitted recipients

At observation on 2026-11-30, PR #1350 head
`a1a9ca677e88060e68359bee35fe15f76dedb058`, Main run `46377080076`,
had 64 queued jobs all requiring `flagquantum-a800-cpu`: 32 Runtime,
26 coverage, two older-Python Core and four Python 3.12 Core shards.
The repository had 15 online busy A800 CPU registrations, 119 online idle
BW registrations and 64 online idle MC registrations. These are a point-in-time
observation, not a permanent capacity claim.

Move only the six Core legs to the following existing online, idle BW slots:

| Leg | Existing selector |
| --- | --- |
| Python 3.10 | `fq-bw1100-11-cpu14-validation` |
| Python 3.11 | `fq-bw1100-12-cpu13-validation` |
| Python 3.12 shard 0 | `fq-bw1100-14-cpu13-validation` |
| Python 3.12 shard 1 | `fq-bw1100-15-cpu14-validation` |
| Python 3.12 shard 2 | `fq-bw1100-16-cpu13-validation` |
| Python 3.12 shard 3 | `fq-bw1100-17-cpu14-validation` |

Each registration passed all four locked offline profiles in the existing
[immutable qualification record](ci-cpu-cache-qualification.json). Each selector
is distinct from every fixed Runtime and heavy coverage recipient. Distinct
hosts avoid placing two Core legs on the same host. MC representatives failed
the original Python 3.10 qualification and are excluded from this change.

## Scope and acceptance

Use an explicit recipient map indexed by the unchanged matrix and the existing trusted-repository selector,
retaining hosted execution for fork pull requests. Preserve the Python version
and shard sets, check names, all commands, locked images, exact source validation,
node selection, seeds, scientific inputs, worker budgeting, timeouts, report
collection and required gates. Do not edit runner services, labels or quotas.
Runtime and coverage routing remain unchanged in this slice.

Verify every recipient against the original qualification record, the current
online inventory and fixed Runtime/coverage recipients. Compare the complete
workflow after normalizing only the two declared runner selectors.
Run CPU routing, hosted-capacity and resource-budget policy tests. The next
published head must independently pass complete CI, execute every original Core
node, retain its reports and prove whole executed jobs below 600 seconds.
The first head 2b9903892 dispatched all six Core legs to their intended BW recipients, but its explicit interpolated job names failed the required-check validator. Black also rejected two files formatted by Ruff. Dependency-bound jobs failed the same Black check. Preserve those failures. The correction keeps the original matrices and implicit check names, indexes the recipient map in runs-on, and uses Black. Local policy checks do not prove remote workload performance. Preserve all
previous failures, cancellations and over-target durations.

This change has no product, API, scientific or scalability claim. It does not
complete the architecture migration or authorize a merge or force push.
