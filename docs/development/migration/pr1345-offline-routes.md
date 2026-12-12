# PR 1345: restore qualified routing for offline recipients

Owner: Integration. This declaration precedes the CI implementation.

Run 46342331197 on head 4cccda61b459028305ed5f0454609c3a6ed4ee4f
has 419 completed jobs and five queued jobs, with no active jobs or failures.
All five requested dedicated recipients are offline in the GitHub inventory.
Retain this run as incomplete; queued work is not passed work.

Apply only equivalent replacements already implemented in the later migration
queue: Runtime35 to BW2cpu15, Runtime41 to BW11cpu13, Runtime56 to BW10cpu13,
Runtime64 to BW10cpu15, and the invalid-singles-angle serial coverage workload
to BW2cpu16. Existing declarations runtime35-slot-routing.md,
runtime-offline-three-peers.md and source-transport-bounds.md retain the detailed
same-admission evidence. All five replacement recipients are online and idle at
this observation; this does not promise future availability. Preserve the original
qualification ledger, four-CPU/24-GiB admission, test selections, scientific
workloads, timeouts, hosted buckets and unique pinned recipients. Do not change
runner services or labels, introduce fallback, or remove checks.

Compare complete expanded workflow and planner semantics allowing only these five
routing scalars. Run existing routing and planner checks. The new head requires
its own complete CI before the user-authorized normal merge. Retain the old run
and its quality/package overruns; this is not a passing 600-second acceptance
claim. Later queue changes own those duration improvements.
