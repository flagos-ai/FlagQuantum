# Coverage workload scheduling across existing qualified BW resources

Owner: Integration. Declaration precedes implementation.

On 2026-11-30, inventory recorded 217 online runner registrations, four busy
and 213 idle. These registrations do not represent independent physical hosts.
Job 141768625914 used the generic BW selector and occupied bw1100-16-cpu16.
Jobs 141768627324, 141780005961 and 141771980341 were queued because their
sole selector was fq-bw1100-16-cpu16-validation. The mixed pool/fixed-slot
routing creates head-of-line blocking across runs. No matrix max-parallel
limit explains that queue.

Replace the seven already BW-qualified coverage singleton routes with the
existing flagquantum-bw1100-cpu pool selector. Preserve the original workload
to qualification-slot mapping as provenance; do not treat it as an execution
reservation. Every actual recipient must already appear in the four-profile
locked-image qualification, and the offline action must still verify the
locked coverage image and measured resource admission. Do not mutate runner
labels, quotas, registrations, images or public APIs.

The original complete test selections, hashes, exclusive execution settings,
timeout budgets, dependency checks and scientific assertions remain unchanged.
Maxwell and other unqualified A800 workloads retain their existing routes.
This change removes coverage singleton affinity only; fixed Runtime/Core
routes and indivisible optimizer duration misses remain separate outstanding
work. The acceptance target remains less than 600 seconds for every whole job.

Verify before publication that every currently online member of the BW pool
matches a qualified registration. Unit verification must preserve exact
selection unions and reject missing qualification. Remote acceptance requires
actual recipient records, unchanged selected-node lists, resource outcomes and
whole-job durations. Existing running jobs cannot adopt new routing without a
new run and must retain their original outcomes.

Local implementation verification: all 119 currently online BW pool members
match the 126 recorded qualified registrations. The complete existing seven
file routing/resource/capacity suite passes 224 cases. Two additional cases
execute the actual workflow guard with qualified and unqualified recipients;
the guard accepts only the former. Coverage planning retains the same shard
files and changes only the seven qualified singleton runner selectors. Black
and Ruff pass. Remote workload and duration acceptance remains outstanding.

A paired planner comparison uses the actual pre-change implementation and
3409 nodes across 205 files and 256 nonempty shards. Every shard file and the
complete plan.json are byte-identical. The only seven matrix differences are
the declared singleton runner selectors. This proves planner equivalence for
that complete fixture; remote actual-workload selection remains required.
