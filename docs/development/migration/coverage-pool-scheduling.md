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

## Actual seven-workload qualification

Run 46408397820 at e27ed7d370dbc95cb01a8ec27ead8f330c458e9e passes all
seven changed singleton routes. Whole-job durations are 255/237/202/206 seconds
for embedding shards 14/15/16/17, 204/205 seconds for autocallable shards
37/38, and 224 seconds for wide-state shard 45. Each used a different pool
registration from its former fixed recipient.

All seven original report ZIPs are independently SHA-256 verified against the
GitHub artifact digests. Their complete timing-node sets equal their original
planned singleton selections exactly; selected and recorded counts are one,
reports are complete and execution exit status is zero. Every resource report
retains four CPUs, 24 GiB and the exclusive-test profile. Embedding work occurs
in the original module setup fixture; setup is retained and is not misreported
as a scientific test-call duration. This qualifies the seven changed routes,
not the still-running full workflow or its long optimizer workloads.

## Subsequent wide-state worker termination

At `e782c09fbb17ee9575e8d56c6f6b0a7dfb8e59ac`, run 46438564561 job
141922451550 terminates the complete glued-trees 20-bit state oracle with
worker exit status -9 (SIGKILL). The job used BW registration
`fq-bw1100-11-cpu16`, four CPUs, 24 GiB and one worker with four threads.
The failure occurs in the actual test after successful source recovery and
dependency consistency checks. No Python assertion or native traceback
establishes its cause; OOM is not proven by this report. The job takes 306
seconds and the failed pytest phase 117.33 seconds.

The earlier successful BW qualification remains historical evidence but is
insufficient to establish reliable execution of this memory-intensive oracle.
Route this unchanged singleton to the existing A800 CPU pool, whose admitted
memory is larger, independently of its elapsed-time hint. The other six
qualified serial routes remain on BW. Preserve all 20 bits, all 200 terms, ten
repetitions, the original first time and the complete independent state
comparison. No test reduction, runner reconfiguration or automatic retry is
introduced. Remote acceptance of the larger-memory route is still required.
