# Move two mixed Runtime partitions to existing qualified BW slots

Owner: Integration. Declaration precedes the protected routing change.

All 32 original A800 Runtime report ZIPs from #1351 run `46386670543` were
downloaded and checked against GitHub's SHA-256 artifact digests. Selection
manifests show that shards 0–29 each contain one expensive scientific case;
shards 30/31 contain 136/137 ordinary integration nodes respectively. Their
collection and execution profiles both use parallel-tests admission. No
singleton can be assumed safe on a smaller service merely from its filename.

Move only shard 30 to `fq-bw1100-16-cpu15-validation` and shard 31 to
`fq-bw1100-2-cpu14-validation`. Both registrations are online, have the four
original immutable offline-profile qualifications and are not named by another
fixed Runtime/Core/coverage job. They may execute ordinary pool work before
accepting these jobs; current busy status is not a fixed-route conflict.

These mixed partitions use the existing BW admission of four workers and one
numerical thread each under four CPUs/24 GiB, rather than A800's 12 workers
under 12 CPUs/64 GiB. Original nodes, inputs, assertions, tolerances, full
collection, launch proofs on shard 8, images, source checks, fork guards and
required gates stay unchanged. All 128 shard indexes and hosted buckets remain.
No quota, label or runner service is changed.

Before publishing, verify both recipients against the unchanged qualification
record, distinctness from every fixed job, exact original selection digests and
complete YAML equality after normalizing only the two recipient scalars. Run
routing, hardware, capacity and resource-budget checks. The next exact head
must independently execute the complete original selection under the actual
BW limits with no missing nodes or new resource refusals, and every executed
job must finish below 600 seconds including setup/upload. Local policy tests
do not qualify remote timing or memory outcomes.

The remaining 30 scientific A800 Runtime singletons and expensive coverage
routes require their own measured workload qualification. This change does
not claim to eliminate the complete queue or finish architecture acceptance.
