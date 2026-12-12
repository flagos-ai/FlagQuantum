# Runtime launcher placement

Owner: Integration. Declare placement before changing protected CI policy.

Run 46369168777 on PR #1362 head 3521e8f1f contains a successful Runtime
shard 0 job (141682332938) lasting 639 seconds including setup and cleanup.
The integration step occupies 394 seconds; the two real-launcher checks add
4 and 68 seconds after it. Setup also includes a 51-second job initialization,
35-second artifact download and 38-second isolated environment preparation.
The original outcome remains a duration-target miss.

Move only the two existing torchrun steps from shard 0 to shard 8. In the same
run, shard 8 (141682334260) completes in 199 seconds on the same A800 CPU pool.
This keeps the exact commands, single execution count, core-py3.12 isolated
profile, CPU thread limits, source verification, test selection, dependencies
and aggregate gate. No test or probe is removed and no runner capacity changes.
This measured placement is not a universal duration guarantee.

Validate expanded YAML and the existing capacity-policy regression suite.
Require exact-head full CI and retain every executed whole-job duration; both
the source shard and destination shard must be below 600 seconds. Preserve
all original failures and timing misses. CPU two-rank probes establish CPU
contracts only, not accelerator or multi-node scalability.
