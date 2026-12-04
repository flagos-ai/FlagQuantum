# Release qualified CPU work from fixed-slot affinity

Owner: Integration. This declaration precedes the protected routing change.

## Observed queue and pool inventory

On 2026-12-04, workflow run `47251937991` at
`e2b03bc4f812ec4e0861ba7bf42653533856dad5` had 372 jobs in its latest
attempt: 79 completed, 64 in progress, 17 pending and 212 queued. These are
job states, not independent runner or host counts.

The same-day runner inventory contains the following CPU pools:

| Pool selector | Slots | Hosts | Online | Idle in first snapshot | Locked-image qualification in first snapshot |
| --- | ---: | ---: | ---: | ---: | --- |
| `flagquantum-bw1100-cpu` | 128 | 8 | 113 | 102 | 126 recorded recipients |
| `flagquantum-h800-cpu` | 48 | 3 | 48 | 48 | none |
| `flagquantum-h100-cpu` | 32 | 2 | 32 | 32 | none |
| `flagquantum-mc550-cpu` | 64 | 4 | 64 | 64 | none; representative checks failed |
| `flagquantum-a100-cpu` | 14 | 1 | 14 | 14 | none for this CI image set |
| `flagquantum-a800-cpu` | 16 | 2 | 10 | 0 | retains its explicit Runtime lane |

A second snapshot showed all MC550 slots busy and the BW pool fully allocated,
so idle-slot counts are a scheduling observation rather than a reservation or
a durable capacity guarantee.

The queued set included:

- 64 Core jobs that repeated eight fixed BW selectors eight times each;
- four Runtime jobs blocked on fixed BW recipients;
- 73 jobs already using the generic BW pool;
- 71 jobs requiring the A800 CPU pool.

The completed workflow definition separately contains 92 Runtime legs whose
fixed BW recipients prevent later jobs from reusing that capacity when another
run reaches them.

The fixed selectors explain why otherwise idle BW registrations cannot accept
the Core and Runtime work. A runner that carries the generic BW label does not
match a job that also requires another registration's unique validation label.
The workflow has no matrix `max-parallel` cap on Core or Runtime.

## Why the other CPU pools are not interchangeable yet

H800, H100, MC550 and A100 registrations carry both a pool-specific selector and
the generic `flagquantum-cpu` label. GitHub combines `runs-on` labels with
boolean AND semantics. An array containing several pool labels would require
one runner to carry every label; it would not express "any of these pools".
Removing the pool label and using only `flagquantum-cpu` would expose
unqualified A800 and A100 registrations as well.

Idle status does not prove that a runner has the four immutable offline image
profiles used by Core and Runtime. The initial qualification record listed 126
BW1100 actual recipients and no H800, H100, MC550 or A100 recipient.

Qualification run
[`47254760631`](https://github.com/flagos-ai/FlagQuantum/actions/runs/47254760631)
then checked all three H800 hosts and both H100 hosts against the exact image
lock without networking. Every host failed closed because `core-py3.10` was
missing. The actual sampled recipients were:

- `fq-h800-26-202-cpu01`;
- `fq-h800-27-10-cpu07`;
- `fq-h800-27-1-cpu09`;
- `fq-h100-2-1-cpu01`;
- `fq-h100-1-75-cpu14`.

Earlier representative MC550 checks also failed `core-py3.10`, and MC550
coverage uploads had failed. At that stage, MC550 was available to jobs that
explicitly chose its existing pool, such as the Triton lane. H800 and H100 remain
available to workloads that explicitly choose their labels and provision their
own dependencies; they are not yet eligible for the locked-image Core jobs.

## Change boundary

Use the existing `flagquantum-bw1100-cpu` pool selector for:

- both older-Python Core legs in `cpu-core`;
- all eight Python 3.12 Core legs in `cpu-core-3-12-tests`;
- all 64 older-Python integration legs in `cpu-core-integration-tests`;
- the 92 BW-qualified Runtime legs.

Retain the existing `flagquantum-a800-cpu` selector for Runtime shards 0-29
and shards 47, 68, 69, 85, 96 and 124. Their 12-CPU and 64-GiB admission has
not yet been shown to be replaceable by the BW pool's four-CPU and 24-GiB
admission.

Preserve every Python version, shard index, test selection, marker, seed,
thread and worker budget, timeout, source verification, locked-image profile,
artifact upload and required aggregate. Preserve hosted execution for fork
pull requests.

Before attaching an image, verify that the actual `RUNNER_NAME` appears in the
126-recipient locked-image qualification record for the workload profile.
This guard is required because a pool label distributes work to all matching
registrations and does not itself prove that an individual registration has
the required cached images.

## Admission path for H800, H100 and MC550

Each additional pool follows the same admission gate:

1. Provision the four images from the verified offline bundle; do not pull them
   while accepting source code.
2. Run `prewarm-ci-cpu.yml` for every real host or recipient that may receive
   work and retain the exact run and job identities.
3. Record the actual recipients and the immutable `images.lock` blob.
4. Add a pool-specific route and keep the actual-recipient guard fail closed.
5. Distribute only compatible Core shards to the new pool; do not move the 36
   A800 resource-qualified Runtime shards without a matching CPU and memory
   proof.
6. Start a new workflow run because already queued jobs retain their old
   selector expressions.

## Acceptance

Local verification must prove that:

- the Core selection count and `(Python, shard)` union are unchanged;
- the Runtime selection count and shard union are unchanged;
- exactly the listed 92 Runtime shards use the BW pool;
- exactly the listed 36 Runtime shards retain the A800 pool;
- H800, H100, MC550 and A100 remain excluded from the locked-image Core route
  until their actual recipients enter the qualification record;
- every pooled workload names a profile present in the immutable
  qualification record;
- an unqualified actual recipient fails before image attachment;
- the complete CPU routing, resource-budget and workflow-policy tests pass.

Remote acceptance requires a new run because already queued jobs retain their
original selector. Every dispatched Core and pooled Runtime job must report an
actual recipient from the qualification record, retain its complete report,
and finish below 600 seconds. Historical jobs keep their original outcomes.

This change does not qualify A800 workloads on BW, edit runner labels or
registration, change product behavior, or authorize a merge or force push.

## Shared Core admission

Use `flagquantum-core-qualified` for the three Core jobs. Assign it only to a
current registration whose runner name and four locked-image checks appear in
the qualification record. GitHub can then give the next Core job to any
eligible BW1100 or MC550 slot. The workflow checks the actual recipient again
before using a cached image. Trusted same-repository routing and the hosted
route for forks remain the same.

The qualification record now includes all 64 MC550 slots, with links to the
individual qualification runs and jobs. Production Core canaries passed for
Python 3.10, 3.11 and 3.12. [Qualification record][cpu-proof]
[Older Python canaries][mc550-older-core] [Python 3.12 canary][mc550-core-312].

Each slot has a separate rootless Docker store. Transfer one checksummed archive per host over the
management connection and load it into the independent stores for idle slots.
Requalify the actual registrations after import and after any image lock
change before assigning the shared label.

Runtime and Coverage continue using their existing selectors and resource
budgets. On a new workflow run, the changed Core route takes effect as soon as
source preparation succeeds.

[cpu-proof]: ci-cpu-cache-qualification.json
[mc550-older-core]: https://github.com/flagos-ai/FlagQuantum/actions/runs/47320756329
[mc550-core-312]: https://github.com/flagos-ai/FlagQuantum/actions/runs/47318778197
