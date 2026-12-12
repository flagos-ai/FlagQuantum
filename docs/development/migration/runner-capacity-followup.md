# Runner capacity and qualification follow-up

## FlagCICD expansion on 2026-12-10

Eight additional CPU scale sets, `flagquantum-cpu-pr-a` through
`flagquantum-cpu-pr-h`, were saved with min=0 and max=3. The platform clamps
larger requested maxima to three. The odd letters use R300 zero-card 8-core
32-GiB resources; the even letters use NVIDIA A100 zero-card 8-core 32-GiB
Kubernetes resources. These are CPU allocations, not GPU allocations.

This adds 24 configured elastic CPU slots. Together with the sixteen existing
two-slot CPU sets and two one-slot build sets, the configured CPU ceiling is
58. This ceiling is neither reserved physical capacity nor demonstrated
throughput. Different scale-set names do not prove separate failure domains.

The bounded validation campaign now partitions the complete `pr-default` tier
into 24 shards, three attempts per new primary pool. Each shard has a distinct
old CPU pool as its spare, with at most two assignments per spare pool. Only
infrastructure failures before scientific execution may switch pools, after
cancellation is confirmed. Admission is bounded to 420 seconds and each
attempt to 2400 seconds. Source checkout has a three-minute step timeout.
The CPU-only campaign is the default; optional CUDA validation cannot prevent
the CPU capacity validation from completing.

Normal PR jobs that require qualified offline images remain on their existing
routes until the new recipients pass the corresponding profiles. A saved or
online scale set is not sufficient evidence to promote those jobs. Native
validation runs 48510958157 and 48510311738 have completed environment and
source build steps and were executing scientific tests at this observation.
No end-to-end speedup is claimed from that intermediate state.

Owner: Integration. Observations on 2026-11-30 are snapshots, not utilization
averages or a count of independent physical hosts.

The initial repository runner inventory contains 227 registrations: 146 busy,
71 online idle and ten offline. BW has 119 online busy registrations, A800
15, and MC550 twelve busy plus 52 idle. Fourteen A100 CPU registrations and
five other registrations are idle. A subsequent snapshot has all 64 MC550
registrations busy, alongside all 119 online BW and fifteen online A800
registrations. Do not infer a global 35-job cap from a quiet-tail snapshot.

Read-only qualification run 46415388991 at
`f5b947fb4ac7a8070cb2bf91bbd7c4d99e13cb73` checks one actual recipient in
each MC550 host group through the existing prewarm workflow, with
export-bundle=false. No images are pulled or imported and runner configuration
is unchanged. All four jobs fail at the first profile because the locked
core-py3.10 image is missing:

| Host group | Actual recipient | Job |
| --- | --- | --- |
| mc550-111 | fq-mc550-111-cpu08 | 141836654446 |
| mc550-112 | fq-mc550-112-cpu09 | 141836654790 |
| mc550-121 | fq-mc550-121-cpu15 | 141836654871 |
| mc550-122 | fq-mc550-122-cpu11 | 141836654704 |

This establishes a missing Core 3.10 image on these four actual recipients.
It does not establish the state of later profiles, certify all 64 slots, or
invalidate already executing coverage-profile jobs. Full BW-to-MC routing
cannot be enabled from this evidence. A100 qualification remains outstanding.

Complete CPU runs 46395058065 and 46397936678 each pass 441 jobs, but fail
the separate whole-job duration objective. The original full optimizer pair
takes 4436/5575 seconds and 4410/5562 seconds respectively. These successful
scientific executions must remain in the record; green workflow status does
not certify the less-than-600-second objective.

Run 46411001418 also records a 630-second successful job 141823603904. Its
network-traffic parameter-1 call takes 443.89 seconds among 226 passing nodes.
This is the same missing-duration-hint case addressed by #1369, whose new
whole-job acceptance remains pending. Keep the earlier 673/625-second misses.
