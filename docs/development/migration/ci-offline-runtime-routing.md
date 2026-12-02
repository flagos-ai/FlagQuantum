# Offline runtime slot routing

Current run 46926474951 leaves runtime shards 47,68,69,85,96,124 queued.
GitHub runner API confirms their six exact slot labels offline, while qualified
BW1100 slots remain online and idle. Replace only these six matrix recipients
with previously cache-qualified online slots, distinct within runtime. Preserve
all128shards, selections, hosted buckets, CPU/memory limits and source integrity.
Do not use exclusive cpu16 heavy-case slots. Shared registrations serialize
jobs; no runner quotas, credentials or services change. The current run must be
retained as incomplete evidence; a new commit requires its own full CI.

Verify the existing complete capacity/routing and source-artifact contracts.
No timeout or scientific assertion relaxation is authorized by this correction.
