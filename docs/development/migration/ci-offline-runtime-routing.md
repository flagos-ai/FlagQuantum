# Offline runtime slot routing

Run 46926474951 left runtime shards 47, 68, 69, 85, 96 and 124 queued.
The GitHub runner API confirmed their exact registrations offline. Commit
b6a8df935 selected six online, cache-qualified replacements but missed both
core recipient isolation contracts. Three replacements overlap Python 3.12
core slots; three overlap older-Python integration slots.

Restore all six original selectors. Preserve the isolation assertions, all
128 shards, test selections, hosted buckets, resource limits and source checks.
The current API inventory has no unused online qualified non-cpu16 recipient.
Exclusive heavy-coverage cpu16 slots must not be borrowed. This restoration
corrects the configuration but does not claim offline slots can execute.
Runner availability must recover or distinct recipients must be qualified
before the six runtime jobs can complete. No runner service or quota changes
are made.

Run the complete runner-routing, hosted-capacity and source-artifact tests.
The first correction replay found the remaining older-Python overlap:
181 passed, 1 failed in 28.12s. Retain that diagnostic; no assertion is relaxed.

A separate coverage shard 105 failed during action resolution before any test
step. It requires an infrastructure retry after its parent run completes,
not a scientific test correction.


## Existing A800 pool overflow

Incoming PR1084 head d245bb98a12ea7b69958d1fcda67b9bd0060ca55 routes the six
unavailable fixed slots through the existing A800 pool. Apply the same six-row
change here. Preserve all 128 shard selections, hosted bucket assignments,
resource quotas, Core fixed-slot isolation and the 92 remaining unique fixed
Runtime recipients. Tests assert the exact pooled shard set (0-29 plus
47, 68, 69, 85, 96 and 124), rather than allowing arbitrary shared recipients.

The runner API reports 16 A800 registrations, 10 online and none idle at the
time of inspection. This provides a schedulable queue, not immediate capacity
or a sub-600-second performance claim. No runner services, labels or quotas
are changed. Requalify the new commit in full CI.
