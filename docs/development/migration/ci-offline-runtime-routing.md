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
