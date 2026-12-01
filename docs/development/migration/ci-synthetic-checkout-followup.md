# Synthetic checkout isolation follow-up

Before implementation: current-head CI jobs 143061012096, 143061008724
and 143063601860 expose two additional synthetic repository fixtures inheriting
the real checkout GIT_INDEX_FILE. Scope environment removal to these test files
so fixture builders and their subprocess consumers use each synthetic local
index. Preserve private indexes for actual CI checkout operations. Update the
MC550 exact-source assertion to require the current explicit private-index
command; retain SHA equality, digest verification and dispatch-only admission.

Verification: all three complete files passed, 41 tests in 1.20 seconds, with
GIT_INDEX_FILE pointing to an absent ambient path. The ambient index remained
absent after the run. This is fixture isolation, not removal of the actual
checkout private-index protection. Other failed CI jobs still require review.

Before follow-up: logs143063607288 and143063631642 expose the same obsolete
exact-source command assertion in two capacity-policy scenarios. Require the
explicit private-index rev-parse command while retaining exact GITHUB_SHA
equality and all existing capacity, trust and dependency isolation assertions.

Capacity-policy complete-file verification:67passed10.77seconds. No capacity
limit, test selection, SHA equality or trusted-change admission was relaxed.
