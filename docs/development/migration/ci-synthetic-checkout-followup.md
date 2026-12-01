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
