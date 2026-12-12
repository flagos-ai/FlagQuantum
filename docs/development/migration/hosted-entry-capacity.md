# Hosted entry capacity

Integration declares this scheduling-only change before implementation. Hosted
capacity remains eight repository-wide groups. Slot 5 is reserved for source
publication and pre-commit entry checks, including manual pre-commit. Long
scientific matrices, release artifacts and installed-package checks use the
remaining slots. Forks continue to use hosted machines and never gain access
to the trusted self-hosted pool. No test selection or failure rule changes.

Observed motivation: PRs 1364 and 1367 waited with no runner or steps while a
fork matrix occupied all eight shared groups. A dedicated entry slot prevents
bulk matrices from holding the prerequisite needed to start trusted CPU jobs.
Already queued workflow revisions retain their original concurrency groups;
this change cannot retroactively reschedule those jobs.
