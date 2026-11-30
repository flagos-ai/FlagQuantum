# Repository artifacts

[`benchmarks/`](benchmarks/README.md) owns recorded benchmark results, including
explicitly scoped scalability evidence. [`validation/`](validation/README.md)
owns the existing development, capability, provider and validation records.
[`releases/`](releases/README.md) owns the immutable release archive catalog.
These records are not release-grade performance evidence unless a capability
manifest explicitly binds and scopes them.

New compact, non-release outputs belong under `validation/`. Historical provider
batches, raw responses, repeated task payloads and bulky intermediates belong in
the team evidence archive rather than the source repository. Original evidence
bytes, revision origins, approvals and measurement statuses remain authoritative.
See [repository governance](../docs/development/REPOSITORY_GOVERNANCE.md) for
retention and migration policy.
