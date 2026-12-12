# Reuse one freshly checked plan during result association

Owner: Runtime / Integration. Declaration precedes implementation.

CheckedExecution.verify_result currently calls _check twice even when the
result carries the exact same plan object just validated by the first call.
Keep the first complete fresh check on every invocation. Reuse its returned
program only when result.plan is that same object within this synchronous
invocation; distinct result plans still receive their own complete check.
There is no cross-call cache or reliance on object identity to skip the first
validation. Preserve all state shape, dtype, MPS, resource, basis, layout,
tamper and result-association checks and their public failure behavior.

Verification requires the existing plan tamper/result-association scenarios,
independent density reset and named-output cases, plus paired complete
induced-coloring probabilities and measured before/after inspection costs.
This does not claim full optimizer duration acceptance. Original 50/100-step
scientific workloads and whole-job times below 600 seconds remain required.

Local evidence: 58 service cases and 61 execution/basis-MPS/interval-MPS/
named-output cases pass. The new scenario accepts equivalent independently
restored plans, rejects mutated shared plans on the next invocation and rejects
mutated independent result plans. All 4096 original induced-color probabilities
are exactly equal against the actual original verify_result loaded from the
declaration commit. One macOS observation records 6.164 versus 5.462 seconds
for full distribution reading; this is not remote performance acceptance.
Black, Ruff and diff checks pass. Locked-environment exact-head CI remains
required before acceptance; no local default-suite pass is claimed.
