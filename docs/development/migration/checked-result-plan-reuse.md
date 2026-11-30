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
