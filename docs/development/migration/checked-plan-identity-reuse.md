# Reuse the freshly validated identity within one inspection

Owner: Runtime; integration owns acceptance evidence. Declaration precedes code.

The checked execution consumer first validates the complete plan payload in
its private program decoder. It then requests plan.identity, which serializes
and validates the same payload again. Return the identity from the freshly
validated payload alongside the decoded executable program, and consume it
within the same inspection or resource/result check.

Every independent call must still validate the current payload, live controls,
instruction layers, profile, basis and layout. Keep separate checks for distinct
result plans. Do not cache across calls or change public plan serialization,
identity computation, errors, scientific workloads or iteration budgets.

Acceptance requires existing sealed-payload and live-mutation rejection tests,
same/distinct result association, and rejection of a different valid plan.
Compare complete probabilities under the original and revised checks before
claiming performance benefit. Whole remote optimizer jobs below 600 seconds
remain required; local observations cannot establish that acceptance.

Local verification passes all 59 checked-plan cases and 45 execution-contract
and comparison cases. Black, Ruff and diff checks pass. A paired execution
loads the actual predecessor functions from commit 5daf646bd and substitutes
both the decoder and its immediate consumers consistently. The full original
minimum graph-coloring example produces exactly equal dictionaries containing
32768 probabilities. One local observation records build/read times of
3.719/4.116 seconds before and 3.630/3.691 seconds after. This is neither a
statistical benchmark nor full-optimizer timing acceptance. The local Torch
2.15.0 installation lies outside the repository's supported less-than-2.15
range; supported locked-image remote validation remains required.
