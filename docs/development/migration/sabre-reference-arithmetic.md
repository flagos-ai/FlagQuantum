# Preserve SABRE absolute arithmetic across supported Python versions

Owner: Compiler and Integration. Classification: single_device_fast_path.

The complete Python 3.10/3.11 selections in PR #1364 run 46387532555
failed the three negative-ULP rounding cases in test_compilation_sabre_scoring.
The original logs retain 22,028 passing cases, 773 conditional skips and three
failures per interpreter. Test phases took 997.00 and 925.86 seconds.

Source inspection of the pre-optimization parent of a2947536f confirms that
the absolute fallback intentionally uses built-in sum for the frontier and
ordered iterative accumulation for lookahead. The independent test instead
used math.fsum and exponentiation. Python 3.12 changed float sum accumulation,
which hid this mismatch in the previously observed interpreter.

Keep product arithmetic and routing unchanged. Correct the independent
exhaustive reference to reproduce the original arithmetic order while retaining
its independent moved-layout calculation and complete candidate enumeration.
Keep every input, permutation, perturbation, seed and exact equality assertion.
Add an explicit sequential-sum execution mode that exercises pre-3.12 semantics
even on a 3.12 test host. Compare both reference and optimized implementations
under that mode, including the complete existing route replacement tests.
Do not loosen tolerances or discard rounding-boundary cases.

Acceptance requires the full focused routing suite and real 3.10/3.11 full
selections on the next head, retaining original failure evidence and every node.
This is a reference correction preserving historical numerical behavior, not
a new route quality or performance claim. No API or scientific workload change
is included.
