# Reuse a freshly validated plan snapshot inside one inspection

Owner: Integration / Runtime. Declaration precedes implementation.

The local induced-coloring profile records repeated plan_to_dict validation
inside Runtime synthesis _program. That function validates the serialized
payload first, then calls plan_execution_program, which validates the same
payload again before reconstructing its canonical executable.

Keep the first authoritative Runtime plan_to_dict validation and all live
controls, fingerprint, layout, resource, basis, state and result checks. Within
that one _program invocation, reconstruct CircuitIR from its freshly validated
program payload and apply Runtime's existing _canonical_program function.
For density matrices, preserve both original and scheduled forms and their
existing comparison. No cross-call cache, public export, signature, schema,
exception or tolerance change is proposed. Mutations between separate public
calls must still be revalidated; validation remains Runtime-owned.

Acceptance requires original tamper/refusal, statevector/density/MPS execution
and complete named-output tests, paired default-parameter state/probability
outputs, and measured before/after build/read timings in the same environment.
This small redundant-work removal is not claimed to bring complete 50/100-step
optimizer jobs below 600 seconds. Their full budgets and scientific outcomes
remain required, as does complete exact-head CI.

Local verification: 133 execution/selection/statevector/MPS/named-output and
service conformance cases pass, followed by 136 source/run/plan-tamper cases
(the groups overlap). The complete 4096-probability default induced-coloring
output and circuit content hash match exactly against the actual original
_program function loaded from the declaration parent. One paired observation
records build/read 6.241/7.121 seconds before and 5.972/6.193 after. This is
one macOS observation, not a stable performance certificate. Black and Ruff
pass. The autoencoder density file skips at collection because NumPy is absent
in this local environment; density remote qualification remains outstanding.

The full local pr-default run terminated after 1414.43 seconds with 22072
passed, 18 failed, 865 skipped and 16030 deselected. This is not a passing
default verification. Five admission failures reflect absent installed package
entry-point metadata; six subprocess/parallel failures require missing
pytest-xdist. One distributed TN numerical failure reproduces with the actual
original _program. The remaining six metric/Hessian/variational numerical
failures also reproduce with that original function (78 other cases pass in
the paired baseline run). The local Torch is 2.15.0, outside the declared
less-than-2.15 range. No assertions, precision witnesses or tolerances were
changed. Exact-head locked-environment CI remains required. An independent
reset-after-entanglement density/named-output case passes among 57 service
checks and agrees with the explicit mixed-state diagonal.
