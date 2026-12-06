# Incoming #1084 increment ad51a31

Owner: Integration. Source intake only; incoming tests were not executed here.

The comparison from `0e54f67e48d1b05accf59973d65e843d217b6626` to
`ad51a31999f13ea0dcb9818ff18793fe27f0067c` contains two commits and 14 changed
files. Every complete blob was downloaded and verified against its Git object
identity. #1084 remains open and draft.

The sole production change extends the existing bounded symbolic decoder's
constructor allowlist with `re`, `im`, `conjugate`, `arg`, `polar_lift`,
`periodic_argument` and `principal_branch`. Existing size and evaluation
budgets remain in place. Reconcile this with the previous special-function,
factorial, sequence and named-constant changes at the Compiler format owner.
This does not authorize unrestricted evaluation or a public API expansion.

Encoding tests now use the shared reference-dependency policy. The updated
shared-fixture suite explicitly intercepts unavailable NumPy/Cirq imports in
subprocesses, checking both optional and mandatory dependency modes. Optional
mode must produce an explicit skip; required reference acceptance must retain
the missing-dependency failure. Preserve this distinction when relocating the
complete developer/testing distribution and updating incoming callers. Do not
report optional skips as scientific acceptance.

The incoming runtime-dependency and nightly audit adjustments do not close
the full reference environment or complete architecture acceptance. This
increment adds no migration package and does not change the five coupled
remaining families or final G0 obligation. The complete blob inventory is
intake evidence; no local execution or external reference result is claimed.
