# Compiler performance parity method

This document defines the acceptance method for replacing the transitional
compiler path with the standalone Rust compiler. It records a planned gate. It
does not claim that the gate, the standalone implementation, or the removal of
Qiskit from the compiler dependency graph has been completed.

The method extends
[the balanced compiler control](COMPILER_PAIRED_MEASUREMENT_METHOD.md). The
earlier controls established the need for equal observer setup and retained raw
samples. This gate adds a fixed case corpus, direct paired observations, an
A/A noise control, and a per-case acceptance rule.

## Completion contract

Removing the transitional compiler path requires all of the following.

1. The fixed compiler corpus compiles successfully with the standalone Rust
   implementation.
2. Every case passes the established semantic, routing, layout, audit, and
   deterministic-output checks.
3. Every case passes the performance parity rule below, or has a reviewed,
   explicit exception with retained measurements and an owned removal plan.
4. A clean environment without Qiskit and without the transitional Python
   compiler package exercises the supported compiler workflow.
5. The Rust side does not import, call, copy, or silently fall back to
   `native_pipeline` or Qiskit at runtime.
6. The obsolete route and its compatibility scaffolding are removed only after
   the previous conditions pass on the integration commit.

An elapsed-time result that is noisy beyond the declared bound is
`inconclusive`, not a pass. A correctness failure blocks performance evaluation
for that case.

## Fixed case corpus

The parity campaign uses the checked-in compiler case definitions and their
pinned SDKBench revision. Report generation must write every case identifier to
the artifact before measuring it, then run that exact set without redrawing,
filtering failures, or substituting cases after seeing timings.

The current development corpus contains 134 case labels. An artifact must
include its complete ordered case list and case-selection hash. Changes to case
definitions require a new campaign identity and a fresh A/A control.

## Correctness gate

Each candidate compilation is compared with the reference compilation for the
same case and seed. The gate requires exact agreement for structured values,
not only equivalent simulator amplitudes:

- normalized operation sequence and operation metadata
- final layout and restoration behavior
- routing and synthesis audit fields
- deterministic normalized-output hash across repeated runs
- established independent evaluator checks and tolerances

The runner records a canonical JSON representation and its SHA-256 digest. A
difference in timing fields is excluded from the representation. Any other
difference fails the case unless the existing compiler contract explicitly
defines that field as nondeterministic.

## Paired performance observations

Both variants use the same host, operating system, Python build, numerical
thread count, pinned inputs, and compiler configuration. No other repository
test or benchmark may run concurrently. Each worker receives two unrecorded
warmups per variant before its first retained observation.

For each case, use at least 31 eligible rounds. Alternate `A/B` and `B/A`
within the round so slowly changing host conditions affect both variants.
Retain both raw durations and the timer scope. A round is eligible only when
both variants pass the correctness gate and both produce a finite positive
duration.

The per-round statistic is

```text
log_ratio[r] = log(candidate_seconds[r] / reference_seconds[r])
```

The case estimate is the median of the paired log ratios. Report its
exponentiated value as `candidate_seconds / reference_seconds`, alongside the
individual reference and candidate medians. Independent medians are diagnostic
only and do not decide the gate.

Use a deterministic bootstrap with at least 10,000 resamples to report a 95%
confidence interval for the paired ratio. Report the confidence interval,
bootstrap seed, resampling unit, and number of eligible rounds. The confidence
interval is computed from paired round ratios, never from separately pooled
reference and candidate samples.

## A/A noise control

Build two source directories from the same commit, with byte-identical compiler
artifacts and the same extension hash. Run them through the same runner as the
later `A/B` comparison.

The A/A control must show that the corpus can produce useful conclusions on the
measurement host. For each case, its paired ratio confidence interval must lie
inside the declared parity interval. A case that cannot distinguish identical
artifacts is not evidence for or against the candidate.

The A/A result is frozen before the candidate campaign. A failed A/A run may be
repeated only after recording a concrete host or runner defect and changing the
campaign identity. It must not be repeated solely to obtain a favorable result.

## Acceptance rule

The initial parity interval is `[0.98, 1.02]`. A case passes non-inferiority
when the upper bound of its 95% paired ratio confidence interval is at most
1.02. It passes two-sided parity when the complete interval lies inside
`[0.98, 1.02]`.

The campaign report classifies each case as one of:

- `correctness_failed`
- `performance_regression`
- `performance_improvement`
- `parity`
- `inconclusive`

The Rust replacement is eligible for default-path promotion only when every
case is `parity` or `performance_improvement` and the A/A control passes. If
the precision available on the host cannot resolve a case inside the parity
interval, the case remains `inconclusive` and blocks default-path promotion.

The threshold and required confidence level are fixed before the campaign.
They may not be changed after inspecting candidate results.

## Implementation work

The following work is planned in this pull request.

- [ ] Add a runner that records the fixed case list, correctness evidence, raw
      paired durations, environment, commits, binary hashes, and generated
      statistics in one artifact.
- [ ] Add per-case paired median ratios, bootstrap confidence intervals, and
      the classifications above.
- [ ] Add an A/A command that verifies byte-identical compiler artifacts before
      accepting observations.
- [ ] Add a no-Qiskit compiler import and workflow test.
- [ ] Inventory all Rust and Python dependencies on `native_pipeline` and
      delete every runtime dependency from the standalone path.
- [ ] Retain exact semantics while moving matrix-block merge records and their
      validation into the standalone implementation.
- [ ] Retain exact decomposition semantics and ordering while porting two-qubit
      decomposition into the standalone implementation.
- [ ] Run the fixed corpus through the A/A control and the candidate comparison
      on a quiet host.
- [ ] Triage every regression and inconclusive case with focused profiles and
      retained raw samples.
- [ ] Remove the transitional compiler route and Qiskit compiler dependencies
      only after the complete gate passes.

## Existing user workflow

The planned work does not add or change a public API. The supported workflow is
the existing compiler entry point:

```python
import flagquantum as fq
from flagquantum.compiler import optimize

source = fq.Circuit(3).h(0).h(1).h(2).to_ir()
result = optimize(source)

assert result.instructions == source.instructions
print("compiler workflow passed")
```

Expected result:

```text
compiler workflow passed
```

The example verifies that independent gates remain unchanged. It is a
correctness smoke test, not a performance result.
