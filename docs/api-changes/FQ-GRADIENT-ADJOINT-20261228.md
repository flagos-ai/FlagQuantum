# Analytic expectation gradients through fq.gradient

**Proposed on 2026-12-28 · Approved by explicit user directive on 2026-12-28**

Review owner is the FlagQuantum Stable Core API maintainer. The requester approved the proposed contract after reviewing the decision request.

This review covers [PR #1641 at 5a4b8ee](https://github.com/flagos-ai/FlagQuantum/compare/6e6f1e34262d86e2b9fef77f3ca76842ed6e7c20...5a4b8ee51693fb0c2199f932a760a474b9c71a24)
on [#1629](https://github.com/flagos-ai/FlagQuantum/pull/1629) at
`6e6f1e34262d86e2b9fef77f3ca76842ed6e7c20`. Recheck the diff if either
revision changes. After #1629 merged, GitHub retargeted #1641 to main.
At main revision `c39b7424c2cdec52a17d30427663b6eb95f4c8e8` the proposed
signature and refusal deltas still apply. Resolve the merge conflict and
verify the combined tree after human approval. The review covers the public contract only. The kernel,
implementation, test results and merge still require independent review.

## Decision requested

A user training a named circuit wants the derivative of a scalar expectation.
They need to require a reversible sweep or see why automatic selection ran
autograd. Today they can differentiate a callable, but that route cannot prove
which backward algorithm ran. Reuse the existing scalar gradient selector and
its method report. Keep the lower-level algorithm available for users who also
need the expectation value and parameter names.

Approve or revise all three decisions together.

1. Accept a circuit paired with an observable through the existing arguments.
   Keep `loss` for keyword compatibility. Document the two legal pairs in the
   type reference so the wider annotations do not imply arbitrary combinations.
2. Extend the result with optional fallback and execution details. Guarantee
   only the evidence keys specified below. Add no root export.
3. Retain the callable refusal class and replace its obsolete global statement
   with a message scoped to callables. Treat the text change as a compatibility
   risk because existing machine-readable contracts check it exactly.

Alternatives include keeping the algorithm in its namespace, which avoids
stable changes but requires callers to implement selection and reporting,
or exposing an experimental selector, which allows iteration at the cost of
two selectors. Prefer the namespace alone if the evidence schema is unsettled.

## Signature and result contract

The current root signature comes from `contracts/gradient-api-v1-candidate.json`.

```python
def gradient(
    program: Callable[[Tensor], Any],
    parameters: Tensor,
    loss: Callable[[Any], Tensor] | None = None,
    *,
    method: str = "auto",
    step: float | None = None,
    directions: int = 1,
    generator: Generator | None = None,
) -> GradientResult: ...
```

Proposed root signature, with equivalent dispatch in `flagquantum.gradients`:

```python
def gradient(
    program: Callable[[Tensor], Any] | Circuit,
    parameters: Tensor,
    loss: Callable[[Any], Tensor] | Observable | None = None,
    *,
    method: str = "auto",
    step: float | None = None,
    directions: int = 1,
    generator: Generator | None = None,
) -> GradientResult: ...
```

The frozen `GradientResult` keeps its first four fields in order. Append the
last two fields with defaults.

| Field | Current | Proposed |
| --- | --- | --- |
| gradient | Tensor | Detached Tensor with the input shape, dtype and device |
| method | str | Resolved method, now including `adjoint` |
| exact | bool | True for either analytic route |
| step | float or None | None for either analytic route |
| fallback_reason | absent | str or None, default None |
| evidence | absent | dict[str, Any] or None, default None |

Only a completed sweep may report `method="adjoint"`. Require
`evidence["backward_status"] == "completed"` and
`evidence["checkpoint_policy"]["strategy"] == "reversible_adjoint"`.
Other keys are diagnostic and may vary. Do not expose mutable internal state.
Autograd has no sweep evidence. Only automatic fallback sets a nonempty
reason. Existing callable results have both new fields set to None.

## Dispatch and errors

| Request | Expected behavior |
| --- | --- |
| Callable with an optional callable loss | Preserve current selection, validation and numerical behavior. Explicit adjoint still raises CapabilityError. |
| Circuit and observable, auto | Try adjoint. Fall back to autograd only for an unsupported gate or observable profile. Report the cause. |
| Circuit and observable, adjoint | Require a completed sweep. Raise CapabilityError for an unsupported profile. |
| Circuit and observable, autograd | Evaluate the bound expectation directly. Never attempt a sweep. |
| Incomplete pair, invalid method, nondefault step, directions or generator on the analytic route | Raise ValidationError. Unknown keywords such as shots or noise_model remain TypeError. |
| Invalid values or binding | Reject before running a sweep. Never retry through autograd. |
| Execution failure or incomplete sweep | Propagate the error. Do not report a gradient or change methods. |

Proposed callable refusal text from the reviewed diff:

```text
method='adjoint' requires a Circuit and an Observable. For a callable use method='autograd' to run backward.
```

Limit the initial analytic guarantee to a static, single-process, batch-one CPU
circuit with the default initial state and no classical control. Bind a finite
real vector in circuit precision, one value per name in
`circuit.parameter_names` order. The sweep accepts native RX, RY, RZ and CX
instructions and weighted Z or ZZ terms with an optional scalar offset.
Require at least one nonconstant term for the sweep.

**Implementation gaps to resolve after approval.** The draft kernel raises
ValueError for some environment and input checks. The direct autograd route
skips some of those checks. Require consistent validation across all three
routes, with ValidationError for malformed values and CapabilityError for
unsupported execution environments. Preserve kernel execution errors. Verify
that autograd can differentiate the requested expectation before claiming a
successful fallback. Document the new fields and update the callable wording
in the same release.

## Migration and compatibility

Existing callable code continues to work. The second form is proposed for
users who require sweep evidence. Use the second form in production only after approval and release.

```python
import torch
import flagquantum as fq

x = torch.tensor([0.27])
old = fq.gradient(lambda p: fq.Circuit(1).ry(0, theta=p[0]).expectation_z(0), x)
c = fq.Circuit(1).ry(0, fq.Parameter("a"))
new = fq.gradient(c, x, fq.Z(0), method="adjoint")
torch.testing.assert_close(old.gradient, -x.sin())
torch.testing.assert_close(new.gradient, old.gradient)
assert new.method == "adjoint" and new.evidence["backward_status"] == "completed"
```

Four-argument result construction remains valid. Reflected signatures,
dataclass field enumeration, repr, and mappings produced by asdict change.
Consumers with a closed schema should select the original four fields until
they accept both optional fields. Handle CapabilityError by class instead of
matching the old sentence. No checkpoint, plan or wire format change is
requested. Verify any persisted result fixtures before release.

No callable form or field is deprecated or scheduled for removal. First
deprecation version and removal version are therefore inapplicable. The
release version is unassigned. If exact error text or a four-field schema
must remain stable, defer this extension until the owner approves a
versioned transition. No silent replacement is authorized.

## Verification and release

CI on the reviewed commit detected [signature drift](https://github.com/flagos-ai/FlagQuantum/actions/runs/52221082665/job/161503902325),
[a changed refusal](https://github.com/flagos-ai/FlagQuantum/actions/runs/52221082665/job/161503902612)
and [a missing contract phrase](https://github.com/flagos-ai/FlagQuantum/actions/runs/52221082665/job/161503902495).
These findings applied to the original branch. On the unmodified PR tree at 5a4b8ee, the migration
example returned -0.2667 for both methods (rounded to four decimals) and
reported reversible_adjoint. All five tests in test_adjoint_routing.py passed
locally on macOS with Python 3.11.16. These checks cover only the example
and routing cases. The amended integration tree on 6452230 passed the public API snapshot,
174 focused tests (two skipped), 19 gradient mode tests and the architecture
check locally. Remote CI remains the release gate.

After recorded human approval, submit the narrow integration change with
an amendment to the gradient candidate and the callable-specific entries
in `contracts/gradient-methods-contract.toml` and
`contracts/native-gradients-contract.toml`. Preserve historical decisions
and compare against the target branch. Do not regenerate the baseline.
Review the API reference, typing, docstrings, gradient guide and release notes.

Require tests for the example, repeated parameter names, independent
analytic derivatives, dtype and shape preservation, unsupported gates and
observables under both auto and strict selection, invalid inputs, failed
backward execution, callable dispatch, four-field construction and evidence
isolation. Include negative checks for unapproved signatures and refusal
changes. Run the following checks plus full required CI.

```sh
python tools/architecture/public_api_snapshot.py
python -m pytest -q tests/unit/test_public_api_candidate.py \
  tests/unit/test_public_api_snapshot.py tests/unit/test_gradient_methods_contract.py \
  tests/unit/test_native_gradients_contract.py tests/unit/test_adjoint_routing.py
```

### Proposed release note

`fq.gradient` accepts a named static CPU circuit and
observable for analytic expectations. Use `method="adjoint"` to require a
reversible sweep. Automatic selection reports any fallback. Gradient results
gain optional `fallback_reason` and `evidence` fields. Callable adjoint
requests still raise CapabilityError with revised guidance.

## Human decision record

On 2026-12-28 the requester explicitly approved this proposal in the Codex
conversation about PR #1641, in response to the question covering the
signature, result fields and callable error text. This approval covers the
2026-12-28 proposal for 5a4b8ee, including the existing name and placement,
the two evidence guarantees and the compatibility rules above. It does not
authorize unrelated changes or replace repository review or release gates.
