# Complete CPU nightly workflow integration

Q-0009 maps the full Qualtran v0.7.0 `.github/workflows/nightly.yaml` at commit
`bcb17bb25360ed68ce3bc084645db3e929799389`, Git blob
`8c45bc2e3f0b903b1c672e9b720915131d493042`, into
`.github/workflows/cpu-nightly.yml`. The frozen source is unchanged. This is an
Integration-owned workflow change, with no compiler, numerical or public API
change.

## Complete source roles and native adaptations

| Source responsibility | Native owner and behavior |
| --- | --- |
| Weekdays at 11:00 UTC and manual dispatch | Identical cron and explicit dispatch on the independent Nightly CPU workflow; no PR trigger or default required-check change. |
| Read-only workflow permission | Only repository contents read access is requested; checkout credentials are not persisted. |
| Workflow/ref concurrency and superseded-run cancellation | A native workflow/ref group and existing hosted capacity group queue runs. Cancellation is disabled to retain main revision readings under the native release policy. |
| One bounded Linux pytest job | One hosted Ubuntu 24.04 job, bounded at 120 minutes, reuses the existing `nightly` tier. The test step is bounded at 90 minutes. |
| Checkout and Python setup | Native checkout/setup versions follow existing CI. External Graphviz is deliberately absent: the nightly marker selection excludes `graphviz_render`, and the pinned `dot` installation remains in the isolated PR renderer job. |
| Python 3.10 source interpreter | Native supported CPython 3.12 is selected, consistent with the existing reference lane; lower supported versions retain their ordinary CI owners. |
| Test dependencies and editable source installation | Existing isolated-python and install-cpu-torch actions prepare a job-private CPU environment. Native dev/jax/viz/interop extras and `check_dependency_policy.py --print-test-environment ftqc-reference` retain dependency ownership; `pip check` must pass. |
| Required native references | Preflight checks Qualtran 0.7.0, the actual Kickmix 0.1 Simulator and CPU-only Torch. A missing extension or GPU Torch refuses before the test step. |
| Full serial pytest invocation with duration reporting | Existing `tools/ci_tier.py nightly` retains its entire CPU-safe selection. `-n 0 --durations=10` preserves serial execution/reporting. No slow-case or notebook exclusion is introduced. |

The job uses the existing hosted reference-environment preparation path. Its
nightly selection excludes `graphviz_render`, so it does not claim the locked
offline CPU image or the nightly environment contains external Graphviz.
`tests/unit/test_drawer_call_graph.py::test_svg_requires_graphviz` keeps the
failure behavior visible when Python can export DOT source but no executable is
available. The pinned binary and real SVG smoke render remain prerequisites of
the isolated `graphviz-render` job in `.github/workflows/ci.yml`. Existing
offline CPU jobs and their image lock are unchanged.

The native nightly selection excludes `benchmark_contract`, `scalability`,
`distributed_multinode`, `distributed_accel`, `gpu` and `graphviz_render`. It
includes slow CPU cases, CPU distributed semantics and release gate tests. This
is broad CPU validation, without a hardware, performance or scalability
qualification claim. Test extras and reference versions are existing native
policy inputs, not a duplicate upstream dependency lock. The separate
scientific-lock parents retain their acceptance scope.

## Local execution and retained boundaries

The workflow's actual test command is executed through the unmodified tier CLI
against an isolated nine-case pytest fixture. Four CPU/slow/CPU-distributed/
release-gate cases run, while all five excluded categories are deselected.
The success path returns zero; an injected real pytest assertion failure returns
one through both CLI/subprocess layers. CPU selection and failure propagation
are observed execution, not inferred only from YAML text.

Source fingerprints, full preparation ordering, permissions, runner/CPU limits,
serial arguments and time bounds are verified independently. Existing CI-tier,
resource-budget and package-policy tests cover the reused boundaries. Shell
syntax and embedded preflight Python are checked without installing dependencies
or dispatching a remote job. Strict typing, formatting, lint, Integration scope,
repository language, links, required-check consistency, architecture, internal
IR and protected API checks remain acceptance gates.

This accepts the workflow source integration and its local dispatch semantics.
The complete hosted repository suite has not run in this chat. A future hosted
run's result remains its own evidence; the fixture does not certify every test,
SDK, original scientific environment or runner capacity. It does not accept the
separate PR workflow, external Scorecard publishing, GPU gate or final G3 CI.
No job, release, security upload or merge is triggered by this batch.

### Open frozen-fixture prerequisite

Subsequent full-source PR workflow review found a concrete prerequisite that
the isolated dispatch fixture did not cover. For example,
`tests/unit/test_development_tools.py` reads the sibling `ftqc-reference-env`
tree and the external progress CSV directly. The hosted setup currently installs
packages but does not create that source/metadata layout. Package installation
alone cannot supply those files. Other reference consumers also require Jupyter
template data and qualified tool-profile inputs.

Q-0009 is therefore **implementation in progress**, not accepted as a complete
source/dependency closure. Its published workflow and passing local dispatch
evidence remain valid, but they do not close the missing fixture preparation.
Shared frozen input provisioning must be audited and added before this parent
can be accepted. Do not hide the gap by excluding `ftqc_reference`, silently
skipping original comparisons or treating the isolated fixture as the full suite.
No hosted failure was observed; this gap follows from the actual selected
readers and the preparation steps. The complete PR workflow remains Q-0011.

This procedural module defines no quantum primitive stream, resource model,
complex state, measurement history or private work register. Those remain owned
by the algorithm tests selected by the existing tier.

## Complete integer and bit encoding dependency boundary, 2026-11-30

The complete integer, bit, bounded integer, bounded value, one's-complement,
fixed-point, vectorized integer and array-value encoding test files now route
missing NumPy through the existing unavailable_reference policy. The bounded
SELECT consumer also routes missing Cirq through that policy. Optional runs
explicitly skip unavailable references, while mandatory reference execution
preserves the original ModuleNotFoundError. The runtime dependency witness
introduced in the preceding batch now applies the same NumPy policy.

Actual missing-SDK injection covers all eight modules and both affected
consumer calls in both policy modes. The eight complete encoding files pass
1,967 cases with eleven retained original numerical warnings. The final
runtime/dependency-boundary collection passes 23 selected cases with one
dependency deprecation warning. Strict typing passes the two typed dependency
witness files. Existing untyped encoding test functions have no whole-file
strict certificate. Black, Ruff, Integration scope, architecture, IR, protected
API and whitespace checks pass.

The unchanged global dependency-policy scanner reports 545 findings after this
batch, compared with 555 before it. These ten resolved references are actual
dependency handling changes. Remaining findings and the hosted frozen-input
preparation gap keep Q-0009 and Q-0011 open. The complete existing quantum gate,
complex-state, measured-history, work cleanup and separate resource assertions
ran through their original test entry points. No physical algorithm or resource
model was changed by this dependency-boundary repair.

## Complete classical consumer collection boundaries, 2026-12-01

Sixteen complete classical consumer modules now use the existing
unavailable_reference boundary for their NumPy and SymPy imports. This covers
action dispatch, automatic partition, basis vectors, bit binding, contiguous
indices, controlled bits/values, lookup, Montgomery multiplication/window,
OnEach, partition, Pauli values, power, signed truncation and updates.
Optional absence explicitly skips; mandatory reference absence preserves the
original ModuleNotFoundError. No numerical implementation or comparison changed.

The complete consumer and shared-boundary run passes4380cases with56existing
numerical warnings. The updated full missing-SDK injection suite passes458cases,
including both dependency modes for every new boundary. Strict typing passes
the shared injection owner. Black, Ruff, Simulation scope and whitespace checks
pass. Global unmodified dependency policy reports441findings, down from457.
Full workflow acceptance remains open. Receipts use
g2-classical-guards-{regression,injection,strict,black,ruff,dependencies}-20261201.log.

## Complete component consumer collection boundaries, 2026-12-01

Sixteen complete component consumer files now retain optional NumPy absence
through the existing unavailable_reference policy. This covers adjoint/control,
AutoPartition, bit and opaque values, casts, control extension/selection, dense
and superoperator tensors, builder/rebindings, pure evaluation, trace-only,
wire graphs and zero initialization. The wire-graph Cirq leaf uses the same
policy. Mandatory absence remains a ModuleNotFoundError.

All1209complete consumer and shared-injection cases pass in133.74seconds.
Strict typing passes the shared injection owner; Black/Ruff, Compiler scope,
architecture, IR/API and whitespace checks pass. The unmodified global dependency
checker reports424findings, down from441. Full workflow acceptance remains open.
The separate UI export change was withdrawn after two disk-full export attempts.
Only generated current-run catalogue outputs were removed (about229MiB each
attempt); source files, reference environments and existing evidence remain.
Receipts use g2-component-guards-{regression,strict,black,ruff,architecture,ir,
api,dependencies}-20261201.log. Failed UI receipts remain separately recorded.

## Complete field and fixed-point consumer boundaries, 2026-12-01

Five complete field/fixed-point consumers use the existing missing-reference
boundary for NumPy and the empty-polynomial Cirq execution leaf. The files cover
finite-field construction/codecs, field register types, fixed-point register
types, the complete error-analysis notebook and empty polynomial storage.
All1561complete comparison cases pass. The selected field/fixed-point missing-SDK
injection group passes20cases. Mandatory absence retains its original exception.
Strict typing of the shared injection owner, Black/Ruff, Simulation scope,
architecture, IR/API and whitespace checks pass. Global dependency findings
fall424to418; the complete workflow remains open. No numerical code changed.
Receipts use g2-field-guards-{regression,injection,strict,black,ruff,architecture,
ir,api,dependencies}-20261201.log. No quantum gate/model counts are introduced.

## Complete drawing consumer boundaries, 2026-12-01

Nine complete drawing consumers use unavailable_reference for NumPy and
Matplotlib. They cover classical component graphs, custom labels/symbols,
default/register symbols, lane lifetime/serialization, root order and tensor
network output. Mandatory reference absence remains an error. Complete
regression passes372cases with8existing pydot warnings; missing-SDK injection
passes10cases. Strict typing of the injection owner, Black/Ruff, Compiler scope,
architecture, IR/API and whitespace checks pass. Global dependency findings
fall418to398, leaving complete workflow acceptance open.

The first regression found a stale connector refusal assertion. Published
74d695ec1 already admits TextBox captions. The revised scenario verifies this
existing behavior and independently rejects a Circle connector caption. The
production drawing contract is unchanged. Receipts use
g2-drawer-guards-{regression,injection,strict,black,ruff,architecture,ir,api,
dependencies}-20261201.log. No quantum execution or resource claims are added.

## Complete chemistry consumer boundaries, 2026-12-01

Fourteen complete consumer files cover single/double factorization encoding,
indexed data, inner/outer preparation and walks, plus Hubbard GQSP, LCU,
PREPARE, SELECT and walk execution. Their NumPy/Cirq imports use the shared
unavailable_reference policy. Optional absence is explicit. Mandatory absence
retains ModuleNotFoundError. No algorithm schedule or resource model changed.

The initial combined run hit its 180-second harness limit without a reported
assertion failure. Two complete-file groups pass all 143 cases, 83 in 161.11s
and 60 in 54.42s. These complete runs supersede the partial timeout receipt.
Missing-SDK injection passes 10 cases. Strict typing of the shared injection
owner, Black/Ruff, Compiler scope, architecture, IR/API and whitespace checks
pass. The unmodified global dependency scan falls from 398 to 377 findings and
still fails. Whole-workflow acceptance remains open. Raw receipts use
g2-chemistry-guards-{regression-first,regression-remaining,injection,strict,
black,ruff,architecture,ir,api,dependencies}-20261201.log. No new quantum
primitive or model resource claim is introduced by dependency handling.
