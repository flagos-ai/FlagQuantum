# Complete chemistry tutorial helpers

## Source and ownership

Q-0337 covers the complete four-function `chem_tutorials.py` from Qualtran
v0.7.0, revision `bcb17bb25360ed68ce3bc084645db3e929799389`, original blob
`e2ae163c0e2d33e072423bf4aa3e388fc1bfe89c`. Copyright Google LLC,
Apache-2.0. The native scaling example retains the source notice.

| Complete source function | Native owner and interface |
| --- | --- |
| linear | `examples/algorithms/chemistry_scaling.py` linear_values with float-array input, slope and intercept |
| fit_linear | Same owner, fit_line returning the two fitted Python floats |
| gen_random_chem_ham | Existing `chemistry_authoring.py` authoring_integrals with spatial-orbital count and explicit seed |
| plot_linear_log_log | Scaling example plot_power_law accepting existing Matplotlib axes and returning None |

These are classical example helpers. Root framework exports and algorithm
execution retain their existing owners. Reusing authoring_integrals avoids a
second random-Hamiltonian implementation. Convert source spin orbitals to
spatial orbitals with the same integer floor division before calling it.
The existing example uses explicit RandomState seeds, while the source consumes
global NumPy random state. Tests supply identical random streams to compare
every resulting tensor entry, including zero and odd orbital counts.

## Actual numerical and plotting consumers

The line evaluator preserves the original arithmetic expression. The fitter
uses the same SciPy curve_fit with the same default arguments. Source returns
a NumPy vector despite its tuple annotation. The native example returns a
pair of Python floats as its explicit interface adaptation.

The plotting helper fits log(x), log(y), generates 200 evenly spaced x values
between the first and last samples and evaluates exp(intercept) times x raised
to the fitted slope. It preserves both line styles, supplied color, sample
markers, generated legend text and log axes. The original prose describes an
additive constant, but the actual source implements a pure power law. Native
behavior follows that unchanged executed expression.

Tests compare actual source and native line coordinates, fitted parameters,
all plotted sample and curve coordinates, labels, styles and axes scales.
Both real figures are saved with the Agg renderer and compared pixel for pixel.
Empty, mismatched and non-finite fit inputs preserve the actual SciPy error
messages. All 18 seeded orbital fixtures match entry for entry.
The two original numeric tests execute unchanged after their source hash check.

## Acceptance boundary

The complete helper source closes independently of original tutorial notebook
defects. The complete Q-0338 test-file responsibility map is below. Notebook
execution evidence belongs to the existing tutorial owners and is reused
without changing the reference notebooks.

| Original test function | Native consumer and execution evidence |
| --- | --- |
| test_rand_ham | Unchanged original assertion runs in test_chemistry_tutorial_helpers.py. Seeded native authoring_integrals comparisons check every tensor entry and symmetry. |
| test_fit_linear | Unchanged original assertion runs in the same helper test. Native fit_line and plotting cases compare fitted values and rendered coordinates. |
| test_resource_estimation_notebook | CHEMISTRY_RESOURCE_TUTORIAL_AUDIT.md owns the immutable 34-cell original, its cell-12 legend TypeError, all remaining diagnostic cells, and independent native notebook execution. |
| test_writing_algorithms_notebook | CHEMISTRY_AUTHORING_FILE_AUDIT.md owns the immutable 27-cell original and independent native notebook execution, including lookup models, alias rows, diagrams and append. |

The test source blob is `2c2e8daa9ee0d13788a43bdbad09f9160fcfcc4d`.
The direct notebook blobs are `86889c2116aed7385ef814e42ddec5c1895eb149`
and `262f4e1c4ebc5dbc1114ae062b87698588e1935d`. The source resource
notebook's legend error remains a reproduced upstream defect under the
approved faithful-migration closure policy. A diagnostic run that continues
after that error is recorded separately from successful strict execution.
The existing original notebook kernel receipts remain attributed to their
original tutorial batches, commits 96b28877 and f0c3ca63.

On 2026-11-30 the helper, resource tutorial and authoring tests jointly passed
39 cases with zero skips using the existing isolated dependency directories.
The initial direct invocation lacked SciPy on its import path. The configured
G2 runner resolves the existing installation without installing dependencies.
Both original notebook test functions were invoked unchanged in fresh kernels.
The authoring notebook passed. The resource notebook reproduced the same
cell-12 TypeError. The external evidence receipt is
`ftqc-reference-env/g2-chemistry-original-notebook-tests-with-kernel-20261130.log`.
Initial attempts encountered sandbox local-port restrictions and missing
dependency paths in the child kernel. The final run used permitted local
ports and propagated the existing isolated paths. No source cell or assertion
was changed. This is one original pass and one reproduced original defect,
separately from the 39 passing native and numerical comparison cases.

This helper file emits no quantum primitives, has no measurement branches or
quantum work registers, and introduces no resource formulas. Existing tutorial
model estimates remain separate from emitted-circuit counts in their owners.
The concentrated batch reuses those numerical, stored graph and append
consumers. No full scientific environment or standalone chemistry calculation
is implied by these helper-level results.

The batch passes 45 concentrated and 29 local integration cases with zero
skips. Strict typing for both new Python files, Black, Ruff, Algorithms scope,
architecture, internal IR, protected API baseline and whitespace checks pass.
