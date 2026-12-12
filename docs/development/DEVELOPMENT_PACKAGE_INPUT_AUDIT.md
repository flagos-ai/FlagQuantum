# Developer package build declaration audit

## Complete declaration and ownership

Q-0053 covers the complete `dev_tools/pyproject.toml` from Qualtran v0.7.0,
revision `bcb17bb25360ed68ce3bc084645db3e929799389`, original blob
`46f067567919a8176e943f1f9e9fa2d08e17d427`.
All build-system, project and setuptools keys are checked against the unchanged
source. The original project declares setuptools >=61.0, Python >=3.10 and one
explicit package. It declares no installation dependencies.

FlagQuantum's root `pyproject.toml` owns distribution identity and dependencies.
Reusable developer functions and module commands live in the existing checkout
namespace `tools.development`. This is the native installation-layout adaptation
already documented in that domain's README. An ordinary contributor uses
`from tools.development.process import output_of` from the source checkout.
Documentation helpers consume the optional documentation environment described
by their existing owner audits.

## Actual build and source boundary

`tests/unit/test_development_package_input.py` copies the unchanged declaration
and developer package into a temporary project and executes the actual
setuptools wheel backend. Every top-level Python module is byte-identical in
the resulting wheel. Distribution name, version, Python constraint and absence
of dependency metadata match the original declaration. An isolated interpreter
loads the shell helper directly from the wheel and executes a bounded command.

The explicit source package list omits the nested `make_reference_docs` package.
That directory exists in the original checkout but is absent from the wheel.
An isolated import-spec probe confirms the omission. The original declaration
and package source retain that packaging defect. The user-approved complete
faithful-migration rule of 2026-11-27 permits individual acceptance with this
defect and its native layout adaptation recorded separately.

A separate isolated native subprocess receives the explicit optional dependency
paths, imports the existing reference renderer and file/process helpers, writes
and reads a report, and executes the same bounded command. Existing complete
reference template/rendering and development helper acceptance is reused for
those modules' behavior. The native checkout layout remains its documented
contract.

## Scope

The actual builder uses the previously audited optional setuptools 80.9.0 and
wheel 0.45.1 environment. All temporary copies, wheels and reports stay inside
the test-owned temporary directory. Every child process has an explicit bound.
The reference package's Apache notices remain in its unchanged module bytes.
No new production package or dependency is introduced.

This build declaration owns no quantum state, primitive gates, measurement
branches, work registers or resource formulas. Quantum execution evidence stays
with the algorithm owners. Full dependency locks, standalone installed native
development tools and release artifacts retain separate scope.

The concentrated regression passes 58 cases with 892 retained parser and package
walk warnings. All 29 integration cases pass. Strict typing for the new file,
Black, Ruff, Integration scope, architecture, internal IR, protected API baseline
and whitespace checks pass. These results retain the source wheel omission and
the existing API-renderer setter refusal as explicit counterexamples.


## Individual faithful-migration review, 2026-11-30

The complete declaration maps to the root native distribution policy and the
existing checkout developer namespace. Every source key, packaged top-level
module, metadata field and direct build dependency has recorded verification.
The actual source wheel executes its included helper in an isolated interpreter.
The native checkout executes the file/process helpers and reference renderer
through their existing owners. These responsibilities cover the complete file.

Q-0053 is accepted under the approved
[G2 closure rule](G2_FAITHFUL_MIGRATION_CLOSURE_PROPOSAL.md).
The source wheel still omits its nested documentation renderer. Contributors
using that source wheel cannot import the renderer. Developer tooling owns the
follow-up to the original explicit setuptools package list. Native contributors
use the documented checkout namespace, which executes the renderer through the
existing optional dependency environment. Standalone native developer packaging
has its own future release contract. The checkout layout is an explicit native
adaptation, and the omitted source module remains a reproduced upstream defect.

The 2026-11-22 strict, format, architecture, internal IR and protected API checks
remain applicable because this disposition changes only this audit document.
The current complete package/helper/setup/template/package regression passes
58 cases with zero skips and 1,029 visible parser/package warnings. The existing 29-case integration receipt remains historical.
Source and native implementation files and their original references are intact.
Development packaging has no quantum primitive, model, measurement or work-bit
accounting. Algorithm execution evidence remains with the respective owners.
