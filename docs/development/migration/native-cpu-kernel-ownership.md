# Native CPU kernel ownership

## Authorized scope

The approved structure plan, section 15, places reusable native CPU operators at
`flagquantum/simulation/kernels/native_cpu/`. This is the final physical owner of
the existing five Python files and four C++/header files. The extension becomes
`flagquantum.simulation.kernels.native_cpu._C`; only one compiled module is built.
Statevector engine policy remains in `simulation/statevector/`, and Runtime
continues to select execution paths. Embedded Stim and Sparse Blossom keep their
current owners, source locks, compiler flags and licenses.

This declaration precedes changes to protected packaging and CI surfaces. The
Integration scope check covers old/new source paths, their existing consumers,
packaging, installed-artifact checks and the sole relocation ledger. Main and
PR #1084 have identical bytes for all nine source inputs at the reviewed pins.
New incoming commits must be audited before publication; this is not a claim
that the #1084-dependent compiler/Core migration is complete.

## Public and historical boundaries

ARCH-009 explicitly defines an internal Simulation implementation and a private
extension. The stable/experimental snapshots contain none of these locators;
`PUBLIC_API_POLICY.md` classifies absent symbols as internal. The earlier CPU
vocabulary proposal also identifies these helpers as internal. Therefore the
old Python directory and extension locator are removed, without a forwarding
package or duplicate binary. Public `fq.Circuit`/`fq.Module` behavior, signatures,
result fields, numerical support and operational environment variables remain.

Existing partial ledger targets are rebound directly to the final owner, and
nine exact whole-file rows record the move without chains or a second registry.
Historical proposals, raw numerical observations and serialized evidence remain
intact. Operational imports, live architecture navigation and build commands use
the new owner. Earlier migration documents that named a then-current native
provider explain this later physical move instead of creating a compatibility
promise for an internal path.

## Implementation and acceptance

- Preserve every C++/header byte, all dispatcher operator names, Stable ABI
  macros, numerical bodies, precision, layout admission, environment toggles,
  extension cache/error behavior and explicit PyTorch fallback semantics.
- Update the loader, all production/test/tool imports, setup extension and
  translation-unit paths, MANIFEST, cibuildwheel smoke and existing platform CI.
- Add one parent traversal to the Linux/macOS relative Torch-library rpath:
  `../../../torch/lib` becomes `../../../../torch/lib`. Preserve in-place durable
  absolute rpaths, ephemeral-build-path rejection, Windows DLL/reproducibility
  handling and build-time load checks.
- Run the original numerical and packaging tests with the real extension, plus
  the full default selection and local integration coverage. Keep original
  nodes, inputs, clocks, tolerances and unavailable-hardware skips.
- Build a real wheel and sdist. Verify native inputs, headers, licenses,
  package resources, one new extension and no old owner. Build again from the
  sdist and install the wheel outside the repository in an isolated environment
  with the selected compatible Torch distribution. Exercise forward/backward,
  original native numerical tests, extension availability and explicit fallback.
- Require the existing Python/Torch/platform CI matrix and every executed job
  below 600 seconds before qualification. A local build, source-only assertions
  or mocks do not prove multi-platform ABI acceptance. Preserve failed evidence.

The migration is incomplete until these checks pass on its own committed source.
It introduces no new public abstraction, performance claim, Rust implementation,
resource requirement, dependency range or scientific evidence allowance.

## Stacked pull-request checks

This independent migration is reviewed against the qualified root-ownership
branch, `refactor/root-tool-ownership`. Add that exact existing base to the
existing full-CI pull-request allowlist and its policy assertion, so all original
checks run automatically before main integration. Preserve the one-run-per-PR
trigger, manual entry, all jobs, resource admission and budgets. Integration owns
this branch admission; it can be removed during the existing final G0 cleanup
once no open dependent PR targets that base. No product compatibility layer is
introduced by this CI trigger.
