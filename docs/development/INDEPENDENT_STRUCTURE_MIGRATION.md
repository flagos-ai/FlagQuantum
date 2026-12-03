# Independent structure migration

## Ordered integration status (2026-11-30)

PR #1331 is merged at `4920a966bc4effeec96b5b9cdd06ebfa732aa0e3`.
Its published head `471a2b938be1b6dd46078e433b307cbfd5bb7239` has
250 successful checks and four existing conditional skips in the complete
paginated check inventory.

PR #1345 is merged at `91abca8d44f7af1120dcc12a3c9e18293b644ba8` and
PR #1346 at `7b3366c0a99cbd72ac40e6338ddcb256a5f461b7`. Their respective
published heads `ab9fa59d59d86a2a94256dfb3812bd815a528b46` and
`e5f948c81fac6f27abde81be9789690eec793dee` each pass 430 checks with three
existing conditional skips, including CI complete. Both merged trees match
their verified published trees. The #1345 main smoke run `46353828915` passes.
The #1345 executed quality, dependency-floor and package jobs took 677, 896
and 710 seconds respectively; these remain duration misses, not ten-minute
qualification. The offline-recipient recovery is documented in
[its declaration](migration/pr1345-offline-routes.md).

PR #1348 head `c1c54a1c19279421968fa7a7438974e0555c9d5e` passes its own
CI run `46357171911`: 430 successful checks and three existing conditional
skips, including coverage and CI complete. It is merged at
`ec5fc7bddf0d536dddbdf4c0db78f4e2aa01e366`, whose complete tree matches the
verified published head. Quality, Python 3.10 dependency-floor and package
jobs take 855, 689 and 676 seconds; these remain duration misses.
Main subsequently advanced through #1360 and #1361 to
`8c880caa400c0e2442626df356bf2f3e26b5c6ea`; its smoke run `46361040763`
passes. GitHub marks #1355 through #1359 merged through the cumulative #1360
history. The current main tree equals published #1361 plus the existing
#1345 offline-routing declaration. Do not replay obsolete prepared source
trees over this integrated baseline.

PR #1349 synchronized at `cac0198def93b76702a4f31812889a95cabbbc76`,
whose tree matches this main revision. CPU run `46361582817` then failed
before tests while recovering source artifacts. Current head
`bf6939e9f00a49dd416ae2e2b84bfaf685ecec32` applies the separately declared
internal source recovery budget correction from 75 to 95 seconds within the
unchanged 110-second outer bound. All 103 existing source/archive regressions
pass. CPU run `46363015784` is active and GPU run `46363015761` passes.
Earlier cancelled/failed runs remain unqualified; partial results do not
qualify the current head. The source-equivalent main synchronization also
passed the existing 132 CI resource/planning policy tests.
Prepared conflict reconciliations for #1350
through #1353 retain the identical cumulative tree rather than restoring
removed internal relays. Prepared #1355 through #1361 retain each independent
migration and connect the ordered prerequisite history. The #1350 through
#1353 local histories are also synchronized to the current main tree. These local commits
are not qualified by historical CI and require their own published-head checks.

The latest still-published #1360 head
`78231886629f8306325bbb2d7eb9efab26a4f8fa` and #1361 head
`7195336663d5071be3b546f938b04653851c653b` each have 443 successful jobs and
four existing conditional skips. Full job inventories across their five
workflows show maxima of 582 and 586 seconds respectively, with no executed
job at or above 600 seconds. Those observations apply only to those commits;
new history reconciliation and documentation commits require fresh CI.

PR #1084 remains open and is no longer a draft. The last audited head before
the Graphviz notebook-import repair is
`a7384dcb55482b00741f8c1fbeceafd917677170`; its final exact-head CI is
pending, so the results below qualify earlier/current-main revisions only until
those runs finish. Its active changes, integrated developer module union,
all-domain G0 and deferred Rust work retain the scope below.
An incremental audit from `df28d6d9024d173c428ea1ff50a27c8991fcb182` through
`c8e77f8932b1d6b6cd2afe81fd6fc511046ec3da` verifies all four changed Git
blobs against their object identities. The new Compiler format factory
`legacy_auto_partition_factories.py`, its tests and two audit documents have
no exact-path overlap with the current relocation ledger. They remain part
of integrated Compiler acceptance: preserve the explicit complete child
Program provider, empty-layout intake, register validation and refusal of
nonempty constructor intake. This incremental source review does not qualify
the complete incoming branch or establish that its head has stopped changing.
The next increment through `143dd461618ba5e0ad56dee4fbeb19e451c3401f`
contains twelve independently verified blobs. It implements the scoped empty
quantum field polynomial contract and records scalar-phase approvals. Keep
the degree-minus-one zero-width polynomial boundary, positive physical host
requirement and unchanged numeric codecs. Proposal 132 explicitly records
pending implementation; its approved SDK wire declarations do not authorize
this structural migration to invent or silently extend public signatures.

## Current qualified baseline and next complete package

The latest published independent closures are:

- [#1360](https://github.com/flagos-ai/FlagQuantum/pull/1360), root/tool and
  validation-evidence ownership, head `35224e403`: 443 successful jobs and four
  original conditional skips, with every executed job below 600 seconds
  (maximum 586 seconds).
- [#1361](https://github.com/flagos-ai/FlagQuantum/pull/1361),
  [native CPU kernel ownership](migration/native-cpu-kernel-ownership.md), head
  `b232722f828abe24646c473eb9c8027099e2dcda`: 443 successful jobs and four original
  conditional skips, maximum 567 seconds. Its own source, original test
  selections, real wheel/sdist builds, independent installation and native
  numerical tests were verified; preceding-head CI was not substituted.

Both were merged on 2026-11-30. These qualifications apply to those exact published
sources, not subsequent local G0 changes. The
[expert Compiler consumer closeout](migration/expert-compiler-consumer-closeout.md)
removes internal reliance on retained public facades without changing their
exports or definitions. Documentation and acceptance fixes do not create new
migration work packages or change the approved final scope.

The remaining scope is the integrated #1084 Core/Compiler/Simulation/Drawer
families, the complete main/incoming developer-distribution union,
and final all-domain G0 acceptance. At incoming head
`0f813d6f25940a2c301d4e1468c1d34579a223cb`, the destination-aware union still
contains 65 Python modules: 38 Benchmarking and 27 Testing modules. All 65
current destination paths exist in #1084; 46 are present in main and 19
remain incoming-only. The earlier 56-module inventory is historical. The
current 46-module subset is not an acceptable replacement for this union.
Comparison of the 46 overlapping destination blobs finds one incoming change:
`benchmarks/src/flagquantum_benchmarks/dynamic_remote_preflight.py` imports the
canonical `flagquantum.runtime.dynamic.circuit` locator when classifying a
static circuit. The other 45 blobs are byte-identical to main; the 19
incoming-only blobs remain distinct integration inputs. Incoming product
dependencies must be integrated before extraction. The exact legacy source,
current destination and blob inventory is
[recorded separately](migration/developer-distribution-incoming-inventory.json);
it is planning evidence, not a claim that those paths have moved. The existing
Runtime watchdog implementation and justified public facades remain exceptions
to ordinary developer-tool extraction. Rust
continues to wait for #1084 closeout and architecture acceptance.

At the last audited head, `a7384dcb`, all 19 incoming-only destination blobs
match the recorded incoming object IDs byte for byte: four Benchmarking
timing/physical workload modules and fifteen Validation component,
physical-fuzz, example and notebook modules. Their maintained callers import
the developer distributions' canonical destination namespaces. The two stale
maintained documentation examples now use
`flagquantum_validation.component_examples`,
`flagquantum_validation.example_checks` and
`flagquantum_validation.notebook_execution`. The Graphviz lane then found the
separate maintained notebook import of the retired
`flagquantum.algorithms.primitives.multiplexers.select_sparse` locator; it now
uses the canonical `flagquantum.algorithms.chemistry.sparse.select_sparse`
module in the executable notebook and documentation. This closes the physical
reconciliation work while preserving the two documented public compatibility
bindings: the released watchdog pickle locators and the frozen lazy
`require_general_mps_capacity` workload binding. Exact-head CI remains the
qualification gate.

The new [Core type ownership evidence](migration/core-types-ownership.md)
records the complete direct-consumer replay for the eight shared register and
type source relocations: all 422 files completed in 27 isolated groups, with
group 25 replayed in a fresh Python 3.12 dependency stack. Zero bindings remain
unresolved. The source rows deliberately retain `planned` and `unclassified`
status until final package/publication acceptance. This evidence does not
resolve #1084's dirty merge state or authorize the coupled
Core/Compiler/Simulation/Drawer migration.

Execution priority remains completion of the approved structure. CI correctness,
packaging and required checks remain acceptance gates. The 600-second shard
target remains an unresolved performance objective, but further performance-only
work must not displace independent structural closure. Directly coupled changes
wait for #1084 functional closeout; integration rehearsals do not authorize
publishing or merging its draft feature state.

For context, the earlier named-result stage
[#1354](https://github.com/flagos-ai/FlagQuantum/pull/1354), head
`f46fccce160da3efaadaeee73c13c5e3ecb7ad8c`, had 430 successful checks, three
existing conditions and 394 test partitions below 600 seconds; quality, one
dependency-bounds cell and package were above the preference at that stage.
The subsequent [query/aggregation closure](migration/runtime-query-aggregation-retirement.md)
and [CI execution graph](migration/ci-gate-parallelism.md) removed the two
prepared Runtime relays and parallelized complete acceptance. Historical inputs
and inventories below retain their original scope; they are not current-head
integration qualifications.

The implementation now covers the independently auditable structure migration,
including product modules, development tools and repository configuration. The
allocator move in commit `08549f62` was the first package, not the scope limit.
The implementation migration and internal-forwarder retirement have passed final local acceptance. The retirement inventory records the retained public boundary and the removal of unused private merge buffers. This is a
structure change: it introduces no Rust implementation or performance claim.

## Original frozen integration inputs

| Input | Revision |
| --- | --- |
| Main | `7278efd00f6768fbbacff6a41eb4dec57a59783e` |
| PR #1084 base | `03017ddf96dd2d9604f2dbc4d2cdfe2f3837f878` |
| Audited open, draft #1084 head | `9b1a8cd196f9d8b8427b382c404f66705cc57840` |
| Migration branch | `refactor/compute-local-memory-owner` |
| Review | [Draft PR #1331](https://github.com/flagos-ai/FlagQuantum/pull/1331) |
| Audit date | 2026-11-26, Asia/Shanghai |

The actual PR diff is its base-to-head diff. A main-to-PR comparison alone also
contains main changes absent from the feature branch and would overstate overlap.
The audit additionally checks the complete PR tree for new target collisions and
new consumers, including paths whose content is unchanged from the PR base.
Git trees, not the capped GitHub changed-files API, provide the inventory.
The final incremental check from `8b1aca5b` to `9b1a8cd1` covers seven changed paths,
with no relocated-source intersection or newly added target collision.
Target emulation retains its extension SDK target-description adapter in
`compute/remote/emulation.py` and delegates execution to the existing Runtime
entry. Moving that adapter into Runtime would violate the Ecosystem boundary.

Repeat the overlap and consumer audit if either input advances before integration.

## Authoritative implementation owners

| Family | Result |
| --- | --- |
| Direct devices | Platform contracts, registry, PyTorch/FlagOS/FlagGems adapters, target observation and allocator observation live in `compute/local/`. |
| External tasks | QPU, Jiuding and Kaiwu implementations live in `compute/remote/`. Remote owns extension-backed target emulation; Runtime owns deployment planning and execution. |
| Realtime | Protocol, channels, payloads, session and service live in `compute/realtime/`, retaining their standard-library-only boundary. |
| Kernels | Catalog, Triton and existing kernel adapters live in `simulation/kernels/`. Catalog imports remain metadata-only. |
| Dynamics | Lindblad numerics, generators, problem validation, integrators and adjoint live in `simulation/dynamics/`; workflow composition lives in `runtime/evolution/`. |
| Training | Module integration, training lifecycle and compilation orchestration live in `runtime/training/`; checkpoint persistence lives in `runtime/checkpointing.py`. |
| Results and profiles | Execution, MPS, trajectory and count results live in `runtime/results/`. Training/scale/capacity definitions live in `runtime/profiles/`; measured MPS profiling lives in `runtime/observability/`. |
| Operator semantics | Schema, algebra, observable models, channels, superoperators, registry data and embedding live in `core/operators/`. Measurement requests live in `core/measurement.py`, noise composition/profile in `core/noise.py` and `core/noise_profile.py`. |
| Registration | Circuit spelling/method installation lives in `compiler/construction/operator_registration.py`; immutable registry semantics stay in Core. |
| Algorithms | Existing main implementations are grouped into primitives, chemistry, many body, search, estimation, optimization, optimizers, linear algebra, quantum ML and error mitigation. Generic Hamiltonians belong to Primitives; spin models belong to Many Body; PCA and SVD belong to Linear Algebra. |
| Frontends | Torch capture lives in `compiler/frontends/torch/`; structured Python capture lives in `compiler/frontends/_structured/`. Existing formats remain in their already authoritative owners. |
| Services | The package maintains published entry points. Preparation belongs to Compiler; plan inspection/preflight to Runtime; ground-state/research workflows to Algorithms; Qmod adaptation to Ecosystem; synthesis composition/program to Synth and bounded named-result readout to Runtime. The northbound capabilities aggregation belongs to `_api.py`. |
| Deployment | Remote owns package models and submission validation; Compiler owns routing evidence; Runtime owns deployment planning, dynamic sealing/rematch and measured count extraction. The old package is a facade. |
| JAX numerics | Statevector, MPS and tensor-network numerical modules live below their engines' `jax/` directories. Shared JAX primitives live in `simulation/numerics/jax.py`. |
| CPU adjoint numerics | Pure CX permutation/adjoint and scalar rotation VJP/seed functions live in Simulation. Runtime retains policy, shard state, communication, deferred execution and lifecycle dispatch. |
| Tools | 138 existing root tool implementations are grouped into `tools/ci`, `validation`, `architecture`, `docs` and `release`; the old root command wrappers are removed and operational callers use their owners. |
| Root configuration | Architecture/team policies live in `config/`; the Conda recipe lives in `config/environments/`, with its editable path adjusted to the same repository checkout. |
| Workshops | Executable material lives in `examples/workshops/flagos2026/`; standalone guides live in `docs/guides/workshops/flagos2026/`. The six-notebook localization exception moves with the same notebooks. |

The cumulative [path map](migration/independent-structure-path-map.md) and
[machine-readable symbol ledger](migration/independent-structure-moves.json)
identify every relocated file and every partial extraction. An implementation
has one owner even when more than one historical public module exports it.
No empty directories are added for capabilities present only in #1084.

The existing integrators remain a cohesive `dynamics/integrators.py` module.
Splitting each function into a package would not improve this implementation's
boundary. Per-trajectory stream ownership stays in `runtime/trajectories/rng.py`:
choosing a deterministic stream by global trajectory ID is execution lifecycle.
It does not justify a new Trajectory-to-Simulation dependency. Existing QEC,
Fermion, Primitives, Twin and format families already in their intended owners
are retained unless a concrete relocation is recorded in the map.

## Independence and retained families

Every wholly relocated implementation is unchanged by the audited PR. The one
partially extracted PR-modified source is `simulation/density_matrix.py`: the
five embedding helpers are individually AST-identical between the PR base and
head. The rest of that file remains in place. No target in the migration map
collides with a PR-added target. Other compatibility imports remain available to
the frozen PR snapshot while its consumers are reconciled.

| Retained family | Concrete reason and integration action |
| --- | --- |
| Core IR; static/dynamic construction; registers and lowering | #1084 directly changes IR, `_construction`, register/component and lowering families. Integrate their complete program/type/validation closure before moving these implementations. Published `fq.Circuit` and dynamic entry points remain unchanged. |
| Rotation synthesis mathematics | #1084 directly changes/adds Synth rings, lattices, rotation protocols and Clifford+T implementations. Move this connected mathematical family to Compiler synthesis after integration; the independent public workflow move is already implemented. |
| Density-matrix, classical/basis and new numerical families | #1084 changes density-matrix implementation and adds extensive classical, basis, encoding and numerical components. Migrate their complete integrated family. Do not create absent implementations or overwrite PR additions with main's smaller family. |
| Drawer | #1084 substantially adds/changes diagrams, symbols, viewers and assets. Consolidate the integrated renderer family and asset paths together. |
| Native CPU ABI and build closure | Implemented and independently qualified in #1361 at `simulation/kernels/native_cpu/`, with one private extension and no old package. Preserve this owner while reconciling incoming source-manifest and installation readers; do not repeat the completed move or restore its old path. |
| Benchmarking and testing distribution | #1084 changes benchmarking implementations and introduces testing-tool consumers. The maintained benchmark console entry lives in `pyproject.toml`, which #1084 also changes. Move into the optional developer distribution together with metadata, installed entry points and independent-wheel tests. |
| Root data and dependency policy | Maturity/origin and dependency policies are in `config/`; all three root CI JSON files are in `tools/ci/`, with unchanged data and synchronized default consumers. Historical contracts/evidence and arbitrary explicit policy arguments are preserved. Standalone bootstrap and directly coupled tooling are completed in the qualified #1360 root/tool closure; incoming semantic reader changes still require reconciliation. See the [dependency policy declaration](migration/dependency-policy-location.md). |
| Compose and container closure | Implemented in `docker/compose.dev.yaml` with explicit repository project directory in every documented command. Both workflow filters and ownership are synchronized. Latest incoming retains the same YAML/README/Dockerfile and an old-base publication workflow already evolved by main; retain this migration at reconciliation. See the [Integration declaration](migration/development-compose-location.md). This is no longer a deferred family. |
| Standalone source bootstrap | `tools/ci/ci_source_archive.py` is the unchanged standalone implementation. Pre-checkout API fetches, object repair, all callers, complete incremental-pack ancestors and fallback fixtures use its canonical location, without a package-import facade. See the [Integration declaration](migration/root-tool-ownership.md). |
| Existing tools directly modified by #1084 | Current dependency, Cirq, multi-level IR and distribution-verifier implementations move to architecture, validation and release owners with every operational caller synchronized. Incoming semantic changes and new development tools remain separate integrated-source work; no old-root forwarder is retained. |
| Rust | Implementation, dependencies and experiments wait for #1084 closeout and architecture acceptance. Existing Rust priorities, boundaries and numerical/performance acceptance remain unchanged. |

A file retaining its current owner because it implements orchestration is not an
unmigrated numerical engine. Runtime exchanges, gradient reduction, layout plans,
provider submission lifecycle and training/checkpoint policy stay in Runtime.
Pure mathematical helpers extracted from those files are individually recorded;
partial rows never redirect the entire original module.

## Compatibility after internal retirement

The [itemized retirement inventory](migration/internal-forwarder-retirement.md)
and its JSON identify every removed path, all 100 public compatibility entries (including 16 pre-existing expert Compiler facades),
and the subsequent retirement of the three unused structured merge-buffer files.
They supersede the initial blanket facade policy of commit `5f8e97c77`.

283 tracked files, including all 138 historical root tool wrappers, are removed.
Old Kernel/JAX/algebra/Torch frontend trees are absent. Internal Runtime, service,
deployment and provider helpers use direct canonical imports. CI, hooks and
wheel test commands invoke the owning tool directories. No generic module alias
helper remains and canonical imports do not recreate historical namespaces.
Published facades share the actual classes/functions through ordinary imports.

Runtime imports exactly the same three reviewed frontend symbols directly from
`compiler.frontends.torch._module_builder` and `compiler.frontends.torch._training`.
The approved exact importer/name constraints remain; the intermediate compiler
module/training facades are removed. Frozen interface records are historical
contracts; path resolution maps their source identities without editing them.

The old `compiler/_hybrid/` namespace is removed, including its three import-only
files and README. Their future incoming test consumers are reconciled through
the existing mapping at #1084 integration; they are absent from current main and
create no runtime or public compatibility requirement. See the
[retirement declaration](migration/private-structured-namespace-retirement.md).
The feature branch's model/verifier semantics still require their complete
integration; no current facade is kept merely as a merge buffer.

Public compatibility follows exact API, maintained namespace and serialization
obligations, itemized per file. Actual pickle bytes written by the pre-retirement
wheel prove the MemorySnapshot, CollapseOperator and LindbladPlan module paths.
Remote credentials explicitly forbid serialization, so their private old modules
are removed while their public namespace exports remain. Removing other public
entries requires an API-owner-approved versioned public migration under release
policy; there is no automatic 0.5.0 expiry.

Source identity mapping protects frozen evidence references, not runtime imports.
The guard rejects missing owners, duplicated definitions, resurrected retired
files/directories and absolute or relative imports of retired internal modules.
Unknown evidence paths do not acquire fabricated successors.

## Validation and evidence

The environment is Python 3.12.14 and Torch 2.14.1. Use the repository as
`PYTHONPATH`; CPU fixtures and fake providers do not establish physical GPU/QPU
support, distributed capacity or a performance improvement.

```sh
python -m pytest tests/unit tests/api_contract tests/team -n 4 -q \
  -p no:cacheprovider --ignore=tests/team/remote/test_kaiwu_live_smoke.py
python -m ruff check flagquantum tests tools
python -m black --check flagquantum tests tools
python -m mypy --strict --python-version 3.12 --ignore-missing-imports flagquantum
python tools/architecture/check_architecture.py
python tools/architecture/public_api_snapshot.py
python tools/architecture/check_qubit_vocabulary.py
python tools/architecture/check_team_scope.py --validate
python tools/docs/check_docs_links.py
```

The worker compatibility scenario exports a real package source archive and runs
both historical and canonical worker modules in isolated subprocesses. Additional
fixtures cover shared provider registry state, historical pickles, class type
hints, metadata-only imports, relocated Conda checkout resolution, forbidden
Realtime/Kernel dependencies and relocation-scanner negative cases. Existing
frozen realtime pickle bytes are retained. Ports/subprocess fixtures require an
environment permitting local sockets; sandbox denial is not a behavioral failure.

The [acceptance record](migration/independent-structure-acceptance.md) records
19,269 passed / 957 skipped in Unit/API/Team and 1,591 passed / 193 skipped in
root/local integration, eleven passing quality checks and installed-wheel verification.
The expanded migration is reviewed through draft PR #1331; CI must qualify its
new pushed head independently of the earlier allocator-only result. Frozen public API files, contracts and raw
scientific evidence are not regenerated. Historical recorded failures remain
failures. Native accelerator, distributed and #1084 integrated acceptance remain
separate gates.

Rollback is a normal commit revert of the atomic migration and its path-policy
updates. No persisted public payload, checkpoint schema or provider receipt is
rewritten by rollback.

The [internal-retirement acceptance record](migration/internal-forwarder-retirement-acceptance.md)
qualifies the cleaned tree separately from the preceding facade-based migration.

## Subsequent independent batches

The [example batch](migration/example-structure-migration.md) groups repository
examples by capability, deletes old example paths and updates operational
consumers without changing installed product exports. Historical contract
references resolve through the existing source ledger. Its stacked PRs receive
the same CI through explicit architecture branch selectors.

The [matrix-free batch](migration/matrix-free-structure-migration.md) places
linear algebra primitives under Numerics. A pre-move public-plan pickle proves
the only additional retained boundary: two concrete type locators. No numerical
operation is forwarded at an old path.

The [physical dynamics batch](migration/physical-dynamics-structure-migration.md)
places existing physical numerical functions under Dynamics and deletes three
old internal modules. Runtime consumes canonical numerical owners directly;
Core physical records and public execution results retain their identities.

## Follow-up delivery boundary

The example, matrix-free and physical dynamics batches are reviewed together in
one follow-up integration PR, based on the qualified #1331 head. Each batch keeps
its own path map, compatibility basis and focused validation. One complete CI
run must qualify their combined tree, including coverage ownership, installed
artifacts and public serialization. Passing a preview or an earlier batch does
not qualify that combined commit. The directly #1084-dependent migration remains
a separate integration boundary, and Rust work remains deferred.

The [follow-up acceptance record](migration/followup-structure-acceptance.md)
records complete local regressions, installed-wheel verification and the
remaining exact-commit CI and incoming-integration gates.

The [shared-kernel batch](migration/shared-kernel-structure-migration.md) gives
catalog admission and compiled complex-contraction primitives one owner under
Simulation Kernels. Old internal files are removed; no public compatibility
entry or eager package import is added.

The [experimental ownership closure](migration/experimental-implementation-ownership.md)
removes the remaining behavioral definitions from experimental entry modules,
keeping their shipped workflows and explicitly unstable status unchanged.

The [shared gradient numerics batch](migration/shared-gradient-numerics-migration.md)
places the one finite-difference quotient and step calculation in Simulation
Numerics. Public gradient requests, results and frozen source identifiers stay
unchanged. The old internal Core file is removed without a forwarding entry.

The [Runtime trajectory kernel batch](migration/runtime-state-kernel-ownership.md)
places trajectory collapse and static state application in Simulation. Runtime
retains seeds, feedback decisions, shot records and resource/evidence assembly.
Forward/reverse local block composition shares one Simulation tensor product.

The [density/instrument numerical batch](migration/density-instrument-numerical-ownership.md)
places the dense readout adapter, checked instrument weights and the shared
caller-generator draw in Simulation. Runtime keeps request admission, private
generator creation, result metadata and evidence assembly.

The same batch places raw dense probability extraction, joint reduction and
parity reconstruction in Simulation Numerics. Backend/catalog selection and
resource admission remain Runtime; the existing normalization tolerance moves
with its numerical kernel, unchanged.

The [Dynamics normalizer retirement](migration/dynamics-normalizer-retirement.md)
removes unused internal reexports from the evolution engine. Problem normalization
keeps its existing owner, and its test consumers import that owner directly.
Seven declared public evolution exports and their historical identities remain.

The [Simulation private-binding closure](migration/simulation-private-binding-retirement.md)
also retires unused Statevector and Stabilizer aliases. Production, tests and
benchmark producers import the defining modules directly; recorded benchmark
results, contracts and published type/function identities are unchanged.

The [QEC private-alias closure](migration/qec-private-binding-retirement.md)
retires nine unused imports while itemizing thirty-three existing frozen
namespace, replacement-owner and serialization obligations.

The [independent helper-binding closure](migration/internal-private-binding-closure.md)
combines QEC alias retirement with unused Compiler Topology and internal
Runtime Dynamic aliases; frozen public and historical QEC boundaries remain.

The [readout sampling numerical batch](migration/runtime-readout-sampling-ownership.md)
places final trajectory, Pauli-distribution and retained noisy-MPS mixture
sampling in their existing Simulation owners. Runtime keeps request/RNG policy,
readout corrections and published result validation; no forwarding is added.

The [observable numerical family](migration/runtime-observable-numerical-ownership.md)
places dense JAX readout, physical output contractions and weighted native/eager
scalar evaluation in Simulation. Runtime keeps validation, reconstruction,
weight-cache ownership, device policy and result/evidence. The public native
provider remains unchanged; its old internal Runtime import alias is retired.

## MPS local numerical response

The constrained rank protocol delegates the computations that actually supply
its state, score and derivative to existing Simulation pullback numerics.
See [ownership](migration/runtime-mps-local-numerical-ownership.md) and
[acceptance](migration/runtime-mps-local-numerical-acceptance.md). Runtime
retains communication, optimizer policy, independent analytic validation and
evidence-only tensor allocations. No directory, dependency or forwarding is added.

## Exact-argument private forwarding closure

The [direct-call retirement record](migration/private-direct-call-retirement.md)
tracks eight private wrapper deletions, their complete current callers, the
private measurement delta and independent source/installed acceptance.

## Runtime watchdog ownership and private forwarding

The [lazy forwarding record](migration/lazy-private-forwarder-retirement.md)
tracks four private wrappers, complete direct callers, the finite existing
public export boundary, Runtime-owned production watchdog, and individually
proven public serialized callbacks and watchdog payloads.


## Shared Runtime placement counts

The [placement ownership record](migration/runtime-placement-count-ownership.md)
consolidates the shared node-count formula and torchrun local-size resolution
at their backend-neutral Runtime owner. All current executor callers import
that owner directly; private wrappers and duplicate formulas are removed.
Existing subgroup, environment precedence, communication policy, schemas and
public class identities retain their semantics.


## JAX representation conversions and in-process shard gates

Applied closure: numerical gate application belongs to the existing Simulation
JAX statevector owner; Runtime retains optional-engine readiness, gate-shape
admission and shard record reconstruction. Representation-specific MPS split
evidence and tensor-network conversion move to their existing executor modules,
with all consumers updated and no old shared forwarding bindings.

See [the boundary and acceptance record](migration/jax-representation-conversion-ownership.md).
Preview acceptance is not formal source, wheel or published-head qualification.


## User-requested test partition critical path

The same change addresses the measured CI bottleneck with source-bound timing
weights, complete heavy-case isolation, bounded one-worker resource profiles,
256 coverage partitions, 128 Runtime partitions and four Python3.12 unit
partitions. Exact CPU Toffoli permutation reuses the existing implementation
and complete tests from PR1253 without merging its branch. See the
[implementation and pending elapsed-job acceptance](migration/ci-partition-critical-path.md).
The ten-minute target still requires the new published run; local scientific
acceptance and the complete original-corpus replay do not certify it.


Runtime partitions now collect their original tier/shard selection serially
before starting workers, then execute the verified exact node list. This avoids
repeated full-tier discovery by every worker. Only sole measured-heavy Runtime
selections use the existing exclusive CPU profile; mixed selections retain
parallel workers. Collection failures/skips, original admission, selected-node
identity and execution reports remain retained. This refinement changes no
product source, public contract, scientific workload or compatibility boundary.


### PR 1344 full timing census and internal import closure

Coverage run `45998519970` records all 38,464 selected nodes exactly once across
256 digest-verified reports, retaining the original failed Lindblad outcomes.
The complete integrator test file now imports Runtime evolution explicitly and
passes all 48 cases independently, without relying on another module to import
the historical `flagquantum.lindblad` facade. Public compatibility scope is
unchanged. Updated scheduling weights and qualified routing of indivisible heavy
cases are documented in [the critical-path record](migration/ci-partition-critical-path.md).
Published candidate CI and the whole-job ten-minute target remain outstanding.

## Complete private construction ownership

The remaining private method installer and program-composition adapters move to
`compiler/construction/gate_methods.py` and `compiler/construction/composition.py`.
Core retains its canonical published controlled-form rule and immutable operator
schemas; it does not import Compiler. Circuit and DynamicCircuit retain their
public classes, MRO and shared generated method objects. The actual private
method implementation origin follows Compiler, without forged module tags.
Historical contract source identifiers resolve through the existing ledger;
contracts, refusal phrases and original behavior assertions remain intact.
The two old private modules have no compatibility forwarding files.

This is original independent ownership cleanup inside existing PR #1361. The
complete declaration and acceptance requirements are recorded in
[migration/core-construction-ownership.md](migration/core-construction-ownership.md).
The separately sealed 923e CI qualification does not qualify later source.
