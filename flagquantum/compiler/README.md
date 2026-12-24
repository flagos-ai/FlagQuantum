# Compiler

The compiler groups implementation modules by responsibility. The stages below
share `CircuitIR` where their entry points require it.

| Stage | Implementation | Output |
| --- | --- | --- |
| Source capture and adaptation | [`frontends/python/`](frontends/python/) and [`frontends/structured/`](frontends/structured/) | Internal `HybridProgram` |
| Circuit construction and lowering | [`construction/codegen/`](construction/codegen/README.md) and [`frontends/structured/`](frontends/structured/) | `CircuitIR` or a template with bindings |
| Circuit optimization | [`optimization/`](optimization/) | Optimized `CircuitIR` |
| Target adaptation | [`lowering/`](lowering/) and [`topology/`](topology/) | Target-legal circuit and scheduling evidence, as required by the selected path |
| Code generation and interchange | [`formats/`](formats/) | OpenQASM, QCIS, or QIR text |
| Output verification and artifact construction | [`artifacts/`](artifacts/) | Verified executable artifact |

[`pipeline.py`](pipeline.py) exposes the native circuit entries and forwards
orchestration to [lowering/pipeline.py](lowering/pipeline.py). `registers/`
provides shared register decompositions. `frontends/torch/` owns the PyTorch frontend
capture and training compilation. Source capture lives in [`frontends/`](frontends/README.md). Construction
verification, analysis, semantics, scheduling, and gate emission live under
[`construction/`](construction/PROFILE.md#responsibility-directories). Retired
private imports and their authoritative replacements are listed in the
[construction migration](construction/PROFILE.md#retired-private-imports).
Documented compiler entry modules remain
importable at their existing paths. Deployment packaging is owned by
[`flagquantum.compute.remote`](../compute/remote/). Bounded Pauli products and
product-formula schedules are implemented in [`lowering/`](lowering/).

## Rust compiler wheel

A standalone build uses one Rust extension, [`_rust`](rust/).
[LocalTarget](artifacts/local_target.py) lowers bound circuits to the selected
basis, routes interactions with FlagQuantum SABRE and restores the caller's
layout at feedback joins. Calibrated targets use link-error routing. The
Python planner supports checkouts without a compiled extension.

The single-qubit run pass in [`optimization/`](optimization/) can multiply a
run's matrices through the private PyO3 extension built from [`rust/`](rust/).
The existing Python pass handles run selection, gate emission, and equivalence
checks. Builds without the extension use the Python matrix product.

For routed RX/RZ/CZ targets, ideal emulation batches bound physical rotation
runs after native CZ block optimization and verification. The Rust kernel
compares a merged rotation word and an Euler word, keeps a strictly shorter
word, and checks the absolute matrix residual. CZ gates delimit the runs on
their two wires. Measurements, controls, and custom annotations are boundaries.
The versioned emission and the noisy execution use the verified target program
so their instruction lineage and channels describe the emitted gates.

Release wheels build the standalone Rust compiler extension and the C/C++
extensions through `cibuildwheel`. The installed-wheel smoke test exercises the
default compiler in a runtime without Qiskit or Cirq. The reference
`_native_compiler` extension is not a release member.

To build a wheel from the source distribution, install Rust 1.89 and the
Python build dependencies. Use the same Torch build floor as the release
wheels. Given an activated build environment and a downloaded source archive:

```bash
uv pip install 'torch>=2.10,<2.11' 'setuptools>=77.0.3' setuptools-rust==1.14.0 wheel
uv build --no-build-isolation --wheel flagquantum-0.4.0.tar.gz
```

## Standalone compiler build

Standalone is the default build in a clean checkout and an unpacked source
distribution. Build it with the dependencies listed above.

```bash
uv build --no-build-isolation --wheel
```

The standalone crate owns calibrated routing, feedback dataflow, guarded
inverse cancellation and bounded interaction search. At optimization level
two, the standalone compiler
reduces canonical scalar gates on wire stacks and prices forward and reverse
SABRE routes including output restoration. Equal-cost routes are ranked by
scheduled depth. Targetless compilation and undirected coupling maps can
also combine adjacent interactions into standard gates and share an exact
scalar phase correction across local unitary runs. These rewrites stop at
measurements, classical controls, parameter bindings and matrix inputs.
Feedback keeps the current
placement across unconditional operations and restores it at guarded joins.
RX/CZ targets use a phase-correct nine-gate SWAP. Source archives retain the
reference build inputs for conformance work. See the
[provenance notes](../../docs/development/COMPILER_UPSTREAM_REUSE.md).

An explicit reference build uses
`FQ_BUILD_UPSTREAM_COMPILER=1` and produces `_native_compiler`. It requires
Rust 1.90 or newer; the standalone compiler and release wheels build with
Rust 1.89. That extension
statically links mimalloc for its Rust allocations. On macOS the reference
wheel build selects dynamic pthread keys so the extension can share a process
with Qiskit. Direct Cargo builds use the system allocator unless the
`wheel-mimalloc` feature is enabled.

On macOS arm64, the historical mixed `cp310-abi3` wheel was exercised on
CPython 3.10, 3.11, and 3.12 with PyTorch 2.10. Those measurements remain
reference evidence, not a claim about the standalone release wheel.

The target snapshot supplies the native gate descriptors. This path can emit
`rx`, `rz`, `sx`, `x`, `cx`, and `cz`. It requires `rz`, either `rx`
or `sx`, and a supported entangling gate. A directed coupling map describes
directed CX links. An undirected map can be used with bidirectional CX or CZ.
When several supported gate families are declared, the compiler prefers SX
for single-qubit synthesis and CZ on undirected links. The selected basis is
shared by compilation and independent replay. A target may declare additional
operations without requiring this compiler to emit them.

The upstream candidate accepts bound one- and two-qubit matrix operations in
static inputs and feedback branches. It checks their shape, finite entries,
and unitarity with the existing `1e-9` tolerance. The native adapter maps both
matrix axes from CircuitIR operand order to the compiler's local basis order.
Target-aware Rust synthesis then emits native gates. Static qualification
applies the recorded global phase when comparing operators. Dynamic
qualification checks the compiled branch against its logical result and
classical measurement order.

To build the candidate with profile-guided optimization, use a native host
toolchain and provide the `llvm-profdata` executable compatible with that
toolchain. Run the following from the checkout with the same build
dependencies installed.

```bash
python tools/reference/native_pipeline/tools/build_pgo_wheel.py \
  --out-dir dist --llvm-profdata /path/to/llvm-profdata
```

The builder compiles an instrumented extension from the locked Cargo sources,
trains it on deterministic static and feedback circuits, and invokes the
ordinary mixed wheel build with the merged profile. Training calls the native
compiler directly and uses no external quantum SDK. The profiling workloads
are independent of the fixed performance fixtures. Both phases run with
temporary host build directories.

Use `tools/reference/native_pipeline/tools/audit_qualification.py` to check reports from the
fixed static, feedback, sampling, and source-recompilation runs. The auditor
cross-checks fixture hashes, case coverage, physical payloads, replay
receipts, and performance stages. Its summary records the public handoff
observations separately from the candidate measurements.

Install the wheel in a fresh environment with PyTorch, then run
`python -I /path/to/FlagQuantum/tools/validation/verify_installed_rust_compiler.py`
from outside the checkout. The smoke check verifies both native extensions,
observes the Rust kernel through the standalone optimizer and checks the
statevectors from both the optimizer and the public compile entry in an
environment without Qiskit or Cirq.

## Native compiler source layout

FlagQuantum owns the compiler entry points, CircuitIR integration, wire and
readout semantics, and artifact contracts. The Rust pipeline and its binding
for the comparison build live in `tools/reference/native_pipeline/src/` and build into the private `_native_compiler`
extension. Selected Rust sources from Qiskit 2.6.2 are bundled under
`tools/reference/native_pipeline/vendor/qiskit/` with their license and pinned source revision.
The native compiler uses those sources at build time and runs without the
Qiskit or Cirq Python SDK. See the repository NOTICE for attribution.

## Static Rust target pipeline

Set `FQ_RUST_STATIC_PIPELINE=1` with an explicit reference build to exercise the
static pipeline through the existing target legalization and circuit-artifact
compiler.
The initial profile accepts fully bound H, X, RX, RY, RZ, U3, CX, CZ, and SWAP
instructions on same-width undirected coupling maps, with automatic routing
and identity initial placement. The Rust call routes the circuit, lowers the
routed operations to RX/RZ/CZ, compacts each source-local rotation recipe, and
schedules the final instructions.

An explicit build containing `_native_compiler` uses the reference compiler
through the existing compiler entry. Published wheels and default source
installs do not include it. The reference pipeline routes a wire-dependency
graph with the Qiskit
2.6.2 SABRE decay preset (seed 19, up to 20 trials). The private routing
probe ranks forward SWAP count to reproduce the upstream trace. The device
compiler compares the SABRE trials with a persistent-layout candidate and
ranks forward and restoration SWAPs together. On up to eight wires a bounded
exact search can shorten the known restoration.
It also accepts explicit bound two-qubit unitary matrices. Rust synthesizes
them to RX/RZ/CZ, verifies the complete local matrix including the recovered
phase, and compacts block-local diagonal rotations. It emits the native word
through the device artifact's global-phase equivalence contract.

The router consumes ordered FlagQuantum wire operands. Gate matrices stay in
the FlagQuantum basis. The pass emits forward SWAPs, physical operands, and
the pre-restoration layout. The compiler separately restores the layout
before creating target artifacts.

The installed native backend also provides the optimizer through `fq.compile`
and `flagquantum.compiler.compile` for calls without a target or topology.
Optimization levels, custom passes, and the runtime configuration use the
existing compile arguments. Calls with `optimize=False` retain source lowering.
Level 2 also folds known classical values and removes stores overwritten before
any read. The logical feedback pass preserves measurements and the final
classical register, including bits unused by later quantum gates.

The native backend uses the upstream planner through the manual
topology compiler and its routing estimates on connected, static circuits with
one- and two-qubit unitary instructions and wire-scoped ordering barriers.
Barriers retain their position relative to their operands and create no routing
interactions. Native SABRE ranks its existing swap
and layout trials by forward, direction-repair, and output restoration SWAPs.
For tied estimates it favors lower scheduled physical depth, with restoration
SWAP count as an upper bound on the depth added at the output.
On an undirected device, fixed-layout routing also searches from the final
layout. Reversing that route moves its restoration SWAPs to the physical
prefix, preserving identity at both ends. The compiler selects that route
only when its full SWAP count and scheduled depth both meet or improve on
the forward route.
Explicit `sabre_layout` also considers a reverse SABRE trace starting at the
requested output layout. For compact undirected straight-line programs a
bounded SWAP search can refine that trace or refine a fixed-layout route.
Refinements preserve the fixed input assignment when required and restore the
caller's output order. They are used only when fewer SWAPs are emitted. An adjacent program keeps its initial assignment and receives
any required direction repair. Automatic selection prices the resulting plan and
can reuse it during emission.

With optimization enabled, the manual topology compiler runs the native
optimizer before and after routing. A bare coupling map has no target gate
basis, so this path keeps explicit two-qubit gates visible to the router and
subsequent device translation. Placed synthesis honors classical guards and
barriers, and accepts only local rewrites within the device's direction and
link-cost constraints. The placement of retained routing SWAPs is preserved
when unconditional inverse pairs cancel on disjoint operations. User-supplied
passes run at both stages.

The compiler crate pins `rand` and `rand_pcg` to the Qiskit reference versions
to reproduce trial seeds and tie breaking. Their licenses are MIT OR
Apache-2.0. The dependencies are scoped to the Rust crate with `rand` default
features disabled and require no runtime SDK. A replacement must preserve
the seeded route traces and can be made behind the router's internal trial
seed and tie-selection calls.

The compiler adapts the Rust result to the existing routed, native-gate, and
schedule records. The artifact compiler still verifies layout lineage,
reparses the emitted OpenQASM, and binds the resulting executable artifact to
the original input. The current profile carries individual source instruction
lineage. Collective KAK synthesis and rotation fusion across source records
remain integration work for this pipeline.

The private `collect_static_two_qubit_blocks` kernel forms pre-routing blocks
with exact FlagQuantum-order matrices and retains every member's source index.
It uses wire-local block ownership adapted from the Apache-2.0
[rustworkx bicolor collector](https://github.com/Qiskit/rustworkx/blob/0.18.1/rustworkx-core/src/dag_algo.rs).
The collected matrices can be fed into the experimental device profile as
explicit unitaries. The input artifact then identifies that consolidated
circuit. For an original circuit with supported named gates, the same
profile verifies source membership and per-wire order before routing the
grouped interactions. It projects every operation back to its original
source index. The existing native block stage can then resynthesize bounded
groups in Rust and records approved CZ reductions through v4 lineage.
Input artifact identities and the v4 membership limit are preserved.

The private [direct source-block experiment](artifacts/static_block_compilation.py)
accepts an original CircuitIR or circuit artifact and compiles whole logical
blocks. Its in-process evidence links the original source to the routed plan
and the executable. It verifies ordered members, exact block matrices, native
lowering, and artifact conformance during replay. The optional physical cleanup
uses Rust rotation and two-qubit peephole passes before emission. Existing
serialized evidence and compilation dispatch keep their current contracts.

`optimization/local_unitary_synthesis.py` composes existing Euler/KAK, exact
scalar and controlled-rotation owners for explicit one/two-qubit matrix leaves.
It preserves absolute complex phase, including when the matrix is controlled,
and emits named gates without matrix atoms or extra work. This is continuous
rotation synthesis, not arbitrary Clifford+T approximation. Run
`python -m examples.algorithms.local_rotation_array` for an SDK-free array
consumer through `circuit.append(op)`, or
`python -m pytest tests/unit/test_local_unitary_synthesis.py -q` for the local
operator, wire-order, degeneracy and small-interaction checks. Larger local
matrices still require a separately owned decomposition.

The explicit fixed-unitary library constructors in
`formats/legacy_fixed_gate_factories.py` feed the existing typed library resolver.
Their source names are data identifiers and resolve to native gate functions.
Run `python -m pytest tests/unit/test_legacy_fixed_gate_factories.py -q` in the
locked reference environment to check the serialized-library-to-append path.
`formats/legacy_bookkeeping_factories.py` supplies the existing Allocate, Free,
Split, Join and Cast bodies through the same resolver. Its focused consumer is
`tests/unit/test_legacy_bookkeeping_factories.py`, including explicit clean and
borrowed ownership and full complex workspace restoration.
`formats/legacy_exchange_factories.py` supplies Identity, bit/word Swap and
CSwap through the same interface. Run `tests/unit/test_legacy_exchange_factories.py`
to exercise exact synthesis, complex append execution and isolated helper names.
`formats/legacy_rotation_factories.py` supplies all eight basic rotation
constructors. Its focused consumer is `tests/unit/test_legacy_rotation_factories.py`.
`formats/legacy_conjunction_factories.py` supplies And, MultiAnd and the latter's
serialized Adjoint dependency. Create its explicit catalog per compilation, then
use the existing resolver and `circuit.append(op)` consumer. Run
`tests/unit/test_legacy_conjunction_factories.py` for exact source feedback, all
small branch histories, complex amplitudes and live-output ownership.
`formats/legacy_word_factories.py` supplies Xor, XorK, BitwiseNot and the
self-contained OnEach dependency. Its constant encoder is supplied by the
Ecosystem boundary, reusing the existing Simulation codec. Run
`tests/unit/test_legacy_word_factories.py` for all original constructors, encoded
constant boundaries, source-comparable bit order and complete coherent states.
`formats/symbolic_parameters.py` shares owned expression conversion with the SDK
adapter, while `registers/primitives/` retains angle and phase execution recipes.

The internal [register package guide](registers/README.md) maps arithmetic,
modular arithmetic, finite fields, lookup, control and the other register
domains to their owning subpackages and focused tests.

Transform quantum programs while preserving their numerical meaning,
measurement behavior, and required gradients. The design direction is one
verified path from quantum-classical source to target-legal output.

Compiler owns program transformations over Core semantics. Runtime chooses
execution; Simulation supplies numerical kernels; Compute and Remote adapt
resources. Compiler does not run the program.

## Root modules and implementation ownership

[Operands](operands/README.md) owns shared physical value types and views.
[Resource analysis](resource_analysis/README.md) owns component traces, logical
costs, and reporting. [Component libraries](formats/component_library/README.md)
owns the interchange codecs and resolution for serialized component libraries.

Compiler owns the documented expert import paths in this table. Use the stage
implementation for algorithm changes. The root `pipeline.py` keeps the `compile`
and `optimize` signatures and forwards registry and router replacements to their
owners.

| Root module | Implementation owner |
| --- | --- |
| [__init__.py](__init__.py) | Expert exports from the entry and stage modules |
| [angle_synthesis.py](angle_synthesis.py) | [lowering/angle_synthesis.py](lowering/angle_synthesis.py) |
| [basis_conversion.py](basis_conversion.py) | [lowering/basis_conversion.py](lowering/basis_conversion.py) |
| [basis_translation.py](basis_translation.py) | [lowering/basis_translation.py](lowering/basis_translation.py) |
| [layout.py](layout.py) | [topology/layout.py](topology/layout.py) |
| [layout_planning.py](layout_planning.py) | [topology/layout_planning.py](topology/layout_planning.py) |
| [noise.py](noise.py) | [lowering/noise.py](lowering/noise.py) |
| [openqasm.py](openqasm.py) | [formats/openqasm.py](formats/openqasm.py) |
| [openqasm_import.py](openqasm_import.py) | [formats/openqasm_import.py](formats/openqasm_import.py) |
| [operator_lowering.py](operator_lowering.py) | [lowering/operator_lowering.py](lowering/operator_lowering.py) |
| [pass_manager.py](pass_manager.py) | [optimization/pass_manager.py](optimization/pass_manager.py) |
| [pipeline.py](pipeline.py) | [optimization/pass_registry.py](optimization/pass_registry.py), [optimization/pipeline.py](optimization/pipeline.py), [lowering/pipeline.py](lowering/pipeline.py) |
| [qcis.py](qcis.py) | [formats/qcis.py](formats/qcis.py) |
| [qir.py](qir.py) | [formats/qir.py](formats/qir.py) |
| [resource_estimation.py](resource_estimation.py) | [optimization/resource_estimation.py](optimization/resource_estimation.py) |
| [routing.py](routing.py) | [topology/routing.py](topology/routing.py), [topology/routing_strategy.py](topology/routing_strategy.py), [topology/routing_emission.py](topology/routing_emission.py), [topology/link_error_rates.py](topology/link_error_rates.py), [topology/sabre.py](topology/sabre.py), [topology/layout_restore.py](topology/layout_restore.py) |
| [select_lowering.py](select_lowering.py) | [lowering/select_lowering.py](lowering/select_lowering.py) |
| [translate.py](translate.py) | [formats/translate.py](formats/translate.py) |

The 16 forwarding modules in this table preserve documented expert imports.
`pipeline.py` also preserves the existing entry signatures and replacement hooks.
Compiler owns their compatibility scope. Retirement requires an approved public
import migration and its declared target version.

Private root imports have been retired after repository consumers migrated.
The former `module_builder.py` and `training.py` files were private Runtime-to-Compiler
integration boundaries, not expert API additions. Runtime now imports the same
three approved symbols directly from their Torch frontend owners; the exact
importer/name restrictions remain in architecture policy. Unused private stage
reexports and the unused `_registry_admitting` wrapper are also removed.

The live `_optimize_to_fixed_point` helper binds the public registry factory for
`optimize` and post-routing optimization. That dependency injection is actual
entry-point behavior, not an old import adapter.

| Retired root modules | Authoritative implementation |
| --- | --- |
| `_arithmetic_kernels.py`, `_fourier_kernels.py` | Same filenames under `registers/` |
| `_pauli_products.py`, `_pauli_schedule.py` | Same filenames under `lowering/` |
| `_fixed_word.py`, `_phase_factors.py`, `_phase_polynomial.py`, `_sparse_predicate.py` | Same filenames under `construction/semantics/` |

For local contributor workflows and dependency boundaries, see
[optimization/README.md](optimization/README.md) and
[lowering/README.md](lowering/README.md).

Compiler implementations import their owning stage modules directly. Root
forwarding files provide the documented expert import paths. The construction
target scheduler deliberately calls `pipeline.compile` to share orchestration
and preserve its registry and router replacement hooks. The import boundary is
checked by `tests/team/compiler/test_implementation_import_boundaries.py`.

Additional contributor workflows are documented in
[formats/README.md](formats/README.md), [topology/README.md](topology/README.md),
[registers/README.md](registers/README.md), and [frontends/torch/README.md](frontends/torch/README.md).

The private hybrid stages also have explicit implementation owners.

| Existing hybrid entry or helper | Implementation owner |
| --- | --- |
| `frontends._structured.specialize.specialize_program`, `TraceGate`, `SpecializedTrace` | [frontends/structured/specialize.py](frontends/structured/specialize.py) |
| `frontends._structured.specialize` input metadata and signature helpers | [frontends/structured/runtime_inputs.py](frontends/structured/runtime_inputs.py) |
| `frontends._structured.SpecializationError`, `frontends._structured.specialize.SpecializationError` | [frontends/structured/diagnostics.py](frontends/structured/diagnostics.py) |
| `frontends._structured.lower_dynamic_program` | [frontends/structured/dynamic/program.py](frontends/structured/dynamic/program.py) |

The [hybrid contributor guide](frontends/structured/README.md#input-validation-and-specialization-ownership)
describes the shared input boundary and its local accepted/rejected workflow.

## Reusable Module frontend

[Module capture](frontends/torch/_module_builder.py) owns the private entry approved in
[the lowering contract](../../docs/development/MODULE_REUSABLE_EXECUTION_CONTRACT.md).
It replaces Runtime's capture with canonical CircuitIR placeholders plus the
existing Torch FX binding graph. The graph is an ephemeral classical artifact,
not another quantum IR. Preserve detach nodes: these bindings are differentiated
again, so post-autograd detach-to-alias decompositions are inappropriate here.

For a typical change, run:

```bash
python -m pytest tests/unit/test_module_ir_capture.py tests/unit/test_module_ir_replacement.py -q
```

The first file checks angle values and nonuniform VJPs against independent Torch
arithmetic. The second runs the same public Module consumer with canonical and
legacy JAX lowering, including changing inputs, Adam and checkpoint recovery.
Only admitted pure binding operations lower to JAX. Unsupported operations retain
the existing JAX builder compatibility route with a reason; instruction matrices
and captured trainable constants are refused rather than silently changed.
Runtime owns reuse and invalidation; Simulation receives Core instructions and
numerical values without importing this capture type.

## Exact identity removal and small components

Submitted nonzero angles are not deleted by a near-zero cutoff. Identity removal
requires a zero scalar or an exactly zero folded residue. Tolerance-based matrix
folds conservatively retain supplied small components, including tiny phases;
this can cost gates relative to the former lossy policy. Numerical target-basis
synthesis retains its separately declared residual tolerances. See
[the precision-policy benchmark note](../../benchmarks/notes/exact_identity_policy.md)
for the current measurements and limits; archived measurements are not rewritten.

## Start here

From the repository root:

```bash
python -m examples.circuits.compiler.compiler_optimize
python -m examples.circuits.compiler.target_aware_compilation
python -m examples.circuits.compiler.compiler_synthesis
```

The first example checks optimization against the original circuit, prints the
gate count at every implemented optimization level, and shows a reserved level
failing closed. The second checks routing legality and numerical equivalence on a
concrete topology. The third spells gates a target cannot run in the gates that
target publishes, and checks each rewrite against the original on the shipped
statevector engine; run it before changing an Euler form, an entangler cost, or a
ladder. Use
`optimize(program)` for target-independent optimization and
`compile(program, coupling_map=...)` for target-aware compilation. Both take
`optimization_level=`, which selects how much of the pass library runs and
defaults to `2`, the level that runs all of it. Both also take `passes=`, which
admits a transformation this repository does not ship; see
[Admit a pass of your own](#admit-a-pass-of-your-own). Use
`synthesize_one_qubit`, `synthesize_two_qubit`, and
`synthesize_state_preparation` for basis rewriting; they are not stable
`fq.compiler` exports, so reach them by module path.

With a topology, `compile` defaults to `routing_strategy="auto"` and records its
choice among deployable strategies. It preserves final layout restoration and
calibration restrictions. To retain the earlier implicit policy, pass
`routing_strategy="restore_after_each_gate"`. Without a topology no routing
search runs. Automatic selection may cost additional compilation time; minimum
estimated routing cost is not a runtime or target-CZ optimality claim.

SABRE search recovers from repeated layouts or an exhausted speculation budget
by undoing its unused SWAP suffix and forcing one front-layer operation onto an
edge. This adapts Qiskit's release valve and Cirq's repeated-search guard to FQ
IR. See the [upstream reuse audit](../../docs/development/COMPILER_UPSTREAM_REUSE.md)
for pinned sources, license notices, implementation differences and remaining
gaps. It is a progress guarantee for connected operands, not an optimality claim.

### Export a synthesized circuit and prepare an offline deployment

Run [the Bell-state `@qfunc` example](../../examples/synthesis/synthesis_offline_deployment.py)
from the repository root.

```bash
python -m examples.synthesis.synthesis_offline_deployment
```

The example prints standalone OpenQASM 3, then a `DeploymentPackage` for the
fixed two-qubit target `local/offline-line` with 256 shots and its OpenQASM 2
payload. Both branches start from `synth.synthesize(bell).circuit`. The example
builds the package locally without credentials or a provider submission.

### Save and reload a routed executable and its evidence

Run [the routed artifact example](../../examples/circuits/compiler/routed_artifact_preflight.py)
from the repository root, choosing a directory for the JSON handoff.

```bash
python -m examples.circuits.compiler.routed_artifact_preflight --output-dir /tmp/fq-routed-artifact
```

The example starts with `fq.Circuit(2).rx(...).ry(...).cx(0, 1)`, using
`complex128`, and places its logical qubits in physical slots `(2, 0)` of a
synthetic directed target `0 -> 1 -> 2`. Two SWAPs route the nonlocal CX through
workspace slot 1 and restore the output placement.

The selected directory receives `source.json`, `snapshot.json`, `program.json`,
and `evidence.json`. The example reloads all four files and passes the
`ProgramArtifactV3` and compilation evidence to offline deployment preflight.
It then re-imports the resulting OpenQASM 3 and compares the CPU complex state
with the source circuit in logical order, checking that workspace slot 1 is
back in `|0>`.

Expected output includes `Inserted SWAPs 2`, `Logical result slots (2, 0)`,
and `Offline preflight and CPU state verification passed`. The snapshot
describes this local exercise and expires one hour after capture. Each run
creates a fresh snapshot and replaces the four JSON files in the selected
directory. This contributor example exercises internal compiler, artifact, and
preflight interfaces alongside the public circuit and execution APIs.

Change the circuit in `run_example` or the declared gate set in
`_target_snapshot` to explore this path. Run the example and its focused tests
after editing either.

```bash
python -m pytest -q tests/integration/test_routed_artifact_preflight_example.py tests/hybrid_compiler/test_physical_resource_allocation.py
```

## Change the owning stage

| Change | Entry point |
| --- | --- |
| Canonical gate rewrites | [canonicalization.py](optimization/canonicalization.py) |
| Pass composition and compile orchestration | [pipeline.py](pipeline.py) |
| Declared optimization levels and the pass order each one runs | [optimization_levels.py](optimization/optimization_levels.py) |
| The pass registry, the pass binding, and the fixed point | [pass_manager.py](optimization/pass_manager.py) |
| Cancellation of a declared inverse pair | [inverse_cancellation.py](optimization/inverse_cancellation.py) |
| Resets on a wire still in the zero state | [zero_state_reset.py](optimization/zero_state_reset.py) |
| Commutation rules and the block partition | [commutation.py](optimization/commutation.py) |
| Cancellation across a proven commuting gap | [commutation_cancellation.py](optimization/commutation_cancellation.py) |
| Diagonal gates before a measurement | [diagonal_before_measure.py](optimization/diagonal_before_measure.py) |
| Connectivity and routing | [coupling.py](topology/coupling.py), [directed_topology.py](topology/directed_topology.py), [routing.py](topology/routing.py), [routing_strategy.py](topology/routing_strategy.py), [routing_emission.py](topology/routing_emission.py), [routing_cost.py](topology/routing_cost.py), [link_error_rates.py](topology/link_error_rates.py), [sabre.py](topology/sabre.py), [layout_restore.py](topology/layout_restore.py), [topology_legalization.py](topology/topology_legalization.py) |
| Qubit layouts and the layout restore | [layout.py](topology/layout.py) |
| Initial placement on a device | [layout_planning.py](topology/layout_planning.py) |
| Native-gate and target requirements | [native_gate_legalization.py](lowering/native_gate_legalization.py), [target_legalization.py](lowering/target_legalization.py) |
| Named-gate identities and the basis search | [basis_translation.py](lowering/basis_translation.py) |
| Conversion into a named basis | [basis_conversion.py](lowering/basis_conversion.py) |
| Exact quarter-turn rotations | [angle_synthesis.py](lowering/angle_synthesis.py) |
| One-qubit Euler angles | [one_qubit_synthesis.py](optimization/one_qubit_synthesis.py) |
| One-qubit run folding | [one_qubit_optimization.py](optimization/one_qubit_optimization.py) |
| Two-qubit block folding | [two_qubit_optimization.py](optimization/two_qubit_optimization.py) |
| Two-qubit block splitting | [two_qubit_optimization.py](optimization/two_qubit_optimization.py) |
| Two-qubit KAK angles and entangler cost | [two_qubit_synthesis.py](optimization/two_qubit_synthesis.py) |
| State-preparation ladders from amplitudes | [state_preparation_synthesis.py](optimization/state_preparation_synthesis.py) |
| The runnable path through all three synthesis entry points | `python -m examples.circuits.compiler.compiler_synthesis` |
| Dependency scheduling | [schedule_legalization.py](lowering/schedule_legalization.py) |
| Emission and round-trip checks | [target_emission.py](formats/target_emission.py), [target_conformance.py](artifacts/target_conformance.py) |
| OpenQASM interchange | [openqasm.py](formats/openqasm.py), [openqasm_gates.py](formats/openqasm_gates.py), [openqasm_import.py](formats/openqasm_import.py) |
| Structured hybrid programs | [frontends/structured/](frontends/structured/README.md) |
| Measurement-feedback traversal and CircuitIR emission | [frontends/structured/dynamic/program.py](frontends/structured/dynamic/program.py) |
| Measurement predicates and condition-partitioned values | [frontends/structured/dynamic/expressions.py](frontends/structured/dynamic/expressions.py) |
| Static resource estimation | [resource_estimation.py](optimization/resource_estimation.py) |
| QIR base-profile emission | [qir.py](formats/qir.py) |

## Replace a fact the passes read

The optimizer's passes read two opcode tables -- the self-inverse opcodes and
the opcodes whose parameter is a rotation angle -- and one derived partition of
the program into commuting blocks. Those are registered analyses, not module
globals: each pass declares what it `uses` and what it `preserves`, and the
manager hands it exactly those facts.

The registry and the manager are published under `flagquantum.compiler`, beside
`optimize` and `compile`: that facade is the expert interface, and it is not the
root `fq` API, which stays `fq.run`, `fq.plan`, `fq.Circuit`, `fq.Module`. What
the registry still does not allow is editing the default pipeline from outside --
`default_pass_registry()` returns a new registry every call, the built-in pass
names cannot be shadowed, and an out-of-tree pass reaches a compilation through
the `passes=` argument below or through
`flagquantum.ecosystem.extensions.pass_admission`. The names below, by contrast,
are for replacing a fact the built-in passes read while working on Compiler
itself.

Two properties are enforced before the first pass runs. A name that no analysis
is registered under is refused where the pass is registered, so a misspelled
declaration cannot leave a half-applied pipeline. And an analysis that says it
is independent of the program is computed once for a whole fixed-point run,
which is only sound if every pass that reads it also declares that it preserves
it -- so a reader that omits the claim is refused rather than silently handed a
stale table.

A fact that does depend on the program, such as the commuting-block partition,
is recomputed from the program the round actually produced, and only when a
reader that declared it reads it. Replacing one `AnalysisSpec` in the registry
changes what a pass removes without touching the pass.

## Admit a pass of your own

A transformation this repository does not ship runs inside the same pipeline the
declared levels use, by name:

```python
import math
from dataclasses import replace

import flagquantum as fq
from flagquantum.compiler import optimize
from flagquantum.core.ir import Instruction


def lower_x(program):
    # One qubit wide, so the replacement names that qubit directly.
    return replace(
        program,
        instructions=tuple(
            Instruction("rx", (0,), {"theta": math.pi})
            if held.name == "x"
            else held
            for held in program.instructions
        ),
    )


program = fq.Circuit(1).h(0).h(0).x(0).to_ir()
out = optimize(program, optimization_level=1, passes={"acme.lower_x": lower_x})
print([held.name for held in out.instructions], out.metadata["admitted_passes"])
# ['rx'] ['acme.lower_x']
```

The admitted passes run after the level's declared stages, in the order the
mapping declares them, and they run inside the loop rather than once at the end,
so a pass that is not idempotent is held to the same fixed-point verdict the
built-in passes are. `compile` forwards the same mapping to both points it
optimizes -- before routing and again after it -- so an admitted pass sees the
SWAPs the router inserted on the second run.

Four refusals, all of them before the first pass runs, all of them with the
offending name in the message: a name a built-in pass already owns (a level's
meaning is not up for redefinition), a name bound to something that is not
callable, an empty name, and a mapping handed to `compile` while
`optimize=False` (the same call asked for a transformation and asked for nothing
to run). A pass that returns a non-program, or one that never settles, fails with
`CompilationError` and names the pass.

`metadata["admitted_passes"]` appears only on a program an admitted pass ran on,
and `metadata["optimization"]` keeps its single `level` key either way -- so the
recording of what the level did is not rewritten by what the caller added.

A mapping carries names and functions, not declarations. A pass that reads an
analysis, or that vouches for one, is registered on the exported registry and run
by the exported manager, which is the same engine the levels run on:

```python
from flagquantum.compiler import (
    OPTIMIZATION_PIPELINE,
    PassManager,
    default_pass_registry,
)


def count_opcodes(program):
    return len({held.name for held in program.instructions})


def drop_redundant_hadamards(program, analyses):
    """The fact is read from `analyses`, not recomputed from scratch."""
    if analyses["acme.opcode_count"] < 2:
        return program
    return optimize(program, optimization_level=2)


registry = default_pass_registry().with_analysis("acme.opcode_count", count_opcodes)
registry = registry.with_pass(
    "acme.drop_redundant_hadamards",
    drop_redundant_hadamards,
    uses=("acme.opcode_count",),
)
manager = PassManager(registry)
program = fq.Circuit(1).h(0).h(0).x(0).to_ir()
out = manager.run(program, (*OPTIMIZATION_PIPELINE, "acme.drop_redundant_hadamards"))
print(manager.analyze(program, "acme.opcode_count"), [held.name for held in out.instructions])
# 2 ['x']
```

A pass that declares `uses=` is called with the program and a lazily resolved
mapping, so a fact it never reads is never computed. A pass registered through
`passes=` instead is called with the program alone, which is the whole of what a
mapping can declare.

`PassManager.analyze(program, name)` answers the same query without running a
pass, which is what a caller inspecting a program before choosing a
transformation needs. Extension passes keep their `extension.` prefix, spelled by
`extension_pass_name(extension, pass_name)`, so a trace can tell a name this
repository guarantees from a name a plugin supplied.

## Reach a Clifford+T basis

A target publishes a gate set and no more, and the named-gate identities in
`basis_translation.py` reach every opcode they name. A rotation is the one
family they cannot reach: `rz`, `phase`, and `u1` are the same gate up to a
global phase, no identity rewrites one of them, and the Euler synthesis needs a
z-rotation opcode to rewrite into -- so a target publishing only `h`, `s`, `t`,
and `cx` used to refuse a rotation outright.

`angle_synthesis.py` closes the half that has an exact answer. `rz(n * pi/4)` is
a single-qubit Clifford+T operator for every integer `n`, so it collapses onto
eight residues, and each residue carries a short word over `t`, `tdg`, `s`,
`sdg`, and `z`. `basis_translation.translate` consults those words as one more
candidate rewrite, ranked by the same rule it applies to every rule: a fully
native rewrite beats a shorter one that names a gate the target lacks.

```python
import math

from flagquantum.compiler import angle_synthesis

angle_synthesis.quarter_turns(3 * math.pi / 4)  # 3
angle_synthesis.QUARTER_TURN_WORDS[3]  # (('s', 't'), ('tdg', 'z'))
```

Two properties are worth knowing before you read the table. Each residue's first
word carries the minimum number of `t` gates, and the tests re-derive that by
enumerating the vocabulary rather than trusting the table. Each residue also
carries a fallback word, so a target publishing `t` but not `tdg` still reaches
`rz(-pi/4)`; without it `{t, s}` is not a group and would miss a residue.

What the module refuses is as load-bearing as what it answers. The classification
is an exact equality against a multiple of `pi/4`, so `pi/8`, `pi/3`, and `0.3`
fail closed rather than being answered with a rotation nobody asked for, and a
trainable angle is refused by the same check so a rotation never leaves the
autograd graph by being replaced with a constant word. Approximating an
arbitrary angle to a target accuracy is the Ross-Selinger problem, needs exact
arithmetic in `Z[omega, 1/sqrt(2)]` and integer factorization, and is not
implemented here; the parity contract records that gap rather than papering over
it.

```bash
pytest tests/unit/test_compilation_angle_synthesis.py
```

## Convert a program into a named basis

Native-gate legalization answers a question about a device. The loop underneath
it was never about one: choose a rewrite, check every leaf, bound the added
operations, record the replacement. `basis_conversion.py` is that loop, and
`native_gate_legalization.py` keeps the part that really is about a device --
reading `gates.native` out of a capability snapshot, matching it through the
capability matcher, and the wording its own refusals use.

```python
import flagquantum as fq

from flagquantum.compiler.basis_conversion import convert_basis

result = convert_basis(fq.Circuit(2).h(0).cx(0, 1), gates=("h", "cz"))
print([item.name for item in result.program.instructions])  # ['h', 'h', 'cz', 'h']
print([item.source_opcode for item in result.decompositions])  # ['cx']
print(result.source_basis, result.target_basis)  # ('cx', 'h') ('cz', 'h')
```

The answer is a report, not a bare program: the result, both bases as distinct
opcode names, one `GateDecompositionRecord` per rewritten instruction naming the
source position and the replacement opcodes, both content hashes, and a
`conversion_identity` over the whole claim. When nothing needed rewriting,
`changed` is False and `program is result.source_program`, so a caller can tell
"already in the basis" from "converted to it".

A named basis is validated before it is used, and every offending entry is
reported at once rather than the first. A bare string is refused instead of
being iterated character by character, aliases are canonicalised, and a channel
or a non-gate is refused by name -- there is no vendor basis table here and no
default basis, because a conversion that guessed would be a conversion nobody
asked for.

What it will not do is approximate. A gate outside the basis with no exact
decomposition is refused by name, and so is a decomposition whose own leaves
escape the basis, so a converted program is always exactly the program it was
given, up to the one global phase the IR cannot record. The four refusal kinds
are listed in `REFUSAL_KINDS` and each one names the instruction it is about.

The identity table is extensible without a second registry. A caller holding a
verified identity the table does not carry appends it with
`basis_translation.with_equivalence_rule`, which validates the rule and returns a
new frozen mapping, and passes the result to `convert_basis`:

```python
from flagquantum.compiler.basis_conversion import convert_basis
from flagquantum.compiler.basis_translation import (
    EQUIVALENCE_RULES,
    with_equivalence_rule,
)
from flagquantum.core.ir import Instruction


def tdg_to_x_t_x(instruction):
    # Tdg is X T X up to one global phase, the phase FlagQuantum IR cannot hold.
    return tuple(
        Instruction(name, instruction.wires, metadata=dict(instruction.metadata))
        for name in ("x", "t", "x")
    )


rules = with_equivalence_rule(EQUIVALENCE_RULES, "tdg", tdg_to_x_t_x)
converted = convert_basis(
    fq.Circuit(1).gate("tdg", 0), gates=("h", "s", "t", "cx"), rules=rules
)
print([item.name for item in converted.program.instructions])
# ['h', 's', 's', 'h', 't', 'h', 's', 's', 'h']
```

Registration is not permission to leave the basis: the search expands a
registered rule's leaves through the table again, and every leaf is re-checked,
so a rule that names a gate the target lacks is refused exactly like a built-in
one. A new rule is appended rather than put first, so a rewrite the table
already had keeps winning a tie; displacing the built-ins takes an explicit
`replace=True`.

```bash
pytest tests/unit/test_compilation_basis_conversion.py
pytest tests/unit/test_compilation_basis_translation.py
```

## Cost a static program

`estimate_resources(program)` reports what a program contains and how its
dependencies pack, without running it: the operation count per opcode, the
schedule depth, the per-wire depth, the widest operation, the T family (`t` and
`tdg`) and its depth, and the channel count. The depth is the compiler's own list
schedule over the declared dependencies, so it is a lower bound for a real device
rather than a duration: no gate timing, connectivity, or routing overhead enters
it. A program whose instruction sequence has data dependence is refused with a
`CapabilityError` naming the instruction index and the reason, because a
straight-line list has no loop bound to estimate. Fault-tolerant costing is
layered above this unit rather than folded into it;
`flagquantum.algorithms.logical_resources` charges the tally and the depth on a
rotated surface code.

The record says which instruction sequence its figures are figures *of*. As
written, the basis is `ESTIMATE_BASIS`, `static_instruction_sequence`. Pass
`gates=` and the program is converted into that named basis first, and the basis
is reported as `named_basis:` followed by the basis's own canonical names -- so
a quarter-turn rotation counts as one `rz` in the first case and as one `t` in
the second, and neither count is a claim about a run. The conversion's own
identity travels on the record as `conversion_identity`, so a count over a
rewritten sequence is traceable to the rewrite that produced it.

Converting runs no more than counting does, and a basis that cannot express the
program exactly is refused rather than approximated: `estimate_resources(c, gates=("h", "t", "cx"))`
on a program carrying a `y`, or a channel, raises the same
`BasisConversionError` [`convert_basis`](#convert-a-program-into-a-named-basis)
raises. Naming a basis never turns a refusal into a number.

```python
import math
import flagquantum as fq
from flagquantum.compiler import estimate_resources

as_written = estimate_resources(fq.Circuit(1).rz(0, math.pi / 4))
print(as_written.basis, as_written.operation_counts)
# static_instruction_sequence {'rz': 1}

in_basis = estimate_resources(
    fq.Circuit(1).rz(0, math.pi / 4), gates=("h", "t", "cx")
)
print(in_basis.basis, in_basis.operation_counts, in_basis.t_count)
# named_basis:cx,h,t {'t': 1} 1
```

```bash
pytest tests/unit/test_resource_estimation.py
```

## Emit QIR

`qir.py` writes one program as QIR base-profile LLVM IR text: the
`FlagQuantumEntryPoint` definition with its `entry_point` attribute, the
`__quantum__qis__*` calls for the lowered program, a `__quantum__qis__mz__body`
per measured wire, the `__quantum__rt__tuple_record_output` and
`__quantum__rt__result_record_output` calls that record the output, the
declarations those calls need, and the module flags that declare the QIR version
and the two dynamic-management settings. `translate(program, format="qir-2.0")`
reaches the same text, so a consumer can be pointed at either entry point. QIR is
an open specification, so nothing here depends on a vendor component.

What it does not do is the half its name does not cover. Both dynamic-management
flags are `false`, so no `__quantum__rt__qubit_allocate_array`,
`qubit_release_array`, or `read_result` call is emitted and a program cannot
allocate a qubit at runtime through this path. Profile-QIR, the adaptive
profile, pulse-level generation, and runtime library extension calls are absent.
Only the constant-index pointer kind is emitted, and this is text rather than an
object file: no LLVM compilation runs, so conformance is the repository's own
semantic check plus a host C parser accepting the text as LLVM IR syntax. An
opcode with no QIS instruction is lowered to a native sequence equal to the
requested gate up to an unconditional global phase, which recorded measurement
output cannot observe; a gate the base profile cannot carry is refused by index
and opcode rather than approximated.

```bash
pytest tests/hybrid_compiler/test_qir_emission.py
```

## Save and load OpenQASM

`emit_openqasm` writes one program as OpenQASM 2 or 3 text, and the stable
`fq.from_openqasm` reads that text back. It accepts only the subset the emitter
writes and refuses everything else with an `OpenQASMImportError` that names the
reason in `issue_code`:

```python
import flagquantum as fq
from flagquantum.compiler.openqasm import emit_openqasm

text = emit_openqasm(fq.Circuit(2).h(0).cx(0, 1))
program = fq.from_openqasm(text)

program.instructions            # the imported gates, in source order
program.measurement_qubits      # the qubit behind each classical bit
fq.run(program.to_circuit(), outputs=fq.counts(), shots=256).counts[0]
```

Import returns the program rather than a `Circuit` because a `Circuit` cannot
carry a terminal measurement; call `to_circuit()` for the sampling path and
`to_ir()` when the measurement mapping must be preserved. It never executes
anything, and it does not read arbitrary third-party OpenQASM.

`openqasm_gates.py` holds the gate spellings both directions read. `openqasm.py`
emits, `openqasm_import.py` parses, and `target_conformance.py` checks an
emission against an expected program; the three share one table, so a spelling
one direction accepts and the other writes cannot appear. `tools/validation/check_openqasm_import_contract.py`
reads [openqasm-import-v1-candidate.json](../../contracts/openqasm-import-v1-candidate.json)
against the shipped importer: the refusal vocabulary, the version lanes, the
exposed signature, the root additions, and a reader for every declared rule.

A transformation is acceptable when it preserves the relevant state,
measurement, and gradient references, produces legal output, and has bounded
code growth. An optimization must not remove a trainable gate solely because
its present angle is zero.

A reduction is only as strong as the reordering it is allowed to perform, so
[commutation.py](optimization/commutation.py) answers whether two instructions commute and
partitions a program into commuting blocks, one ordered partition per qubit. It is
a rule source of proof rather than of record: there is no shipped rule table, and
no rule reads a parameter value, so a trainable angle and a batch of angles are
decided exactly like a compile-time constant. Every claimed pair is checked
against the runtime's gate matrices by `tests/unit/test_compilation_commutation.py`,
which is why the reach is measured rather than asserted -- over every placement of
every declared arity-one and arity-two unitary pair it answers 3602 of the 3826
pairs that really do commute and never answers a pair that does not.
[commutation_cancellation.py](optimization/commutation_cancellation.py) is the only consumer:
it removes a parameter-free self-inverse pair whose two occurrences share a proven
commuting block, which is the case `merge_self_inverse` cannot see because a gate
stands between them. On a chain of six controlled gates interleaved with rotations
on their controls it removes 495 of the 708 instructions the previous pipeline
left. Where the residue is declined it is declined on purpose and enumerated, not
unnoticed.
[benchmarks/compiler_commutation_cancellation.py](../../benchmarks/compiler_commutation_cancellation.py)
holds the rule-source sweep, the per-population delta, and a per-opcode comparison
with Qiskit's `CommutationAnalysis` plus `CommutativeCancellation`.

Canonical optimization removes identities, cancels self-inverse pairs, adds up
adjacent rotations that share one opcode, and folds a same-wire run that *mixes*
opcodes -- `x rz(0.4) x`, four `t` gates spelling one `z`, the `h` that routing
walked between two rotations -- into the shortest sequence that reproduces it.
[one_qubit_optimization.py](optimization/one_qubit_optimization.py) is that last pass, and it
is the Compiler-layer counterpart of Qiskit's `Optimize1qGates`. It is exact
rather than exact-up-to-phase: a bare `u3` cannot carry a determinant, so the
leftover is emitted on the same wire as `phase` or `rz` instead of being dropped,
which is what Qiskit does with the `global_phase` field its DAG has and
FlagQuantum IR does not. A run already spelled in one z-rotation/pulse alphabet
is left alone, because the target's own lowering would re-spell the fold into
more gates than the run had; that decline is measured, not assumed. No run
carrying a trainable angle is folded at all -- composition reads numbers, and
`merge_adjacent_rotations` keeps those angles in the autograd graph.
[benchmarks/compiler_one_qubit_optimization.py](../../benchmarks/compiler_one_qubit_optimization.py)
holds the per-length reduction, the statevector exactness, the decline, and the
count difference from Qiskit's pass.

Re-spelling a run **into a declared target basis** is the one part of that
counterpart that is not here, and it is blocked by arithmetic rather than by a
missing routine. The determinant of a word over a target's arity-1 gates is the
product of its factors' determinants, so a word over `{rz, sx, x}` -- the three
arity-1 gates of the `ibm-rz-sx-cx` snapshot -- carries a determinant whose
argument lies in `{0, pi/2, pi, 3*pi/2}` degrees, and a run containing `t`,
`tdg`, `phase`, `u1`, or `u3` carries one outside that set. No word over that
basis reproduces such a run at any length. Qiskit's `Optimize1qGatesDecomposition`
takes that population anyway and pays the difference into `dag.global_phase`,
which its DAG has and `CircuitIR` does not; measured over 4000 seeded mixed runs,
a word that agrees only up to a global phase exists for all 4000 and is three
gates shorter on mean, while one that agrees entry for entry exists for 230 to
425 of them. The gap is the missing field, not missing synthesis. That second
column is reported as a reference rather than a constant because it counts a
floating-point coincidence: which runs the five-gate template happens to hit
exactly depends on exact-equality branches reading `cmath`, so it moves with the
platform's C library. The bound the obstruction actually implies is reported
separately and does not move.
[benchmarks/compiler_one_qubit_decomposition.py](../../benchmarks/compiler_one_qubit_decomposition.py)
measures the determinant subgroup per basis, the two columns per declared pair,
and the phase `native_gate_legalization` already drops on 76 to 78 of 80 seeded
entangled programs; [FQ-IR-GLOBAL-PHASE-20261006.md](../../docs/api-changes/FQ-IR-GLOBAL-PHASE-20261006.md)
is the proposal for the field.

Two-qubit block folding is the same idea one arity up, with one difference that
matters. `collapse_one_qubit_runs` composes a maximal run over one *wire*; the fold
composes a maximal **block** over one *ordered wire pair*, whose members are the
two-qubit gates on that pair plus the contiguous single-qubit gates immediately to
their left that sit on one of the pair's wires. A member's wires are read as a
Kronecker product on the side the pair gives it, so the block's product is the 4x4
operator the program computes, and the product is then compared entry for entry
against each declared two-qubit opcode. That draw-in is what reaches a conjugation
by a single-qubit gate -- `h(1) cz(0, 1) h(1)` is exactly `cx(0, 1)` -- which
neither this pass's two-qubit-run predecessor nor `collapse_one_qubit_runs` can see.
The conjugated wire has to be the one whose role changes, because the operand order
`(0, 1)` and its reverse `(1, 0)` are different blocks: the same three gates with the `h`s on `0`
compose to `cx(1, 0)` and are declined rather than relabelled.
[two_qubit_optimization.py](optimization/two_qubit_optimization.py) is the pass, and it is the
Compiler-layer counterpart of Qiskit's `ConsolidateBlocks` run at the granularity
this IR can prove. It is exact rather than exact-up-to-phase, and it emits at most
one gate: a block whose product is no declared opcode is left where it was, and a
trainable or batched angle is never read.
A larger product is not a more likely one: drawing a single-qubit gate into a block
can turn a product that *was* one declared gate into one that is not, so the widening
is not monotone by construction. The pass therefore keeps the narrower rule it
replaced as a floor -- a block it cannot re-spell is offered to that rule one
all-two-qubit sub-run at a time -- and the floor is measured rather than asserted:
with the sub-run fallback removed, the widened rule is 53 instructions longer than
the rule it replaced over one benchmark population while rescuing folds on 40 of that
population's 120 circuits, and 2 instructions shorter with it.
[benchmarks/compiler_two_qubit_optimization.py](../../benchmarks/compiler_two_qubit_optimization.py)
holds the membership table, the reach and its decline, the boundary sweep with
`false_yes` required to be zero, and a Qiskit anchor that reports what
`OptimizeCliffords` and `CollectCliffords` actually do to a gate-level circuit.

The fold has an inverse, and it is the one form of "take a two-qubit unitary apart"
this IR can state exactly. `split_two_qubit_blocks` reads one two-wire instruction
that carries a matrix and whose opcode no operator schema declares, and emits the two
single-qubit instructions whose Kronecker product it is. It is the counterpart of
Qiskit's `Split2QUnitaries`, with one difference worth stating: that pass sets
`new_dag.global_phase` on the branch it acts on because its factors are normalized,
while the factors here are scaled by the positive real Frobenius norm of the
product's largest 2x2 block and so need no phase field -- which is the field
`CircuitIR` does not have. Measured over the benchmark's 96 seeded products: the
emitted pair reproduces the source statevector to 2.5e-16 and the source matrix to
2.5e-16 entry for entry, with the phase column at 5.6e-17, and nothing is divided
out. A declared opcode is never a candidate, because its name is what the schema
fixes and its declared arity is what two one-wire halves would contradict, and a
Haar-random SU(4) is declined by the same arithmetic -- 0 of 300 accepted.
The input class is narrow because the pass is exact rather than because it is
prudent, and the class is not drawn by a tolerance: a product is recognized by
multiplication and rejected by multiplication. `clifford-t` in
[benchmarks/compiler_two_qubit_synthesis.py](../../benchmarks/compiler_two_qubit_synthesis.py)
publishes neither a z-rotation nor a pulse, so it serves no arm of that measurement
and reports a zero comparable count rather than an agreement it cannot make.
The payoff is reach rather than length, and it is measured as such. A two-wire matrix
instruction is the one shape the single-qubit passes cannot read, so before this pass
it had exactly one route out of `native_gate_legalization`: `synthesize_two_qubit`,
which needs an entangler. A target that publishes a z-rotation and a pulse and no
entangler at all reached none of that population and now reaches all of it. Where an
entangler does exist both routes serve the input and the split is the shorter one on
16 cases of 96, equal on 79, and longer on exactly one -- the identity factor, where
the entangler route's ten leaves are not padded but genuinely paid. The `shipped` and
`hand_split` arms of that benchmark are deliberately not compared by length: the
hand-written route names `x` where the shipped one holds an opaque matrix, and a
basis that publishes `x` keeps the name, so a length comparison would report name
preservation as a property of the pass.
`tests/unit/test_compilation_split_two_qubit_blocks.py` holds the exactness on raw
amplitudes, the refusal directions, and the falsifiability control: the phase-blind
route over the same input has an overlap magnitude of 1 and a raw difference above
0.1, so nothing in that file compares overlaps.


A gate that is its own inverse is one thing; a gate whose inverse is a *different*
opcode is another, and `merge_self_inverse` only saw the first kind, so it left
`s(0) sdg(0)` standing as two instructions although the pair is the identity.
[inverse_cancellation.py](optimization/inverse_cancellation.py) closes that with
`merge_inverse_pairs`, and it holds no opcode table of its own: it reads the
`OperatorSchema.adjoint` declaration through `operator_schema.inverse_operator`,
the same declaration `Circuit.adjoint` already consumes. That keeps the inverse
relation to one source of truth, and
`tests/unit/test_compilation_inverse_cancellation.py` enforces it structurally --
the module contains no opcode spelled as a code string and no module-level table.

The declared rule is a rule of proof rather than of record: every declared unitary
was multiplied by its declared inverse on the runtime's own matrices over seeded
draws, and the worst residual is 2.22e-16 against a smallest wrong-partner
residual of 1.22 -- a control, because a residual of zero would mean nothing if
the same comparison could not produce a nonzero one.

The pass removes a pair only when the gap between the two members is empty on
their own wire, and that boundary is measured rather than asserted:
[benchmarks/compiler_inverse_cancellation.py](../../benchmarks/compiler_inverse_cancellation.py)
drives every pair through ten gaps and reports, per row, whether the gap's
operator commutes with the pair and whether the pair was in fact removable --
measured against whole-register operators, since several of these gates act
trivially on `|0...0>` and a state comparison would call a row redundant for a
reason unrelated to the shape. Of the 60 rows, 6 gaps are empty and 12
instructions are removed there, 32 gaps commute and 24 instructions are removed
across the sub-case where the gap misses the pair's wire entirely, 22 gaps do not
commute and are never crossed, and 20 rows are declined although the pair was
removable: reach left on the table, reported as a number rather than as a promise.
A refusal is therefore either correctness or deferred reach, never a single total.
The module also drives Qiskit's `InverseCancellation` over the identical circuits
and finds the two agreeing on every row.
One identity is a property of the IR rather than of any opcode table. A `reset`
is not in the operator schema at all, yet a reset on a wire that is still in
`|0>` computes its own outcome -- which can only be zero -- and leaves the wire
where it already was, so it is the identity.
[zero_state_reset.py](optimization/zero_state_reset.py) is the rule that sees that, and it is
one sentence long: a `reset` is removed when no instruction that survives before
it touches its wire. It reads no matrix and no parameter, so the module holds
exactly one gate name and imports neither the operator schema nor a matrix
source, and a test asserts both -- a second gate name or a matrix import would
mean the rule had become something else. What it rests on instead is that a
`CircuitIR` register starts in `|0...0>`, and that is checked as a property of
the type rather than assumed: the IR has eight fields, none of which can carry
another initial state, and that test fails the day one can.

The pass is called first in the fixed-point loop, because a reset it can remove
is removable whatever the other passes do and removing it hands them a shorter
program. The loop, not that ordering, is what earns the reach on a wire the other
passes only empty out later: `x(0) x(0) reset(0)` needs a second round, and the
benchmark counts those rows apart from this rule's own reach instead of
attributing them to it.

A refusal here is either correctness or deferred reach, never one total.
`tests/unit/test_compilation_zero_state_reset.py` and
[benchmarks/compiler_zero_state_reset.py](../../benchmarks/compiler_zero_state_reset.py)
split them. A reset behind anything on its own wire is left alone; where that
"anything" provably leaves the wire in `|0>` -- a `z`, an `s`, a zero-angle
rotation -- the refusal is deferred reach, and the benchmark measures it with a
64-trajectory average reduced state of the reset's own wire rather than inferring
it from the shape's name. That average is also what keeps a `measure` honest: a
reset behind a measure is not removable even though the trajectory that drew a
zero did leave the wire in `|0>`, because the other trajectories did not. Over 24
shapes and 30 resets the pass removes 12, the measurement agrees all 12 were
removable in fact, and 13 more were removable and were not removed. A removal
that was *not* removable in fact would be a correctness defect, and that count is
measured to be zero rather than argued to be zero.

The benchmark's second instrument follows from the rule rather than being a
detail. A reset reads a random draw, so removing one shifts the generator stream
and a fixed seed no longer reproduces the same per-shot trajectory even though no
distribution moved. A measure-free program is therefore compared on the exact
final state and a measuring program on outcome shares, and the payload records
which instrument spoke for which population. The share comparison carries a
control that deletes a reset whose wire has left `|0>` and moves a share by 0.51
against a 0.03 tolerance, so the tolerance is a bound something exceeded rather
than a number that happened to hold.

A measurement ends a wire's contribution to the recorded outcome: whatever a later
gate does on that wire cannot reach the classical bits the measurement already
wrote. A gate that commutes with the measurement -- one whose operator is diagonal
in the computational basis -- therefore leaves the outcome distribution exactly as
it was, and [diagonal_before_measure.py](optimization/diagonal_before_measure.py) removes it.
The rule is a declaration rather than a matrix read, and for a structural reason:
this layer may not import `simulation/**`, and no `OperatorSchema` field records
diagonality, so the pass asks the operator instead. A one-wire gate is diagonal
when the polar angle of its canonical Euler triple -- the table
[one_qubit_synthesis.py](optimization/one_qubit_synthesis.py) already owns -- is exactly zero,
and a two-wire gate when its opcode is one of four. Both rules are state
independent: an `x` that happens to be invisible behind a Hadamard preparation is
still not diagonal and is still kept.

Two consequences are deliberate. A trainable `rz`, `phase` or `u1` is reported
diagonal while a trainable `rx`, `ry` or `u3` is not, because the first three have
a tabulated polar angle of exactly zero and the last three do not; a zero-valued
constant is what the rule sees, and a trainer's current value is not. And the
declaration is per opcode rather than per value on two wires, because nothing in
the repository declares two-wire diagonality -- the two hand-written opcode sets
that do exist live in `simulation/` and `runtime/` and disagree with the matrix
census in both directions.

Qiskit's counterpart is `RemoveDiagonalGatesBeforeMeasure`, which states the same
idea as class membership: `RZGate`, `ZGate`, `TGate`, `SGate`, `TdgGate`,
`SdgGate`, `U1Gate` and `CZGate`, `CRZGate`, `CU1Gate`, `RZZGate`. The declaration
here names the same four two-wire opcodes and reaches three rows a class list
cannot express -- an `i` (there is no `IGate` in that list), a `phase`/`p`
(`PhaseGate` is not a `U1Gate` subclass) and a `cphase` (`CPhaseGate` is not a
`CU1Gate` subclass) -- and a further reach that no list of classes can express at
all: `u3(0, phi, lam)`, `rx(0)` and `ry(0)`, which are diagonal as values rather
than as names.

Like the reset rule, a refusal here is correctness or deferred reach and never one
total. A candidate carrying a caller-supplied matrix, a condition, the dynamic
flag, an unknown opcode, or a successor on its own wire that is not an
unconditional non-dynamic measurement is declined, and the decline is conservative:
a false "no" costs an optimization, a false "yes" changes the program. Over 196
shape rows the pass removes 26, none of which was not removable in fact, and
declines 170 -- of which 81 were invisible in fact, 42 behind a condition and 39
because a later instruction stood on the candidate's wire. Those two are counted
apart because they are different limits. The two-wire reach is the largest single
gap: when only one of the candidate's wires is measured, all eleven two-wire
candidates are invisible in fact and all eleven are declined, because the rule
requires a measurement after every wire the candidate touches.

`tests/unit/test_compilation_diagonal_before_measure.py` and the benchmark
[benchmarks/compiler_diagonal_before_measure.py](../../benchmarks/compiler_diagonal_before_measure.py)
hold that evidence. The benchmark measures every removal against an exact outcome
distribution rather than a sampled one, and carries a control that deletes a
non-diagonal gate and an entangler and moves the distribution by 0.49 against a
1e-12 tolerance, so the tolerance is a bound something exceeded rather than a
number that happened to hold. It also runs Qiskit's own pass over the identical 196
programs: the two agree everywhere the class lists allow a comparison, Qiskit
removes 20 where this pass removes 26, and the six rows they differ on are exactly
the three class-membership facts above. The payload records that scope rather than
claiming agreement everywhere.

A *named* gate has no matrix on this layer, so it can only leave a program for
a basis that does not carry it through a closed identity.
[basis_translation.py](lowering/basis_translation.py) is that table, plus the
deterministic search that composes it, and it is the Compiler-layer counterpart
of the equivalence library and basis search Qiskit ships. Each rule is an exact
closed form that forwards the source instruction's own parameter objects and
metadata, so a trainable angle stays in the autograd graph; no rule introduces an
angle the caller did not write; and the search branches on opcode names only,
never on a value. Seventeen of the eighteen entries reproduce their source
exactly and `cphase` is equal to it up to one global phase, which FlagQuantum IR
has no field to record. The table stores the shortest statement of each identity
rather than its closure, so the search expands each rule's leaves through the
table again: a `cz` basis plus a z-rotation reaches all eleven declared two-qubit
opcodes by name, where the four hand-written rules this replaced reached two of
them. The two three-qubit entries cover the whole of this IR's multi-controlled
surface -- `ccx` as its fifteen-gate standard form and `cswap` as a `ccx` around
two `cx` -- and they reach the three bases that publish a `cx` or a `cz` sink.
Qiskit splits the same operation into a Gray-code, a recursive and a V-chain
construction, but at two controls the first of those is `CCXGate` itself and the
other two exist to trade ancillas for fewer entanglers at five controls and up,
which this IR cannot express. The Gray-code *statement* is still measured against
the taken one, and declined: seven declared leaves against fifteen, but eight
two-qubit gates against six.
`ion-trap-rz-rx-rzz` is the recorded gap -- every entangling rule routes down to
`cx` or `cz`, and that basis publishes neither.
[benchmarks/compiler_basis_translation.py](../../benchmarks/compiler_basis_translation.py)
holds the per-rule fidelity, the per-basis reach, and the difference from Qiskit's
`BasisTranslator` on the same target bases.

Native-gate legalization rewrites one-qubit instructions by Euler synthesis
whenever the target publishes a z-rotation and a pi/2 x-rotation: every declared
single-qubit unitary becomes z-rotations plus `sx`, or plus `rx` at a fixed
`pi/2` when the basis publishes `rx` instead. An exact identity is tried first, so
a basis that can carry a gate exactly keeps its exact form. Such a basis cannot
carry the global phase of `h`, `s`, or `t`, and FlagQuantum IR has no field for
it, so those rewrites are equal up to one global phase -- the same contract every
`U3`-based hardware basis publishes. A consumer that compares raw statevectors
instead of measurement statistics has to know that; flag records of it belong in
the capability registry, which `capability-maturity.toml` owns.

Two-qubit KAK synthesis extends that to a matrix-carrying instruction on two
qubits, over any supercontrolled entangler the basis publishes. Six declared
arity-2 opcodes reach a supercontrolled Weyl point: `cx`, `cz` and `cy` as they
stand, and `rzz`, `ryy` and `rxx` at an angle of `pi/2`. `cphase` is excluded on
purpose -- its only supercontrolled angle is `pi`, where it is `cz`, so it would
add a spelling rather than reach. Carrying the interaction rotations is what
opens a trapped-ion or flux-tunable-coupler basis, whose only two-qubit gate is a
rotation and which publishes no `cx` at all; such a basis now reaches all eleven
declared two-qubit unitaries where it previously reached one. The cost is one
entangler for `cx`, `cz`, and `cy`, two for the controllized rotations, and three
for `swap`, which is the far corner of the Weyl chamber; all eleven declared
two-qubit unitaries reproduce their source to within `1.1e-15` over any of the six
entanglers, up to one global phase.
[benchmarks/compiler_two_qubit_synthesis.py](../../benchmarks/compiler_two_qubit_synthesis.py)
holds the reach, cost, and phase measurement, and cross-checks the entangler
count against Qiskit's `TwoQubitBasisDecomposer` over the whole table.

An operator no target vocabulary names reaches this stage as an instruction
carrying a matrix, and four implementations answer it: the KAK route above, the
product-first `_local_replacement`, the `_matrix_replacement` that chooses
between them, and `split_two_qubit_blocks`, which re-spells such a matrix as its
two single-qubit factors. They are one boundary with several implementations, so
[test_two_qubit_decomposition_conformance.py](../../tests/team/compiler/test_two_qubit_decomposition_conformance.py)
states their shared postconditions once and drives all four through every one of
them. The routes do not share an observable convention, and the suite asserts two
rules rather than one: the synthesis routes preserve the source unitary up to one
global phase -- the instrument is the overlap, which cannot see one, and every
route's worst deviation over the 41-case family is below `1.8e-14` -- while the
fold route is exact entrywise, at `1.2e-16`, because `_product_factors` reads the
Kronecker scale into the emitted factors and records no phase at all. The same
input also shows why the phase assertion is an arc rather than an equality: the
phase of the KAK answer genuinely depends on the entangler, spreading over an arc
of up to `5.71` radians across the six of them, and 40 of the 41 cases move by at
least a quarter turn. The floor is a quarter turn and not a half turn because every
such difference is a whole number of quarter turns while which multiple a case
lands on is not portable: one point of the family spreads by two quarter turns on
arm64 and by one on x86-64, since the phase it is read from sits on a grid
boundary and the two `libm`s round it either way. Reach is asserted as a count per
route per entangler arm rather than as a capability, because a product of two
single-qubit unitaries is answered by the product route on a target that publishes
no entangler, while the KAK route refuses every one of them.

The suite also records one diagnosed refusal rather than a passing test. A
two-qubit unitary whose Weyl coordinates have `b == c` makes `m2` in
`_weyl_decomposition` exactly degenerate, and `_diagonalize_m2`'s acceptance
tolerance of `1e-13` sits below that class's intrinsic reconstruction residual of
about `2.3e-9`, so the diagonalizer fails on all 100 attempts and raises the
two-qubit Weyl decomposition error rather than a decomposition. Which matrices hit
it depends on the local frames a degenerate Weyl point is dressed in, not on the
point alone, and `legalize_native_gates` propagates that bare `ValueError` where
every other failure it can reach a caller with is wrapped in
`NativeGateLegalizationError`. The suite therefore pins a family measured to be
refusal-free under a ten-frame sweep per point, and
`test_the_near_product_band_is_refused_by_both_routes` documents the escape as a
limitation rather than endorsing it.

State-preparation synthesis turns an amplitude vector into a circuit, which is the
one place in this package where the input is a classical vector rather than a
program. `synthesize_state_preparation(amplitudes, qubits=None, z_rotation="rz",
pulse_opcode="sx", entangler="cx", metadata=None)` returns the leaves of a
uniformly controlled ladder -- a magnitude pass over the register, then a phase
pass over it, both in the Möttönen-Vartiainen-Bergholm-Salomaa construction -- or
`None` when the named basis cannot carry one, which is the same refusal
`synthesize_two_qubit` gives. Level `j` acts on wire `j` controlled by wires `0`
to `j-1`, each level's control flips are spelled by `synthesize_two_qubit` out of
the caller's entangler, and the result is a plain tuple of `Instruction` with no
runtime selected, no device named, and no state executed. It normalises the vector
rather than requiring one, since a global phase and a scale are both unobservable.

Two constraints in that signature are load-bearing and neither is a preference.
`z_rotation` may only be `rz`: `phase` and `u1` are exactly `exp(1j * theta / 2)`
times `RZ(theta)`, so over a ladder, where the angle is the branch index, the
offset becomes branch dependent and the level stops being one controlled rotation.
And the `ry` groups are emitted in the general Euler form
`RZ(lam) PULSE RZ(theta - pi) PULSE RZ(phi - pi)` rather than through
`synthesize_one_qubit_matrix`, whose shorter spellings move the dropped global
phase by a full `pi` when the polar angle reaches `pi`. A ladder multiplies its
branches' dropped phases into relative phases, so it needs the one form that holds
a constant. Both refusals are therefore fail-closed: a basis this construction
cannot hold is reported as `None` rather than answered with a replacement that was
never verified.

An amplitude vector also has an existing implementation in this repository:
`flagquantum.algorithms.primitives.state_preparation`, which `algorithms.svd` and
`algorithms.pca` call and which the change that added the compiler-side entry point
did not edit. That makes the pair the replacement ARCH-012 clause 2 asks for, and
[test_state_preparation_synthesis.py](../../tests/team/compiler/test_state_preparation_synthesis.py)
is where the two meet, because `tests/**` is the only path both domains share. The
suite states the boundary's postconditions once and drives both implementations
through all of them behind the shipped simulation entry point, and it asserts three
properties as differences so that no check is a claim never seen to fail: the short
Euler forms' phase really does move by `pi` at `theta = pi` where the general form
holds one constant; a `phase` ladder really is `O(1)` away from its `rz`
counterpart, by a different phase on each branch; and a single zero branch of a
magnitude ladder may drop its `RY(0)` group but not its flips, while a whole zero
ladder may drop both. On the uniform superposition the leaf count is exactly
`4 * n + flip_cost * (2**n - 2)` at every width, and the flip cost is the roster's
own measurement of one `cx` rather than a number this package keeps: one leaf for
`cx`, `6` for `cy`, `7` for `rzz` and `9` for `cz`, all four of them arithmetic
because their routes cross only polar angles `one_qubit_synthesis._zyz_angles`
produces exactly. The two entanglers that are not degenerate are a host quantity
instead, because their trailing local factor's polar angle is a general
`2 * atan2(...)` that `_leaves` compares to `pi/2` with `==`: `rxx` costs `10` or
`13` leaves and `ryy` `11` or `13`, depending on which way the platform's own
rounding falls. The suite states that one dimension as the set it is.
Measured, the two implementations agree to `2.6e-08` through `5.7e-08` entrywise,
which is the frozen reference's `complex64` floor rather than this boundary's
rounding: the compiler side reaches `3.9e-16` against the exact direction. The
entry point is not re-exported from [__init__.py](__init__.py); it is reached by
module path, and no capability label is claimed for it here.

The ten passes are one boundary with ten implementations of the same task --
delete work that cannot change an observable -- so a new or rewritten pass is
accepted only when it satisfies the same postconditions as the rest.
[test_optimization_pass_conformance.py](../../tests/team/compiler/test_optimization_pass_conformance.py)
states that contract once and drives every pass through all of it: the program
scaffolding survives, no pass grows a program or emits on a wire the source never
used, no pass mutates its input or answers differently twice, each wire keeps the
order it carried, and the observable the pass may move is preserved. Operations on
*disjoint* wires are allowed to move relative to each other, because they commute
and a pass that folds one wire's stack at a time does reorder them; the order that
may not change is the one two surviving operations share a wire in.

The observable is not one assertion. Eight passes act on unitary opcodes, and for
them the state vector is compared as a vector rather than through the overlap
`1 - |<in|out>|`, because an overlap is blind to the one defect this repository has
already paid for: a fold that drops a global phase. The other two reason about
`reset` or `measure`, which `operator_schema` does not declare, so the statevector
engine cannot execute those programs at all and their observable is the sampled
outcome distribution. That split is derived from the operator schema in the suite
rather than restated there. Each instrument is calibrated by a control that has to
fail it: a pass that appends an identity, a pass that advances one surviving
rotation by a full turn -- a phase of pi, which the overlap cannot see and the
vector difference measures at 0.638 or more -- and the two removals the dynamic
passes refuse, taken by hand, which each move a share by 1.000 against a legitimate
removal's worst 0.0197.

The roster the suite checks is the loop's own composition, not a copy of it:
`optimize` runs its passes to a fixed point and imports them inside the function,
so the suite records the calls the loop actually makes and compares the recording
with its enumeration. A pass added to the loop and not to this file fails there.
Since the composition is named rather than written inline, the enumeration is the
declaration in [optimization_levels.py](optimization/optimization_levels.py) and the recording
is still what proves the loop runs it.

## How much optimization runs

`optimize` and `compile` take `optimization_level`, an integer naming how much of
the pass library runs. The levels are Qiskit's, because the two libraries' pass
sets correspond closely enough that a user moving between them should not have to
learn a second scale, and `optimization_levels.py` records the correspondence per
pass rather than only the numbers:

| Level | Stages |
| --- | --- |
| `0` | None. The program is returned unchanged. |
| `1` | Reset and identity removal, self-inverse and inverse-pair cancellation, adjacent-rotation merging, one-qubit run folding. |
| `2` | Everything `1` runs, plus diagonal-gate removal before measurement and rotation merging across a proven commuting gap. |
| `3` | Declared and reserved. `CompilationError`, because the unitary-synthesis stage Qiskit's level 3 moves into the optimization loop needs a target basis and `optimize` has none. |

`2` is the default and the level every earlier release effectively ran, so a
caller that names no level receives the program it used to receive; level `0`
returns the submitted program instruction for instruction, which is what
supporting "do not optimize" as a level rather than a flag has to mean. The level
that ran is recorded on the result under `metadata["optimization"]`, so a level-0
program that had nothing to optimize is still distinguishable from one that was
never offered to the optimizer at all.

Level 3 is refused rather than approximated. Qiskit's level 3 differs from its
level 2 by moving `UnitarySynthesis` into the fixed-point loop, and that pass can
never be a stage of this ladder: it rewrites each instruction it cannot keep into
a *target's* native gates, so it needs a target basis, while `optimize` is
target-independent by contract and is handed no target. The capability is in the
package and not in this entry point --
[`native_gate_legalization.legalize_native_gates`](lowering/native_gate_legalization.py)
performs that same rewrite against a `TargetCapabilitySnapshot` -- so "write the
missing pass" is not the work that would unblock level 3, and the refusal says so
rather than leaving a reader to look for a pass that already exists. Answering a
request for level 3 with a level-2 program would be a silent downgrade of exactly
the kind this repository forbids, and narrowing the ladder later is a breaking
change while widening it is not, so the refusal is the version that can be
corrected cheaply.
A value that is not an integer is refused for the same reason: `True` and `2.0`
both compare equal to an implemented level, so accepting them would let an
unvalidated value select a pass set.

The declaration is checked against execution rather than against itself.
[test_optimization_levels.py](../../tests/team/compiler/test_optimization_levels.py)
resolves every declared name through the loop's own roster, asserts level 2 is the
whole library and level 1 a subsequence of it, and asserts the reach of each level
over a seeded family: level 1 is strictly shorter than level 0 on all forty seeds
and level 2 strictly shorter than level 1 on twelve, because level 1 already folds
a single-qubit run into one Euler form and level 2's extra reach is what survives
that. Each level is also checked for preserving the state and for never growing
the program, so the levels form a ladder rather than four independent settings.

Routing strategies are one boundary with several implementations, so a new or
replaced strategy is accepted only when the shared conformance suite in
[test_routing_conformance.py](../../tests/team/compiler/test_routing_conformance.py)
passes over it. That suite also runs an independent router and a replacement
router through the compiler, the topology legalizer, and the dynamic-circuit
runtime, which is how the boundary is shown to be replaceable rather than
merely defined.

The reference lookahead SWAP search Qiskit ships was measured against these
strategies before being rejected as a fifth one. It passes the boundary above:
at search depth and width one it reproduces the shipped planner's plan, and every
program it compiles is legal on the device and numerically equal to its source.
It is rejected on cost. No objective of it beats `sabre_layout`, and the objective
Qiskit documents fails closed on programs where one operation stays stranded
behind the front layer, so it cannot be routed at all on part of the workload.
[benchmarks/compiler_lookahead_swap.py](../../benchmarks/compiler_lookahead_swap.py)
holds the measurement and the commands that reproduce it.

The randomized layer-permutation search Qiskit shipped as `StochasticSwap` was
measured the same way, and rejected on cost as well. Its plan is sound: the
placements it records are the replay of its own SWAPs, and every two-qubit
operation it places sits on a device edge. It still retains 1.617 times the SWAPs
`sabre_layout` retains and beats that strategy on none of the 140 measured
programs, and Qiskit's own compiled implementation of the same algorithm retains
0.5% fewer SWAPs on the same basis -- effectively the same count -- so the
shortfall is the algorithm rather than the port. [benchmarks/compiler_stochastic_swap.py](../../benchmarks/compiler_stochastic_swap.py)
holds the measurement and the commands that reproduce it. The checked-in port is
also the only runnable form of the algorithm left to this repository, because
Qiskit 2.0 removed the pass and this repository certifies Qiskit 2.x.

What those strategies cost is a checked-in number rather than an impression.
[benchmarks/compiler_routing_quality.py](../../benchmarks/compiler_routing_quality.py)
compiles the same 140 programs through `flagquantum.compiler.compile` -- the entry
point a caller uses, so the programs are optimized before they are routed, as a
caller's are -- and reports the SWAPs each of the five entry points retains after
post-routing optimization. `sabre_layout` retains 2018, `sabre` 2352, the
automatic selection 4310, `restore_after_each_gate` 4660 and
`persistent_layout` 4716, with every entry point routing all 140 programs, no
two-wire operation off the device, and every compiled program equal to its source
to `2.8e-16`. These are the counts at the default optimization level, `2`: a
caller who names a lower level runs fewer of the optimization passes that remove
inserted SWAPs afterwards, so the level is part of what a retained count means.
Two numbers there are worth carrying forward. The automatic
selection never resolves to a SABRE strategy, because its cost estimate can rank
only `restore_after_each_gate` and `persistent_layout`, and that scope costs
`2.14` times what the best available strategy costs -- so the price of the
restriction is measured rather than merely stated. And the estimate is good inside
that scope: it picks the cheaper of its two candidates on 132 of the 140 programs
and lands within `1.005` of always picking the better one. The eight misses are
not a bias in the estimate. It minimizes the SWAPs a plan *inserts*, as its
objective field states: its planned count equals the router's planned count on all
140 programs for both candidates, and its objective with its declared tie-break
reproduces the selection on all 140. The misses are the gap between two questions.
This benchmark scores the SWAPs *retained*, and the post-routing optimization
removes 5.25% of one candidate's planned SWAPs and 5.49% of the other's, so a
program where `persistent_layout` plans fewer and retains no fewer is scored as a
miss. Those counts are a reading of the shipped router, and
they are only reproducible because that router resolves a physical pair to one
route: `CouplingMap.shortest_path` expands from the lower-indexed endpoint rather
than from whichever endpoint the caller passed, so the two operand orders are
exact reverses of each other and a device that has already answered other queries
routes exactly as a cold one does. A pair on an even ring has two routes of equal
length, so the route is a tie-break, and a tie-break that reads the device's
history would make the count depend on which pass asked first.
`DirectedCouplingMap.shortest_path` breaks the same tie the same way, because SWAP
placement travels the same undirected graph whichever device describes it.
[test_compiler_routing_quality.py](../../tests/benchmark_contract/test_compiler_routing_quality.py)
holds those readings, including a test that fails if the automatic selection
becomes an alias of one candidate or quietly widens its scope.

Everything above prices a route in SWAPs, because a `CouplingMap` states which
qubit pairs a device couples and says nothing about how well it couples them. So
the cheapest route and the cleanest route are the same route, and a hop count is
the only price there is. [routing_cost.py](topology/routing_cost.py) `LinkErrorRates` is the
same couplings with one measured two-qubit error probability per link, and it is
what makes those two questions different questions. Each link carries an
independent error `e` in `[0, 1)` and a route costs the sum of the `e` of the links
it uses; a sum of probabilities is the expected number of fault events rather than
the probability of any one of them, which is what makes it additive along a route
and comparable between routes of different lengths. Correlated and gate-dependent
error is not expressible: one link carries one number, whatever runs on it. The
record refuses rather than defaults, because a link priced at nothing looks like a
free route -- a missing rate and a rate on a coupling the device does not declare
are both errors that name the link -- and it refuses a `DirectedCouplingMap`,
whose wrong-way repair is priced in SWAPs and would be left unpriced by one number
per link.

A calibrated device changes three things a caller can see. `route_to_topology` and
`estimate_routing_cost` take it where they took a `CouplingMap`, and the route
between two qubits becomes the lowest-error path rather than the shortest one, so a
longer route over clean links can win: on a four-qubit line with one chord, both
routes between two qubits are two hops and both insert two SWAPs, and the
calibration is the only thing that prefers one of them. `RoutingCostEstimate`
grows `expected_link_faults` -- `None` on an uncalibrated device, so an existing
caller's plan is unchanged -- and `RoutingStrategySelection.summary()` reports the
objective it actually ranked on, `minimize_expected_link_faults_then_planned_inserted_swaps_then_instructions`
when calibrated. And the automatic selection narrows its candidate set to the
strategies that read the rate, `restore_after_each_gate` and `persistent_layout`:
`sabre` and `sabre_layout` search for their own placements through
`plan_sabre_swaps`, which takes no per-link weight, so pairing either with a
calibration is refused by name rather than left to route by hop count and report a
price the calibration had no part in. The one arithmetic detail worth stating is
that route costs are compared at the precision a calibration carries: two routes
over the same rates in mirror order sum to values one unit in the last place apart,
so the comparison is quantized before it decides anything, and a genuine tie falls
to the hop count and then to the qubit sequence, exactly as the uncalibrated device
already breaks it.
[test_routing_link_error_weights.py](../../tests/team/compiler/test_routing_link_error_weights.py)
holds these claims, including that the estimate is the plan, that the reported
fault total is the total the emitted program pays, and that the ranking picks the
cheaper program on a workload where a SWAP count ties.

Routing moves two-qubit operations onto device edges by inserting SWAPs. No
strategy here synthesizes an operation that touches three or more qubits, so such
an operation is carried through unchanged, and only when the device already
carries the couplings its operands interact over; it is refused otherwise.
Decomposing it is a caller or native-gate step.
[test_multi_wire_routing_locality.py](../../tests/team/compiler/test_multi_wire_routing_locality.py)
holds that boundary, including the case where a chosen layout would move a
legal multi-qubit operation onto non-adjacent physical qubits.

A placement is a tuple of physical qubits, one per logical qubit: the argument
`route_to_directed_topology` takes as `initial_layout`. [layout.py](topology/layout.py)
`Layout` carries the same assignment as a value, and since a routed program on a
device wider than the program leaves slots idle, `Layout` takes a
`physical_slot_count` and reports `None` for an idle slot. Routing on a plain
`CouplingMap` may only use qubits the program owns and so refuses `initial_layout`
outright; a non-identity placement therefore requires a `DirectedCouplingMap`,
where the idle slots are a workspace that the inverse routing SWAPs clean.

[Implementation details](IMPLEMENTATION.md) document stage ownership and
migration constraints. [Testing policy](../../docs/development/TESTING.md)
defines the additional checks for each change.

[Classical vector wrappers](../../docs/development/COMPONENT_CLASSICAL_VECTORS.md) construct typed integer preparations/effects around an existing component, using the existing Program builder and an explicit classical evaluator callback; numerical contraction remains in Simulation.

## Exact physical operation statistics

`formats._physical_operation_statistics.PhysicalOperationStatistics` projects
validated KMX records and native counter pairs into read-only primitive counts.
It retains conditional opcode identity and all 129 exact rotation levels.
`formats.kmx_operation_counts` reuses this projection for its existing CLI.
These counts remain separate from analytical resource estimates.

```python
from flagquantum.compiler.formats.kmx.kmx_circuit import read_kmx_circuit
from flagquantum.compiler.formats.kmx.operation_statistics import PhysicalOperationStatistics

counts = PhysicalOperationStatistics.from_circuit(
    read_kmx_circuit("CCX q0 q1 q2\nZ_POW q0 0.25\n")
)
assert (counts.num_toffoli_like, counts.num_t_like) == (1, 1)
```

Run `tests/unit/test_physical_operation_statistics.py` and the existing
`tests/unit/test_kmx_operation_counts.py` after a projection change. Simulation
owns actual lane counters. Compiler receives primitive snapshots and performs
no numerical execution. Full source disposition and acceptance are in
`docs/development/OPERATION_STATISTICS_AUDIT.md`.

### Scalar physical operand projections

`artifacts.operand_identity` owns the single immutable physical identity.
Its `physical_word` preserves the original 29-bit payload and high-three-bit
family tag. Register identities keep their plain uint32 index.
`diagnostic_text` leaves existing repr intact, and `conjugated_by_h()` exchanges
classical Z/X identities and Boolean ket values with the same payload.
`artifacts._operand_tags` supplies shared tag metadata and execution capacities.
KMB and register format validators consume those declarations.

```python
from flagquantum.compiler.operands.operand_identity import OperandIdentity, OperandKind

bit = OperandIdentity(OperandKind.CLASSICAL, 17)
xbit = bit.conjugated_by_h()
assert xbit.physical_word == (4 << 29) | 17
assert xbit.diagnostic_text == "xb17"
assert xbit.conjugated_by_h() == bit
```

Run `tests/unit/test_physical_operand_projection.py` with the existing identity,
array, word, KMB and register tests after changes. The existing typed binders
carry these identities to `circuit.append(op)`. Complete original-file mapping,
source formatting adaptations, execution counts and remaining boundaries are
in `docs/development/SCALAR_IDENTITY_AUDIT.md`.

### Physical operand union domains

Private `artifacts._operand_views` retains source union admission, constant
restrictions, default sentinels, raw casts and context-dependent diagnostics.
`OperandDomain` records the static context. Values remain existing
`OperandIdentity` instances. Normal typed register binding reuses mixed-domain
admission before dispatching to the existing emitters and `circuit.append(op)`.

```python
from flagquantum.compiler.operands._operand_views import (
    OperandDomain, admit_operand_identity, cast_operand_word,
)
from flagquantum.compiler.operands.operand_identity import OperandIdentity, OperandKind

qubit = OperandIdentity(OperandKind.QUANTUM, 17)
assert admit_operand_identity(qubit, OperandDomain.Z_OPERAND) is qubit
word = qubit.physical_word
assert bool(cast_operand_word(word, OperandDomain.Z_OPERAND, OperandKind.BOOLEAN))
assert not bool(cast_operand_word(word, OperandDomain.MIXED_OPERAND, OperandKind.BOOLEAN))
```

Run `tests/unit/test_operand_union_views.py` with the existing identity, array,
broadcast, condition-scope and shared erasure regressions after changing this
boundary. The complete fourteen-file mapping and raw/effective guard accounting
are recorded in `docs/development/OPERAND_UNION_AUDIT.md`.

### Physical operand array views

`artifacts.operand_array.OperandArray` owns immutable physical identities and
retains owners across range views. Reverse and clamped prefix/suffix transforms
preserve static hints. `repeat_false` uses one cell with zero physical stride.
Private `artifacts._array_views` owns source constructor contexts, truthful type
hints, metadata recomputation, compact copying and checked family projections.
The existing register binders consume these same values through normal append.

```python
from flagquantum.compiler.operands.operand_array import OperandArray
from flagquantum.compiler.registers.layout.operand_word import bind_operand_array

word = bind_operand_array(range(5)).reversed().skip(1).keep(2)
assert [item.value for item in word] == [3, 2]
assert len(OperandArray.repeat_false(1_000_000)._owner) == 1
```

Run `tests/unit/test_operand_array_views.py` with the existing operand/broadcast
suite. `docs/development/OPERAND_ARRAY_VIEW_AUDIT.md` maps all twelve source files
and distinguishes native ownership adaptation, source predicate defects, raw
pointer casts, physical counts and analytical models.

### Raw physical register diagnostics

`formats.kmb.KmxRegister` owns the immutable name and ordered q/b members.
Its `diagnostic_text` preserves literal field contents and order, independently
of the escaped KMX wire encoding. Existing mutable builder columns and Program
register declaration adapters retain their responsibilities.

```python
from flagquantum.compiler.formats.kmb import KmxRegister

register = KmxRegister("word", (("q", 1), ("b", 0), ("q", 1)))
assert register.diagnostic_text == 'KmxRegister{.name="word", .contents={q1, b0, q1, }}'
```

Run `tests/unit/test_physical_register_data.py`. The complete source mapping,
raw untyped-sentinel boundary and resource evidence are recorded in
`docs/development/REGISTER_DATA_AUDIT.md`.

### Aligned physical word storage

`artifacts._word_storage` owns bounded physical integer pointers and spans over
aligned retained bytes. `artifacts._word_arena` owns growable stable chunks,
reservations, rewinding, source-order copies and explicit moves. The ten KMB
operand columns use these owners through the existing mutable circuit builder.
Simulation owns numerical execution. Typed immutable operand identities and
arrays retain their existing authority.

Run `tests/unit/test_physical_word_storage.py` for the shortest contribution
path. Include the KMX/KMB and mutable-builder tests for format changes.
`docs/development/PHYSICAL_WORD_STORAGE_AUDIT.md` maps complete source methods,
replacement tests, host-memory adaptations, resource observations and measured
construction overhead.

`formats/_register_initialization.py` owns unresolved physical initialization
text, its uint32 register indices, declared-width Core values, normalized text
and ordered comma grammar. Ecosystem binds those records to circuit registers.
Simulation owns all random draws and numerical initialization. Run
`tests/unit/test_physical_initialization_text.py` for complete locked-source
format conformance and actual command-binding replacement.

`formats/legacy_arithmetic_factories.py` binds complete addition and negation
constructors to existing typed arithmetic owners. Bookkeeping Always retains
the already resolved child closure. Run `tests/unit/test_legacy_arithmetic_factories.py`
for source gate, phase, output ownership and measured erasure conformance.

`formats/legacy_subtraction_factories.py` binds both subtraction declarations.
`formats/legacy_fanout_factories.py` reuses the source fanout tree for signed
prefix extension. Symbolic Cast metadata stays logical until physical binding.
Run `tests/unit/test_legacy_subtraction_factories.py` for complete dependency checks.

The same arithmetic catalogue resolves the complete CAdd constructor group
through `registers/arithmetic/controlled_addition_component.py`. Its directly
serialized And dependencies retain numeric binary control normalization at the
format boundary. Run `tests/unit/test_legacy_controlled_addition_factories.py`
for constructor, exact source stream, complex branch and resource checks.

ControlledAddOrSubtract uses the same arithmetic catalogue and existing
conditional addition owner. Its positive scalar Controlled(BitwiseNot) dependency
uses exact per-catalogue child context and the existing controlled word owner.
Run `tests/unit/test_legacy_conditional_addition_factories.py` and the word factory
suite for the complete constructor closure and explicit generic-control limits.

`formats/legacy_comparison_factories.py` binds the fourteen comparison constructors
and their private half helper through existing comparison component owners.
`legacy_sign_extension_factories.py` supplies signed directional prefix views.
`legacy_multi_control_factories.py` supplies literal X/Z and the scoped scalar
Pauli ControlledViaAnd dependency. Z/CZ reuse the fixed-gate factory. Run
`tests/unit/test_legacy_comparison_factories.py` and the corresponding sign and
multi-control factory tests. Full scope and retained source/admission gaps are in
`docs/development/RESOLVER_COMPARISON_AUDIT.md`.

Partition, Split2 and Join2 constructors use
formats/legacy_partition_factories.py and existing storage views. Grouped
CtrlSpecAnd constructors use formats/legacy_predicate_factories.py and the
existing control predicate owner, composing the existing specialized adjoint
resolver. Run tests/unit/test_legacy_partition_factories.py and
tests/unit/test_legacy_predicate_factories.py for source gate/phase conformance.
Proposal 120 preserves symbolic shapes only in logical declarations.
See docs/development/RESOLVER_PARTITION_PREDICATE_AUDIT.md for complete scope,
independent primitive/model accounts and original codec failures.

Structured ControlledViaAnd constructor orchestration is owned by
formats/legacy_controlled_factories.py. It delegates positive child semantics to
an injected Program/ControlAdder provider and grouped predicates to the existing
control owner. The default fixed X/Y/Z/H providers and nested constructor recipes
retain exact source controls, phases and erasure. Run
tests/unit/test_legacy_controlled_factories.py for provider replacement,
name collisions, grouped controls and raw measurement branch checks. Generic
serialized child dispatch remains partial. See
docs/development/RESOLVER_CONTROLLED_AUDIT.md for scope and primitive/model
resource separation.

Atomic GlobalPhase library construction uses formats/legacy_scalar_factories.py.
Its zero-port logical signature materializes through the existing scalar phase
recipe on one owned clean carrier, then frees that carrier. Symbolic expressions
reuse the approved parameter path. Its positive control is the existing ZPow
constructor. Run tests/unit/test_legacy_scalar_factories.py and the existing
source-binding and scalar primitive tests. Actual carrier gates/work and the
original zero-cost model are separated in
docs/development/RESOLVER_SCALAR_AUDIT.md.

SU2RotationGate constructors use formats/legacy_su2_factories.py and the existing
SU2 angle formulas, scalar owner and Rx/Rz constructors. The typed four-call
chain retains exact global phase and symbolic parameters. Run
tests/unit/test_legacy_su2_factories.py and the accepted SU2 geometry/source-binding
suites. The original composite wire format loses isolated zero-port scalar
occurrences. Native resolution rejects detectable nonzero counted omissions.
Run tests/unit/test_legacy_disconnected_scalar.py for the unchanged source
round-trip counterexample. See docs/development/RESOLVER_SU2_AUDIT.md.

OnEach constructor adaptation references the resolver-owned real child closure.
The existing component_graph namespace helper can retain external child names
while isolating locally constructed Split/Join helpers. No child body or helper
closure is copied into the wrapper. The final module verifier checks the complete
closure. tests/unit/test_legacy_on_each_factories.py covers a full SU2 child,
exact scalar phase, reversed bindings and restored carrier work. See
docs/development/RESOLVER_ON_EACH_AUDIT.md for remaining signature/storage gaps.

Power constructor adaptation uses formats/legacy_power_factories.py and the
existing component_power owner. The wrapper retains every THRU register and
repeated typed call while the resolver owns the real child and all helpers.
Symbolic declarations and source wire normalization are checked independently
from finite execution. tests/unit/test_legacy_power_factories.py covers nested
word/SU2 children, zero-port scalar occurrences and every small CZPow history.
See docs/development/RESOLVER_POWER_AUDIT.md for precise execution boundaries.

The complete modular-addition constructor family delegates to the existing four
modular component owners through formats/legacy_modular_addition_factories.py.
ModAddK retains its source model-only declaration. Source ModAdd wire signatures
lose Montgomery modulus metadata and remain explicitly refused at the existing
signature check. Direct native ModAdd construction remains available. See
RESOLVER_MODULAR_ADDITION_AUDIT.md and the complete original modular file audit
for source-domain, phase, workspace and analytical-model boundaries.

ModNeg, CModNeg, ModSub and CModSub constructor adaptation uses
formats/legacy_modular_subtraction_factories.py and the four existing modular
graph owners. It retains binary activation values, typed MSB ports, exact AddK
adjoints and symbolic declarations. The complete source-loader and exterior-domain
failures remain observable. See RESOLVER_MODULAR_SUBTRACTION_AUDIT.md and
tests/unit/test_legacy_modular_subtraction_factories.py.

`formats/legacy_modular_multiplication_factories.py` assigns the complete modular
product constructor family to existing doubling, controlled multiplication,
single-window, through-core and directional Montgomery graph owners. Symbolic
constructors remain declarations. The original window wire loses modulus
metadata and fails the exact signature check, as recorded in
`docs/development/RESOLVER_MODULAR_MULTIPLICATION_AUDIT.md`.

`formats/legacy_modular_inverse_factories.py` assigns the complete nine-class
Kaliski chain to the existing six step owners, iteration, algorithm and wrapper.
Constructor metadata preserves word ordering and retained history ownership.
Steps 1 through 5 accept original wire descriptors. Modulus-bearing signatures
retain the original codec mismatch and refuse it, as documented in
`docs/development/RESOLVER_MODULAR_INVERSE_AUDIT.md`.

`formats/legacy_product_model_factories.py` supplies all eight original integer
and fixed-point product declarations. The unchanged roots lack primitive
bodies, so physical lowering refuses these declarations. Existing executable
paper constructions and independent cost owners retain their own evidence.
`docs/development/RESOLVER_PRODUCT_MODELS_AUDIT.md` records the exact directional
ports, symbolic codec limits and separate execution/model responsibilities.

`formats/legacy_contiguous_index_factories.py` preserves the complete original
THRU triangular-index declaration. The source root has no primitive body.
Existing square/add construction and its independent cost model retain their
own execution evidence. See `docs/development/RESOLVER_CONTIGUOUS_INDEX_AUDIT.md`.

`formats/legacy_trigonometric_factories.py` reuses the existing arcsine and
arctangent declaration owners for both complete source constructors. Original
roots remain bodyless, with numerical, foreign and independent paper/lookup
execution evidence retained by their existing owners. See
`docs/development/RESOLVER_TRIGONOMETRIC_AUDIT.md`.

`formats/legacy_permutation_factories.py` binds the complete cycle and permutation
constructors through the sorting declaration and component owners. Original
integer-array wire paths retain exact bounded MSB signatures and typed physical
Programs. Symbolic dimensions retain declarations. Original Shaped/ragged-array
codec failures remain explicit in `RESOLVER_PERMUTATION_AUDIT.md`.

The complete sorting constructor adapter in formats/legacy_sorting_factories.py
reuses comparison and sorting declaration/component owners. Source directional
array ports and retained comparison histories survive wire import, and existing
bound Programs support circuit.append(op). Symbolic and non-power-of-two merge
declarations retain explicit execution refusal. See
../../docs/development/RESOLVER_SORTING_AUDIT.md for physical/model costs and the
remaining zero-length and zero-width identity gaps.

The list constructor adapters independently own HasDuplicates, SortInPlace and
SymmetricDifference metadata translation. They reuse existing sorting signatures
and the literal duplicate graph. Source model-only roots retain bodyless
Programs. Existing native physical sort/set networks keep their separate
acceptance and measured inventories. See ../../docs/development/RESOLVER_LIST_AUDIT.md
for exact ports, symbolic declarations and source erasure boundaries.

formats/legacy_hamming_weight_factories.py reuses Hamming resource-width and
compression-tree owners. Logical junk/output ownership, symbolic lower bounds
and original empty-junk failures are recorded in
../../docs/development/RESOLVER_HAMMING_WEIGHT_AUDIT.md. The concrete bound Program
continues through the existing circuit.append(op) entry.
The same table now resolves outer Adjoint through compilation-scoped exact
Hamming recipes, with an optional explicit inverse owner for unrelated children.
Empty logical junk ownership and source failures remain distinct; see
../../docs/development/HAMMING_INVERSE_CONSTRUCTOR.md.


`formats/legacy_grid_inverse_sqrt_factories.py` binds both original grid
inverse-root declarations through `registers/fixed_point/grid_inverse_sqrt_signature.py`.
Algorithms reuses that signature owner for concrete model calls; Ecosystem owns
conversion of supplied coefficient banks. Original roots remain bodyless and
cannot silently select independent polynomial/Newton execution. Focused checks:
`python -m pytest tests/unit/test_legacy_grid_inverse_sqrt_factories.py`.
See `docs/development/GRID_INVERSE_SQRT_SOURCE_BINDING.md` for complete source,
complex branch, work ownership and separate measured/model evidence.


`registers/phase/grid_qvr_declaration.py` retains the original grid QVR opaque
word and fresh Rz(theta) resource child using the existing allocator and rotation
record. `formats/legacy_grid_qvr_factories.py` binds its original source wire;
it preserves a bodyless declaration instead of choosing a numerical phase.
Algorithms keeps the separately selected absolute-phase emitter. Drawer retains
the original root label. Run `python -m pytest tests/unit/test_grid_qvr_source.py`;
see `docs/development/GRID_QVR_FILE_AUDIT.md` for the complete source disposition.


`formats/legacy_grid_kinetic_factories.py` reconstructs the original per-electron
SumOfSquares/QVR/Free chain from shallow metadata. Actual stored source graphs
remain handled by the existing resolver. Both routes share typed signatures;
the original bodyless leaves and clean Free semantics remain explicit.
Algorithms retains its separately specified compute/phase/uncompute operation.
Run `python -m pytest tests/unit/test_grid_kinetic_source.py tests/unit/test_grid_kinetic_branches.py`;
see `docs/development/GRID_KINETIC_FILE_AUDIT.md` for whole-source and channel evidence.


`formats/legacy_grid_potential_factories.py` reconstructs concrete original
pair/total potential call chains and keeps data conversion at the Ecosystem
boundary. Custom integer banks enter the existing QROM owner; source addition,
Cast, bodyless polynomial/Newton/QVR and clean Free semantics are preserved.
`formats/grid_potential_graph.py` uses the same recipe to retain symbolic
coordinate/precision lookup bodies and their static banks in the existing
ComponentLibrary input graph. Partial dimension bindings retain that graph;
concrete bindings rebuild a Program through the existing resolver. Symbolic
input graphs are not executable Programs. Symbolic resource-query coverage
remains separate. See `docs/development/GRID_POTENTIAL_FILE_AUDIT.md`.
Run `python -m pytest tests/unit/test_grid_potential_source.py tests/unit/test_grid_potential_branches.py`.

### Ordered modular constructor metadata

`formats/symbolic_modular_library.py` builds the complete ordered addition,
constant/scaled addition, negation and subtraction root libraries. It reuses
`ComponentProgramBuilder` and `component_entry_from_program`; private addition
and subtraction recipes own their separate source formulas. The shared private
builder pairs calls with constructor declarations rather than encoding symbols
in function names or introducing another IR.

Use `modular_component_library("CModAdd", unsigned_register_type(3), p)` to inspect
a known-width symbolic root. Constructor expressions and port connections stay
in the existing `ComponentLibrary`. An unbound library grants no physical
execution, and the legacy Montgomery writer still refuses lost modulus fields.
Concrete libraries use the existing modular factories and register binder.
Normal application execution remains `circuit.append(op)`.

Run `tests/unit/test_symbolic_modular_library.py` for source connections and
physical owner replacement, and `test_modular_catalog_libraries.py` for operation
object consumers. The complete domain and evidence boundary is documented in
`docs/development/SYMBOLIC_MODULAR_GRAPH_AUDIT.md`.

### Kaliski and product constructor graphs

`formats/inverse_modular_library.py` retains the source-defined ordering,
exchange, arithmetic, iteration, implementation and public inverse graphs.
`formats/_inverse_iteration_library.py` owns the separate layer recipes.
`formats/product_modular_library.py` retains word doubling and constant-product
roots. These use the shared typed builder and metadata exporter; public inverse
inlining and reversal reuse existing Compiler engines with explicit leaf maps.

For example, `inverse_modular_component_library("KaliskiModInverse", 4, p)`
preserves an unbound modulus in the existing ComponentLibrary. The `uncompute`
direction takes matching logical history rather than claiming it is clean work.
Concrete artifacts feed existing constructor factories and physical owners.
Unbound declarations cannot execute. The symbolic product graph keeps the
original positive reciprocal expression; rebuilding with bound integer values
selects the original concrete negative-inverse branch. Constructor data is not
encoded in function names, and model estimates do not become primitive counts.

Run `test_inverse_modular_library.py` and `test_product_modular_library.py` for
complete source endpoints, source generic adjoints/inlining and SDK-free native
registry consumers. See `docs/development/INVERSE_PRODUCT_ORDERED_GRAPH_AUDIT.md`
for source domain witnesses, missing original erasure recipes and the distinct
resource accounts. The application entry remains `circuit.append(op)`.

## Bounded construction matrices

Private construction `qreg.unitary` verification owns finite unitary matrices on
one to three data qubits, an optional integer power in 1..128, and an optional
initialized disjoint control bit. Data indices are numeric least-significant-bit
indices; matrix operands retain their declared most-significant-first order.
The control may be borrowed, but data must be writable. Source adapters must
still implement their own admission and cannot infer support from this profile.

`construction/unitary.py` preserves the established one/two-qubit decomposition.
The three-qubit path uses complex Givens elimination, diagonal phases and Gray-path
two-level rotations. Both paths verify matrix reconstruction at absolute error
1e-12 and emit registered gates, including phase corrections under a control;
Compiler never executes them. Matrix powers use the original validated matrix,
without normalization or polar correction. Classical storage is bounded at 8x8,
and emitted gates remain subject to the caller's normal planning budgets.

Run the independent complete-column and coherent-state comparison before changing
this numerical path:

```sh
python -m pytest tests/integration/test_synthesis_unitary_decomposition.py tests/integration/test_synthesis_qmod_unitary.py -q
```

The first test exercises the owned representation directly; native qfunc array
unitaries and ordinary Qmod QPE are not introduced by this compiler change.

The three-qubit controlled path combines external controls directly with each
two-level rotation. Gray-path permutations remain unconditional and cancel on
the inactive branch. ZYZ rotations reuse the existing Euler-angle extraction,
and each two-level global phase is conditioned once on the other bits. This
avoids controlling pulse decompositions and their phase repairs repeatedly.
For four/five-qubit blocks with clean helper storage, a rotation and its global
phase reuse the same computed control flag; the phase is applied to that flag
before it is uncomputed. Without enough helper storage, the existing
separate phase decomposition is retained. No phase tolerance or resource limit is
relaxed. `tests/integration/test_synthesis_native_unitary.py` checks coherent
positive/negative controls and helper cleanup; the Lanchester integration test
also retains its original operation and depth ceilings.

Commutation analysis retains one representative per structural predicate class
inside each open block. Its parameter-blind rules depend on opcode, ordered
qubits, presence of a matrix override and whether parameters are empty. Logical
pair counters, the first failing member and every block match the ungrouped
sweep; representatives are discarded when the block closes. This improves long
repeated blocks without changing rule reach or storing a process-wide cache.
Run tests/unit/test_compiler_commutation_scaling.py and the existing commutation
matrix/conformance tests when modifying that grouping.

## Shared Pauli product-formula schedule

`lowering/_pauli_schedule.py` owns the private ordered Lie/Strang term schedule used by
algorithm Circuit construction, Qmod adaptation and native qfunc capture. It
streams term indices and per-term times; it does not own Hamiltonian objects,
coefficient tensors, external syntax, commutation optimization or gate kernels.
Callers retain validation, supported orders, repetition/resource bounds, storage
mapping and live gradient values. Division and declared term order are preserved.

The existing `algorithms.trotter_circuit` and Qmod calls stay unchanged for users.
Run `tests/integration/test_synthesis_shared_pauli_schedule.py` to replace this
schedule behind all three consumers, compare complete complex states and
instruction hashes, and verify live tensor coefficient gradients. Existing
Trotter, controlled/large-Pauli tests and frozen-source replays cover the full
consumers. Native capture uses the same schedule and existing Pauli effects;
it adds no alternate Hamiltonian representation or execution kernel.

`lowering/_pauli_products.py` owns bounded compile-time composition in owner registers
of at most three logical qubits. Native Pauli calls also accept nonempty static
slices or lists/tuples of distinct mutable bits within one owner. Observable
indices address the view order; capture embeds each factor in the owner space,
retaining spectator identity and identity-term phase. Existing initialization,
Const, finite-angle and resource checks remain authoritative. Cross-owner,
repeated and out-of-range views refuse. Run
`tests/integration/test_synthesis_native_pauli_views.py` for full-state
Fermi-Hubbard, reordered views, fixed-seed sampling and compact-owner acceptance. It replaces the former Qmod-private matrix
implementation and is shared by the native frontend. It composes static
operators, never user statevectors. The adapters own finite-value, width,
term-count and repetition checks. Native capture buffers at most 256 consecutive
same-target calls and compacts otherwise over-budget sequences in 64-call chunks;
small programs retain their previous streamed rotation effects. Intervening
operations, target changes and mutable-helper ownership boundaries flush the
buffer. Existing unitary verification, lowering and physical planning budgets
remain authoritative. A phase-equivariant polar correction only repairs products
inside the documented 1e-11 Gram-residual envelope.

Run `tests/integration/test_synthesis_native_compact_evolution.py` for replacement
behind both consumers, independent full complex states, global phase, logical
bit order, helper/effect barriers, buffer bounds, storage refusals and physical
resource limits. The complete retained AQC schedule exercises all 200 calls;
no terms, repetitions or time literals are removed.

## Shared Boolean phase factors

`construction/semantics/_phase_factors.py` owns the former Qmod cube-selection algorithm. It accepts
syntax access/rewrite callbacks and resolved logical locations; the Qmod adapter
and native phase capture both reuse it. Three-to-six distinct signed bit literals
form a cube, and at most eight unique cubes are shared. It does not own syntax,
allocate physical storage, execute states or select Runtime backends.

Native `frontends/python/phase_factors.py` adapts AST nodes and emits predicate graphs
through the existing exact WordExpression compiler. Existing checked locals,
compute, phase, uncompute and release effects own lifetime verification. Only a
phase-expansion budget refusal admits this alternative. Small expressions retain
their previous resources. Original polynomial and physical-input bounds remain;
conditional refusals and signed/scaled numeric reads do not gain new semantics.
The Boolean candidate's twelve-bit intermediate bound also remains; higher masks
may use conservative lowering and must respect actual memory limits.

Run `tests/integration/test_synthesis_native_phase_factors.py` for replacement
behind both consumers, Facility's full source/native/Circuit comparison, exact
classical costs, ordered helper views, positive/negative literals, coherent
spectators, multi-owner cubes, constant phase and workspace cleanup. Existing
Qmod phase-factor tests and all frozen-source replays protect the source path.

Root arithmetic locals in `within` may use standard Python
`Annotated[QNum, literal_width]`, as already supported for ports, or the existing
`QNum[literal_width]` spelling. Both produce the same checked unsigned local
storage and automatic uncompute/release. The standard annotation allows strict
Python type checking; signed/scaled metadata, symbolic widths and extra metadata
remain excluded. See
`tests/integration/test_synthesis_native_annotated_locals.py` for the shortest
phase-and-cleanup example and the admission in
`docs/api-changes/FQ-SYNTH-NATIVE-ANNOTATED-LOCALS-20261110.md`.

Native `inplace_prepare_amplitudes` and `inplace_prepare_state` reuse the existing
`qreg.inplace_prepare_amplitudes` verifier, inverse-effect rule and real RY/CX
lowering. They apply that unitary to a complete initialized writable register;
there is no allocation or reset. The first native admission accepts static real
vectors of length 2..256 and whole-register mutable helper calls. Views, quantum
controls and Const targets remain excluded. Full-column and entangled-input
conformance is in `tests/integration/test_synthesis_native_inplace_preparation.py`.

Native coherent control of static matrices reuses `qreg.unitary`: one writable
scalar or indexed selector plus its target occupy at most five matrix qubits.
`control(~bit, lambda: unitary(matrix, target))` selects zero; positive control
selects one. Full block matrices preserve conditional global phase, indexed
alias checks and the existing unitary/initialization/budget verifier. Const
selectors, computed predicates and multi-bit truth tests remain refused. See
`tests/integration/test_synthesis_native_controlled_matrix.py` and
`docs/api-changes/FQ-SYNTH-NATIVE-CONTROLLED-MATRIX-20261110.md`.

## Upstream routing adaptations

[The source audit](../../docs/development/COMPILER_UPSTREAM_REUSE.md) separates
implemented adaptations from unported mechanisms and pending pull requests.
[Bounded Cirq layer lookahead](../../docs/development/COMPILER_LAYER_LOOKAHEAD.md)
adds a candidate behind the native planner; it preserves the existing restored
layout and directed-operation obligations. Run the focused routing tests listed
there before changing this search.

[Bounded structural pair reuse](../../docs/development/COMPILER_COMMUTATION_PAIR_REUSE.md)
reduces repeated commutation queries inside one sweep while retaining the existing
partition, logical counters and mutable-operand boundaries. Its development
measurements include slower controls and do not certify production performance.

### Native dynamic SABRE candidate

The installed native backend selects Rust feedback routing at the
existing dynamic routing entry. The outer search tracks quantum dependencies
and measurement writes and condition reads. Consecutive gates testing the
same classical bit and value share one routed branch and restore the branch's
entry layout before the join. The OpenQASM 3 emitter preserves those blocks.
The outer route restores the original logical layout, including for final
samples. The target must accept a guarded SWAP when a branch uses one.

The candidate covers undirected coupling maps and bound single-bit feedback
with one- and two-wire operations. The existing dynamic route handles inputs
outside that subset. The integration tests compare both branch outcomes and
classical destinations, check read-before-overwrite ordering, and verify the
sealed OpenQASM 3 deployment package for an admitted target. The branch-local
search compares shared routing with routing each guarded gate independently.

In standalone level-two compilation, target-free bound words can use exact
two-wire matrix products. Blocks need at least four instructions with two
interactions or five with one interaction, up to 32 instructions. Device
compilation validates and decomposes these products. Count a matrix as one
IR instruction only when comparing IR size. Compare physical cost after
lowering both outputs to the same basis and topology. On routed words the
local reducer can conjugate CX by target Hadamards across disjoint work,
retaining the physical pair and routing metadata.

For a consolidated program, `local_product_word` in the program metadata
records the ordered bound gates before matrix fusion. This adds storage
proportional to the input gate count. A standalone level-two device compile
with automatic placement, equal logical and physical widths, symmetric edges,
no link errors and the RZ/SX/X/CX basis can replay that word. The compiler
compares the entire replayed instruction sequence and exact matrix entries
with the current program before considering it. Missing or stale records
leave the matrix path available. The two candidates are ranked by CX count,
then depth including scalar phase correction, then gate count. Both routes
are compiled, so the search can increase compilation time.

The closed Rust route lowers bound U3 and Pauli rotations, moves X and SX
through CX targets, and propagates exact Pauli factors in both directions.
It tracks scalar phase separately. The offline target places the final
scalar on the least occupied wire for this automatic standalone route.

When the target-free reducer accepts a static source with a two-wire
interaction and at most 256 supported bound operations, it can also save
`local_source_word`. This record precedes reduction and can be present
without matrix fusion. On the same automatic device route, the compiler
replays reduction and checks the ordered gate names, wires and angles
against the current named program. If the program has fused matrices, it
also requires successful matrix replay. A distinct direct route competes
with the existing candidates using the same CX, depth and size ordering.
An absent or stale record leaves the existing paths available.

The replay cache holds up to 64 immutable operand pairs. A prepared target
retains one decomposition for blocks up to 256 operations, keyed by gate
parameters and matrix entries. The compiler repeats placement and routing
for each request. Serialized source records increase IR storage and the
first compile can pay for additional validation and routing.

For closed symmetric RZ/SX/X/CX targets, the standalone compiler can replay
validated product records and synthesize selected two-qubit blocks in either
CX direction. It compares routed candidates by CX count, depth and size.
On complete graphs it also tries reversing up to eight individual CZ gates
to move basis changes. Local pulse folding tracks absolute phase, including
the minus sign of a full RZ turn. Missing or invalid records leave the
ordinary matrix compilation path available.

For two-qubit synthesis, the Rust KAK kernel returns the three Weyl
coordinates, absolute phase and four local SU(2) factors. It follows the
scalar IR's complex multiplication convention and rotates both sides of
the Jacobi matrix independently to preserve the gauge near degeneracies.
The scalar implementation remains available without the extension and
when native precision or factorization checks fail. Python selects the
entangler count. For two or three CX gates the Rust template kernel compares
the pulse count and length against the ordinary decomposition. The caller
checks the complete operator before accepting a shorter word. The scalar
template is retained for installations without the kernel.

When all logical pairs are already adjacent, closed routing emits the
first trial's FIFO schedule directly from the dependency graph. Other
placements retain the seeded search and restoration candidates.

For the restored RZ/SX/X/CX candidate, Rust translates bound Euler gates
and Pauli rotations in one batch, verifies local phases, and collects
bounded pairs of wires before proposing a shorter pulse word. Python
still supplies matrix decompositions and verifies each proposed reduction.
Unsupported inputs use the instruction-based implementation. The direct
named route remains a separate candidate with its own gate order.

For RZ/SX/X/CX blocks, Rust constructs the two-qubit product and checks
the phase and residual of a proposed replacement. Weyl coordinates let
it skip a second synthesis when two or three CX gates are already minimal.
Near a reduction boundary or if the coordinates are unavailable, the
compiler still attempts synthesis. Rust also builds and routes both
orientations of eligible recorded products.

For immutable product records, Rust recomputes each matrix at its last
interaction and compares it and all untouched operations to the current
bound circuit. Only an exact match may route the recorded gates directly.
The IR path remains available for mutable or unsupported records. Local
and two-qubit pulse verification share the native phase calculation and
retain their separate acceptance thresholds.

During closed routing the compiler scans identical packed pulse candidates
only once within a frame update. Equal scores retain the first phase.
Device scoring includes the two additional gates on the least occupied
wire when the selected candidate needs a scalar correction.

On the closed RZ/SX/X/CX path, matrix-free canonical operands can be
routed directly after native cancellation of adjacent involutions and
inverse phases. Unsupported words still use the IR passes. Each prepared
target shares its canonical adjacency lists and path order across candidates.
Distance matrices are retained only through width 256. Each different
operation order receives its own dependency graph and trial state.

Closed routing stops sampling seeds when every swap decision has a unique
minimum. Tied choices still use the full trial sequence. A prepared standalone
target retains up to 32 recently used closed routes with a total packed gate
budget of 512 KiB. Keys and layouts are outside this byte budget.
Under eviction pressure, new entries start at the least recently used end
except for every eighth insertion. A hit always promotes the entry.
Each entry is limited to 256 bound operations and 128 KiB of packed gates. Reuse requires the same seed, bound operand values,
matrix entries and both consolidation and source records. Mutable records
bypass reuse. Every lookup reads live matrix entries and bound angles.
An exact hit reuses the validated route before constructing bound instructions.
On a miss, matrices outside the tighter Rust synthesis tolerance still go
through the standard IR unitarity check. Explicit placement, calibrated links and open layouts do
not use this cache. The stored result contains packed bytes, an immutable
layout and an absolute phase. Returned layout lists are independent copies.

For immutable source records, the standalone Rust compiler replays the bound
reduction and block edits against the complete ordered named program. Only an
exact match can supply source indices for a direct route. Adjacent self-inverse
operations cancel before complementary S phases. Mutable records, phase
networks and reductions requiring further IR passes use the full replay path.
