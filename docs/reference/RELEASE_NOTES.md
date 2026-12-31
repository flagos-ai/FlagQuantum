# FlagQuantum Release Notes

These notes describe user-visible behavior, compatibility and support boundaries.
Implemented APIs, recorded development evidence and research goals are distinct.
See the [capability catalog](../generated/CAPABILITIES.md),
[publication validation scope](PUBLICATION_VALIDATION.md) and
[known limitations](KNOWN_LIMITATIONS.md) for the current evidence behind a
claim.

> [!IMPORTANT]
> **0.4.0 is release pending.** The source tree identifies itself as `0.4.0`,
> but this note does not claim that a tag or registry artifact exists. Replace
> the status with the publication date only when the release gate is complete.

## 0.4.0 (release pending)

FlagQuantum 0.4.0 is a breaking minor release. It adds analytic expectation
gradients, forward-mode differentiation and quantum natural-gradient workflows;
widens simulation route selection and Triton CUDA coverage; and introduces
dynamic, mixed-dimensional and explicitly scoped distributed programs. It also
completes namespace and QEC package migrations that affect saved Python objects.

### Compatibility

- Supported runtimes are CPython 3.10 through 3.12 and PyTorch `>=2.10,<2.15`.
  New CPU and CUDA environments should use the recommended PyTorch 2.13.x or
  2.14.x runtime documented in the README.
- Release wheels use the Python and PyTorch Stable ABI for Linux x86_64, macOS
  Apple Silicon and Windows amd64. Optional integrations, including JAX, Triton,
  Stim, PyMatching, provider SDKs and Torch-FL, are qualified separately for
  their supported routes.
- The `0.4.0` source version and its release gate are recorded in the
  [package version identity](../api-changes/FQ-PACKAGE-VERSION-0.4.0-20261231.md).
  Tagging and publication remain release-owner actions after the final revision
  passes every required check.

### Highlights

#### Gradients and optimization

- `fq.gradient` can now accept a static CPU `Circuit` and an `Observable`.
  `method="adjoint"` requires a completed reversible sweep. Automatic selection
  may fall back to autograd only for an unsupported profile and reports the
  cause; `GradientResult` gains optional `fallback_reason` and `evidence`
  fields. Callable adjoint requests remain explicitly unsupported.
- `fq.jvp` now uses forward-mode automatic differentiation across PyTorch
  statevector, MPS and tensor-network routes and the selected JAX route. CPU
  and CUDA coverage includes reverse graphs attached to primal operands or
  tangent directions, and selected Triton CUDA routes implement the same
  forward-mode contract. See the breaking return-value change below.
- Added `QNG`, `QNGOptimizer`, `QNGOptimizerResult` and
  `quantum_natural_gradient` under `flagquantum.algorithms.optimization`. The
  general function builds pure-state statevector natural gradients from JVPs.
  `QNG` is an explicit CUDA-and-Triton plan with automatic gate-plan derivation,
  damping, optional block-diagonal metrics and optional CUDA graph replay.
  Hybrid optimization accepts a prepared QNG plan for a matching single
  parameter group. These are algorithm namespace APIs, not root exports.

#### Simulation and execution

- Existing `ExecutionOptions.backend`, `device` and `method` fields now drive a
  common route-selection model. Torch remains the PyTorch CPU/CUDA/FlagOS path.
  The unified JAX route covers noiseless single-device unbatched statevectors;
  the `triton`/`cuda` and `triton`/`flagos` routes serve their separately
  declared profiles. An explicit unsupported request fails closed unless policy
  permits a recorded fallback.
- Triton CUDA coverage now includes statevector, MPS, density-matrix and
  tensor-network workflows where the native catalog admits them, in complex64
  and complex128 according to route. Forward-mode derivatives, observable
  evaluation, plan replay and empty circuits are covered against PyTorch
  references. `backend="auto"` uses recorded CPU and A800 CUDA evidence and
  selects a candidate only where its recorded model beats the baseline.
- `fq.Module` accepts `"torch"` as an alias for `"pytorch"`. Its
  `density_matrix` method covers PyTorch and JAX noiseless unitary circuits for
  supported Pauli-sum outputs; noise, shots and external states remain outside
  that JAX slice. CUDA complex64 density-matrix evolution and
  `copy.deepcopy` of executed or JAX-backed modules were also corrected.
- Explicit `with fq.distributed(...)` scopes bind the process group, world size,
  rank and device policy used by `fq.run`, `fq.train` and planning. A
  single-rank scope suppresses unrelated collectives; a multi-rank scope uses
  its bound group for execution. Caller-owned groups are never destroyed, owned
  groups are cleaned up, nested scopes are refused and unsupported statevector
  resident or subgroup operations fail closed.

#### Dynamic circuits and experiment files

- `fq.Circuit` now provides `measure()`, `reset()` and `conditional()` for local
  dynamic circuits. Supported noiseless `DynamicCircuit` programs execute on
  local CPU through the stable `fq.plan(...)` and `fq.run(...)` interfaces and
  return `fq.ExecutionResult`. Noise, custom initial states, remote execution
  and native dynamic result fields remain outside the stable local slice.
- `fq.save` and `fq.load` read and write version 1.0 `.fqx` experiment archives.
  An archive contains a static `CircuitIR` and optional recorded numeric results
  in a bounded, digest-checked ZIP container. Loading never runs a program or
  contacts a service. Dynamic, opaque native, Ising, dynamics and planless results
  are excluded; `.fqx` is not an optimizer or process checkpoint.

#### Circuits, compilation and synthesis

- Added typed `ch`, `csx`, `csxdg`, `dcx`, `ecr`, `iswap` and `iswapdg` methods
  to `Circuit` and `DynamicCircuit`. Their adjoints, matrices, fixed-basis
  lowering, export behavior and compiler participation are defined; provider
  support is not implied. Fluent gate chains now preserve concrete builder
  types in the installed typing stub.
- Native `fq.compile` defaults to `routing_strategy="auto"` when given a
  topology. It selects among deployable routing strategies, retains calibration
  restrictions and restores the logical final layout. Qualifying target
  compilation can also resynthesize static numeric CZ blocks when the rewrite
  strictly reduces full CZ count and passes complete operator verification.
  Accepted collective rewrites emit compiler evidence version 4.
- The maintained `flagquantum.synth` implementation candidate, reached through
  factory-created programs and `fq.run(program)`, remains experimental. Its
  bounded local-CPU Python/Qmod profile covers reviewed arithmetic, predicates,
  conditionals, static loops and phase construction. It is not a stable root
  API, general Qmod implementation or hardware capability.

#### Mixed-dimensional circuits and observables

- Added `fq.Register`, dimension-aware `Circuit` construction and addressing,
  mixed-dimensional gates, and the root spin observables `fq.Sx`, `fq.Sy` and
  `fq.Sz`. Existing integer qubit construction and qubit behavior are preserved.
  Layouts that need register or dimension metadata use CircuitIR 2.0 while
  existing qubit CircuitIR 1.0 payloads remain readable.
- Exact simulation profiles use the requested local dimensions and validate
  memory before allocation. Approximate qudit MPS truncation remains under the
  experimental simulation namespace, requires explicit opt-in and refuses live
  gradients. Mixed-dimensional labels do not by themselves establish a physical
  sector or hardware support.

#### Quantum error correction, remote execution and device models

- The QEC package now uses canonical responsibility modules. All 108 ordered
  `flagquantum.qec` exports and the original registered `RotatedSurfaceCode`
  remain available. The 23 historical flat modules and their pickle lookup
  paths are retired; see the migration section below.
- Static Quafu and Jiuding execution paths remain available. A
  full-register terminal-measurement subset of `DynamicCircuit` is normalized
  for the existing static Quafu route, preserving declared qubit-to-classical
  bit permutations. General remote dynamic execution fails closed until a
  detailed device-scoped capability snapshot satisfies the provider-neutral
  matcher. Assessment and offline QPU Twin evidence-freshness tools do not
  activate a provider route.
- Training checkpoints written by qualified paths now use version 3, including
  parameter freeze flags and ordered optimizer parameter names. Qualified
  restore preserves parameter identities, clears stale gradients and rolls back
  supported failures. Version 1 and 2 readers retain their historical behavior.

#### Open-system and scientific workflows

- Static CPU Lindblad workflows now accept explicit ordered finite dimensions,
  dense numeric expectation tensors, basis labels for non-factorized
  coordinates and boson operators with explicit product dimensions. Static
  Hamiltonian terms retain live scalar tensor coefficients and gradients where
  supported. Colliding explicit and generated output names now fail with
  `duplicate_output_name` instead of overwriting a result.
- Contracted Gaussian overlaps use compensated summation so small contributions
  survive cancellation. This numerical correction applies on supported Python
  3.10 through 3.12 without expanding the public API.
- Bounded `fq.run` inputs add named symbolic scalar angles and explicit
  `initial_state` execution for exact unbatched CPU PyTorch statevector
  profiles. Replays require compatible bindings; JSON and `.fqx` records retain
  the input requirement without storing live graphs. Other engines, noise,
  shots, dynamic programs and provider binding remain outside these slices.

### Incompatible changes and migrations

1. **`fq.jvp` now returns `(value, Jv)`.** The previous product-only return is
   removed. Both elements are detached. Unpack the pair at every existing call
   site:

   ```python
   value, tangent = fq.jvp(program, parameters, tangents)
   ```

   See the [API change](../api-changes/FQ-JVP-RETURN-PAIR-20261226.md).

2. **Nine historical top-level packages are removed without aliases:**
   `flagquantum.deployment`, `flagquantum.lindblad`, `flagquantum.noise`,
   `flagquantum.observables`, `flagquantum.operators`,
   `flagquantum.realtime`, `flagquantum.remote`, `flagquantum.services` and
   `flagquantum.testing`. Replace imports using the
   [direct namespace cutover table](../development/migration/post-1084-structure-qualification.md#direct-namespace-cutover).

3. **Twenty-three historical QEC flat modules are retired.** Use the canonical
   responsibility package listed in the
   [QEC package and migration guide](../guides/QEC_PACKAGE_LAYOUT.md). The 108
   ordered root exports remain unchanged. Pickles that name a retired module,
   including the old independent surface class, fail lookup; there is no
   compatibility unpickler. Load trusted pre-retirement objects with the earlier
   release and reconstruct or export their domain data before upgrading.

4. **Runtime policy and simulation selector names have no compatibility
   aliases.** Replace `RuntimePolicy(execution_options=...)` and
   `policy.execution_options` with `RuntimePolicy(options=...)` and
   `policy.options`. Replace `ExecutionOptions(mode=...)` and the corresponding
   plan/runtime-policy `mode` fields with `method`. See the
   [RuntimePolicy change](../api-changes/FQ-RUNTIME-POLICY-OPTIONS-20261210.md)
   and [simulation selector change](../api-changes/FQ-SIMULATION-METHOD-20261210.md).
   Recreate checkpoints, policies or plans that serialize the removed keys.

5. **Target-routed compilation may choose a different route.** When a topology
   is supplied, `fq.compile` now uses `routing_strategy="auto"` by default.
   This can change compiled instructions, hashes, metadata, compile time and
   memory. Pass `routing_strategy="restore_after_each_gate"` to retain the
   former implicit policy. Accepted CZ-block rewrites emit compiler evidence
   version 4 with many-to-many ancestry; readers that accept those artifacts
   must add the strict v4 reader. Programs without an accepted rewrite retain
   their earlier evidence format and identities.

### Experimental and limited scope

- `flagquantum.synth`, Qmod/Python constrained synthesis and approximate qudit
  execution remain implementation candidates or experimental profiles with
  local CPU evidence. They do not promise full Qmod compatibility, optimal
  synthesis, performance or accelerator support.
- Remote dynamic execution and provider discovery remain disabled. The static
  Quafu terminal-measurement normalization does not add mid-circuit feedback,
  reset, conditional execution, partial measurements, expectation outputs or
  other provider paths. New gates do not imply native provider or QPU lowering.
- Shot-table I/O under `flagquantum.qec.execution.shot_data` is a bounded
  Stim 1.16 candidate for six formats. Installed acceptance and complete Stim
  parity are still pending; the format is not a general detector or observable
  stream API.
- Hardware support is recorded per route and workload. CPU tests, A800
  development evidence, explicit hardware tests and production certification
  are separate claims. The new unified routes do not by themselves promote an
  accelerator backend to release-certified performance or capacity.

### Known limitations

- Analytic adjoint expectations are limited to the reviewed static,
  single-process, batch-one CPU profile. Unsupported profiles either refuse or
  report an automatic fallback. Callables do not gain adjoint support.
- The general quantum-natural-gradient function accepts one pure statevector
  and does not define mixed-state Fisher information, higher-order derivatives
  or distributed/MPS reinterpretation. `QNG` adds a separate explicit
  CUDA/Triton plan with structural, precision and device restrictions.
- `.fqx` archives are portable experiment records, not training, optimizer,
  process-recovery, provider-session or autograd checkpoints. They preserve
  static CircuitIR 1.0 results only.
- Mixed-dimensional execution retains exponential state costs for exact methods.
  Approximate truncation has explicit bounds and remains non-differentiable.
- The full support and performance boundary is maintained in
  [publication validation](PUBLICATION_VALIDATION.md) and
  [known limitations](KNOWN_LIMITATIONS.md). Benchmark figures require the
  corresponding audited artifact and recorded environment.

## 0.3.1 (2026-10-16)

- Includes the approved local research-capability services added after the
  0.3.0 distribution was built. The public `flagquantum.services` surface
  discovers and describes three bounded operations, validates and estimates
  requests, executes supported local CPU work, and validates structured
  evidence. No MCP transport or agent runtime is included in the core package.
- The supported ground-state VQE scope remains a supplied two-qubit Pauli sum
  with an explicit ansatz and optimizer. Molecular Hamiltonian construction,
  remote execution, and unsupported scientific scopes are not implied.

## 0.3.0 (2026-10-16)

- Publishes the 0.3 release line as a stable package for Python 3.10 through
  3.12, with the cross-platform Stable ABI distribution pipeline.
- Adds recoverable remote job submissions for Quafu and Jiuding through
  opt-in receipts, plus ordered multi-circuit Quafu collection results.
- Includes English and Chinese editions of the six-lesson FlagOS 2026
  workshop.

- Added opt-in `fq.submit(..., receipt=path)` recovery for Quafu and native
  Jiuding jobs. Matching requests restore automatically; configuration changes,
  damaged records and uncertain attempts fail without automatic resubmission.
  Existing calls without a receipt and standalone `fq.restore_job` are unchanged.

## 0.3.0rc3 (2026-10-10)

- Corrected the cross-platform Stable ABI release build after rc2 validation:
  Linux x86_64, macOS arm64, and Windows amd64 now each produce and test one
  `cp310-abi3` wheel for the supported Python 3.10 through 3.12 range.
- Made the native CPU extension portable to MSVC, including Stable ABI flag
  propagation, OpenMP SIMD compilation, and portable bit lookup, without
  changing the public Python API or the supported PyTorch runtime range.
- Kept `0.3.0rc2` immutable. rc3 is the release candidate that includes the
  verified macOS arm64 and Windows amd64 wheel pipeline corrections.

## 0.3.0rc2 (2026-10-10)

- Migrated the native CPU extension to CPython's limited API and PyTorch's
  Stable ABI. Each supported platform now ships one `cp310-abi3` wheel for
  Python 3.10 through 3.12 instead of rebuilding the extension for every
  interpreter minor.
- Compiled release artifacts against the PyTorch 2.10 Stable ABI baseline and
  validated them on the supported PyTorch `>=2.13,<2.15` runtime range. PyTorch
  2.10 is a build baseline, not the user runtime dependency.
- Updated development images to install the self-contained
  `flagquantum-compiler-qsteed==0.2.0` package. The plugin vendors its verified
  compiler-only closure and no longer requires cloning QSteed during image
  builds.
- Preserved the existing `v0.3.0rc1` tag and incomplete GitHub prerelease as an
  immutable record. Its wheel build did not complete and no `0.3.0rc1`
  distribution was uploaded to PyPI; rc2 is the corrected release candidate.

## 0.3.0rc1 (2026-10-10)

This release candidate packages the user-visible work completed since 0.2.0 for
installation and provider-workflow validation before the final 0.3.0 release.

These entries were written while the release that shipped as `0.2.0` was still
called the first alpha, which is why some of them say the "first-alpha API
freeze" remains pending. That freeze landed as the protected Stable Core
recorded in `docs/public_api_v1.json` and
[Public API Protection](../development/PUBLIC_API_PROTECTION.md); the entries
are otherwise unchanged.

- Added `Circuit.power(k)` to the construction-time composition family. It returns
  the circuit that applies the receiver's program `k` times, for an integer `k`,
  and it is exact for every instruction: the whole program is appended in order,
  so a gate with no angle, a custom `Circuit.unitary(...)` operation, and a noise
  channel all work. `power(1)` copies the program rather than multiplying its
  angles by one, so a symbolic parameter or a trainable angle stays the same
  object, and `power(0)` is the empty program of the same shape. A negative
  exponent is `adjoint().power(-k)`, which keeps the inverse rule in one place, so
  a channel under a negative exponent raises the same `CapabilityError` that
  `adjoint` raises. One rewrite shortens the common case: a receiver that is
  exactly one instruction declaring exactly one parameter has that parameter
  multiplied by the exponent instead of the gate being repeated, and the rule is
  declared per opcode in `flagquantum/core/operator_schema.py` and measured
  through the dense operator by the composition contract gate, so 12 of the 35
  registered opcodes take the closed form and the other 23 repeat. A fractional
  exponent is refused with `TypeError` rather than approximated, because the IR
  has no instruction form for a matrix root. See
  [the power API change](../api-changes/FQ-CIRCUIT-POWER-20261021.md).

- Added the stable `fq.density_matrix(qubits=None, *, name=None)` output request and
  the `ExecutionResult.density_matrix` property, so an execution can be asked for the
  state on a named subset of qubits instead of only for outcome statistics.
  `qubits=None` means every qubit, a subset answers as a `(batch, 2 ** k, 2 ** k)`
  tensor whose index order is the order the caller named, and `Tr(O rho)` read off
  the matrix agrees with `fq.expectation(O)` on the same qubits. Every execution mode
  answers the same matrix; a statevector route refuses above ten qubits and names
  `options=fq.ExecutionOptions(method='density_matrix')` as the cheaper route, and a
  noise model carrying a readout rule is refused by name because readout confusion is
  applied to outcomes after the state. `Circuit.noisy_density_matrix` now reads the
  circuit's dtype the way `Circuit.density_matrix` already did, so the two no longer
  disagree by the `complex64` rounding floor on a `complex128` circuit. See
  [the density-matrix output change](../api-changes/FQ-DENSITY-MATRIX-OUTPUT-20261006.md).
- Added the stable `fq.vn_entropy(qubits, *, log_base=None, name=None)` output
  request and the `ExecutionResult.vn_entropy` property, so an execution can be asked
  for the von Neumann entropy of a named subsystem instead of the caller having to
  diagonalise a reduced state by hand. At least one qubit is required and the
  selection may be any subset rather than a contiguous run; `log_base=None` answers in
  nats and `log_base=2` in bits, under the same `log_base` keyword PennyLane's
  `qml.vn_entropy` accepts.
  Every execution mode that holds a state answers the same number: dense modes reduce
  and diagonalise, while `mps` and `tensor_network` modes contract the named sites out
  of the state they already hold, and the `mps` route reads the canonical form's
  Schmidt values directly when the selection is a leading run, so `fq.vn_entropy([0])`
  answers where `fq.density_matrix([0])` is refused by the amplitude ceiling. Entropy
  is not a sampled quantity, so `shots=` is refused and `mode='stabilizer'` is refused
  by name; a noise model carrying a readout rule is refused because readout confusion
  acts on outcomes after the state. A base with no logarithm is refused rather than
  answered by accident: `0`, a negative base, `1`, and a non-finite base each raise a
  sentence naming the reason, where PennyLane 0.45.1 returns the natural logarithm,
  `nan`, `inf`, and `nan` respectively. See
  [the von Neumann entropy output change](../api-changes/FQ-VN-ENTROPY-OUTPUT-20261101.md).
- Added `optimization_level` to `flagquantum.compiler.optimize` and
  `flagquantum.compiler.compile`. It is keyword-only and defaults to `2`, which is
  the pass composition those entry points already ran, so a caller that does not
  name it receives the program it received before. Level `0` returns the submitted
  program unchanged, level `1` cancels and merges what is adjacent, and level `2`
  also removes diagonal gates before a measurement and merges rotations across a
  proven commuting gap. Level `3` is declared and reserved and raises
  `CompilationError`, because the unitary-synthesis stage it would add needs a
  target basis and `optimize` is target-independent; a value that is not an integer
  is refused the same way. The level that ran is recorded in `metadata["optimization"]`. See
  [the optimization-level API change](../api-changes/FQ-COMPILER-OPTIMIZATION-LEVEL-20261006.md).

- Added the stable `fq.gradient(program, parameters, loss=None, *, method="auto",
  step=None, directions=1, generator=None)` entry point, which returns the
  detached derivative together with the method that produced it, whether that
  method is exact, and the displacement an approximation used. `method="auto"`
  probes the program instead of declaring a route, so it reports `autograd` when
  the program carries a graph, `parameter_shift` when the circuit behind the loss
  is available, and `finite_difference` otherwise. `method="adjoint"` is refused
  with a `CapabilityError` because FlagQuantum has no standalone adjoint entry
  point; the reversible sweep is the backward pass behind PyTorch autograd and no
  result reports whether backward replayed it. See
  [the gradient API change](../api-changes/FQ-GRADIENT-API-20261002.md) and the
  [gradient methods example](../../examples/gradient_methods/README.md).
- Added the stable `fq.jacobian(program, parameters)`,
  `fq.jvp(program, parameters, tangents)`, and
  `fq.vjp(program, parameters, cotangents)` entry points for a program that
  returns several values, so that no single scalar gradient is defined.
  `fq.jacobian` returns every partial derivative shaped
  `(*program_output.shape, *parameters.shape)`, `fq.jvp` applies it forward as
  `J @ tangents`, and `fq.vjp` applies it in reverse as `cotangents @ J`. None
  of the three takes a `method`: there is no shift rule for a vector output and
  no displacement to report, so all three are autograd-only and a program whose
  output carries no PyTorch graph is refused rather than answered with a zero
  derivative. A tangent must be shaped exactly like `parameters` and a cotangent
  exactly like the program output, because a broadcast direction would
  differentiate along a different parameterization. All three serve
  `statevector`, `mps`, and `tensor_network` mode and return the parameter dtype
  and device. See
  [the vector-derivative API change](../api-changes/FQ-VECTOR-DERIVATIVES-20261026.md).
- Added the stable `fq.from_openqasm(source)` entry point, which reads back the
  OpenQASM 2 and OpenQASM 3 text
  `flagquantum.compiler.openqasm.emit_openqasm` writes. It reports the imported
  program, the version it declared, and the classical-bit to qubit mapping its
  terminal measurement block records, and exposes `to_ir()`, `to_circuit()`, and
  `to_openqasm()`. Text outside the canonical subset is refused with an
  `OpenQASMImportError` whose `issue_code` names the reason, so nothing is
  imported approximately. See
  [OpenQASM import](../api-changes/FQ-OPENQASM-IMPORT-20261002.md).

- Added the experimental
  `flagquantum.experimental.distributed.train_distributed_tensor_network`
  workflow, which slices one logical tensor-network contraction across ranks and
  keeps gradient, optimizer, and checkpoint semantics on a declared cut.
  Distributed summaries report rank ownership, memory and communication, and
  keep `scalability_claim_allowed` and `release_gate_allowed` false with their
  blockers attached. The automatic slicer now excludes labels carried only by
  state-copy nodes, which would otherwise yield ranks whose partial is exactly
  zero while the run reported sharded execution. See the
  [two-node runbook](../guides/MULTINODE_RUNBOOK.md).

- Promoted two-node statevector, MPS, and tensor-network training to
  `production_supported` on recorded two-host A800 evidence. Each entry names
  its artifact, its integration tests, and its runbook, and each recorded run
  reports `scalability_claim_allowed` and `release_gate_allowed` false with six
  blockers attached. The recorded shape is two hosts at one device per host;
  wider topologies run on the lane but are not recorded and no wider claim is
  made.

- Added `TwinRegionRelease.assess_support(...)` to distinguish exact released
  circuits from unseen circuits that only fit a regional release's frozen
  mapping, topology, operation, instruction-count, and depth envelope. Only an
  exact released circuit returns a prediction; structurally compatible but
  unvalidated circuits and out-of-envelope circuits return no prediction,
  confidence, or error bound. The check is provider-neutral, offline, and does
  not route or submit work. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added prospective regional Twin holdout studies. Applications can freeze
  disjoint reference and holdout circuit suites before hardware work, persist
  that split, and validate both groups under one simultaneous confidence
  statement. The result reports the holdout Twin-QPU TV-error increase without
  claiming arbitrary-circuit accuracy; cross-group circuit or task reuse fails
  closed. See [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added immutable regional Twin validation histories. Applications can align
  the same fixed regional circuit suite across chronological calibration
  snapshots and persist chart-ready Twin-QPU agreement, ideal-QPU agreement,
  QPU repeatability, uncertainty, task, and shot sequences. Changed targets,
  mappings, topologies, suites, or reused reports fail closed; the history
  performs no provider operation and defines no trust or promotion policy. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added fixed regional Twin validation suites. Applications can predeclare
  distinct connected-region circuits and repeated task counts, checkpoint each
  explicit submission, and validate the complete result collection under one
  simultaneous confidence level. The resulting support verifies only the exact
  suite circuits and exercised directed couplers; missing, duplicate, reordered,
  or identity-mismatched tasks fail closed. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added prospective validation for a composed `TwinRegionModel`. Applications
  can freeze a covered regional circuit before explicit Quafu submission, build
  a repeated validation series from at least two identity-bound tasks, and
  produce exact-circuit `TwinCircuitSupport`. The support includes only couplers
  exercised by that circuit and does not claim arbitrary regional accuracy. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.compose_region_twin()` and immutable `TwinRegionModel` for
  offline measurement-distribution prediction across a connected union of
  compatible local Twin cells. Composition remaps local calibration and noise
  semantics into one regional qubit order and fails closed on overlap conflicts;
  it does not infer cross-cell correlated noise or turn local evidence into
  regional accuracy. See [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.compose_connected_region()` and immutable connected-region
  coverage reports. Applications can combine overlapping, contemporaneous
  `TwinCircuitSupport` cells from one QPU and check an explicit circuit mapping
  against their directed couplers and conservative shared limits. Composition
  is structural only: local TV error bounds and confidence levels are never
  combined into a region-level accuracy claim. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.TwinCircuitSupport` so an existing frozen evidence envelope can
  be narrowed to prospectively validated directed physical couplers and circuit
  depth. Offline support checks fail closed without an error bound for untested
  interactions, reversed directions, excessive depth, or operations of arity
  greater than two. Canonical persistence preserves the boundary without
  changing the frozen evidence-envelope v1 schema. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added fixed Twin candidate circuit suites. Applications can freeze distinct
  circuit predictions for one incumbent and candidate, explicitly submit and
  checkpoint each existing single-task trial, then obtain a simultaneous
  finite-shot comparison across the suite. The result reports mean incumbent,
  candidate, and ideal-SV agreement without claiming arbitrary-circuit support
  or automatically promoting a model. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added resumable Twin candidate submissions. A complete frozen incumbent-versus-
  candidate trial can be bound to one existing Quafu receipt, written once to a
  private file, restored in a later process, and validated without submitting a
  second hardware task. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.prepare_candidate_trial()` and immutable candidate-evaluation
  records for comparing an incumbent and later Twin against the exact same
  prospectively collected QPU counts. The result reports a conservative
  finite-shot interval and returns `improved`, `degraded`, or `inconclusive`;
  only the trial's explicit experiment submission performs provider I/O, and no
  model is automatically promoted. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.align_histories()` and immutable `TwinEvolutionHistory` to
  align calibration drift with Twin↔QPU, Ideal↔QPU, QPU-repeatability and
  verified-bound changes over the exact same snapshots. The offline comparison
  reports synchronized observations without claiming causality or choosing an
  update/promotion policy. See [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added immutable `TwinValidationHistory.append()` for incorporating one later
  snapshot-bound validation series without rebuilding or mutating earlier
  evidence. It preserves target, mapping, circuit, chronology and globally
  unique hardware-report invariants; collection and scheduling remain explicit.
  See [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.dump_validation_history()` and
  `fq.twin.load_validation_history()` for canonical offline persistence of
  longitudinal Twin accuracy evidence. Loading reconstructs nested validation
  series and rejects altered derived metrics; writing uses private permissions,
  is idempotent for identical content, and never replaces different or invalid
  files. See [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.build_validation_history()` and immutable
  `TwinValidationHistory` for one fixed circuit across chronological frozen
  Twins. It keeps Twin↔QPU agreement, noiseless Ideal↔QPU agreement, QPU
  repeatability, and verified TV bounds separate while enforcing snapshot,
  target, mapping, circuit, chronology, and hardware-report identity. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.dump_calibration_history()` and
  `fq.twin.load_calibration_history()` for canonical, credential-free offline
  persistence of cumulative and interval calibration-drift series. Loading
  validates nested records and summaries; writing is private, idempotent for
  identical content, and refuses destructive replacement. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.build_calibration_history()` and immutable
  `TwinCalibrationHistory`. Applications can now turn strictly chronological,
  comparable frozen Twins into cumulative-from-baseline and adjacent-interval
  drift series suitable for charts. The operation is offline and does not
  collect calibration, persist a history database, choose trust thresholds, or
  update a model. See [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.compare_calibrations()` and immutable per-qubit, per-gate, and
  summary drift records. Comparable saved Twins now expose time-normalized T1,
  T2, readout, gate-duration, and channel-model changes using physical QPU
  identifiers. The comparison is offline and reports calibration facts without
  inventing a significance threshold, accuracy claim, automatic model update,
  or trust decision. See [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.dump_twin()` and `fq.twin.load_twin()` so a calibrated QPU
  digital Twin can be reproduced after a process restart without fetching a
  newer calibration. The strict `flagquantum.qpu_digital_twin.v1` artifact
  binds the complete provider-neutral noise model to its frozen snapshot,
  contains no credential or task receipt, and performs no provider operation.
  See [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.twin.TwinSubmission`, `fq.twin.dump_submission()`, and
  `fq.twin.load_submission()` so a frozen Twin experiment and its credential-free
  Quafu receipt can survive a process restart. Loading is offline and never
  submits, polls, retries, cancels, or fetches a task; those provider actions
  remain explicit. The strict `flagquantum.twin_submission.v1` file is private,
  identity-bound, and refuses destructive replacement. See
  [QPU digital twins](../guides/QPU_DIGITAL_TWIN.md).

- Added `fq.submit()` and `fq.restore_job()` for detached Quafu counts and
  Jiuding managed program jobs. Jobs support one-shot status/result queries,
  explicit waits, cancellation requests, and credential-free JSON receipts.
  Existing synchronous `fq.run()` behavior is unchanged. See
  [remote jobs](../guides/REMOTE_JOBS.md).

- Added direct Quafu execution through `fq.run(..., target="quafu:Baihua", shots=1024)`
  without a local compiler dependency. The service uses QuarkCircuit compilation;
  explicit `compiler="qsteed"` preserves local precompilation. Counts and grouped
  Pauli expectations share the existing result contract. This path has mocked
  transport coverage and a limited [Baihua hardware check](../../artifacts/validation/remote_jobs_quafu_20260911.json).

- Renamed the VQE and ADAPT-VQE `optimizer_cls` keyword to
  `optimizer_factory` and published the `flagquantum.algorithms.OptimizerFactory`
  protocol. The old keyword is intentionally unsupported; Adam remains the
  default, and compatible optimizer classes or factory functions are accepted.

- Completed Circuit noise and inspection return annotations and specified that
  `StrictExecutionScope` does not suppress exceptions. CPU probe metadata is
  now read-only through `CPUCapabilityProbe`, supporting both frozen and mutable
  provider implementations. Update mutable metadata through the concrete
  provider type before passing it to the adapter; assignments through the
  protocol are rejected by static type checkers. Runtime call syntax, results,
  and serialized schemas are unchanged.

- Extended `fq.run` with the explicit
  `compiler="qsteed", target="quafu:<backend>", shots=...` remote journey. It
  performs compilation, sealed packaging, submission, and result retrieval
  without changing the `ExecutionResult` return type or silently selecting a
  compiler, provider, or fallback.
- Added `fq.compile(circuit, compiler="qsteed", target="quafu:<backend>")` as
  the direct compiler-selection journey. QSteed results retain logical qubit
numbers and carry an ordered physical `target_qubits` mapping through
  deployment; Quafu submission now uses `compiler=None` and no deprecated
  top-level compile flag.
- Added explicit discovery for independently installed circuit-compiler plugins
  through the existing Ecosystem extension registry. Entry-point identity,
  capability negotiation, CircuitIR ownership, determinism, lifecycle cleanup,
  and fail-closed errors are covered by reusable conformance tests; pulse-level
  artifacts remain outside this circuit-level contract.
- Validated the declared Qiskit 2.0.x/2.5.x, Aer 0.17.x, and PennyLane
  0.44.1/0.45.1 interoperability window with real dependencies. Corrected the
  Qiskit golden path to use the diagnostic `export_qiskit()` /
  `import_qiskit()` pair rather than treating the concise conversion return as
  a report wrapper.
- Promoted the isolated `flagquantum.ecosystem.extensions` protocol to a first-alpha
  candidate with a machine-readable contract and root-surface guard. Public
  conformance entry points and a third-party-style backend example now prove
  that extensions need no runtime or core internals. Individual extensions are
  still experimental by default. Before public release, the protocol moved to
  `flagquantum.ecosystem.extensions` without a compatibility namespace; its
  freeze and the overall first-alpha API freeze remain pending.
  The audit also retains `noise_model` and keeps local `ExecutionPlan` separate
  from provider-facing `DeploymentPackage`.
- Added the stable `flagquantum.errors` lifecycle categories while preserving
  compatibility with Python's `ValueError`, `RuntimeError`, and
  `NotImplementedError`. Existing IR, plan, result, capability, compilation,
  and training-state failures now map to backend-neutral categories. Removed
  the unused `deployment_binding` dictionary from `fq.Module`; application and
  deployment models own this state and preserve it through checkpoints. Old
  Module extra-state containing the field remains readable and is ignored.
- Fixed the first-alpha candidate boundary for Module and training:
  `Module.forward()` returns an autograd Tensor, `Module.execute()` returns
  `ExecutionResult`, and `fq.run()` does not accept Module. `fq.train()` remains
  a minimal caller-owned PyTorch optimizer loop; checkpoint/resume stays on
  Module, while distributed training remains experimental. Added the stable
  `flagquantum.training` lifecycle namespace plus versioned result diagnostics,
  training summaries, and checkpoint-restore metadata. The Module/training
  contract is now frozen; the overall first-alpha API freeze remains pending.
- Unified stable measurement and noise execution through `ExecutionPlan`.
  Explicit measurements are embedded before planning and can no longer silently
  replace IR requests; versioned noise models survive verified plan JSON round
  trips. Added explicit result accessors and removed implicit backend-native
  attribute forwarding. Result summaries now carry schema and version fields.
- Added executable plans with deterministic program/options/environment/compiler
  fingerprints, SHA-256 identity, strict JSON round trips, tamper and stale
  environment detection, and exact `fq.run(plan)` execution without replanning,
  recompilation, or silent fallback. `fq.ExecutionPlan` is now available from
  the curated root API; the overall first-alpha API freeze remains pending.
- Added fail-closed single-node MPS development evidence on 8×A800:
  2/4/8-GPU rank-owned forward, 2/8-GPU packed boundary transport and fault
  cleanup, 2-GPU accelerator backward, and a 100-step 8-GPU SGD soak with
  stable memory and exact checkpoint/restart equivalence. This does not promote
  multi-node or release-certified support.
- Removed the pre-release `flagquantum.algorithms_stack` namespace. Import
  algorithm helpers from `flagquantum.algorithms` and optimization contracts
  from `flagquantum.algorithms.optimization`.
- Removed the pre-release `flagquantum.runtime_stack` compatibility namespace.
  Runtime integrations, benchmarks, plugins, and serialized references must use
  the canonical `flagquantum.runtime` packages.
- Removed the unused pre-release `flagquantum.core.circuit` compatibility shim.
  Import `Circuit` from `flagquantum`, or from `flagquantum.circuit` for an
  explicit implementation-module dependency.
- `fq.Circuit(n_qubits=...)` is now the preferred public spelling for circuit
  size, with `n_qubits` and Qiskit-compatible `num_qubits` properties.
  Positional construction and the `n_wires`/`nqubits` keyword aliases remain
  compatible, while conflicting counts now fail during construction. Serialized
  IR and compiler payload keys are unchanged: renaming a key that a saved plan is
  read back through is a schema version bump, not a vocabulary change.
- Generated gate methods now accept optional semantic qubit keywords without
  removing concise positional calls: single-qubit gates use `qubit=`,
  controlled gates use `control=`/`target=`, and symmetric two-qubit gates use
  `qubit1=`/`qubit2=`. Duplicate, conflicting, and missing qubit arguments fail
  before instructions are added.
- Added staged hybrid optimization for named classical and quantum parameter
  groups. Local VQE convergence workflows can combine Adam/AdamW/SGD/L-BFGS,
  exact full or block QNG, and Rotosolve, with per-step gradient/update/evaluation
  diagnostics. Heisenberg helpers now provide phase-augmented bond-resolved HVA,
  dimer-singlet initialization, and exact small-system energy references.
  The convergence example preserves requested float64 parameters, supports
  identity-layer continuation, applies bounded-memory L-BFGS, and emits an
  explicit exact-energy convergence decision instead of treating loss decrease
  as convergence.
- Distributed MPS training supports an experimental `adam_lbfgs` schedule with
  owner-local limited-memory histories and collective scalar products. The N=8
  Heisenberg benchmark records aligned optimizer-step energy/error traces.
  Exact gradient policy now automatically retains factorization graphs for
  statevector-parity gradients; the recomputation pullback remains restricted
  to explicitly approximate-gradient work.
- `flagquantum.experimental.distributed.train_distributed_statevector(...)` now
  provides multi-step native
  PyTorch training with owner-sharded SGD/Adam state, checkpoint/resume,
  cancellation, memory preflight/measurement and structured lifecycle progress.
- Experimental statevector execution now preserves amplitude sharding through
  PyTorch backward for multi-layer shared-parameter circuits using rank-local
  rematerialization, explicit gate adjoints, and cross-rank VJP reduction.
- An experimental PyTorch-native distributed statevector forward executor now
  runs validated unitary IR with rank-local amplitude ownership across local and
  multi-sharded-qubit gates on Gloo or NCCL. Full-state materialization is
  forbidden and forward-only training/release blockers remain explicit.
- Correctness infrastructure now generates deterministic circuit properties,
  covers every registered operator/lowering pair, versions numerical
  tolerances, retains minimal failure artifacts, fuzzes IR parsing, and
  classifies distributed no-progress with cleanup requirements.
- An experimental extension SDK now supports isolated backend, kernel,
  operator, compiler-pass, device, provider, measurement-collector, and planner
  plugins with version checks, capability negotiation, lifecycle containment,
  credential-safe configuration, and reusable conformance tests.
- The stable root API is bounded by a checked manifest. Experimental and
  compatibility imports no longer silently expand the supported surface.
- Circuit operations and backend lowering availability derive from one typed
  operator registry, with generated capability documentation.
- Runtime configuration is immutable, task-scoped, serializable, and propagated
  explicitly through compile, plan, and execution boundaries.
- Planner requests, executor observations, measurements, failures, provenance,
  and audit decisions use strict versioned contracts with deterministic JSON.
- Performance and memory baselines record uncertainty, correctness, progress,
  and measured hardware provenance without promoting development runs to
  release scalability evidence.
- Packaging enforces Python 3.10–3.12, bounded dependency families,
  reproducible source/wheel contents, lazy imports, and repository hygiene.
- Documentation derives stable API, operator capability, and current issue
  state tables from authoritative sources and fails CI when claims drift.

No release build or distributed scalability release artifact is declared by
these unreleased changes.

## 0.2.0

- Established FlagQuantum IR, `fq.Circuit`, `fq.Module`, `fq.run`, runtime
  planning, explicit sharded statevector/MPS execution, distributed training,
  deployment packaging, and versioned result contracts as the maintained
  product architecture.
- Removed the pre-release v0.1 `DistributedQuantumDevice`, `GeneralEncoder`,
  `InvertibleUnitary`, DTensor interchange helpers, device-oriented gates, and
  device-oriented measurement path without a compatibility layer. They are not
  part of the v0.2 product or its capability evidence.
- Fixed the package release identity at `0.2.0`.
