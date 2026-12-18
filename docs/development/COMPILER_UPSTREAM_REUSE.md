# Compiler upstream reuse

This is an implementation audit, not a claim of parity or superiority. The
compiler must reuse useful upstream work while preserving FlagQuantum IR,
dependency direction, layout contracts, and independent correctness checks.
Naming a paper or a corresponding upstream pass is not evidence of a code port.

## Distribution boundary

Release wheels contain only the independent `flagquantum.compiler._rust`
extension. The crate under `flagquantum/compiler/rust` owns the routing,
optimization, synthesis, and feedback kernels used by the published compiler.
The reference backend under `tools/reference/native_pipeline` and its vendored
Qiskit sources remain in the source distribution for conformance testing, but
they are not runtime package members and are disabled by default.

Set `FQ_BUILD_UPSTREAM_COMPILER=1` only for an explicit reference build. This
does not change the release artifact contract. The historical measurements
below predate the standalone release boundary and do not qualify the current
wheel.

## Native compiler integration in PR #1400

### December 9 local qualification

The call-chain follow-up at `670c68f6223a8c9185fe83017cf4ee1ba6494217`
adds exact scalar dispatch to the existing immutable-artifact snapshot codec.
Alternating paired measurements on frozen instruction trees from all 15 cases
give a median snapshot-time ratio of 0.844 and a maximum of 0.866. These isolated
codec results do not establish an end-to-end speedup. The serialization regression
covers detached nested scalar metadata and stable artifact identity. The complete
SDK-free regression passes 1,169 tests with two skips in 23.17 seconds.

The 15-trial static three-way repeat gives median compilation and end-to-end
ratios of 0.809 and 0.909 against Qiskit 2.6.2, with 14/15 end-to-end wins or ties
and a maximum ratio of 1.035. All native output identities match the preceding
source-wheel run, and gate counts and depths remain at or below Qiskit. Two dynamic
repeats give median compilation ratios of 0.875 and 0.882, and end-to-end ratios
of 0.982 and 0.975. Each dynamic repeat has 13/15 end-to-end wins or ties, with
maximum ratios of 1.025 and 1.010. These dynamic measurements are slower relative
to Qiskit than the preceding source-wheel run. Per-case timing qualification
remains open. Main continues to fail XOR admission in the dynamic harness.

Diagnostic Rust timers cover DAG construction, initialization, routing,
translation, optimization, alternate-route selection, input parsing, and output
packing across 120 executions. Input parsing and output packing have cross-case
median times of 0.040 ms and 0.003 ms. The pipeline median is 1.903 ms. Instrumented
timings include timer and stderr overhead, and nested stages overlap. All temporary
Rust probes were removed before performance qualification.

The updated macOS arm64 wheel is 10,018,681 bytes and includes both Rust and
C/C++ extensions. Its installed SDK-free smoke covers static routing, dynamic
feedback, serialization, and simulation. Existing local PyTorch dependencies and
Cargo caches were reused. Linux and Windows qualification remains pending in CI.
[Snapshot and call-chain evidence](../../artifacts/validation/native-compiler-20261209/scalar-snapshot-summary.json)

The source distribution was subsequently built into a macOS arm64 wheel and
installed in a separate virtual environment. Existing local PyTorch dependencies
were linked individually, and Cargo reused its target cache. SDK-free static
routing, feedback, serialization, and execution passed from outside the checkout.
The source-built wheel passed 1,168 regression tests with two skips in 25.19
seconds. Both distribution content checks and wheel RECORD verification passed.
The wheel is 10,018,534 bytes and the source distribution is 5,705,497 bytes.

Sequential 15-trial interleaved measurements on the full cohort gave static
median compilation and end-to-end ratios of 0.811 and 0.908 against Qiskit.
Dynamic ratios were 0.725 and 0.967. Static end-to-end wins remain 13/15,
with a maximum ratio of 1.037. Dynamic wins remain 14/15, with a maximum ratio
of 1.014. Static quality metrics remain at or below Qiskit throughout. The
dynamic slow case changed from adder ladder to DNN line across runs, while
native compilation was faster in all 15 dynamic cases. Per-case timing
qualification and platform CI remain pending.
[Source-build qualification](../../artifacts/validation/native-compiler-20261209/source-wheel-qualification.json)

The follow-up at `50ec4b58e37a93ca9d92fc593bc615ffb36631fb` passes verified canonical sampling payloads directly
to Rust, avoiding reconstruction of the full Python instruction sequence. The
snapshot remains detached and hash-checked. Noncanonical inputs use the existing
validated CircuitIR reader. Directed placements, wider devices, and tampered
source identities have regression coverage.

Diagnostic stage snapshots across all 15 cases match initialization resource
counts and depth. Before the route selection adjustment, 13 final outputs also
match those resource metrics. QFT ladder's two extra gates originate in the
depth-ranked route choice. Requiring a finalist to preserve total gate count
alongside CZ count and depth restores 78 gates and depth 47. QAOA ladder retains
52 CZ gates versus Qiskit's 54. Every static case now has total gates, CZ count,
total depth, and two-qubit depth at or below Qiskit's values. Resource snapshots
alone do not prove gate-word equality.

The complete macOS arm64 wheel is 10,018,667 bytes and contains both Rust
extensions and the C/C++ extensions. Its RECORD hashes were verified. The
extracted wheel passed 1,168 SDK-free regression tests with two skips, including
compilation, simulation, dynamic feedback, and device artifact readback.

| Native / Qiskit, wheel run | Static | Dynamic feedback |
| --- | ---: | ---: |
| Median compilation time | 0.813 | 0.718 |
| Median end-to-end time | 0.906 | 0.959 |
| End-to-end wins or ties | 13/15 | 14/15 |
| Maximum end-to-end ratio | 1.043 | 1.031 |

An earlier independent static repeat measured a 0.935 median end-to-end ratio
and 1.082 maximum. Per-case timing parity and Linux/Windows qualification
remain open. The table uses an uncontended static wheel confirmation following
the regression and dynamic runs. Main still fails classical XOR admission in the dynamic
harness. Evidence includes the diagnostic snapshots, source-overlay repeats,
and final wheel runs.
[Follow-up evidence](../../artifacts/validation/native-compiler-20261209/direct-payload-summary.json)

The previous qualification below used a rebuilt Rust extension and existing
C/C++ extensions. Its historical measurements remain available for comparison.

The candidate includes main at `e6d0b07b25dafd680d658362de6d47f4430f42e0`.
The fixed 15-case cohort was rerun against that source and Qiskit 2.6.2 using
RX/RZ/CZ, seed 19, independent verification, and FlagQuantum simulation.
Static trials use one warmup and five interleaved measurements. Dynamic
feedback uses six interleaved measurements and 128 shots.

| Native / Qiskit | Static | Dynamic feedback |
| --- | ---: | ---: |
| Median compilation time | 0.935 | 0.723 |
| Median end-to-end time | 0.980 | 0.968 |
| End-to-end wins or ties | 10/15 | 13/15 |
| Maximum end-to-end ratio | 1.072 | 1.027 |

Static CZ counts and depth never exceed Qiskit's results in this cohort.
QAOA ladder uses 52 CZ gates versus 54. QFT ladder uses 80 total gates versus
78, with equal CZ count and depth 37 versus 47. Main produces no verified
dynamic result in this harness because its classical XOR admission fails.
The replacement gate remains open.

A bounded multi-route experiment increased the static median end-to-end ratio
to 1.138, with six wins or ties and a maximum ratio of 1.513. Its source changes
were removed after evaluation. The existing two-finalist route strategy remains
in use.

The current SDK-free source snapshot and rebuilt Rust extension passed 1,168
regression tests with two skips. These runs use macOS arm64, release
optimization level `s`, wheel mimalloc, and existing C/C++ extensions. A complete
wheel rebuild and Linux/Windows qualification remain pending. Compressed raw
reports and source identities are retained in
[the local qualification evidence](../../artifacts/validation/native-compiler-20261209/summary.json).

PR CI reference jobs failed during a 746,713,350-byte artifact transfer before
test execution. A transfer attempt previously consumed the entire shared
540-second deadline, preventing a useful resume. Each curl attempt now has a
120-second bound while preserving the overall deadline, resumable bytes,
redirect refresh, and SHA-256 verification. All 40 reference-environment tests
pass, including a new timeout-resume case. Hosted packaging jobs failed before
runner assignment and have no build logs, so platform packaging remains
unverified.

FlagQuantum owns CircuitIR semantics, wire order, layout, and readout mapping.
The code in native_pipeline/src orchestrates the Rust compilation stages and
converts circuit data internally. Applications use the FlagQuantum compiler API
and CircuitIR throughout. The native path runs without either Python SDK.
[Native pipeline](../../tools/reference/native_pipeline/src)

The build bundles selected Qiskit 2.6.2 Rust crates in vendor/qiskit. The pinned
revision and NOTICE document their source and license. Adapted components,
including SABRE routing and CZ-basis synthesis, retain source attribution.
[Vendored sources](../../tools/reference/native_pipeline/vendor/qiskit)
· [Pinned revision](../../tools/reference/native_pipeline/vendor/qiskit/UPSTREAM_REVISION)
· [NOTICE](../../NOTICE)

The following audit covers earlier changes and their validation. Its dependency
and packaging statements refer to those changes.

## Inspected sources

The routing implementation was inspected directly at these release revisions on
2026-11-19. Immutable links identify the exact reviewed source:

| Project | Release | Commit | Source |
| --- | --- | --- | --- |
| Qiskit | 2.6.2 | `0c26a5a158c4d62b2b303a8c2f3c6eb2b14653b4` | [`route.rs`](https://github.com/Qiskit/qiskit/blob/0c26a5a158c4d62b2b303a8c2f3c6eb2b14653b4/crates/transpiler/src/passes/sabre/route.rs) |
| Cirq | 1.7.0 | `de651a7886d1a1383d595f95f36b93ed3ea91685` | [`route_circuit_cqc.py`](https://github.com/quantumlib/Cirq/blob/de651a7886d1a1383d595f95f36b93ed3ea91685/cirq-core/cirq/transformers/routing/route_circuit_cqc.py) |

The respective source SHA-256 digests are
`66a475009562853e676d1cad43dcc5be8e9654e6ef37e3eed407122313998f8f`
and `deeefc23fdf13dedecedd727f78666a4d1e8ee1fa21d667437c9c6717cf42e88`.

Two additional inspected references are Qiskit's
[`two_qubit_decompose.py`](https://github.com/Qiskit/qiskit/blob/0c26a5a158c4d62b2b303a8c2f3c6eb2b14653b4/qiskit/synthesis/two_qubit/two_qubit_decompose.py)
and Cirq's
[`two_qubit_to_cz.py`](https://github.com/quantumlib/Cirq/blob/de651a7886d1a1383d595f95f36b93ed3ea91685/cirq-core/cirq/transformers/analytical_decompositions/two_qubit_to_cz.py).
The modern Qiskit wrapper calls accelerated implementations; reading that wrapper
alone does not constitute an audit of its numerical implementation.

## What is actually reused

| Capability | Upstream mechanism | FlagQuantum implementation | Status and limits |
| --- | --- | --- | --- |
| KAK and supercontrolled basis synthesis | Qiskit Weyl coordinates and zero-to-three-entangler closed forms | `optimization/two_qubit_synthesis.py` | Existing mathematical/implementation adaptation, with native instructions and deterministic Python algebra. The historical originating Qiskit revision has not been established by this audit. This change adds explicit attribution; it does not claim a new synthesis port. |
| Native CX pulse synthesis | Qiskit `get_sx_vz_2cx_efficient_euler` and `get_sx_vz_3cx_efficient_euler` | `optimization/two_qubit_synthesis.py` | Adapted numerical templates with native Euler leaves, preserved CX direction, bounded cost selection and complete-operator verification. See [source, acceptance and limits](COMPILER_CX_PULSE_SYNTHESIS.md). No complete synthesis parity or SDK ranking follows. |
| Bounded search recovery | Qiskit `swap_map_trial`, `State::force_enable_closest_node` | `topology/sabre.py`, recovery branch in `plan_sabre_swaps` | Newly adapted control flow: undo the speculative SWAP suffix, remove its output records, choose the closest blocked operation, and bring its operands together along a shortest path. |
| Repeated-search detection | Cirq `RouteCQC._route`, its `seen` set and forced shortest-path strategy | `topology/sabre.py`, `seen_layouts` | Newly adapted algorithmic mechanism. FQ tracks repeated full layouts between executed instructions; Cirq tracks repeated SWAP choices within a timestep. This is not a port of all RouteCQC. |
| Full-CZ interaction formulas | Cirq's `_xx_interaction_via_full_czs`, `_xx_yy_interaction_via_full_czs`, `_xx_yy_zz_interaction_via_full_czs` | Not enabled | Rejected after both fixed-pulse and arbitrary-RX development probes increased instruction counts. The existing Qiskit-derived two-qubit constructor remains authoritative; see [retained comparisons](COMPILER_CZ_CIRQ_REUSE.md). |
| Local cleanup after CZ synthesis | Cirq's `_merge_single_qubit_gates` and `single_qubit_matrix_to_pauli_rotations` | `optimization/_cz_local_cleanup.py`, called by `optimization/_cz_blocks.py` | Integrated in PR #1229. Native pending-per-wire accumulation emits shorter RX/RZ runs behind the existing complete-operator verifier; symbolic and protected inputs retain their established path. |
| Frontier-relative scoring | Qiskit `State::choose_best_swap` and layer-local score updates | `topology/sabre.py` | Integrated in PR #1232; retained absolute-score tie behavior and the small-circuit path. See [relative scoring](COMPILER_SABRE_RELATIVE_SCORING.md). |
| Multi-trial routing/layout | Qiskit's independent trials and best-result selection | `topology/sabre.py` | Integrated in PR #1233: original route plus three seeded trials, scored including restoration and directed operand repair. See [bounded trials](COMPILER_ROUTING_TRIALS.md). This is not the complete Qiskit layout pipeline. |
| Layer-by-layer lookahead and paired SWAPs | Cirq `_choose_optimal_swap`, `_choose_pair_of_swaps`, `_cost` | `topology/_layer_lookahead.py` and `topology/sabre.py` | Adapted as one additional bounded candidate. See [layer lookahead](COMPILER_LAYER_LOOKAHEAD.md). Integrated in PR #1234 with source-conformance and native routing tests; it is an additional candidate, not all of RouteCQC. |
| Characteristic-polynomial CZ count | Cirq `num_cnots_required` and `_gamma` | Not enabled | Conservative list-algebra proposal tested, then rejected for insufficient complete-workflow benefit, larger QFT allocation peak and extra work on reducing blocks. See [retained source and controls](COMPILER_CIRQ_INVARIANT_PRUNING.md). No production or dependency change. |
| Two-qubit collection and re-synthesis | Upstream collect/consolidate/re-synthesize workflows | `optimization/_cz_blocks.py` | FQ-owned implementation of a shared pattern. It must not be described as copied Qiskit or Cirq code. |

The integrated candidate is commit
`858df9dbd5ba964e8e59b3383304547710a1dee5`. PRs #1229 and #1234 each passed
239 checks with three optional checks skipped before merging. The candidate's
installed-wheel smoke run
[44585780031](https://github.com/flagos-ai/FlagQuantum/actions/runs/44585780031)
also passed. These are source and CI integration facts, not a package-release
or comparative-performance claim. Original failed attempts remain in their PRs.

The prospective SDKBench runs
[ordinary](https://github.com/sdkbench-org/sdkbench/actions/runs/44587635615) and
[target-artifact](https://github.com/sdkbench-org/sdkbench/actions/runs/44587642527)
completed on attempt 1 with this compiler and harness commit
`9e3992d14342601662443b6720dd6757905c3f3b`. Each retained 30 application cases,
90 accepted complete case/participant outcomes, 900 independently replayed blocks
and 2,700 measured compilations. The immutable
[ordinary report](https://github.com/sdkbench-org/sdkbench/blob/89c1448fedc75b785080ccfc9be5f7f145020133/docs/analysis/COMPILER_ORDINARY_RESULTS_20261120.md)
and
[target-artifact report](https://github.com/sdkbench-org/sdkbench/blob/89c1448fedc75b785080ccfc9be5f7f145020133/docs/analysis/COMPILER_TARGET_ARTIFACT_RESULTS_20261120.md)
retain every case and participant pairing, raw archives, source/build identities,
resource evidence and local replay checks. Both reports were integrated through
SDKBench PR #9 after its 14 exact-head CI checks passed.

These are bounded CPU engineering observations, not release certification or a
global SDK ranking. Some cases use fewer FlagQuantum CZ gates; others use more.
The reports also retain compilation-time and process-memory losses to Qiskit.
The ordinary profile does not invoke target-CZ block resynthesis. Target-artifact
time includes FlagQuantum target validation, provenance, artifact construction
and serialization, while the other participants retain compiler workflows.
Final identity placement is required throughout, but the target-artifact profile
uses native restoration for FlagQuantum and the common external restoration for
Qiskit/Cirq. These are complete delivered workflows, not identical internal
algorithms or isolated synthesis timings.

The two profiles use distinct draws and hosts: do not divide their metrics or
attribute between-profile differences to a compiler pass. Six-qubit cases have
complete-operator acceptance; widths 8/12 retain three-probe scope. Neither study
contains an old-FlagQuantum source control. Host/build attestation and publication
qualification remain separate; publication eligibility is false.

The same-revision default-versus-explicit routing-policy control has a separate
[declaration](https://github.com/sdkbench-org/sdkbench/blob/9ce37f85bef327603bc64f63eec7e0fddc9436ef/docs/analysis/COMPILER_ROUTING_POLICY_DECLARATION_20261120.md)
and [retained execution](https://github.com/sdkbench-org/sdkbench/actions/runs/44623673659).
The cross-SDK reports above do not supply that control. The approved default
proposal's original before-merge time/memory requirement was unmet; subsequent
qualification cannot retroactively establish it.

The implementation still lacks several important upstream mechanisms. The
presence of SABRE or KAK alone does not establish equivalent compilation quality.

### Formula conformance and comparative performance

An internal formula-conformance test may disable an upstream optimization to
isolate the particular closed forms being checked. That setting applies only
to the diagnostic. SDKBench comparisons must retain their declared participant
settings, including upstream optimizations that FlagQuantum has not implemented.
Missing pulse optimization is a FlagQuantum gap to measure and improve, not a
reason to constrain a competitor. The published compiler studies do not set
`pulse_optimize=False` in their Qiskit adapter.

## Recovery port and deliberate modifications

Previously, reaching `4 * n_wires` speculative SWAPs was treated as evidence that
the front layer could not be routed. A heuristic can cycle even on a connected
line, so this inference was invalid. The new implementation uses the existing
budget to trigger progress instead of reporting an unroutable circuit.

Qiskit's rollback is adapted directly to FQ's retained SWAP list, placement list
and source anchors. Only SWAPs since the most recent executed instruction are
removed. Earlier placements, quantum dependencies and classical dependencies are
unchanged. The existing source-to-output attribution remains authoritative.

Cirq's repeated-choice guard is adapted to repeated complete layouts. With an
unchanged frontier, repeating a layout repeats the deterministic search state.
The set is cleared on every executed instruction and bounded by the existing
speculation budget. At most `4 * n_wires` layout tuples are retained, using
O(`n_wires ** 2`) additional integer references in the worst case.

The forced path selects the closest blocked instruction as Qiskit does, rather
than Cirq's farthest pair. A path with `d` edges needs exactly `d - 1` SWAPs to
make the operands adjacent. FQ splits those SWAPs between its two ends and stops
one edge short. This uses FQ's existing deterministic `CouplingMap.shortest_path`
and avoids importing an upstream graph or layout object. The next outer
iteration executes at least the selected instruction. Disconnected pairs and
routes requiring physical ancillas outside the IR are still rejected before
search. This mechanism is an explicit compiler routing strategy, not a numerical
backend substitution.

No new public export, routing enum, signature, result field, serialized schema
or dependency is introduced. Existing strategy names and restored-output-layout
contracts remain. Successful routes can change when the previous heuristic
revisited a layout; exact emitted gate sequences are not promised to be frozen.

## Ownership, licensing and dependency decision

Compiler owns the adaptations. Both inspected upstream files carry Apache-2.0
notices. The modified FQ module preserves the IBM and Cirq Developers notices,
names the original source files, and explicitly identifies FQ's modifications.
The repository's `LICENSE` supplies Apache License 2.0. No root `NOTICE` or
`NOTICE.txt` was found at either inspected upstream release. These notices live
in the Python module so they accompany the implementation in built packages.

This change introduces no production dependency, subprocess compiler invocation,
Rust extension, or vendored graph library. Upstream Qiskit DAG/layout objects and
Cirq circuits do not cross into Core. Suitable code is ported behind the
existing compiler boundary rather than invoking another SDK and presenting its
output as a native FQ implementation. The replacement interface is the existing
`plan_sabre_swaps` input/output contract; removal requires no consumer change.
Upstream updates should be reviewed against the pinned sources and the native
conformance tests, rather than copied wholesale.

## Reproducible regression and acceptance

`tests/unit/test_compilation_sabre_progress.py` includes an 11-wire line-topology
regression reduced from 88 CX operations generated with `random.Random(500)`.
The retained 29-operation circuit previously failed after 45 consecutive
speculative SWAPs. The same circuit now completes, respects every coupling edge
and restores the output layout. This was found during development; it is not a
held-out task or a cross-SDK performance result.

The baseline was replayed from commit
`bcbdc9164370da91aba1286158caeb6a8767ba98`; its `sabre.py` SHA-256 is
`9d246bc1016021a910e85fa310effdff1c43afb50ef56c64d0dacc2370a91c30`.
The new plan places all 29 source instructions with 71 forward SWAPs; final
restoration is additional. This is recovery from failure, not evidence that 71
is an efficient or optimal route.

The independent reference computes the complete CX/SWAP operator as a permutation
of all 2,048 computational basis indices, rather than checking only the all-zero
input. Other tests cover odd/even path lengths, removal of rolled-back SWAPs and
anchors, deterministic planning, randomized complete-operator checks, symbolic
parameter identity, classical read-after-measurement order, and disconnected
failure. Existing routing conformance tests cover consumers unchanged.

Run the focused acceptance checks:

```bash
python -m pytest tests/unit/test_compilation_sabre_progress.py \
  tests/unit/test_compilation_sabre_routing.py \
  tests/unit/test_compilation_sabre_layout.py \
  tests/team/compiler/test_routing_conformance.py \
  tests/team/compiler/test_barrier_routing.py \
  tests/unit/test_compilation_default_routing.py \
  tests/unit/test_compilation_routing_estimate.py -q
```

The supported user workflow remains:

```python
import flagquantum as fq
from flagquantum.compiler import CouplingMap, compile

circuit = fq.Circuit(4).h(0).cx(0, 3)
compiled = compile(circuit, coupling_map=CouplingMap.line(4))
print(compiled.metadata["routing"]["mapping_restored"])
# True
```

For a larger executable workflow, use `python -m examples.circuits.compiler.target_aware_compilation`.
The path is `single_device_fast_path`; no distributed capability is added.

This recovery port does not establish lower CZ counts, shorter compiled depth,
lower compilation time or parity with either upstream compiler. Those require
separate unchanged SDKBench runs and prospective held-out tasks. In particular,
source-CZ optimization and restored versus free final permutations remain
separate comparison factors.

### Bidirectional layout refinement

The standalone SABRE kernel adapts the interaction projection and reversal in
`crates/transpiler/src/passes/sabre/dag.rs` and the forward/backward loop in
`layout.rs` from the pinned Qiskit 2.6.2 reference (IBM, Apache-2.0).
The compact DAG keeps parallel dependencies and original group indices.
Two forward/backward iterations update each placement before routing the
complete word. For connected sparse targets of width 4–8 the candidate
budget is one identity and two seeded shuffled starts, with duplicate refined
layouts omitted. The search is skipped on words longer than 256 operations
or with fewer than six excess CX over the estimated logical cost.
Both endpoint permutations are synthesized. The incumbent is retained unless
the scheduled candidate improves at least one of CX, depth and length without
increasing the others. This is a bounded adaptation of layout search, without
the reference runtime or a guarantee of identical placement.

### Short products and layout search budget

The standalone kernel applies the basis-cost criterion from Qiskit 2.6.2
ConsolidateBlocks to runs with two or three logical CXs. It collects the
wire-local runs from a verified named word before mapping, checks the full
partition, and uses the existing Weyl screen and matrix-verified synthesis.
Both orientations must save logical CXs to be eligible individually. Scalar
corrections from phase gates and synthesis follow each emitted route.
This optional pass preserves the public targetless IR and its replay records.
For six to eight wires and at least 24 operations, skip the extra products
when two orientation candidates are already available.

Repeated forward/backward sweeps stop at a fixed placement because the same
seed is reused. After adjacent cancellations, skip pulse refinement if every
new layout exceeds the incumbent CX count by more than the width (twice the
width on paths where linear windows can recover more gates). This heuristic
can miss improvements. The final decision still compares all three scheduled
costs and retains the incumbent on a tie.

### Reusing routing decisions and moving pulses through SWAPs

The exact restored search caches up to 32 shortest exchange plans per thread.
The key includes ordered graph adjacency and the sequence of undirected
interactions. Each hit checks the SWAP budget and rebuilds the events from
the current directed operands and local operations. No angles or output
words are cached. Closed SABRE trials on a single DAG skip seeds only if
they reproduce every candidate index drawn by a prior search, including
singleton choices. This keeps the first occurrence of each route.

After selecting a physical word, the standalone compiler tries moving single
wire pulses through complete CX(a,b), CX(b,a), CX(a,b) triples. Exchanging
pending pulse lists preserves their wire order and scalar phase. All other CX
boundaries flush their two slots. The normal cancellation and scheduling
passes then run on each direction, with the existing three-cost acceptance
rule. No new reference code or runtime dependencies are used.

### Linear windows containing local pulses

The independent physical-word pass now considers up to 16 consecutive gates
on at most four neighboring slots of a path. It records the input Pauli
string of each local pulse. For a prefix with binary map A, rows of A give
the Z masks and rows of its inverse transpose give the X masks. A CX adds
the control row into the target in A and performs the opposite update on
the dual map. This handles RZ, X and SX without changing scalar phases.

A breadth-first table supplies one shortest CX sequence for the final
linear map on the path. The rewrite must replay all pulses in their original
order, with identical masks and angles. If any mask is unavailable, the
candidate is discarded. The pass tries both scheduling directions on the
selected physical word, keeping only improvements with no regression in CX,
depth or gate count. The greedy window choice and a single shortest witness
do not ensure global optimality. Extra device edges can occur in the input.
Output CXs of the replacement use only path edges. For small devices with
extra edges the topology caches a spanning path or a failed search.

### Alternative CX sequences in physical windows

When the first shortest sequence cannot accommodate all local pulses,
the independent compiler can traverse predecessor states from the final
binary map. Each step uses a legal path edge and leaves enough budget for
the remaining distance to identity. Match the last pending pulse at the
latest position with its exact input Pauli string. Keep its original angle
and reverse the scratch sequence only after a complete match.

Try the shortest distance first. A second budget of two more CXs is allowed
only if the replacement would still strictly reduce the window cost. Each
attempt visits at most 32 states. For paths that close into a cycle, the
compiler can also cut the cycle at a different, lightly used physical edge.
Existing phase-preserving pulse merges run after successful rewrites. All
candidates must pass the existing CX, depth and total gate comparison.
This bounded search does not certify optimality.

### Restored lookahead scheduling

The standalone Rust router builds its logical lookahead only for a blocked
front. Physical swaps rescore that same ordered horizon against the current
layout until an operation runs. Successor storage preserves both dependencies
when a pair shares two wires. The breadth-first traversal, 20-interaction
limit, distance decay and lexicographic tie order are unchanged. Scratch
storage belongs to one routing call and does not cache compiled circuits.

### Restored level-two device optimization

The automatic, fully restored RZ/SX/X/CX path adapts the level-two branch
of `tools/reference/native_pipeline/src/pipeline.rs::optimize_with_synthesis`
after route selection. The two-qubit analysis and replacement sequence
follows Qiskit 2.6.2 `crates/transpiler/src/passes/two_qubit_peephole.rs`
(IBM 2024, Apache-2.0). The implementation in `device_word.rs` uses local
physical pulse blocks of at most 24 operations, the independent KAK kernel,
CZ-to-CX lowering, and an absolute-phase witness on the translated block.
It only admits a strict CX saving without increasing block size.

Single-qubit folding, axis merging and commuting CX cancellation then run
until depth and size stabilize or eight rounds finish. The scalar repair
cost participates in that comparison. Each round may offer a scheduled
candidate, with the original selected route retained unless CX count,
depth and size are all nonincreasing and at least one improves. The pass
is optional for up to eight wires and 512 pulses. These bounds, native
basis, numerical checks and candidate rules differ from the general DAG
pipeline. This does not port level three or control-flow transformations.

### Restored placement and routing

The independent restored level-two device path now also follows the
direct-embedding / SABRE decision in the reference pipeline's
`layout_for_level`. The interaction graph and unweighted feasibility
test adapt Qiskit 2.6.2's `vf2/vf2_layout.rs` (IBM 2022, Apache-2.0).
A local bounded frontier matcher tries up to 512 states and ranks
embeddings by summed physical travel. Both boundary permutations are
materialized. An embedding with no internal swaps can still be too
expensive after those boundary swaps.

The alternative uses two restoration-aware SABRE policies, trying reverse
order when forward search yields no admitted candidate. Paths use parallel
restoration and other connected graphs compare spanning-tree and cycle
plans. After native lowering and cancellation, the surviving route also
receives level-two device optimization before comparison to the incumbent.
The branch is limited to symmetric, connected, noncomplete targets with
3–8 wires, validated named words of at most 256 operations and an incumbent
with at least four CXs. It does not implement calibrated VF2 scoring,
unbounded matching or the full upstream trial budget.

### Admission and pre-layout reduction of restored candidates

The initial bounded search still screens raw routes. The intermediate
CX-only cutoff after lowering has been removed. It could discard a
restoration before scheduling and two-qubit synthesis removed its extra
CXs. Candidate selection compares complete routes, including the cost of
scalar repair, against the incumbent's CX count, depth and size.

For the optional restored placement, the level-two initialization order
in `tools/reference/native_pipeline/src/pipeline.rs` is also applied to
the expanded logical word. The existing independent reduction pass removes
zero rotations, cancels inverse pairs and merges commuting rotations.
A changed word gets its own placement search. Unsupported reductions leave
the initial candidate available. This handles a static subset of the
reference pass and preserves the phase of a full turn. Identical physical
event streams share one restoration within a trial pair. Small packed
words use a directed edge table for commuting CX cancellation.

Within one restored placement call, identical ordered pairs in the two
logical words allow reuse of the embedding result and its return swaps.
A failed embedding can also be reused. Routing and lowering still use the
individual words.

On complete graphs with 2 to 8 qubits and at most 256 named operations,
the independent compiler also explores equivalent decompositions before
two-qubit block synthesis. It exchanges the operands of all CZ, RXX and
RYY gates together, then tries up to three individual RXX or RYY reversals.
Directed CX gates keep their operands. Phase gates lowered to RZ contribute
half the angle to the scalar. These bounded alternatives are a local search
strategy, not an upstream pass. Selection includes scalar repair and requires
non-increasing CX count, depth and total gate count with a strict improvement.

The symmetric alternatives share an expansion within one invocation. Each
symmetric gate records its actual output range. Reflecting this range updates
both the operands and routing wires, including the outer RZ gates of RYY.
The route and schedule are recomputed for each alternative. Level-two block
synthesis can reuse a result (including its scalar or a failed attempt) only
for the same ordered pair and byte-identical packed pulses in that invocation.

For the static SABRE dependency order, disjoint ready gates have distinct
first operands. A 64-bit ready set therefore gives the same ordered-wire
priority as the reference heap for one- and two-wire gates up to 64 qubits.
The heap remains available for larger widths and other arities. Duplicate
dependencies across both wires of a pair are counted separately.

For already adjacent closed routes, check the coupling graph before
calculating distances. Each group can have at most two direct successors,
one per wire. The compact schedule stores group membership in one linked
index array and visits successors in reverse insertion order, matching
the first SABRE trial. Classical dependencies retain the general DAG.

For non-path restored placements, keep the first policy's random draws
when both forward policies produce the same events. If no finalized
placement improves the caller's limits, replay draws for the next eight
seeds, including singleton draws. Select the earliest divergence, breaking
ties by seed offset. At most one additional forward search runs, using the
same distance matrix and the original cost limits. This local extension
does not change the reference trial count or require a reference backend.

The restored-placement retry owns the first forward trial's validated
wire list, initial operations and dependency groups. Only the same word
can consume this snapshot, with fresh random and layout state. Original
and reduced words keep distinct snapshots.

On a path, after the usual candidates fail the caller's limits, try a
different odd-even restoration on the original routed events if it changes
the swap sequence. Otherwise allow a reverse traversal if the selected
word has not already been routed backwards. Only one fallback is considered.
Both keep the input and output wire order and use the same final cost test.

The level-two pulse loop keeps a bounded, invocation-local table of exact
single-wire runs. Keys include all pulse tags and angle bits. A hit reuses
the verified shorter recipe with its scalar adjustment, or the decision
to keep the original run. Collisions replace entries after a full key
comparison. Nothing is retained between compiler calls.

The odd-start restoration reuses the first event buffer. Before changing
the suffix it resets the inserted SWAP operands to SABRE order, so the
second orientation pass starts from the same events as a fresh copy.
Small-device scoring and RZ motion use inline storage up to eight wires.

For local device blocks, the standalone compiler passes Weyl factors directly
to the Rust CX template and Euler emitter. The emitter reconstructs the pulse
product using the device basis and returns its phase only after a matrix check.
Rejected candidates retain the existing IR synthesis path. The independent
IR comparison tests cover zero through three CX gates.

The standalone path router also tries a bounded reverse search when restored
placement has not improved the incumbent. It enumerates meeting edges for
each pair in reverse source order, tracking parallel swap depth and inversion
count in path coordinates. It keeps eight distinct permutations and lowers
up to three routes. The heuristic only selects candidates. Acceptance uses
the final CX count, depth and gate count including scalar repair. This
search is local to FlagQuantum and does not require the reference backend.

For an automatically placed, full-width level-two word on up to eight
wires, the independent decoder may combine scalar repair with an existing
RZ. A reverse scan tracks the output Z string of each wire through CX and
RZ. A non-diagonal local gate invalidates that wire's image. Only a known
single-wire image with a free output layer qualifies. The decoder subtracts
twice the scalar angle from the original RZ and appends the corresponding
phase gate on the output wire. The native prefix stays in the device basis.
The same test can admit a restored candidate that otherwise exceeds the
size limit by one gate. Unfolded and folded routes have separate cache keys.

The standalone scheduler ranks device pulses by the longest remaining
chain of conflicting axes. CX controls use the Z axis and targets use the
X axis. Equal axes may commute but still require separate time slots.
Both traversal orders are compared with the incumbent after accounting
for scalar repair on the resulting suffix. The placement search can also
reschedule a rejected CX reduction whose depth exceeded the limit.
The linear window reducer keeps sixteen future suffix costs plus the
current cost and reconstructs only improving segments. Forward and reflected placement
can share a layout when both the physical adjacency and logical interaction
masks match. This lookup keeps two entries per worker, including failed
matches. Routing events still use the current directed operands.

Each worker retains at most 128 two-wire synthesis entries (24 packed
pulses each) and 32 single-wire runs (64 pulses each) across compilations.
Keys include exact pulse tags and angle bits. Pair keys also include width
and physical endpoints. Negative synthesis results are reusable. Individual
entries are discarded on replacement or worker exit. Every device word
still passes its own validation and final phase-aware scoring. The CX
reduction screen and CZ synthesis also share the last non-fused Weyl
factorization by exact complex matrix bits, isolated from IR conventions.

The bidirectional adapter may reverse all three CX directions of a SWAP
after scheduling. Each triple must be consecutive on both endpoints, even
when unrelated wires have intervening gates. Triples never overlap. The
adapter tries one simultaneous reversal, plus each individual reversal
when there are exactly two triples. Each trial runs commutative cancellation
and critical-path scheduling and includes the new phase tail in its cost.
The ordinary scheduler retains the original directions. Both paths share
the scoring implementation in the independent Rust final_schedule module.

The target-independent canonicalization and block passes reuse the input
CircuitIR when no edit occurs. Cancellation and rotation merging strictly
reduce the instruction count on every edit. The numerical folds track
actual replacements, including any that preserve length. No equality
comparison reads tensor values and no decision survives the pass. A later
compile checks the current angle and gradient state again.

The standalone final scheduler also handles CX cancellation across a
linear network. This is a local extension of commutative cancellation.
Write the pending gate as (I + Z)/2 + (I - Z)X/2, with Z on its control
and X on its target. Under conjugation by CX(a,b), a Z string containing
b toggles a, and an X string containing a toggles b. Both updates retain
the sign. An RZ must miss the X string and SX or X must miss the Z string.
A matching physical CX cancels exactly when both strings are singletons
on its ordered endpoints. No intermediate string is emitted as a gate.

The scan uses disjoint spans of at most 24 following gates, then rescans
accepted schedules up to a total of three rounds. Every round checks
depth and size with the scalar repair included. The scheduler validates
the input wire range before using eight-bit masks.

The same bounded conjugation scan transports one local generator after
CX cancellation. For RZ the mask follows Z, while X and SX follow X.
A pulse on the other axis stops the scan when its wire intersects the
mask. A fold requires a single matching wire and opcode. Two SX gates
give X, two X gates cancel, and two bounded RZ angles add without any
modulo reduction. In particular, a sum of 2 pi retains the minus sign.

The scheduler tries forward and backward folds and revisits forward
folds after an accepted backward change. When the route contains a
SWAP triple it can also move a pulse to the first different wire where
its generator becomes local again. This works through partially
overlapping restoration steps. Each candidate returns to chronological
order before scheduling and comparison of all three emitted costs.

The critical-path scheduler assigns gates directly from rank buckets to
idle layers. Both scheduling paths share the same axis and occupancy
rules. The critical path uses the validated 512-gate bound for its local
arrays. Each link is reused only after its successor has been read. The
emitter preserves within-layer ties in both directions. The same wire
depths serve the schedule score and scalar repair search. Backward pulse
scans index the original word and allocate output only on a match.

For a restored full-width identity layout, the compiler keeps the
validated source template separate from the decoded instruction tuple
until the final phase correction and placement metadata are available.
Physical passes and artifact legalization materialize their input before
use. The ordinary output still uses CircuitIR construction and validation.
Small concrete undirected maps with no slot remapping prepare a frozen
set of legal ordered edges. Directed and remapped targets keep their own
edge checks. No decoded instruction or mutable output mapping is cached.

For closed, phase-foldable routes with identity boundary layouts, a
restored placement with fewer CX gates can miss a depth or size limit
before final scheduling. The adapter preserves the ordinary winner and
reconsiders this placement after scheduling, counting the emitted phase
tail on both sides. Acceptance requires a strict improvement with no
increase in CX count, depth or size.

A path with at most 32 source operations permits one transposed
placement trial during this retry. With a forward placement the search
is limited to four wires. If no forward placement was available,
the trial is limited to routes exceeding two CX gates per source operation.
The local implementation transposes the logical word before placement.
RY negates its angle, U3 negates theta and exchanges phi and lambda, and
an odd number of Y gates contributes a scalar pi. Unknown operations
decline the trial. Every gate in the packed output basis is symmetric,
so reversing that word transposes it back without conjugating the scalar.
Only an identity final mapping is eligible.

When a rejected forward placement is available, schedule it before
budgeting a transposed retry. Each CX occupies two wire slots and each
single-wire operation occupies one. The final score includes the scalar
repair, so the occupied slot count is the emitted size plus the CX count.
For a nonempty schedule on at most four wires, keep the extra search
below 32 emitted CX gates. At or above 32 CX gates, run it only when
at least one third of the slots are idle. This heuristic can miss a
better route on an unseen circuit. It does not change admission of a
forward result or the separate fallback for missing forward placements.

The standalone final schedule also projects the packed word onto
three- and four-wire sections of a physical path. Disjoint operations
keep their relative order outside the projection. Every CX crossing a
section boundary closes the current segment. This lets the existing
bounded parity synthesis see interactions separated by spectator gates.
Each replacement reproduces the linear map and the ordered Pauli masks
of local pulses. The pass reschedules the result and accepts a strict
improvement only if the emitted CX count, depth and size, including
scalar repair, are all no worse. The original layout stays fixed.

Critical scheduling uses the incumbent emitted depth to bound both
directions before materializing a reordered word. Each occupied layer
after the first has a dependency or a wire conflict with the previous
layer. That chain remains present in either output order. Reordering
preserves the CX count and the uncorrected gate count. With scalar
repair, an equal-depth trial remains eligible if it could replace a
two-gate tail with a single gate. All surviving trials still use the
full emitted cost, including the actual phase folding site.

On sparse devices the standalone adapter can reconsider an automatically
placed, fully restored word by reversing the operands of CZ, RXX and
RYY before expansion. These matrices are invariant under exchange of
their two wires. The directed decompositions can take different routes.
The search keeps the original placement ceiling, then compares the
scheduled result with the final incumbent including scalar repair. Both
outputs must have identity layout. Ties keep the incumbent.

This optional search covers four to six wires and at most 25 operations.
It requires at least two symmetric operations and four more emitted CXs
than the logical estimate (two per RXX or RYY and one per other pair).
Above four wires it skips ceilings exceeding twice the input length.
On four-wire paths with a ceiling of at least 32 it uses the bounded
meeting frontier directly. Otherwise it runs placement without replay or
additional fallback trials. These heuristics can miss improvements.
