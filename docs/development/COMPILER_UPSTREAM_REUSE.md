# Compiler upstream reuse

This is an implementation audit, not a claim of parity or superiority. The
compiler must reuse useful upstream work while preserving FlagQuantum IR,
dependency direction, layout contracts, and independent correctness checks.
Naming a paper or a corresponding upstream pass is not evidence of a code port.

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
[Native pipeline](../../flagquantum/compiler/native_pipeline/src)

The build bundles selected Qiskit 2.6.2 Rust crates in vendor/qiskit. The pinned
revision and NOTICE document their source and license. Adapted components,
including SABRE routing and CZ-basis synthesis, retain source attribution.
[Vendored sources](../../flagquantum/compiler/native_pipeline/vendor/qiskit)
· [Pinned revision](../../flagquantum/compiler/native_pipeline/vendor/qiskit/UPSTREAM_REVISION)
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
