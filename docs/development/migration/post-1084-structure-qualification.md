# Post-1084 structure qualification

This migration starts at merge commit `97eb9e9a27353f94da9806b2e31ef775b86c36ea`. Its first parent is `7c0394d0ba6319015ab8c5a54dbcf3701a54e379` and its second parent is the final #1084 head `c39ed7d6aeb663d8711f0583f85dc34038c2f287`. The merged source is authoritative for behavior. The rehearsal supplied destination and compatibility information. The final integration also includes main commit `c0c567d03917eb191090bc7e3281c3b24af65903`, which carries the shared Core runner pool and sealed Graphviz environment. The test path comparison uses that updated main.

## Ownership and identity

- Circuit IR implementations live under `flagquantum.core.ir.circuit`. The existing IR namespace exposes the same objects, and the published qualified names still resolve to those objects for Python serialization.
- Shared register types live in Core. Static width validation and dynamic append validation live in Compiler Construction. The public Circuit and DynamicCircuit types retain their signatures, class identities and execution delegation. The frozen composition refusal wording and relabelling reader stay at the locations required by their contract.
- Compiler owns the format, lowering and rotation-synthesis families. Ecosystem owns the external constructor adapters. Simulation owns the numerical codecs, classical evaluators, basis executor and density reduction. Algorithms and Drawer use their domain packages and reuse shared implementations.
- FTQC reference inputs and the program boundary audit live in CI and Validation, respectively. The benchmark implementation lives in its optional distribution. The product's legacy command delegates to that implementation and reports that the optional distribution is required when it is absent.
- The current register scope audit refreshes five source hashes. Its probe results, contract identifiers and other evidence fields match the historical receipt.

## Reconciliation

| Record | Coverage |
| --- | --- |
| [Product file map](post-1084-module-map.csv) | 3,197 paths across both merge parents, merged main and this branch. No merged product path lacks a current destination. |
| [Test path map](post-1084-test-path-map.csv) | 1,117 modified test modules retain their original paths. The map records source and destination blobs. |
| [Evidence and contract map](post-1084-evidence-map.csv) | 2,723 retained paths with SHA-256 receipts. One generated current-scope receipt has refreshed hashes. |
| [Physical relocation manifest](independent-structure-moves.json) | Whole-file and split ownership records used by the architecture and vocabulary checks. |
| [Developer compatibility ledger](developer-distribution-public-compatibility.csv) | Historical developer entry points and their installed implementation owners. |

## Layout comparison with the plan

The tree at `a3cecfe774ba02aa0fb653ab36014c8b543ca91a` contained 223 of the 238 literal paths listed under `flagquantum/` in the plan. The follow-up now matches 234 paths and retains all twelve planned capability directories.

The follow-up places logical bindings, integers, fixed-point metadata and finite fields in Core Types. Compiler Registers separates component port binding from physical layout, and the structured frontend uses its own `structured/` package. Simulation owns the shared random streams and packed words, Clifford propagation, and numerical Rydberg trajectories. Remote deployment packages live under `compute/remote/package.py`, QEC rotation costs under `qec/resources/rotation_cost.py`, and the synthesis workflow's numeric decoding under `synth/_numeric_readout.py`. The former `synth/_readout.py` remains retired, and generic distributions stay under `runtime/results/readout.py`. The superseded private files and imports are recorded in the relocation manifest.

Two planned frontend files are packages (`compiler/frontends/python/` and `compiler/frontends/structured/`), as the plan allows for multi-module families. Provider submission and execution live under `compute/remote/`. Runtime owns remote preflight and package sealing under `runtime/dynamic/`. The current routing has no separate generic `runtime/executors/remote.py`.

## Direct namespace cutover

PR #1384 removes the nine historical top-level packages `deployment`, `lindblad`, `noise`, `observables`, `operators`, `realtime`, `remote`, `services`, and `testing`. The user explicitly authorized a direct cutover on 2026-12-05. The [cutover contract](../../../contracts/post-1084-namespace-cutover.json) lists the replacement modules and the six root API qualified names that change. Root export names, signatures, numerical behavior and versioned wire schema identifiers retain their existing contracts.

| Old import family | Replacement |
| --- | --- |
| `deployment` | `compute.remote.package`, `runtime.planner.deployment`, `runtime.results.counts` |
| `lindblad` | `runtime.evolution` |
| `noise` | `core.noise`, `core.noise_profile`, `core.operators.channels`, `runtime.noise_registry` |
| `observables` and `operators` | `core.measurement`, `core.operators` submodules and `compiler.construction.operator_registration` |
| `realtime` and `remote.realtime` | `compute.realtime` |
| `remote` providers and jobs | `compute.remote` |
| `services` | Workflow owners in `algorithms.optimization`, `runtime` and `synth` |
| `testing` | `runtime.observability.watchdog` and the optional Validation distribution |

The MPS release manifest binds the old and new workload digests. Its gate verifies
their bytes differ only in the import of the existing Validation function.
Previously signed measurements retain their original source digest.

New pickles use the defining modules. Python pickle payloads that name a deleted module cannot be read directly after the cutover. Use the previous release to load affected payloads before moving their data to a supported interchange format where available.

`Circuit.compose` and `Circuit.power` use the same Compiler Construction helper to create fresh instructions. The public wrappers still check their construction contracts, including the frozen composition refusal messages and qubit relabelling ownership.

## Local qualification

- An implementation comparison verified the main baseline syntax trees outside imports, module paths and the Drawer docstring example for all 379 moved product modules. Circuit IR qualified names have an additional installed pickle round trip.
- The simulation replay reported 17,172 passed and one conditional skip. The modified FTQC domain suite collected 55,268 cases. Its focused replay reported 724 passed and one conditional skip. These selections were run at their respective migration checkpoints.
- The Circuit IR and benchmark compatibility replay reported 180 passed. An installed product wheel exercised Circuit IR identity and pickle. The separately installed benchmark command produced the same listing as the product compatibility command. The product-only command exited with code 2 and printed installation instructions.
- Architecture, source relocation, dependency policy, public API, vocabulary and local Markdown checks were exercised locally. Required workflows and device coverage are confirmed separately at the PR head.
- Source artifact checks reported 117 passed. The incremental pack reconstructs the exact PR merge tree using a target-only cache or an older PR cache, including changes from before the recent PR window.
- The coverage-input integrity checks passed all eight cases with a 96-descriptor limit and Python cyclic garbage collection disabled. SQLite connections are closed after each shard in the workflow and its fixture.
- Pinned reference runs exercised resource counting, elliptic curve and KXOR ownership, all nine reference docstring examples, 35 component-generator and development-tool cases, 10 reference-template cases, and eight data-type and register-wiring notebook cases. The original package blobs and numerical comparison assertions were retained.
- After integrating main, 338 CI policy, artifact and runner tests passed. The five locally runnable notebook suites reported 49 passes with the noninteractive Agg renderer, including the exact pixel comparison. The local environment did not have the optional Q# notebook dependencies; that lane is verified separately by CI.

## Runnable workflow

```python
import flagquantum as fq

circuit = fq.Circuit(2).h(0).cx(0, 1)
assert circuit.to_ir().instructions[-1].wires == (0, 1)
```

This uses the existing Circuit entry point and emits the same two-qubit program. With both distributions installed, `flagquantum-benchmark list` and `flagquantum-benchmarks list` invoke the same benchmark registry.
