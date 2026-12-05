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

The product tree at `a3cecfe774ba02aa0fb653ab36014c8b543ca91a` contains 223 of the 238 literal paths listed in the plan. All twelve planned capability directories are present. The nine additional top-level packages (`deployment`, `lindblad`, `noise`, `observables`, `operators`, `realtime`, `remote`, `services`, and `testing`) provide historical imports or serialization locators. Their implementations are owned by the destination modules. The compatibility ledger records the exceptions and retirement conditions.

Paths in this table are relative to `flagquantum/`.

| Planned path | Current ownership |
| --- | --- |
| `core/types/bindings.py` | `core/ir/program/register_bindings.py` owns IR register bindings. |
| `core/types/integers.py`, `core/types/fixed_point.py`, `core/types/finite_field.py` | `core/types/register_types.py` exposes the type families and uses the existing private fixed-width and binary-field modules. |
| `compiler/frontends/python.py`, `compiler/frontends/structured.py` | `compiler/frontends/python/` and `compiler/frontends/_structured/` own the multi-module frontends. |
| `compiler/registers/bindings.py` | `compiler/registers/register_binding.py` owns program parameter binding. |
| `simulation/pauli_propagation/` | Existing Pauli operations live in `simulation/pauli.py` and backend-specific simulation code. A separate propagation package was not introduced by the migration. |
| `simulation/dynamics/trajectories/` | `runtime/trajectories/` owns trajectory streams, distribution, and checkpoints. State update and sampling stay with the simulation backends. |
| `simulation/_rng.py`, `simulation/_bit_packing.py` | `runtime/trajectories/rng.py` owns trajectory seeds. Physical basis streams and packed words are in `simulation/basis/physical_basis_rng.py` and `simulation/basis/_packed_word.py`. |
| `compute/remote/package.py` | `compute/remote/packages.py` owns deployment packages and their validation. |
| `runtime/executors/remote.py` | `compute/remote/` owns provider submission and execution. Runtime handles dynamic remote preflight and package sealing under `runtime/dynamic/`. |
| `qec/resources/rotation_cost.py` | `qec/resources/rotation_synthesis.py` owns the rotation cost models. |
| `synth/_readout.py` | The synthesis workflow uses the shared readout implementation in `runtime/results/readout.py`. |

`Circuit.compose` and `Circuit.power` use the same Compiler Construction helper to create fresh instructions. The public wrappers still delegate execution and check their construction contracts, including the frozen composition refusal messages and qubit relabelling ownership.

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
