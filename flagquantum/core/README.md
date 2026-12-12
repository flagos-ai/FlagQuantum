# Core

Operator algebra, observables, channels and embedding share `operators/`. Measurement requests live in `measurement.py`; noise composition and device profiles in `noise.py` and `noise_profile.py`. Core does not import Simulation to validate measurement semantics.

Core defines FlagQuantum's backend-neutral language: circuit IR, operator and
parameter semantics, target capabilities, numerical requirements, and the
versioned contracts exchanged across domain boundaries. These definitions are
the single source of truth consumed by Compiler, Runtime, Simulation, and
Compute or Remote.

Core does not compile or execute programs, choose resources, implement
simulation kernels, call vendor SDKs, or expose service and framework adapters.
It must remain independent of Compiler and Runtime implementations, Simulation,
Compute, Remote, ecosystem frameworks, gateways, and infrastructure libraries.

## Where to start

- `ir/`: canonical circuit representation, validation, and serialization. The
  public IR is `ir/__init__.py`; the internal level boundary behind it, and the
  shortest path for changing a level, are in `ir/README.md`.
- `operators/schema.py`: canonical operation names and schemas.
  `operator_schema.py` retains the existing published Core import boundary.
- `ir/state_space.py`: internal finite product dimensions and ordered explicit
  basis labels shared by dynamics. Explicit labels do not infer tensor factors
  or certify physical sectors; no circuit or root export is added.
- `parameters.py`: symbolic parameters and binding semantics.
- `value_parameters.py`: the internal symbolic-object predicate shared by register
  metadata and numerical consumers. It has no numerical kernels or mandatory
  Sympy import; the original single-checker return and error behavior is retained.
- `value_math.py`: source-ordered products, sums and symbolic extrema shared by
  register metadata and Compiler cost models. Optional Sympy stays lazy.
- [`types/signatures.py`](types/signatures.py): internal ordered register collections with separate
  input/output namespaces and quantum, classical and combined width queries.
  Add symbolic resource queries and QROM layout consume this metadata.
- [`types/registers.py`](types/registers.py): internal, immutable register type/direction/shape
  metadata. Proposal 103 prerequisite 0.1 admits these standalone descriptions,
  not new Program IR value kinds or executable component calls. Numerical codecs
  remain in Simulation; bound construction and lowering remain in Compiler.
- `ir/program/register_verifier.py`: finite concrete bit/opaque/unsigned word
  ports and producer-derived types over the existing Program SSA. Split/join
  signatures reuse the common definition and linearity checks, including
  zero-width word ownership. Numerical codecs and gate expansion belong to
  Simulation and Compiler. Run `pytest tests/unit/test_program_registers.py`.
- `rydberg.py`: the approved experimental Rydberg frontend over ProgramRecord.
  `ir/program/physical.py` owns its typed control profile and semantic checks;
  `ir/program/physical_codec.py` owns native source encoding using the existing
  scalar codec; the numerical plan stays outside Core.
  `geometry.py` owns finite Cartesian pairs for this profile and the separately
  scheduled Remote normalizer replacement. Neither file executes dynamics.
- `ising.py`: the experimental four-sigma, total-vacuum Ising source builder.
  It reuses the same ProgramRecord, typed physical profiles and source codec.
  Braid-only sources retain version 1.1; exactly one `dephase_pair()` observation
  selects source 1.2. Exactly one `measure_pair()` selects source 1.3 for a
  declared sampled observation; the two forms are mutually exclusive. Both
  observe the current first pair without adding physical time or a classical
  bit. The sampled builder returns the source, never an outcome. Rydberg
  source 1.0 is unchanged.
  Charge projectors are CPU mathematical inputs. Native braid execution,
  executable plans and numerical F/R/Kraus actions remain outside this source gate.
  Runtime separately admits matching native plans, including one explicitly
  seeded CPU trajectory for sampled source 1.3. Core owns no numerical observation algorithm, RNG,
  execution state or plan/environment version activation.
- [`targets/`](targets/): vendor-neutral capability values and matching.
  `target_capabilities.py` preserves the published import path.
- `numerics.py`: precision and accuracy requirements, not numerical kernels.
- `contracts.py`: versioned cross-domain execution and evidence records.
- `controlled.py`: the published backend-neutral controlled-form rule. It reads
  the canonical operator schema and produces the IR instruction form shared by
  its consumers, with no Compiler import. The approved control proposal requires
  this single semantic authority. Program-specific inverse/power/control adapters
  and mutable Circuit spelling installation belong to
  [Compiler construction](../compiler/construction/README.md).
- [`artifacts/program/`](artifacts/program/): versioned artifact envelopes,
  validation, binding, and readers. `_artifacts.py` forwards the existing imports.
  The approved v2 circuit payload budget is 65,536 mapping/list entries, separate
  from the 4,096-entry structured envelope budget. Upgrade receiving readers
  before sending expanded artifacts. Executable v2 and structured v3 admission
  limits are unchanged; downstream compilation evidence has separate limits.
- [`artifacts/compilation/`](artifacts/compilation/): stored Compiler evidence,
  shared validation, and version dispatch. `_v4.py` implements the approved unallocated,
  undirected many-to-many block profile. It checks structure, exclusive input
  and output membership, schedule dependencies, topology-space mapping replay,
  resource bounds, and canonical identities. It does not verify a claimed
  quantum operator residual. Compiler must recompute that witness from actual
  retained programs; Runtime and Deployment admission are separate changes.
  The v1-v3 readers and frozen identity fixtures remain unchanged.

`runtime_config.py` is configuration data owned by Core; configuration
resolution and execution policy remain Runtime responsibilities.

The private `types/_word_operations.py` owns unsigned 64-bit scalar carry, borrow,
mask extraction and full multiply-add values. It has no numerical execution
state. Complete source correspondence is recorded in
`docs/development/WORD_OPERATIONS_AUDIT.md`.

## Ten-minute change path

For a small semantic change, modify the narrowest owning file, add its Core
contract test, and run:

```bash
python -m pytest tests/team/core tests/api_contract \
  tests/integration/test_cpu_vertical_slice.py -q
python tools/architecture/check_architecture.py
python tools/architecture/check_dependency_policy.py
```

Before changing an exported type, serialized schema, IR version, or protected
behavior, read `docs/development/PUBLIC_API_PROTECTION.md`. Such a change needs
an approved contract proposal and migration evidence; do not update snapshots
merely to make checks pass. Ordinary compiler transforms, runtime policies,
backend adaptations, and simulation math should be changed in their owning
domains without extending Core.

For native-control construction, run:

```bash
python -m examples.circuits.rydberg_program_geometry
python -m pytest tests/unit/test_rydberg_program.py \
  tests/unit/test_rydberg_source_codec.py \
  tests/unit/test_rydberg_program_compatibility.py -q
```

A typical geometry change belongs in the typed profile and its consumer tests;
numerical evolution belongs in Simulation. Do not reserve physical opcode names
globally or modify old plan fixtures to hide a failure.

For discrete braid source construction and its admission/refusal boundaries:

```bash
python -m examples.circuits.ising_braid_source
python -m pytest tests/unit/test_ising_braid_source.py \
  tests/unit/test_ising_braid_contract.py \
  tests/unit/test_ising_sampled_source.py \
  tests/unit/test_rydberg_program_compatibility.py -q
```

Append order is braid order, never a timestamp. Keep typed source verification
in the existing physical-profile boundary and exact serialization in its codec;
do not introduce circuit lowering, a Hamiltonian logarithm or another executor.

## Rydberg presence source

`RydbergProgram.measure_presence(atom, *, at, efficiency)` records one named-atom
observation in the existing physical IR. It uses source 1.4 only when present.
Snapshot validation requires the time strictly inside the original control
horizon. Core owns scalar, roster and source validation; output-grid placement,
private sampling and conditional numerical execution belong to later domains.
The existing unconditional Lindblad assembler refuses this source before grid
assembly. Ordinary pulse/transport sources retain source 1.0 bytes.

Private declared-width integer semantics are split between
`types/integers.py` for immutable allocated-word values,
`types/_fixed_width_products.py` for source-ordered limb products,
`types/_fixed_width_modular.py` for modular cofactor algorithms and
`types/_unsigned_integer_text.py` for integer grammar and digit conversion.
Compiler report formatting consumes this shared grammar. Quantum-register MSB
ordering remains at its existing boundary. See
`docs/development/FIXED_WIDTH_INTEGER_AUDIT.md` for source limitations and aliases.

## Compilation evidence reader change path

Execution classification: `single_device_fast_path`. This codec establishes no
simulation, hardware, distributed, performance, or SDK parity claim. The v4
contract landed in Integration before this Core implementation; see
`docs/api-changes/FQ-COMPILER-CZ-BLOCK-LINEAGE-20261118.md`.

For the shortest example, run the cancellation and SWAP/reversed-CX round-trip
scenarios in the codec tests. They keep collective input ancestry, including an
empty output, and demonstrate rejecting a resealed stale source or target:

```bash
python -m pytest tests/unit/test_compilation_evidence_v4.py \
  tests/unit/test_compilation_evidence_legacy_identity.py \
  tests/team/core/test_compilation_evidence_bundle*.py -q
```

The shared `read_compilation_evidence_bundle_json` entry dispatches exactly by
version. Never regenerate the v1-v3 fixtures, downgrade collective records into
single-source records, add numerical imports to Core, or treat successful codec
reading as permission to execute the artifact. The experimental read-only
`load_compilation_evidence` view preserves the v4 identity and canonical JSON;
it does not add execution admission. No production writer or automatic
block stage is enabled by the reader alone. The current support boundary remains
codec-only until those separately owned consumers pass their handoff tests.
