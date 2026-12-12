# Classical-vector construction source audit

This audit covers all three functions of the unchanged Qualtran v0.7.0
`qualtran/simulation/xcheck_classical_quimb.py`, frozen at
`bcb17bb25360ed68ce3bc084645db3e929799389`. Q-0898 remains open for the
executable-admission and foreign-protocol boundaries below. The already accepted
notebook and five-function test asset are documented in
[CLASSICAL_TENSOR_NOTEBOOK.md](CLASSICAL_TENSOR_NOTEBOOK.md).

## Ownership and interface

| Source responsibility | Native owner and contract |
| --- | --- |
| `_add_classical_kets` | Compiler `component_classical_vectors.py`: traverse signature inputs and define/call integer-state functions |
| `_add_classical_bras` | Same Compiler owner: traverse outputs and define/call integer-effect functions |
| `flank_with_classical_vectors` | `flank_component_with_classical_vectors`: states, one child call, optional evaluator, effects, finalize |
| `IntState` / `IntEffect` imports | Compiler `component_basis_vectors.py`, existing canonical owned-word state/effect functions |
| `BloqBuilder`, signatures, registers and soquets | Existing native component builder and Core typed registers/bindings; no foreign object in IR |
| `as_composite_bloq().on_classical_vals` | Explicit caller evaluator; Simulation owns numerical evaluation |
| NumPy array operations | Existing local row-major array traversal; no broadcasting |
| Type-only classical values and `cast` | Native mapping types and concrete integer admission; no runtime protocol discovery |

The source has no classes, constants, registries or import-time execution beyond
imports and definitions. Imports local to each helper remain implementation
dependencies, not new public exports. Compiler constructs programs; Simulation
contracts their tensors. No backend selection or numerical kernel is added to
Compiler. Unsigned basis indices use MSB-first words; shaped registers traverse
row-major. State/effect functions own their words, the child retains its existing
workspace ownership, and physical binding uses existing clean allocation/release.
Users still append the resulting operation to their circuit.

## Actual correction and failure order

For a shaped output, source first converts values with `asarray`, looks up its
binding, and rejects a scalar soquet before iterating. Native now performs the
same lookup and scalar-binding rejection before defining effects or consuming
words. Previously a nonempty array could consume the first scalar word before
failing, and an empty array silently accepted it. Four shapes, including two
empty shapes, test missing and scalar bindings against the original helper and
prove that the original scalar remains available after refusal.

Short value arrays preserve the successful prefix in both implementations:
ket/effect traversal adds the first element and fails indexing the next one.
Neither path promises rollback. Scalar, vector, matrix and empty-array wrappers
check states/child/effects call order. Explicit outputs bypass the evaluator;
automatic outputs invoke it once with the original mapping object.

## Retained boundaries

- Source can construct `IntState` with float, symbolic or NumPy boolean values,
  zero width, or symbolic width. Five tests prove construction acceptance only;
  they do not claim source contraction/execution succeeds. Native executable
  loaders continue to reject those cases. This audit does not relax Core width
  or integer admission.
- Automatic classical outputs of the source empty-array identity fail with
  `KeyError` at `RightDangle`; native explicit evaluation succeeds. Explicit
  empty-array outputs construct on both sides. The source is not patched.
- Native evaluator injection replaces foreign composite/protocol discovery.
  Symbolic/classical/foreign dtype support and full diagnostic equivalence remain
  open. Native validation and function definition have their own observable
  failure boundary; this is not a claim of identical builder internals.
- Numerical wrong-output overlap is zero; physical effects express clean-release
  promises. The same concrete X fixture now exercises both through normal
  component binding. Automatic output 1 gives numerical overlap one and a
  physical all-zero state after the two X instructions. Explicit wrong output
  0 gives numerical overlap zero and a physical slot still at one after the
  single X. The emitted allocation and free events are identical. That wrong
  output violates the caller's clean-release promise. It is an audit fixture,
  and no runtime projection or reset is inferred from the release event.

## Amplitudes, workspace and resources

The regression reuses the existing measured Add consumer: all 64 inputs and all
16 measurement histories (1,024 branches), including a spectator and an initial
imaginary amplitude. Every unnormalized branch equals the initial vector divided
by four; all consumed/work bits return to zero. Eight ordinary append trajectories
also finish at zero. Existing H/S shaped-vector contractions and gradients remain
covered. No replacement numerical engine or test-only production dispatcher is
introduced.

| Accounting layer | Verified result |
| --- | --- |
| This graph-construction correction | No added primitive gates, measurements, feedback or workspace |
| Physical vector wrapper | Existing child instruction counts plus X popcount of input/output values (0–11 in the Add fixture) |
| Unchanged source QEC wrapper model | Six additional Clifford units; all other model fields unchanged |
| Numerical vector graph | States/effects and contraction nodes; not physical gate counts |

Actual physical instruction counts and source analytical QEC costs are separate
quantities. The correction changes invalid construction behavior, not a supported
circuit's gate stream. Q-0898 is not marked closed by passing this bounded audit.

## Local acceptance

Implementation commit `405f8802` adds 25 source-boundary cases. The concentrated
run passes 2,365 tests in 45.31 seconds (27 retained warnings), including the
1,024 measured Add branches. CPU/tensor-network integration passes 84 tests in
5.60 seconds (two retained warnings). Strict typing covers both changed Python
files; Black, Ruff, Compiler scope, architecture, multi-level IR and protected API
checks pass. The touched helper has 73 statements and 30 branches, all covered.
The measurement-uncomputation example also runs successfully. Six relevant
source blobs, including the implementation and original test file, match the
frozen inventory. Evidence logs use `g2-classical-vector-source-` in the reference
workspace. The historical default-suite timeout remains open and was not rerun.

## Executable constructor boundary follow-up (2026-11-29)

A fresh source probe separates successful construction from actual execution.
The original float0.5 and symbolic-value vectors fail bit validation;zero-width
vectors fail final dtype consistency;symbolic-width vectors refuse decomposition
and tensor simulation. NumPy boolean vectors, however, both decompose and
contract successfully. The native private wrapper now normalizes np.bool_ to a
built-in integer through the existing basis loader, just as for Python booleans
and NumPy integral scalars. No Core or loader contract is widened.

Both boolean values match the canonical integer Program exactly and the original
closed X tensor equals one. The native closed physical graph emits two X gates,
restores its owned bit and preserves a complex spectator superposition through
ordinary append. There is one deterministic branch,zero measurement/private
scratch,and no hidden phase adjustment. The source closed QEC model reports
three Cliffords,which is separate from the two emitted X instructions. Original
bra-to-Cirq conversion is not asserted as a supported source physical stream.

The joint regression passes 359 source/native cases. The helper remains open
as Q-0898 for constructor-only symbolic/width profiles and their logical graph
representation;successful physical execution is not inferred from constructor
acceptance. The exact source outcomes are recorded in
'g2-vector-source-execution-intake-20261129.json'. No frozen reference is edited.

Final shared-consumer regression passes 897 cases, including three local
integration files. Strict typing passes seven implementation/example/test files;
Black/Ruff, both team scopes, architecture, multi-level IR and protected API
baseline pass. All twelve reference blobs and real Qualtran0.7.0/Kickmix0.1
Simulator availability are verified. Dependency diagnostics remain identical to
b54d5be4d:576findings in367files,with no added findings or checker waiver.

## Approved value-bearing logical declarations — 2026-12-01

Proposal 133 is explicitly approved. Core now retains a BasisVectorDescriptor
on bodyless scalar quantum val functions, with exact owned value and state/effect
direction. Unannotated FunctionRecord hashing preserves the previous contract.
Compiler integer basis construction retains floating/symbolic values and
empty/symbolic widths as logical declarations. Classical vector wrappers retain
those values element by element; NumPy integer/boolean normalization remains.
Concrete integer execution continues through the existing loader.

Exact declaration adjoints flip ports and direction together. Graph copies retain
the descriptor. Component-library export reconstructs val/bitsize arguments from
the descriptor and rejects an incompatible constructor identity. Library round
trips compare actual producer/consumer connections because independent call
scheduling can differ. Physical lowering retains the missing-body diagnostic.
No declaration implies reset, preparation, release or numerical execution.

The current five-file concentrated regression passes 83 cases, including the
existing full measured Add branch consumer and normal append execution. Core and
existing vector regression passes 87 cases. Strict typing covers nine Compiler
and test files and four Core/test files. These are scoped receipts; Q-0898 stays
open pending complete review of descriptor consumers, symbolic/empty graph export
and the remaining source-defined constructor domains. No parent is accepted by
this partial implementation receipt. Declarations emit zero primitives and own
no executable workspace; existing primitive and source model evidence stays
separate. Frozen reference sources remain unchanged.

## Constructor boundary and descriptor transport receipt — 2026-12-01

Core 9e0b13346 validates concrete int/float ranges using the original constructor
boundary and explicitly rejects logical descriptors in native physical JSON.
Compiler 7357cfbbd retains SymPy widths, including constant SymPy integers, as
logical declarations. NumPy float16/32/64 normalize exactly to owned Python
floats. Extended-precision NumPy scalars retain explicit unsupported admission.

The restored existing reference environment executed 138 concentrated cases,
including unchanged-source comparisons, complete complex execution and cleanup
regressions. After expanding serialized transport to empty width, symbolic value
and symbolic width, all 82 targeted cases passed with no skips. Strict mypy
passed all seven changed Python files under the repository configuration.
Black, Ruff, integration scope, architecture, multi-level IR, API baseline and
diff checks passed. No reference source was modified or dependency installed.
Declarations emit zero primitives and own no physical work. Existing primitive
counts and upstream model estimates remain separate and unchanged.

The original component-library codec drops Symbol assumptions. Serialized tests
use source-representable symbols and retain that codec boundary explicitly.
Q-0898 stays open. Remaining review includes one-bit numeric float execution,
constant SymPy constructor values through basis factories, and complete consumer
coverage. Current evidence establishes constructor and graph transport behavior,
not those remaining executable domains.

## Numeric decomposition admission receipt — 2026-12-01

Compiler c88dc20d6 closes two executable admission differences observed directly
in unchanged IntState/IntEffect decompositions. A concrete one-bit width accepts
numeric zero/one floats and SymPy integers. Those values now use the existing
exact integer loader. Multi-bit constant SymPy values retain logical declarations;
the basis factory no longer silently converts them to executable Python integers.
Both directions are tested. Complex imaginary amplitude, emitted X instructions,
output ownership and clean release agree with the canonical loader. There are no
measurements, private work or extra primitives. Model Clifford units remain a
separate upstream estimate from the emitted zero/one X instructions.

The seven-file concentrated regression passes 150 cases without skips in4.74s.
Strict mypy passes all four modified files. Black/Ruff, Compiler scope,
architecture, IR, API and diff checks pass. The preceding constructor receipt's
one-bit and constant-value follow-up is superseded by this implementation.
Q-0898 remains open for the complete consumer and constructor metadata audit.
In particular, original SymPy Integer(1) bitsize refuses decomposition although
its source signature is QBit; a QBit signature alone cannot retain that original
constructor distinction. This remaining graph-export boundary requires review.
No reference source is changed.

## Descriptor consumer audit — 2026-12-01

| Consumer | Current ownership and disposition |
| --- | --- |
| Core verification and hashing | Descriptor validation is centralized in register_verifier; FunctionRecord includes it in identity and retains the prior descriptor-free hash. |
| Component copy, namespace and reachable closure | Existing dataclass replacements preserve child definitions and the descriptor; no field-by-field reconstruction drops it. |
| Exact adjoint | component_adjoint reverses port direction and descriptor state together, preserving the value. |
| Component library export | _basis_declaration reconstructs val and inferred bitsize and checks constructor identity. Original separate bitsize is the Proposal134 gap. |
| Physical register binding | Missing bodies are rejected before physical allocation or gate emission. |
| Physical JSON | Explicitly rejects logical basis declarations instead of serializing incomplete records. |
| Tensor-node graph wiring | Passes the actual FunctionRecord to the explicit numerical supplier. The graph owner neither invents a body nor interprets the descriptor as reset/projection. |
| Basis numerical suppliers | Existing Simulation integer/bit encoders own numerical admission. Logical declarations require an explicit supplier and do not imply executable support. |

The remaining source-constructor distinction is concrete storage QBit versus
original SymPy Integer(1) bitsize. Proposal134 records its exact Core/Compiler
boundary and awaits approval. No implementation of that contract is included.
Current published head d2eed4dac was independently verified on PR1084, including
its updated batch receipt. Global dependency output is514findings and remains
failing; prior513receipts are historical. Complete graph closure and acceptance
remain unclaimed while the constructor-width gap exists.
