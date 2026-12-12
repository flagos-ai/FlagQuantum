# Original Hubbard GQSP degree-127 ancillary boundary

## Stored dependency linkage, 2026-11-30

The original-parameter test now binds the Compiler Programs used by the actual
controlled GQSP graph. Both PREPARE directions match all 1024 source Always
columns, including nonzero logical temp. Positive reflection matches its full
512-column controlled operator. Positive SELECT and its explicit inverse match
all 131072 columns each through the phase-aware all-history certificate,
including private cleanup. These checks connect the stored dependencies to the
complete retained QPE coherent witness. Existing exact packed/mixed controls
and recursive operand comparisons are reused. Production decompositions and
separate primitive/model resource rows are unchanged. The source outer-Free
residual and the recorded finite witness scope remain explicit.

The complete original textbook-QPE test includes a decomposition regression for
`HamiltonianSimulationByGQSP` on the 2-by-2 Hubbard model, hopping and interaction
both one, time five and precision `1e-7`. This batch verifies that exact case and
its complete direct PREPARE, SELECT, controlled reflection and GQSP dependencies.
Reference: unmodified Qualtran v0.7.0 commit
`bcb17bb25360ed68ce3bc084645db3e929799389`.

## Result and source limitation

The existing native operation constructs successfully at the original parameters:
normalization 20, degree 127 and 255 signal rotations. A generic precision or
construction refusal is no longer the remaining issue. The original
`assert_valid_bloq_decomposition(TextbookQPE(...))` assertion also passes.

On a normalized complex superposition of three target basis states, with signal,
selection and all ancillary bits initially zero, the complete native and source
channels before the final original Free agree in absolute complex amplitudes.
Maximum discrepancy is below `1e-14`. However, the two outer PREPARE junk bits
have nonzero probability approximately **0.3289881219704**. The complete state
has norm one. Projection onto zero junk retains squared norm approximately
**0.6710118780290**; no normalization is applied to conceal that loss.

The original graph explicitly applies two clean Free bits after
PREPARE/GQSP/unprepare. Its Free tensor is a zero bra. Structural decomposition
validation therefore does not certify physical auxiliary cleanup or unitarity
of the resulting 17-bit root. This is a concrete counterexample at the original
parameters, rather than extrapolation from the earlier degree-one example.

Native `HubbardHamiltonianGQSP` retains the two outer junk bits explicitly.
They are logical output storage, not clean reusable workspace. Omitting them
is rejected. They cannot be silently supplied as supposedly restored QPE work,
discarded, reset or projected to make a 17-bit unitary callback. Neither original
source nor native algorithm is changed to repair the reference in this batch.
Q-0634 remains open for its complete native QPE integration obligations; this
counterexample records the exact source boundary rather than claiming success.

## Ownership and exact channel proof

This is `single_device_fast_path` scientific verification. Existing Algorithms
owns composition, Compiler owns instruction transformation, Ecosystem imports
original gates, and Runtime/Simulation retain execution ownership. No production
owner, public entry, constructor contract or serialization vocabulary changes.
The existing `circuit.append(op)` path is checked on the actual 28-bit operation.

Canonical logical order is signal, the eight named selection bits, eight target
bits, and two retained outer junk bits. All words are MSB-first. Two separate
reflection junk bits and seven clean workspace bits are restored between
children. Seven measurement slots are reused after each child's writes.

The proof uses actual emitted children, not a substituted Hamiltonian matrix:

- The complete 10-bit PREPARE and inverse operators are evaluated on all 1,024
  basis columns. Native and independently captured original Always(PREPARE)
  streams agree, including every complex phase and private-work cleanup.
- Native and original SELECT phased permutations match on all 65,536 logical
  inputs. Both native controlled polarities and both independently emitted
  directions are checked on all 131,072 inputs each. Inactive sectors are exact
  identities; all private work is zero.
- The shared all-history And certificate now also tracks monomial complex phases.
  Its former positive-permutation entry retains its positive-phase assertion.
  Actual dense primitive execution on every small basis input and both raw
  measurement outcomes independently validates Y, CY, diagonal phases, swaps,
  exact CSwap and the existing And/erase blocks. Unknown gates, conditional
  atoms and invalid erase predicates are refused.
- The complete source selection-only reflection is formed from the verified
  PREPARE operator. Its action on all clean-junk inputs restores reflection
  junk, with leakage amplitude below `3e-18`. Every controlled zero-mark column
  is checked from actual primitive instructions and every erase branch.
- All 255 emitted native signal rotation matrices match the actual original
  rotation matrices, with maximum discrepancy below `7e-16`. The source's actual
  509-operation boxed GQSP schedule determines all control polarities, operands
  and directions. Literal child concatenation matches the complete operation
  appended to a native DynamicCircuit.
- Composing these independently verified full complex channels produces the
  complete retained-junk state. This avoids allocating a dense 28-bit state
  vector while preserving coherence, phase, all work-zero proofs and every
  raw history. It is a test certificate, not a new execution backend.

Every original PREPARE, SELECT, GQSP, reflection, Free and textbook-QPE source
and relevant test blob used here is checked against the independent locked
manifest. Qualtran 0.7.0 and native Kickmix 0.1 Simulator are verified before
reference tests. Source code is not edited or replaced by the native reference.

## Resources and verification

Actual emitted instruction inventory, all-history measurement exponent, physical
storage and the original QEC model/peak are recorded separately in JUnit.
The actual body contains 258,411 emitted instructions, including 60,038 T/Tdag,
94,874 CX, 33,828 H, 7,880 measurements and 7,880 resets; the positive-scalar
child proof covers all `2^7880` histories without attempting floating-point
representation of each tiny unnormalized branch. The 17 source-visible bits,
two retained outer junk bits, two reflection junk bits and seven work bits total
28 physical bits. Zero junk projection is not counted as workspace cleanup.
The original five-child resource model remains a model, independently checked
against the native declared call graph. Its QEC estimate is 4,074 CSwap, 7,370
And, 23,136 Clifford, 2,805 rotations and 7,370 measurements, with peak 28.
The measured instruction inventory is not relabeled to equal these model units.

Receipts use `g2-hubbard-gqsp-full-degree-*20261125` in the reference workspace.
The concentrated regression additionally checks old positive-permutation users
in QROAM, QFT, compare/exchange, sorting and bounded increment. Original-source
regressions and the prior local integration evidence are reused; this batch
makes no whole-repository, GPU or performance claim. Pending proposals and
ReadTheDocs disposition remain unchanged.

Concentrated dependency and existing-certificate regression: 197 passed.
Independent Cirq 1.6 run: 27 passed. Complete changed-file strict typing,
Black/Ruff, Integration scope, language, links, architecture and IR/API checks
are recorded with the batch. A final focused run covers the additional full
source PREPARE inverse, controlled SELECT inverse columns and clean Free
assertions. The unchanged 720-diagnostic dependency baseline remains explicit.

## Stored retained-junk composition — 2026-11-30

The shared Compiler Hamiltonian component now supports explicit caller-owned
THRU junk storage. The prepare/processor/unprepare calls remain unchanged,
including Always wrappers. This mode omits the outer allocation and clean Free
while retaining every junk register, dtype, shape and original preparation order.
The caller initializes junk when required and receives its complete final state.
Nonzero junk inputs remain supported coherent sectors. The literal source
allocation/release path remains the default and carries its original promise.

A three-bit coherent counterexample verifies all eight complex operator columns
against independently constructed source gate recipes. Its final junk has
probability0.64 on one; a second call restores the whole initial vector. Both
modes emit identical physical gates, but only the literal mode emits the outer
allocation/free events. No measurement, reset or projection is inserted.

Actual positive/negative-time source GQSP components additionally compare all16
complex columns including nonzero junk input sectors. The zero-input/zero-output
junk block independently equals the original projected tensor. Existing nested
private work remains zero under the complete logical-operator check. These
checks cover small executable source contexts. The degree127 residual above
remains its independent full-size certificate; no large stored QPE acceptance
is inferred from the small contexts. Whole Q-0634 remains open.

Physical storage adds the explicit junk ports and removes their outer lifetime
events, with no added gates. Primitive inventories and original QEC models
remain separate. This internal Compiler composition reuses existing Program
registers and introduces no Core opcode or public export.

This batch passes24 component/control cases,54 Hamiltonian/full-degree/QPE
regressions and84 focused register integration cases. Strict typing covers both
changed Python files. Black,Ruff,Compiler scope,architecture,IR/API and
whitespace checks pass. The full degree127 source residual is reproduced.

## Stored retained-unitary QPE composition

The shared Compiler composition now provides an exact retained Hamiltonian
processor pair. Both directions expose the same caller-owned junk. Its inverse
reverses the stored Always(PREPARE), processor, Always(unprepare) calls using
explicit child pairs. Repeated powers reuse the retained storage between calls.

The fixture-specific original Hamiltonian at time 0.15 and precision 0.05 is
composed into one- and two-bit QPE. The complete complex isometry includes all
16 target inputs, including nonzero retained junk. Its reference is an independent
Cirq composition of original PREPARE and GQSP tensors, controlled repeated
unitaries, rectangular preparation and inverse QFT. Native binding and execution
continue after original SDK imports are disabled. Exact erasure restores a
complex coherent input, phase storage and all private scratch. The one-bit
round trip has eight measurements and all 256 histories are enumerated. The
two-bit case has 26 measurements, uses the existing all-history erase certificate
and verifies both uniform histories numerically. Native DynamicCircuit trajectory
execution and ordinary circuit.append(op) construction are covered separately.

JUnit records forward and round-trip primitive inventories, physical wires and
measurement exponents separately from the source power-call model (1 or 1,2).
The fixture-specific Select supplies no QEC cost owner, so that model is recorded
as unavailable. No estimate is substituted for measured gates.

This closes the retained-unitary pair and small stored GQSP/QPE composition
boundary. Q-0634 remains open for the actual degree-127 Hubbard stored QPE graph
and its full dependency ownership. The source clean-Free defect above remains
explicit. Q-0631 large factories remain a separate open parent.

## Degree-127 controlled stored graph and exact inverse

The shared controlled GQSP owner now accepts exact forward/inverse pairs for
its source-selected child calls. It preserves the forward schedule and derives
the inverse by reversing typed calls. The owner never reverses measurement
instructions to infer an erasure implementation.

At the original Hubbard parameters, both controlled processor directions match
the unmodified source recursively through named operands, rotation parameters,
control recipes and measurement-owning descendants. Each retained Hamiltonian
direction binds to 20 logical bits, 30 physical bits and 265,907 instructions.
The complete primitive inventory agrees between the two directions. The exact
controlled inverse is additionally verified as a full complex matrix against
the source adjoint on the small fixture.

The original three-bit QPE graph now constructs and physically binds using these
actual native child definitions. It retains 19 target bits, including two outer
junk bits, and uses 32 physical bits. Actual counts are verified to equal seven
controlled evolutions plus rectangular preparation and the inverse QFT. JUnit
keeps that primitive inventory separate from the source power-call model 1,2,4.
The existing degree-127 full-channel/source-Free counterexample and its detailed
child proofs are rerun in the same concentrated regression.

The large QPE graph has not yet received a complete coherent channel certificate
across its seven retained evolutions and Fourier transform. Q-0634 therefore
remains open. Structural and physical binding evidence alone does not certify
its complete state or restore the source's defective clean-Free contract.

## Complete retained three-bit QPE channel witness

The degree-127 full-channel test now composes the verified native and source
PREPARE, SELECT, reflection and all 255 signal-rotation channels across seven
complete retained evolutions. Reversed-MSB phase controls with powers 1,2,4
produce U**k in phase sector k. All eight sectors are retained coherently through
the actual native three-bit inverse QFT, whose complete operator is compared
independently with Cirq. The normalized complex input is the same three-term
superposition used by the original degree-127 cleanup counterexample.

The complete output agrees with the independently composed source channels,
with maximum complex error about 1.97e-14 in the first run. Every sector is then
recovered with its exact inverse powers. Applying the inverse rectangular window
checks final phase-zero storage and restoration of the entire input, including
retained junk. Full private-work and measurement-history proofs for each child
are reused from the preceding checks. No extra clean-Free or zero projection is
inserted between evolutions.

This is a child-channel composition witness on a specified coherent input, plus
full child operators and structural power ownership. It does not execute the
entire 32-wire primitive stream as a dense statevector or exhaust all 2**19
logical target inputs. The stored controlled graph, both inverse directions,
physical binding and exact primitive-count closure remain independently checked
in test_controlled_hamiltonian_gqsp_source.py. Further review must connect each
controlled dependency channel to this complete witness before whole Q-0634
acceptance. The original nonzero clean-Free counterexample remains unchanged.

The controlled stored-graph review additionally evaluates every one of its 255
controlled SU2 rotations in each direction as a full complex two-bit operator
against the matched original child. The entire graph is validated first. Each
rotation then uses its complete dependency closure to avoid repeatedly verifying
unrelated definitions. All scalar phases and inverse parameters remain visible.
