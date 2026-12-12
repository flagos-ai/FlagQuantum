# RSA modular exponentiation

The locked reference is Qualtran v0.7.0,
`bcb17bb25360ed68ce3bc084645db3e929799389`. This batch covers
`qualtran/bloqs/cryptography/rsa/rsa_mod_exp.py`,
`rsa_mod_exp_test.py` and `factoring-via-modexp.ipynb`.

## Binding and reference comparison

The native declaration preserves the big-endian through exponent, fresh
right-side result word, source initializer and symbolic child counts.
The circuit prepares 1 on the low bit of the initially clean result.
It visits exponent wires from low to high significance, using the
same squared constants, including repeated constants of value 1.
Every child keeps the same physical result binding and cleans the
shared work. The native factory also matches the source symbolic
expression and the seeded concrete rejection sampling.

Three complete gate comparisons bind the actual locked child Soquets
in their original order. They cover moduli 3, 15 and 6, each with
permuted physical wires, locally assigned measurement slots and
full primitive comparison of initialization, controlled multiply,
inverse accumulation and exchange. The channel certificate covers
all 32 basis exponents across the three cases and every balanced
measurement-erasure history in each circuit. Two independent full
sparse runs per case check complex amplitudes and all clean work.

| Base, modulus, exponent bits, result bits | Native emitted | Source model |
|---|---|---|
| 2, 3, 3, 2 | 618 T/T†, 144 measurements, 18 wires | 144 AND, 6 CSwap, 144 measurements, peak 18 wires |
| 4, 15, 4, 4 | 2,928 T/T†, 704 measurements, 27 wires | 704 AND, 16 CSwap, 704 measurements, peak 27 wires |
| 5, 6, 3, 3 | 1,287 T/T†, 306 measurements, 22 wires | 306 AND, 9 CSwap, 306 measurements, peak 22 wires |

The native exact exchange stream uses seven T/T† per controlled swap.
The source default T estimate discounts that leaf. The per-stage
comparison includes its underlying gates and feedback.

## Source boundary and test disposition

For modulus 8 the factoring factory produces three result bits. The
source high-level callback computes the value, and the lowered source
fails because a modular-add constant cannot fit. The native executable
binding rejects that configuration at admission. The user can supply an
explicit result width that accommodates the modulus. A zero-width
exponent has a mathematical result of 1 on the admitted domain. The
native binding emits only that initializer; the source composite
classical simulator fails in its empty-bit conversion.

The native callback matches the original 100 seeded factory cases.
The full frozen test file reports 14 passes, five source skips and one
expected failure. The frozen 18-cell tutorial passed in an independent
source kernel. The [native tutorial](../../examples/notebooks/register_factoring_via_modexp.ipynb)
repeats the twenty values of (8^emod 221), determines period 8,
recovers factors 13 and 17, and binds a small modular exponentiation
circuit. Its six code cells and two SVGs passed in a separate native
kernel. Q-0469 and Q-0472 close. Q-0471 retains the recorded source
boundary and the unverified full-width demonstration stream.


## Shared Program constructor and dependency closure

The source implementation blob is
`280bc11da4d7a5adef3382989b6e9bfed95a83ff`, also pinned in the original inventory.
`compiler/registers/modular/modular_exponentiation_component.py` now owns the
source-ordered typed root. Its exact constructor key is registered by
`compiler/formats/legacy_modular_exponentiation_factories.py` without an upstream
runtime dependency. The existing component tutorial delegates to this owner;
five complete published tutorial Programs remain exactly equal, including the
1024-bit logical example and empty exponent.

| Complete source member group | Native owner and disposition |
| --- | --- |
| Class fields, coprimality, signature | Existing Algorithms value object; exact Compiler constructor validates metadata and preserves exponent THRU / x RIGHT |
| make_for_shor | Existing seeded and symbolic Algorithms factory; original hundred-case evidence reused |
| _CtrlModMul, build_composite_bloq | Shared typed Program, original IntState(1), Split, reverse MSB-index traversal, every repeated squared multiplier, Join |
| build_call_graph, _K, _generalize_k | Existing source declarations and RSA generalized multiplier model; measured primitives remain separate |
| on_classical_vals, wire_symbol | Existing Algorithms callback, original label and generic register diagrams |
| Three examples and DocSpec | Actual source constructors and wire round-trips inspected; ordinary eight-bit result has a full native body, symbolic example remains a declaration, 2048-bit result remains a logical diagram witness |

Executable graphs import the already certified controlled modular multiplication
Programs. The result is a fresh logical word transferred to the caller, not
private work that should return zero. Every multiplication lease closes. The
teaching consumer explicitly requests one-level multiplier declarations, which
continue to refuse physical binding. It does not claim those declarations are
identities or that a large graph was physically executed.

The numerical `make_on` entry now delegates to the shared ModExp Program.
An explicit private classical-scratch pass follows ordinary fresh-SSA binding,
retaining the existing workspace and caller-slot budgets. The former flat
multiplier traversal is removed from this consumer. The default Program binder
and its fresh classical output contract are unchanged.

The new constructor checks depth-zero, one and two libraries against original
root calls, named operands and exact child primitives/feedback on moduli three,
six and fifteen, including repeated multiplier one and zero exponent. Primitive
reference comparisons bind each original multiplier's lifetime separately;
root Soquet connections are independently compared. No source reference is
patched and measurement bodies are not reversed as matrices.

Complete valid-input columns pass the existing all-history And-channel
certificate. Explicit raw histories preserve absolute complex amplitudes for
one exponent bit; larger histories verify each conditional half-probability
and use normalized sparse execution together with the certificate, avoiding
numerical underflow. All private work is zero and the logical result remains
owned. The exact primitive/model resource scan also checks live peak from
allocation events, rather than pool capacity. Unknown constructor fields,
wrong signature, noncoprime inputs and the original full-ring loader boundary
remain explicit rejections. The original empty-exponent classical conversion
failure is retained separately from its successful physical initializer.

Generic ModExp Adjoint now reconstructs the exact typed inverse through scoped
constructor recipes. The comparator, controlled modular add, constant load,
scaled traversal and modular multiply owners all reverse logical calls using
explicit specialized adjoints. And erasure is regenerated from those calls;
measured primitive bodies are not reversed. The comparator uses its literal
reverse, even though its mathematical operator is self-adjoint, because the
source inverse has a different private allocation and primitive order.

The source signed comparator inverse fails during decomposition with a
SignExtend/SignTruncate port-name mismatch in both control polarities. The new
native inverse refuses that same boundary explicitly. Unsigned and Montgomery
inverses and both modular control polarities retain literal source gate proofs.
Forward signed comparison remains unchanged. The ModExp inverse consumes x
only on the prepared image and returns the exponent; it is an adjoint isometry,
not an assertion of clean release for arbitrary result inputs.

Q-0471 remains open for the original full-width physical demonstration. The
numerical binding migration is implemented separately below; source constructors
and logical diagrams do not substitute for full-width physical evidence. No Core schema, backend selection, G3
or automatic PR merge is part of this batch.


## Current Program and source model scan

These are the Program route's actual counts. Both directions with one exponent
bit give the same row, with reversed source calls and different ownership of x.
Source default T estimates use four T per CSwap; the explicit seven-T setting
matches the unmodified source's literal exact swap circuit. They are distinct
cost settings, not a changed reference.

| Base/modulus, exponent/result bits | Direction | Actual T/Tdag | Actual CX | Actual measurements | Live peak | Source default T estimate | Source T with exact swap cost seven |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2/3, 0/2 | forward or inverse | 0 | 0 | 0 | 2 | 0 | 0 |
| 2/3, 1/2 | forward or inverse | 206 | 524 | 48 | 16 | 200 | 206 |
| 2/3, 3/2 | forward | 618 | 1572 | 144 | 18 | 600 | 618 |
| 5/6, 2/3 | forward | 858 | 2268 | 204 | 21 | 840 | 858 |
| 4/15, 2/4 | forward | 1464 | 4016 | 352 | 25 | 1440 | 1464 |
| 2/3, 2/2 | inverse | 412 | 1048 | 96 | 17 | 400 | 412 |

The zero-exponent row emits one X for the original basis ket/effect. Actual
live peaks equal the source QubitCount model in all eight scanned cases.
Ordinary native append executes both local strategies with noncontinuous
bindings, an entangled borrowed spectator, a minimal clean pool, copied Programs
and lowered JSON round-trips. Complete returned states preserve private zero
work. Independent original tensor contraction also matches unnormalized complex
amplitudes in three raw one-bit histories.

A direct binding intake found 1155 instructions in both the old explicit
numerical path and new Program path for base two, modulus three and one exponent
bit. Primitive inventories agree. The old path reuses four caller slots; the
Program uses 48 measurement SSA slots and a different private wire order, first
visible at instruction 41. No identity of the complete binding streams is
claimed. This is concrete evidence for the next allocation/binding adapter,
not a reason to alter the original source or add arithmetic gates.

## Numerical binding replacement

The existing numerical entry keeps its public signature, validation, MSB-first
operands, exact workspace requirements and `circuit.append(op)` protocol. It now
binds the shared typed Program and assigns its private measurement SSA values to
the caller's existing scratch slots. Private quantum leases use the authoritative
register workspace allocator. The scratch pass adds no gates and changes no
quantum operands, parameters, output aliases or lease events. Exported classical
values cannot be recycled. No Core contract or serialized vocabulary changes.

The old and shared schedules have equal primitive inventories, but are not
related by a single global wire permutation: independent work operations can
appear in a different order, and lease reuse changes physical identities. The
old schedule first differs in work placement at instruction 41 and gate order at
instruction 77 in the two-bit example. These differences are recorded rather
than hidden by a gate multiset comparison. Actual numerical instructions are
compared in order with untouched source child generators, using the new concrete
allocation lifetimes and caller feedback slots; original root Soquet edges are
checked independently. The previous hand-coded old-layout reference is removed.

Tests exercise repeated multiplier one, reversed physical bindings, all input
columns and the compositional every-history certificate, complex sparse states,
empty exponents, source tensor amplitudes and minimal work. The source-free
replacement test disables the former flat emitter and executes both native
strategies with an entangled spectator. Caller slots are the only destinations;
their values remain the latest assignments in the emitted schedule. This does
not promise equality to the old schedule's internal scratch identities or raw
measurement histories. The full 2048-bit physical graph remains unverified.

The replacement batch passes 56 concentrated cases in Cirq 1.7.0, three new
native/replacement/tensor cases and 18 affected full ordered source-stream cases
in Cirq 1.6.1. It also passes 145 local integration cases, strict typing of six
Python files, Black/Ruff, owner scope, language/links, architecture, IR and API
checks. Existing exact inverse dependency evidence is reused. The one-bit
numerical entry emits 1155 instructions, including 206 T/Tdag, 524 CX and 48
measurements on 16 wires using exactly four caller slots. Its source default
T estimate remains 200; explicitly pricing the exact swap at seven gives 206.
Zero exponent emits one X on two result wires with no measurement or scratch.

## Repeated component construction and bounded graph profile

Component import now has an explicit builder-owned operation returning the local
callee name without consuming handles or emitting a call. Ordinary call_program
still performs exactly import followed by call_dict. Scaled modular addition
imports a distinct reduced constant once inside each builder, while retaining
every original per-bit compute/add/erase operation and explicit inverse pair.
The mapping expires with the construction; there is no persistent cache or new
function registry. This removes repeated construction and validation, not gates.

Eleven complete Programs are unchanged from published 4551a7e11: eight scale
cases include zero, positive, negative and repeated residues, forward/inverse
and widths two/four/eight; three ModExp cases cover moduli three/fifteen and
widths two/four/eight. All eight scale cases also retain the complete bound
record, including instruction order, parameters, classical feedback, output
aliases and workspace events. Existing source and absolute-amplitude evidence
for these identical artifacts is reused. New explicit-import tests cover name
conflicts, failed imports, no-call ownership and every small coherent measurement
branch. The original import test file is retained unchanged.

The final affected regression passes 194 cases in Cirq 1.7 and 117 cases in
Cirq 1.6. Local integration passes 145 cases; the source/environment lock passes
separately. Three changed Python files pass strict typing, format, lint, owner
scope, language/links, architecture, IR and API checks. The earlier run before
restoring the existing test file is archived and is not the final regression.

The stored graph profile for exponent three, base four and modulus fifteen is:

| Result bits | Definitions | Unique structural bodies | Stored operations | Observed process RSS peak |
| --- | ---: | ---: | ---: | ---: |
| 16 | 3866 | 97 | 35770 | 259817472 bytes |
| 64 | 3866 | 97 | 106330 | 253837312 bytes |
| 256 | 3866 | 97 | 388570 | 445366272 bytes |

Structural fingerprints normalize private function and recursive call names;
all other fields remain present. These are observations of existing graph
representation, not physical primitive counts, source cost models, a benchmark
speedup claim or evidence of full-width execution. The first 2048-bit attempt
reached its 90-second observation limit with peak observed RSS 632569856 bytes;
it was terminated and reaped. A separate extended-budget attempt is recorded
independently. No complete 2048-bit graph or literal physical stream is claimed.
The next work must distinguish stored graph completion, physical stream
expansion and numerical simulation instead of treating them as one result.

## Reuse controlled addition within one scaled construction, 2026-12-01

The constant owner now separates its source ket/add/effect composition from constructing the common controlled modular-add body. Scaled addition constructs that immutable body once per invocation and its exact inverse once when needed. Each constant retains its original complete Program and independent state/effect lifetime. There is no persistent cache. Ten forward/inverse Programs at widths 2, 4 and 8 equal published 6403bde52 field for field; eight width-2/4 full bindings also equal, including instructions, feedback and allocation events. Existing source phase/channel/cleanup and separate primitive/model evidence therefore remains applicable.

The complete affected four-file regression passes 146 cases with 12 existing warnings. Cirq 1.6 source/component and construction regression passes 95 cases. Local integration passes 154 cases. Strict three-file typing, Black/Ruff, Compiler scope, architecture, IR/API and whitespace pass. Eight explicit construction tests verify one dependency per direction and invocation-scoped lifetime. Single local width-4 negative-scale samples changed from 0.577 to 0.339 seconds forward and 3.709 to 2.077 seconds inverse; these are concurrent local observations rather than performance certification. No primitive or source cost changes occur. The full 2048-bit physical demonstration remains open. An initial integration command selected a nonexistent file and collected zero tests; its output is excluded, and the actual three-file 154-case integration run is retained separately.

## Immutable leaf-block sharing during namespace remapping, 2026-12-01

The shared namespace owner now retains an immutable BlockRecord when it contains no function reference. Blocks with calls retain the full original name remapping. Function names, function order, SSA identities, literals, feedback, register metadata, external exclusions and serialized values remain equal. No global pool, new IR representation or dependency registry is introduced.

Six width-2/4/8 modular exponentiation forward/inverse records and full physical bindings equal published 152b17ed2. The inverse binding explicitly transfers ownership of its consumed result input. The initial observer used a default entry, then omitted input widths/ownership; those observer failures do not certify execution. The corrected complete comparison passes. Both SDK profiles pass the complete38-case namespace/import/traversal group. Another211 affected adjoint, modular and local integration cases pass. Strict2, Black/Ruff, Compiler scope, architecture, IR/API and whitespace pass. Existing original gate order, complex state, measurement branch, work cleanup and distinct primitive/model evidence is reused for equal Programs.

Independent256-bit three-exponent-bit processes retain3866definitions and388570logical operations. Actual BlockRecord objects fall from3866to1826. Observed peak process RSS is323469312bytes before and281280512bytes after. Single local construction times are33.570and35.112seconds respectively. This is a memory observation, not a timing improvement or full-width physical certificate. The2048-bit graph and full primitive stream remain open.

## Allocation diagnosis and rejected block pool, 2026-12-01

The published leaf-sharing commit 4fe70978f was independently verified at the GitHub branch ref after transport failures. SSH has no usable key. A bounded HTTP/1.1 push reported a low-speed disconnect, although the subsequent ref read confirmed the original commit arrived.

A width-16 allocation trace retained 39,205,827 traced bytes across 3,866 definitions. The largest non-import allocation sites include dataclass replacements, builder SSA identities, namespace names and word rebindings. A separate width-64 sample contains 106,330 logical operations, 62,518 operation objects and 47,028 distinct operation values. Logical occurrence counts and object storage counts describe different quantities.

An invocation-local equal-Block pool was tested and removed. On independent width-256 processes, the published baseline used 281,018,368 peak RSS bytes and 33.6099 seconds. The pool used 283,721,728 bytes and 36.1535 seconds despite reducing actual Blocks from 1,826 to 1,158. Both Programs retained 3,866 definitions and 388,570 logical operation occurrences. The pool passed six complete forward/inverse Program and binding comparisons, 188 affected regression cases, 34 Cirq 1.6 cases and strict typing, format, ownership, architecture and IR/API checks. These checks do not justify retaining a memory optimization whose measured peak increased. The production files and test additions were restored to 4fe70978f.

Receipts are g2-graph-allocations-20261201.log, g2-operation-sharing-probe-20261201.log and g2-block-pool-{profile,equality,regression,cirq16,quality}-20261201.log in the reference evidence directory. The initial deeper allocation trace was manually stopped due to instrumentation overhead. The smaller trace completed with a 90-second subprocess bound. The 2048-bit physical graph and stream remain open. No source gate decomposition or primitive/model accounting changed.

## Reuse multiplication forward bodies for exact adjoint pairs, 2026-12-01

The multiplication owner now retains the scale, inverse-scale clear and exact swap Programs built for its forward composition. Its exact-adjoint pairing reuses those same immutable Programs rather than constructing their forward bodies again. Validation, allocation, scale/clear order, inverse-scale representative and failure timing remain in their original positions. Inverse components still follow their original builders. The lifetime is confined to this invocation.

Six width-2/4/8 forward and inverse complete Programs equal published a3b42ef3e. Four width-2/4 full physical bindings equal, including instructions, measurement feedback and allocation events. The width-8 comparison covers the complete Program, with physical evidence reused from equal accepted bodies. The complete affected regression passes198cases and the Cirq1.6 group passes44cases. Strict2, Black/Ruff, scope, architecture, IR/API and whitespace pass. Two construction regression cases verify each scale is built once per direction and rebuilt on the next invocation. Source primitive counts and model estimates are unchanged. Existing complex-phase, measurement-branch and cleanup certificates apply to the equal Programs.

Separate local width-8 inverse processes retain9871definitions. Observed construction changes from9.374357to8.865838seconds and peak RSS from261947392to253198336bytes. These single local observations do not certify2048-bit execution. Receipts are g2-mul-reuse-{equality,regression,cirq16,quality,timing}-20261201.log. The full-width physical graph and stream remain open.

## Share modular addition dependencies across multiplication scales, 2026-12-01

The scaled-addition owner exposes a private composition helper accepting direction-indexed modular-add bodies owned by one multiplication invocation. The existing scaled-addition entry retains its signature and creates independent bodies on every invocation. Multiplication shares the same width/modulus body lazily across scale, clear and their exact inverses. The original validation and first-use construction positions remain intact. Registers, MSB order, logical calls and workspace ownership remain equal to the published source-aligned Programs.

Six complete width-2/4/8 forward and inverse Programs equal a138ca5c2 using both published owners loaded unchanged. Four width-2/4 physical bindings equal, including instructions, feedback and allocation events. The affected complete group passes228cases, Cirq1.6 passes74cases, strict4 and format/scope/architecture/IR/API checks pass. Construction tests verify one modular-add body per direction across both scales and fresh construction in the next invocation. Existing original phase, branch, cleanup and separate primitive/model certificates are reused through complete Program equality.

Single local width-8 inverse observations change from9.965906to9.006286seconds and256917504to272957440RSS bytes, retaining9871definitions. Width-256 forward observations change from16.133540to13.749355seconds and254902272to265961472RSS bytes, retaining1931definitions. This is a construction-time improvement with increased observed peak memory. It does not resolve the2048-bit memory boundary. Receipts are g2-shared-add-{baseline-equality,regression,cirq16,quality,timing,forward-profile}-20261201.log. The full physical graph and stream remain open.

## Share modular-add construction across exponentiation multipliers, 2026-12-01

The multiplication implementation now accepts invocation-owned direction-indexed
addition bodies through a private helper. Its existing public entry retains the
same signature and independent invocation lifetime. ModExp supplies one mapping
to all distinct multiplier constructions and their exact inverses. Laziness
preserves original validation and first-use order. Each stored definition,
namespace, operand, return value and call remains in its original position.
This reuses construction of immutable dependencies without deleting logical
source calls or changing physical primitive/model accounting.

A fresh width64 intake found 46,528 call occurrences and 46,528 distinct call
objects, so identity caching of existing calls cannot remove their storage.
No such cache was introduced. Separate width256 baseline/new processes retain
3,866 definitions. Construction observations are 31.806878 versus 32.552235
seconds and 273,760,256 versus 254,427,136 peak RSS bytes. Memory decreases in
this sample while construction time increases. These observations do not prove
performance equivalence or full2048-bit construction.

The complete five-file affected regression passes60cases with12existing
warnings. Strict typing passes five complete files. Black/Ruff,Compiler scope,
architecture,IR/API and whitespace checks pass. Construction tests verify one
addition body per direction across distinct multipliers and a fresh mapping on
the next invocation. Complete baseline Program/binding comparisons and the
Cirq1.6 replay are recorded in the accompanying receipts after completion.
Initial binding probes omitted the ModExp entry and explicit right-output
ownership. Corrected comparisons use the existing entry/output/input-ownership
contracts. Frozen source code and existing complex-phase,branch,clean-work and
separate actual/model certificates remain unchanged.

All six width2/4/8 forward/inverse Programs equal the unchanged published
baseline. All four width2/4 complete bindings also equal, including instructions,
measurement feedback, allocation events and returned ownership. Width8 physical
binding is not rerun by this comparison. Its accepted physical evidence is
reused through complete Program equality. Cirq1.6 construction/runtime replay
passes17cases. Receipts are g2-exp-add-reuse-{equality,regression,cirq16,quality,
profile,wide}-20261201.log in the reference environment. The final bounded wide
probe remains a separate construction certificate, with its outcome appended
when the process terminates.

The changed-code bounded2048-bit stored graph completes in236.603557seconds,
with780,959,744peakRSSbytes,3,866definitions and3,022,810stored operation
occurrences. It remains below the existing768MiB limit and completes before
the240second limit. This closes the previously incomplete stored-graph probe.
Complete physical-stream expansion and numerical execution remain separate
unverified obligations, so Q-0471 stays open. Fourteen baseline/current valid
and invalid construction outcomes also agree, including empty exponents,
invalid dimensions, noncoprime and full-ring cases. The dependency-policy scan
still records457findings. Disk inspection found178MiB free; deleting only the
ignored, regenerable local mypy cache recovered about63MiB. Other worktrees and
environments were retained.

## Complete local-binding allocation prepass, 2026-12-01

Local register binding previously walked every expanded call occurrence just to
sum clean and borrowed allocation capacity before the physical binder ran.
It now computes the same sums in a nonrecursive dependency postorder, once per
reachable definition, adding a child's capacity for every original call.
Validation still precedes this private prepass. It retains the same conservative
cumulative allocation bound, physical pool construction, call scheduling and
compaction. This does not yet replace cumulative capacity with peak liveness or
stream materialized instructions. Those remain separate scalability concerns.

The complete local-binding and affected graph/register/ModExp consumer group
passes63cases. Six width2/4 complete multiplication/ModExp bindings equal the
unchanged published local binder, including events, feedback and output ownership.
The full complex scalar carrier and ordinary append trajectory/batched tests
remain active. Strict typing passes both changed files, and Black/Ruff, Compiler
scope, architecture, IR/API and whitespace checks pass. Source primitive order
and model costs do not change. Clean/borrowed power20 and literal power5 tests
verify exact call multiplicity and capacity equality.

An isolated power20 observation stores23definitions and44operations. Its old
prepass visits6,291,454expanded operations in0.526363seconds. The new prepass
takes0.000025667seconds and both report3,145,728clean allocation bits. This is a
capacity-analysis observation, not quantum execution throughput. The initial
measurement script used a nonexistent RegisterType.width field; the corrected
probe uses num_qubits. The full2048 physical stream remains open.

Receipts use g2-allocation-capacity-{focused,regression,equality,quality,profile,
cirq16}-20261201.log in the reference environment. The previous complete2048
stored graph evidence is reused because this change does not alter its builder.

Cirq1.6 complete local/register/runtime replay passes27cases with2existing warnings.

## Scheduled local workspace capacity, 2026-12-01

Local physical binding now composes allocation/free lifetime summaries over the
same per-function physical schedule as the existing binder. Each summary retains
net live storage and its maximum prefix. Initial quantum input storage is counted
conservatively. Total live storage bounds either pool independently, capped by
that pool's original cumulative allocation bound. Free operations use physical
operand widths, never their dirty flag as a proxy for original pool ownership.
Measurement retirement is ignored conservatively. No workspace API changes.

The complete five-file local/register/graph/ModExp consumer regression passes
66 cases. Six full width2/4 multiplication and ModExp bindings equal published
4f41d49ec, including instructions, events and outputs. Mixed-pool joined frees
with either dirty flag, transferred outputs and input reuse pass. Cirq1.6 replay
passes30cases with2existing warnings. Strict typing passes2files; format, scope,
architecture, IR/API and whitespace checks pass.

The existing power20 capacity probe has23definitions and44stored operations.
Its cumulative bound is3,145,728clean bits; scheduled capacity is4clean bits,
including one conservative input bit. Analysis takes0.000898250seconds in this
observation. This measures capacity reservation, not primitive throughput or an
executed power20 circuit. The original literal sum takes0.494237875seconds.
Complete2048stored graph evidence is reused. Its full physical stream remains
open, including materialized instructions and overall resource limits.

Receipts are g2-live-capacity-{regression,equality,quality,profile,cirq16}-20261201.log.

## Consumed quantum SSA mappings, 2026-12-01

The finite call expander releases consumed qubit mappings in primitive and
call frames after ownership transfer. Classical, packed-register and scalar
mappings retain their existing behavior. Returned values retain exact indices.
Missing callees are resolved before their operands, preserving the existing
incremental missing-dependency diagnostic. No source graph or primitive changes.

Two complete ModExp expansions at widths2/4 equal published5b52b4f9f, including
4,864/17,538 operations and returned values. A nested4,096gate regression retains
one live mapping across the active frames instead of historical qubit versions.
The full seven-file consumer group passes292cases, including classical feedback,
register binding and incremental/deep call expansion. Cirq1.6 focused replay
passes64cases with1existing warning. Strict2 and all strict checks pass.
The first concentrated run exposed a changed diagnostic order, which was fixed
before acceptance. Initial quality invocation had a misspelled test path and then
encountered a temporary disk-full write; corrected final checks all pass.

Receipts use g2-ssa-release-{focused,equality,regression,quality,cirq16}-20261201.log.
This reduces invocation-map retention. Full physical instruction materialization
and complete2048physical stream remain open. No new parent acceptance.

## Dense physical-stream compaction, 2026-12-01

The local binder now returns its existing complete binding when the used physical
wire map is already the identity and the circuit width is already compact. This
avoids rebuilding every Instruction, output word and WorkspaceEvent for an
unchanged layout. Sparse wire maps still use the existing compaction path.
The test retains the actual binding object across an 8,192-instruction nested
call stream, so equality alone cannot conceal the old duplicate materialization.

Complete width-2/4 ModExp bindings equal the published dd18638be owner, including
1,155/4,217 instructions and 155/467 workspace events respectively. The complete
seven-file consumer regression passes 293 cases. Independent Cirq1.6 replay
passes 35 cases with one existing warning. Strict typing passes both changed
Python files, and Black/Ruff, Compiler scope, architecture, IR/API and whitespace
checks pass. An initial comparison used the wrong entry name and was corrected
to each Program root. An initial strict test referenced an implicit re-export;
the test now captures the explicit register-binding owner.

No source decomposition, feedback, allocation order, primitive histogram or model
estimate changes. Existing complex-state, raw branch and clean-work evidence is
reused through complete binding equality. This removes one avoidable full-stream
copy, but does not establish full 2,048-bit physical execution. Q-0471 remains
open. Receipts use g2-dense-stream-{focused,equality,regression,cirq16,strict,
black,ruff,architecture,ir,api}-20261201.log.

## Per-object stream reuse for sparse physical compaction, 2026-12-01

Physical compaction now preserves each existing Instruction and WorkspaceEvent
whose wire operands are unchanged. Only objects with remapped wires are copied.
The identity-map fast path remains intact. An 8-bit ModExp profile emits the same
48,169 instructions and 4,711 events with peak traced binding memory reduced from
36,631,572 to 21,042,858 bytes in paired local observations. Stored definitions,
composed primitive counts and all measurement/cleanup events are identical.

The complete seven-file regression passes 294 cases. Width-2/4 binding equality
remains exact at 1,155/4,217 instructions and 155/467 events. Strict typing,
Black/Ruff, Compiler scope, architecture, IR/API and whitespace checks pass.
A sparse-map test verifies unchanged objects are retained while remapped objects
are rebuilt, with the original binding left immutable. This is a physical-stream
memory reduction, not a gate-count or full-width execution claim. Q-0471 remains
open for the complete 2,048-bit stream.
