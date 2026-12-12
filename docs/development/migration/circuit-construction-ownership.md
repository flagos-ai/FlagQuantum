# Circuit construction ownership

Before implementation: preserve the public Circuit class, signatures, object
identity and execution conveniences at flagquantum.circuit. The approved final
plan explicitly permits delegation of construction implementations without
moving the protected class. Move instruction construction, parameter merging,
qubit validation and channel materialization from Circuit.gate into
compiler/construction/circuit.py. The public method keeps mutation and execution
cache invalidation; the compiler implementation returns the exact Instruction.
No Runtime/Simulation dependencies, new public abstractions, duplicate class,
contract edits or new compatibility layers. Existing fq.Circuit and historical
flagquantum.circuit.Circuit are protected public identities, not internal debt.

This is a construction ownership extraction, not completion of composition,
parameter binding, DynamicCircuit or the full final structure. Replay native
construction/channel/reset behavior and frozen API, architecture and vocabulary.

Qualification: initial335-case replay332passed with3sandbox loopback failures.
The three exact single-rank distributed tests then passed with local networking
permission. API, architecture and vocabulary gates pass. Extracted instruction
construction AST equals original gate body after only self.n_qubits argument
extraction; no arithmetic, rejection text or schema behavior changed. RuffBlack
and diffcheck pass. This slice is local only pending broader construction work
and publication; it does not complete the approved final structure.

Before parameter ownership extraction: move instruction parameter enumeration
and immutable instruction binding into the same construction/circuit owner.
Root public properties/methods delegate and retain type(self) construction,
subclass behavior and configuration. Preserve parameter recursion semantics,
Instruction fields, matrix/metadata identities and gradient connectivity.

Before dynamic extraction: retain one public DynamicCircuit class at the root
dynamic entry, delegating pure instruction construction to compiler/construction/
dynamic.py. Runtime internal consumers import the root public class directly,
not Compiler. Preserve historical class __module__ and runtime.dynamic.circuit
public locator for existing pickle identity; the old file becomes a named-class
public compatibility binding only, with no private helper reexports. Basis:
previous production class module, protected public dynamic-circuit-v1 contract
and existing serialized class locator. Owner integration; remove only through
explicit API/serialization migration, not this internal cleanup. No duplicate
class and no runtime Compiler import exemptions. Move the exact clause helper
and instruction construction; preserve all validation ordering and metadata.

Before source identity registration: record DynamicCircuit source relocation
from historical runtime module to root public frontend, with only the class
retained in historical compatibility. Record the private clause parser as a
partial move with retired reexport, so no private forwarding is reintroduced.
All original source identities remain attributable without modifying contracts.

CI distributed shards failed PF00 diagnostic attribution: frontend paths moved
outside construction, but their C1 branch stayed nested under the construction
prefix guard. Before implementation, classify canonical frontends/python before
that guard, and use actual canonical frontend module names in parameterized
checks. Preserve all C1-C6 stage assertions and live worker receipt requirements.

Dynamic ownership qualification:90initial dynamic/parameter/channel cases pass
5.18s. Complete dynamic, hybrid-session, classical, relocation, public import
compatibility and dynamic API-contract replay473passed27.70s. Existing public
class identity and populated dynamic pickle/IR roundtrip pass. Clause parser
and conditional instruction ASTs match original after append separation.
APIarchitecturevocabulary gates pass, relocation0errors. Full PF00 contract
first replay failed sandbox sysctl/ps; privileged exact replay pending.

PF00 qualified environment replay80passed1failed11.54s: microsecond deadline
case returned measurement_failed once. Direct receipt subsequently reports
timeout and reaped group; exact failing test replay1passed1.14s. No assertion
change or claimed stable full pass; retain this transient for CI follow-up.
All19 canonical diagnostic stage cases passed including both moved frontends;
actual timing/memory/diagnostic worker evidence assertions passed in the80.
RuffBlack27filespass; final architecture/API/vocabulary and relocation passed.

Before static sequence ownership extraction: move the exact private input
embedding helper from root to construction/circuit, and instruction sequence
adjoint, placement and controlled expansion to existing construction/composition.
Public methods retain count/placement rejection, object creation and cache
mutation required by frozen source/behavior contracts. Preserve eager versus
lazy mutation: compose uses a generator so earlier valid instructions remain
appended if a later remapping fails, exactly as the current loop does. No
atomicity improvement or eagerly materialized compose sequence is authorized.

Initial composition replay584pass2fail110.78s: frozen consumer census requires
root Circuit directly call Core remap_qubits. Restore exact compose loop and
remove new placement helper, without contract/reader changes. Retain independent
adjoint/control sequence generation and embedded-state owner extraction. The
placement migration is not qualified by this slice.

Final retained-scope qualification: composition contract124passed60.88s after
restoring exact frozen remap consumer; guide/parameter/dynamic stable26passed
1.17s. The prior462semantic composition/adjoint/power/control cases passed
before that restore, and restored compose equals its already qualified HEAD
implementation. APIarchitecturevocabulary pass. Embedded state AST exact.
No frozen contract or census edits, no retained placement wrapper.
