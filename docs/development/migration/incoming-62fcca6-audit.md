# Incoming #1084 increments through 62fcca6

Owner: Integration. This is a source intake audit, not integrated acceptance.

The two commits after `29b9d12422cfa227b6c294e06c6cd7885167ccbe` through
`0d32bd8522333f7ea6a4860d889a7bb876aea33e` change five files. All five
complete Git blobs were downloaded and independently verified against their
Git object identities. The subsequent commit
`62fcca6eb3c1daff0a8c83847b9b6db5642d8fd5` changes three documentation/test
files, likewise downloaded and independently hash-verified. Incoming tests
were not executed by this audit. The PR remains open and draft.

Physical register binding now drops consumed quantum SSA wire mappings after
emission, retaining successor mappings. This relies on verified single-consumer
quantum ownership; classical snapshots and workspace events keep their existing
lifetimes. The incoming 8192-rotation scenario compares the complete emitted
instruction tuple and returned wire, checks no workspace events, and observes
a maximum of two live map entries. Preserve this production delta together
with the connected Core/register/lowering family.

Hubbard walk capture adds an explicit `retain_signal_junk` option with its
default false. The opt-in path retains PREPARE junk as caller-owned signal
THRU registers and delegates to the existing qubitization context owner. It
must not be mistaken for evidence that the original private temporary is
always clean. Preserve the option, signature mapping, reflection owners and
ordinary/controlled directional pairs together with their tests.

The follow-up tests compare ordinary and positive-controlled native walks
with independent source forward execution on a three-term complex witness,
including occupied retained signal sectors. All-zero and all-one histories
match within 3e-10; native inverse restores the witness. The source evaluator
uses the accepted ModAddK classical permutation for its generic adjoint. This
does not prove literal ModAddK primitive equality or enumerate the complete
input operator. Private erasure relies on the existing arbitrary-input
certificates. Complete fourteen-bit QPE physical execution remains open.

These additions refine the pending migration inventory. They do not close
Q-0631, authorize partial family extraction, complete integrated G0, reduce
the five remaining architecture families, or start the deferred Rust work.
