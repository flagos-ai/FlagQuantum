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
