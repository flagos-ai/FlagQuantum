# Sparse chemistry

Sparse Hamiltonian SELECT belongs in select_sparse.py. Generic Majorana and
QROM primitives remain in shared Algorithms and Compiler owners. Verify
tests/reference/qualtran/test_select_sparse_qualtran.py after changing this
implementation. The historical multiplexers package export binds this same
class; internal callers use the canonical chemistry module directly.
