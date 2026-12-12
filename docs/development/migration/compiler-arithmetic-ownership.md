# Arithmetic instruction ownership

Before implementation: move the shared private arithmetic instruction recipes
into registers/arithmetic/_arithmetic_kernels.py and the existing arithmetic.py
implementation into arithmetic/addition.py. Delete both original files without
forwarding or package reexports. Update every direct consumer, reference test,
source identity and dependency scan. Preserve each publication implementation's
non-import AST, including its measured cleanup and error behavior. Do not copy
incoming algorithms. The integration tree has independently validated owners
at these paths, to be reconciled with incoming behavior separately.

The arithmetic family constructs Core instructions; Simulation owns numerical
execution. Verify arithmetic, comparison, borrowed workspace, Algorithms and
THC/QROM consumers with frozen contracts, fixtures and tolerances unchanged.

Validation: complete Compiler team and arithmetic/Algorithms/THC/QROM/reference
selection passes2113cases in56.19seconds, no skips, eight historical deprecation
warnings. First replay was incomplete during low disk space; after deleting only
the task-owned rebuildable Sphinx cache,20source/THC cases pass6.94seconds and
the complete replay passes. Original failure log is retained.

The source manifest explicitly records the empty owning arithmetic package as
well as both implementation moves: the namespace remains usable for its child
modules, but former functions are not reexported. No checker exemption added.
Full relocation and retired-import scans return zero; unchanged vocabulary and
architecture gates pass. Ruff,16fileBlack, two guide links and whitespace pass.
Non-import ASTs match each original publication implementation. Remote exact-head
CI and final installed-package acceptance remain pending.
Logs:/private/tmp/fq-arithmetic-publication.log and
/private/tmp/fq-arithmetic-publication-final.log.
