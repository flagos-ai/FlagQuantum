# Chemistry SELECT implementation ownership

Move sparse SELECT to algorithms/chemistry/sparse and THC SELECT plus Givens
rotations to algorithms/chemistry/factorization. The three historical internal
implementation files are deleted. Four scientific consumers import their new
owners directly. Complete non-import ASTs are preserved from the publication
parent; the incoming rehearsal implementations are not copied into this slice.

The original multiplexers package exports SelectSparse, SelectTHC and
THCRotations explicitly in __all__. Preserve those package-level class bindings
with explicit lazy imports of canonical implementations. Eager imports cause a
canonical-first circular dependency through the shared Majorana primitive.
No historical leaf forwarding file is required or retained.

All 13 cases across the four complete scientific consumer files and the new
two-order subprocess regression pass without skips in 16.96 seconds. Ruff and
Black pass the changed source. Architecture boundaries pass. Both new package
directories are included by the declared setuptools namespace discovery.
This verifies discovery rather than a built wheel.

The complete relocation/compatibility replay passes 185 cases and fails one
while writing its generated source archive with ENOSPC. Preserve that failed
attempt; archive-worker replay, installed-artifact checks and publication are
not yet qualified. Current parent CI must finish independently.
