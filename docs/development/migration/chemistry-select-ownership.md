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

Follow-up verification after removing regenerable task-environment bytecode:
the complete relocation/compatibility replay passes all 186 cases, zero skips,
in 24.16 seconds. The earlier ENOSPC attempts remain failed historical attempts.
A fresh package staging directory produces the platform wheel successfully.
All 1,227 packaged Python files equal checkout bytes; the three retired leaves
are absent. Both import orders pass from the extracted wheel outside the
checkout using existing dependencies. This is artifact import verification,
not a fresh dependency installation or native-kernel qualification. Wheel SHA256:
429529f3af1564431056037da452a76c6a7439537b549ad31e24a93ab7a38df4.
Publication and current-head CI acceptance remain pending.

CI follow-up: strict typing requires an explicit class-union return annotation
for the lazy export hook, using TYPE_CHECKING imports to preserve runtime order.
CI pins Black24.1.0; its multiline-string formatting differs from local26.10.1.
Reformatted with24.1.0; both changed files pass its check and Ruff. Complete
13case scientific/import-order replay passes20.46seconds; API baseline passes.
Focused strict mypy passes. Full local1227file mypy reports four existing
OpenFermion optional-dependency typing errors, so it is not claimed passing.
CPU runtime33 failed source-artifact HTTP recovery before tests executed.

A second style run uses Black26.10.1 while dependency-bounds pins24.1.0.
Split literal assignment from placeholder replacement; both formatter versions
now accept the identical file. Both import-order subprocess regressions pass.

Observable namespace follow-up: replace the one supported child-module dynamic
name construction with an explicit lazy import of flagquantum.observables.boson.
Preserve its historical module identity, exported classes, delayed loading and
unknown-attribute refusal. Complete boson and structure compatibility files pass
205 cases with zero skips in24.88s; API baseline, Ruff and Black pass. This does
not qualify the later incoming integration or its expanded compatibility cases.
