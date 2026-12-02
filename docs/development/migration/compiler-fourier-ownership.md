# Shared Fourier instruction ownership

Before implementation: place the existing private flat QFT instruction recipe
under compiler/registers/phase, the approved phase decomposition family. Preserve
the publication tree's existing algorithm exactly; do not copy the incoming
forward/adjoint implementation from the integration rehearsal. Adjust only Core
import depth and direct consumers. Delete the former implementation without a
facade, record historical source identity, update dependency scans and guides,
and verify Fourier construction and algorithm workflows with unchanged contracts.

The phase package owns instruction construction, not numerical execution or
backend selection. Public QFT and synthesis entry points stay unchanged.
Integration has a separately tested recipe with incoming behavior; its full
publication remains pending. Neither local replay certifies whole migration.

Publication validation:214complete algorithm, synthesis, construction and source
relocation cases pass in6.32seconds, no skips. Full relocation and retired-import
checks return zero. Unchanged qubit vocabulary gate passes, including zero rejected
keyword call sites. Ruff/Black, two domain-guide link checks and whitespace pass.
The recipe's complete non-import AST equals its own publication pre-move source.
The old file is absent; the source manifest preserves historical definition
identity without exposing a compatibility module. Remote exact-head CI remains
pending. Log: /private/tmp/fq-fourier-publication.log.
