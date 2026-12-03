# PR 1084 CI and main reconciliation

The integration branch incorporates main at
`c2437d88c3b2e461ba8042f41d61e8cae1c179dc`. Construction, classical-control,
arithmetic, lookup and Fourier consumers use main's defining module locations.
The integration's exact adjoints, measured cleanup, component traces and resource
models are retained. The THC resource model moves with its SELECT owner.

## Reference failures

- Rotation-word generation squares magnitudes by multiplication, matching the
  source scalar operation at half-integer rounding boundaries. It retains the
  standard-library implementation and dependency-free validation.
- Permutation comparisons expand each source one-qubit matrix through its Cirq
  recipe and account for its connected scalar phases. Per-gate operands, complex
  matrices, final amplitudes and clean workspace remain checked.
- Tensor diagonal, column and rank reductions use their original Quimb 1.15.0
  in a scoped test environment. Qualtran retains Quimb 1.11.2.
- UI comparisons verify every source example root, every graph edge and every
  exported file. Archived diagrams are reused only for matching filenames;
  floating-attribute cache misses use the unchanged source diagram generator.

## Local verification

On 2026-12-03, the merged working tree passed 2,152 compiler and related scenario
tests, 402 CI/relocation/compatibility tests, Ruff, architecture and team-scope
checks, and strict typing of all 2,463 package source files. The reference fixes
also passed 349 tensor-reduction tests, 26 permutation/rotation tests, the full
UI export comparison and the real UI notebook. These are local CPU results.

## CI execution

The reference producer seals a run-bound wheelhouse and verified source inputs.
Parallel consumers verify and restore that exact artifact offline. Packaging
tools and the independently pinned tensor reference are included. Browser tests
run in their own minimal hosted job. Runner throughput, complete CI and GPU
results must be measured on the resulting remote revision before merge.
