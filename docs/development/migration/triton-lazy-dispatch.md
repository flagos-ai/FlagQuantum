# Triton lazy dispatch cleanup

The private kernel package previously repeated fourteen export-to-module entries
in a string routing table alongside its type-checking imports and export list.
Eight literal module destinations now select those same fourteen wrappers.
The package still imports no Triton implementation until a wrapper is requested.
The wrapper value is cached in module globals, and an unknown name still raises
`AttributeError(name)` chained from `KeyError(name)`. The export order, flat-local
amplitude limit, type-checking imports and numerical kernels are unchanged.

A loader replacement probe checked all fourteen destinations against the
existing type-checking imports, cached object identities, and unknown-name
refusal without importing Triton. The probe is retained at
`/private/tmp/fq_check_triton_lazy.py` in this execution environment.

Complete consumer replay across 35 files: 212 passed, 37 skipped in 162.61 seconds.
The existing accelerator tests require unavailable hardware/dependencies; these
skips do not certify GPU execution. Log: `/private/tmp/fq-triton-literal-consumers.log`.
Ruff, Black and changed-file whitespace checks passed.

The unchanged internal legacy-import auditor now reports 36 errors or review
items, down from 37. Twenty-nine references are covered by separately recorded
historical public module identity requirements; seven other dynamic import
sites remain subject to review. This is local qualification only. Publication,
current-head CI and global migration acceptance remain incomplete.

The independent publication tree received only the reviewed kernel initializer
and this record after its original initializer was compared with the integration
preimage. Five complete publication-tree consumer files passed: 64 passed,
7 hardware/dependency skips, 1.48 seconds. Log:
`/private/tmp/fq-triton-publication.log`. This does not qualify unpublished
PR 1084 features or a later remote head.
