# Density-matrix package ownership

Before implementation: convert the existing density_matrix module into the
same-import-path package, move its catalog dispatch into dispatch.py and update
the direct dispatch consumer. Preserve all numerical function/class ASTs,
public/private bindings, module qualified identity and monkeypatch behavior.
Delete the replaced flat files; add no forwarding dispatch module. Update prior
relocation destinations to the physical package initializer without changing
source identities or frozen contracts. This slice uses publication source,
without copying incoming PR1084 numerical changes from the rehearsal.

Initial qualification293passed3.64s;53dynamic/channel/dispatch/relocation tests
passed1.15s; APIarchitecturepassed. Relocation reader detected an ambiguous
historical identity because the new whole-module row included definitions already
attributed to their original Runtime owners. Exclude those already accounted
symbols from the new row; retain their original source attribution and updated
physical targets. Do not duplicate or rewrite historical identities.

Partial relocation validation must resolve an explicitly registered whole-file
move of the old implementation before checking its retained imports. The Core
embedding extraction predates this module-to-package conversion. Reuse existing
source_path only for partial rows, retaining absence/duplicate checks. Test a
module-to-package chain and prove a duplicate implementation still fails.

Final qualification: numerical definitions AST-identical;293noise/device/instrument
tests passed3.64s,53dynamic/channel/dispatch tests passed1.15s and30final ledger/
dispatch tests passed0.66s. APIarchitecturevocabulary gates passed, relocation
reader0errors. Prior Runtime origins retained for three instrument definitions.
RuffBlack/diff checks pass. Final distribution and published-head CI pending.
