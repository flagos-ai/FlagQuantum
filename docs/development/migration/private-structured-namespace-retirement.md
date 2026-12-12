# Retire the unused private structured namespace

## Integration scope

The approved internal-forwarder cleanup removes unused private namespaces and
keeps only published or serialized public boundaries with an itemized basis.
The current `compiler/_hybrid/` directory contains three import-only files and
its local README. The model and verifier implementations already live in
`compiler/frontends/_structured/`.

A complete tracked-source import audit at qualified head `e057f07a9` finds no
absolute, relative, parent-module or literal dynamic imports of the old namespace.
The two incoming test files recorded by the original retirement inventory are
absent from this checkout. They use the feature branch's own implementation;
they do not require current main to retain a merge-buffer facade. The inventory
already classifies these paths as private, with no public API promise. Current
canonical model/verifier classes carry their canonical definition modules.

Integration therefore removes `__init__.py`, `model.py`, `verifier.py` and the
README together, and marks the existing four ledger rows retired without adding
new relocation rows. The historical source identities still resolve through the
same ledger. The public compatibility inventory and frozen contracts remain.
The implementation owners, definitions, instructions, algorithms, scientific
inputs and behavior are unchanged.

## Incoming reconciliation

When #1084 closes, integrate its model/verifier changes into the existing
structured owners and rebind incoming imports through the existing path map.
In particular, reconcile `tests/team/compiler/test_construction_register_width_model.py`
and `tests/unit/test_drawer_register_score.py`; preserve their test bodies and
new feature semantics. Deleting the unused current facades does not execute or
modify that unfinished feature branch. Its Core/construction/register/lowering
migration and the complete developer-distribution union retain their original
closeout gate.

## Acceptance

This declaration precedes the protected artifact-checker change. Add the exact
retired Compiler prefix to the existing archive rejection rule. Extend the
existing canonical-first retired-import scenario, and exercise a real wheel and
sdist containing a stale old model file. Keep every existing test and oracle.
Run source ownership, historical private-contract readers, public API and pickle
compatibility, Compiler/Dynamic/frontend and packaging tests. Require the
complete default selection, real isolated wheel/sdist builds, independent
installation and the changed commit's own complete CI below 600 seconds per
executed job before qualification. Parent e057 remains a separately sealed,
fully qualified source; it does not qualify this later deletion.

This is completion of the original private-forwarder cleanup in existing #1361,
with no new public facade, dependency, contract, performance claim or Rust work.

## Complete-default reader correction

The first complete default invocation at `6c1eb9854` retained 22,016 passes,
864 skips and three failures. Two existing tests exposed a dotted module
authority reader that imported the retired namespace directly; the third
exposed three old Compiler README links. The failed run and its original
outputs remain retained; it is not qualification.

Integration declares the following correction before changing the protected
reader: `tools/validation/check_multi_level_ir_contract.py` must resolve each
module candidate through the existing whole-file source relocation ledger
before importing it. It must still import the actual current authority and
check every requested attribute. No contract, expected result, test body or
public API changes. `flagquantum/compiler/README.md` will name and link the
existing structured owner without claiming aliases remain. The existing
contract readers, full original default selection and packaging acceptance
must pass for the subsequent source before publication in the same #1361.

## Import-scanner type correction

The corrected reader's focused and complete default tests pass. Its explicit
mypy check also follows the existing source relocation helper and exposes
an un-narrowed AST node access in `retired_import_errors`: only import nodes
produce candidates, but the type checker cannot infer this from the candidate
list. Integration declares a control-flow-only correction in
`tools/architecture/source_relocations.py`: explicitly continue past non-import
nodes before checking retired names and reporting their line numbers. Keep
all import paths, relocation rows, errors, test oracles and scientific behavior
unchanged. Retain the original mypy failure, verify both changed tools and the
original scanner tests, then qualify the resulting committed source.
