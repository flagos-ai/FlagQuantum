# Statevector execution statistics ownership

Before implementation: move the exact private execution-statistics TypedDict out
of Circuit into simulation.statevector.statistics. Update Circuit's type-only
annotation import and both Simulation consumers. Remove the original private
definition without a forwarding alias; preserve all fields and behavior. No
public exports, contracts, count validation or execution methods change.

The integrated rehearsal passed composition124, native/dynamic/dtype261 and
product-state22 tests; frozen API, architecture and formatting gates passed.
Those receipts apply to the rehearsal. Validate the publication tree separately
before committing this independent migration.


Publication-tree receipt: complete native/dynamic/dtype/product-state283passed
5.21s with loopback access; complete composition124passed59.06s. Frozen API,
architecture, Ruff, Black and diffcheck passed. Only the private statistics type
and three direct type consumers change; no count helper relocation is retained.

Before source-map completion: record this exact symbol extraction as a partial move, with its private reexport retired and original module retained for Circuit. Preserve historical baseline hashes and all prior move rows. Verify relocation identities and absence of duplicate definitions through the existing reader.

Source-map receipt: nine existing relocation tests pass0.08s; complete publication-tree relocation_errors returns zero. Only the new symbol-specific partial row is added; historical source revisions and existing entries are unchanged.
