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
