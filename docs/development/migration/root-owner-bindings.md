# Root object bindings use implementation owners

The root observable/measurement exports and submit/restore_job currently traverse
historical public facades. Bind the identical existing objects from Core and
Compute directly, preserving root exports, identity, signatures and serialized
module names. Keep historical facade modules for external callers. Assert every
changed root object is identical to both its historical public binding and its
current implementation owner; protect root lazy loading and the public API
snapshot. Algorithm module-valued exports need separate review and remain unchanged.
