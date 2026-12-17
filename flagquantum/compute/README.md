# Compute resources

Directly controlled devices live in `local/`, external task systems in `remote/`, and realtime messaging in `realtime/`. Runtime chooses and schedules work; Compute adapts the chosen resource. The root retains the published device lookup and platform contract exports. Numerical algorithms belong to Simulation, and program transformation belongs to Compiler.

Allowed dependencies: Core contracts and optional vendor SDKs inside their owning adapters.

Published entry points: `flagquantum.compute` for device lookup and `fq.submit`
for remote jobs. Implementations live in `local/`, `remote/`, and `realtime/`.
`flagquantum.compute.contracts`, `flagquantum.compute.remote`, and
`flagquantum.compute.realtime` retain their published imports and serialized identities;
change behavior in the owning implementation, rather than these facades.
Importing Compute alone does not load Torch or provider SDKs. See the
[relocation ledger](../../docs/development/INDEPENDENT_STRUCTURE_MIGRATION.md)
for compatibility ownership and removal gates.

## Experimental controller service

[FQLink](fqlink/README.md) owns the controller emulator, shared-memory
transport and native RPC worker. It consumes the wire contract from
`realtime/` without importing the platform registry in `local/`. Local
retains platform discovery and general device management. FQLink manages
only its own worker and buffers. The protocol package never imports the
service. No stable Compute exports change.

## Ten-minute contributor path

1. Read the implementation matching the behavior under change and its existing test.
2. Make one focused change inside this domain, keeping published contracts unchanged.
3. From the repository root, run:

   ```sh
   python -m pytest tests/team/compute -q
   python tools/architecture/check_architecture.py
   ```

CPU tests establish behavior and fixture conformance; physical hardware and
distributed capacity require their separate evidence gates.
