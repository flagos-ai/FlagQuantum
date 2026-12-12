# Compiler frontends

The [Python frontend](python/README.md) captures source-backed `@qfunc`
functions. The [structured frontend](structured/README.md) captures and lowers
hybrid programs. The [Torch frontend](torch/README.md) captures reusable modules
and training graphs. Register expansion and target lowering are owned by
[construction](../construction/README.md) and [lowering](../lowering/README.md).

Allowed dependencies: Core IR and Compiler transformations; Torch for the Torch frontend.

Published entry points: Existing fq.Module capture and compiler.frontends.torch._module_builder/compiler.frontends.torch._training entry points. Historical import paths are forwarding facades;
the implementation in this directory is authoritative. See the
[relocation ledger](../../../docs/development/INDEPENDENT_STRUCTURE_MIGRATION.md)
for compatibility ownership and removal gates.

## Ten-minute contributor path

1. Read the implementation matching the behavior under change and its existing test.
2. Make one focused change inside this domain, keeping published contracts unchanged.
3. From the repository root, run:

   ```sh
   python -m pytest tests/unit/test_structure_import_compatibility.py -q
   python tools/architecture/check_architecture.py
   ```

CPU tests establish behavior and fixture conformance; physical hardware and
distributed capacity require their separate evidence gates.
