# Kickmix lookup and unlookup parity

This audit covers K-0109 through K-0112 at Kickmix revision
`9a0c11a4ee7697c082fbf8f2e1e8bf4a71fcb453`.

| Source file | Git blob | Native coverage |
| --- | --- | --- |
| `gen_lookup.cc` | `d527eeeddf06c10ffe69ab6408594c60fd248182` | Lookup, unlookup, binary/unary conversion and the known incomplete-table phase gap below |
| `gen_lookup.h` | `248ec9915419e51c5183c1c37f69df80d79b2fcf` | Big-endian views, operand kinds, workspace ownership and slot contracts |
| `gen_lookup.perf.cc` | `fea4812e05e740ac486b0d7fce57ca895f253a37` | Both 8-bit address, 30-bit output, dynamically bound classical-table workloads |
| `gen_lookup.test.cc` | `99cbcc91f13cc0df4c534407f507942d8d502275` | Nine unchanged tests, including four diagrams and five fuzz tests |

The compiler reuses three independently accepted owners:

- [Binary/unary conversion](REGISTER_BINARY_UNARY_CONVERSION.md) provides the
  fixed in-place buffer and measured adjoint (`b265e105`, 56 streams).
- [Recursive lookup](REGISTER_RECURSIVE_LOOKUP.md) provides coherent X/Z lookup
  for complete tables with constant, classical or quantum coefficients
  (`1b5f4195`, 480 streams).
- [Measured unlookup](REGISTER_MEASURED_UNLOOKUP.md) clears a previously
  computed output, composes both conversion directions with a full phase
  lookup and reuses the caller's phase and feedback slots
  (`5054899c`, 783 streams).

The underlying test suites check complete small complex states, reset and
measurement histories, workspace cleanup, append entry points, and source
gate counts. The current lookup-specific rerun passed 412 tests and the concentrated regression
passed 5,413. Strict typing, formatting, scope, architecture, internal IR
and public API checks passed. The two
new workload checks retain the complete opcode, operand, feedback and block
mark order. They check the classical inputs declared at the physical
transport boundary, the exact serialized source digests and decoding back
to the native program. A fresh C++ build against the unchanged generator
reproduced the fixture byte for byte.

## Workloads and counts

Both workloads allocate eight address wires, 30 output wires, ten clean
workspace wires and 7,680 caller-owned classical table bits in source order.
The forward case uses one additional measurement slot. Erasure has 256 phase
slots and one additional measurement slot. Register declarations are
excluded from the comparison. All other serialized records match.

| Workload | Emitted operations and scopes | Mark records | Total records | HMR | CCX | Locked C++ generation | Native Python generation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lookup | 9,465 | 1,022 | 10,487 | 255 | 254 | 40 μs | 22.733 ms |
| Measured unlookup | 8,484 | 68 | 8,552 | 57 | 14 | 80 μs | 22.036 ms |

The committed fixture gives the remaining opcode counts, including
7,680 classical inversions during erasure. These are physical records.
Expanded runtime instructions and fault-tolerance cost models are
separate. Native timing is the median of seven runs after one warmup,
measured while local checks ran. Layout construction is outside the timed
region for both implementations. Native measurement includes physical
program validation; the locked C++ workload times builder generation.

## Open functional boundary

An incomplete controlled table can leave a low-only subtree. In the
locked source, HMR feedback for that subtree can introduce an extra
phase on the parent control in outcome one. The native source-ordered
emitter reproduces this effect. With a one-bit controlled all-false table
and coherent control, the affected output can be orthogonal to ideal
identity, even though workspace clears. Complete tables with explicit
zero rows support ideal coherent lookup. The historical acceptance kept K-0109
open for this incomplete-table functional boundary.

Run the native workloads or regenerate their source evidence:

```sh
python -m benchmarks.benchmark_physical_lookup
python tests/unit/fixtures/generate_kickmix_lookup_workloads.py \
  --source-root <locked-kickmix-root> \
  --output tests/unit/fixtures/kickmix_lookup_workloads.json
```

## Complete four-function review and empty tables (2026-11-29)

| Original function | Authoritative native owner |
| --- | --- |
| gen_binary_to_unary | bits/binary_unary_conversion.binary_to_unary_operations |
| gen_unary_to_binary | bits/binary_unary_conversion.unary_to_binary_operations |
| gen_lookup | lookup/recursive_lookup.recursive_lookup_operations |
| gen_unlookup | lookup/measured_unlookup.measured_unlookup_operations |

All four definitions and their direct builder, bit/field, workspace, classical
feedback and lowering dependencies were inspected. Ordered source table/address
views map to existing big-endian native ports. Caller-provided work stays clean;
measurement and phase slots retain the documented owners. No new graph,
executor or public entry replaces circuit.append(op).

This review found and fixed one missing source-success path: zero-row tables
with nonempty output. The old unconditional nonempty-table check is removed;
an empty leaf emits no body while the original recursion and feedback still
execute. Fresh unchanged C++ generation records twelve address0..2/control/X-Z
cases. Ten successful cases match every primitive, operand, feedback slot and
component mark. The two zero-address uncontrolled cases throw original broadcast
length errors; native refusal remains explicit. The harness catches the original
invalid_argument only to report it and does not alter generator behavior.

Every small measurement/reset branch matches the complete independent complex
phase formula, including output and spectator superpositions and clean private
work. Empty controlled tables retain the source low-only feedback defect;
zero rows are not silently turned into a physical identity. Actual empty-table
inventories retain n resets, n HMR, 2n address X operations, and n controlled
compute/feedback pairs. Source model estimates are not invented from them.

Current concentrated regression passes 556 cases. Fresh original lookup and
unlookup workload fixtures reproduce the published complete streams byte for
byte;original nine-test and prior480/783/56stream certificates are reused within
their recorded domains. Twenty-eight source/dependency blobs match the frozen
inventory. Under the user-approved faithful-migration rule K-0109 is accepted,
with ideal partial-table coherence and unmet generation speed retained as
separate follow-ups. No original code is patched or defective phase called
correct. Source fixtures, zero-row generation mode and full branch evidence
remain reviewable in tests.

Final acceptance also passes 82 local integration cases,strict typing across
nine distinct implementation/test/benchmark files,Black/Ruff,Compiler scope,
architecture,IR/API and whitespace. Dependency diagnostics are identical to
acbfb4859 (576findings/367files). Fixtures can be independently regenerated:

```sh
PYTHONPATH=tests/unit/fixtures python tests/unit/fixtures/generate_kickmix_lookup_workloads.py \
  --source-root /path/to/locked-kickmix --empty \
  --output tests/fixtures/kickmix_empty_lookup.json
```

The actual locked generator remains unchanged;only the test harness reports its
original invalid_argument failures as returncode3. Other failures still fail
fixture generation. The first probe's uncaught broadcast failure is retained
separately and is not a successful stream.
