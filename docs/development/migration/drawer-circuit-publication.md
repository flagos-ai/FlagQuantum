# Drawer circuit implementation ownership

Before implementation: publish the twelve reviewed existing circuit/register
rendering implementations at drawer/circuits and drawer/registers. Their complete
non-import AST matches published head 28a281d8f. Preserve the existing root Drawer
API, all rendering logic and runtime assets under drawer/tex. Update root bindings
and direct test consumers, record each move and its exact definitions in the
existing source-relocation ledger, and delete the previous implementation files.
No internal forwarding modules or frozen contract updates are permitted.

This is the independently complete existing renderer migration. Incoming-only
register/component/symbol/resource renderers remain in the separate integrated
rehearsal and are not certified by this publication. Keep the public API snapshot
and original vocabulary/parity contracts unchanged. Complete renderer, source
relocation, compatibility, architecture and API checks are required before push.

Supported workflow: create fq.Circuit(2), apply h(0) and cnot(0, 1), then call
flagquantum.drawer.draw(circuit, format="text"). The returned text still depicts
the same Bell circuit. Public callers do not need internal renderer imports.

Before guide synchronization: update the live Drawer contributor guide and
qubit naming guide to point to canonical renderer owners. Preserve historical
API proposals, scientific evidence and frozen contract identifiers verbatim;
the relocation ledger resolves their original source identities.

Validation receipt: all 329 complete renderer, compatibility and public API
cases pass in 26.88 seconds; all 44 source-relocation and CUDA-Q parity contract
cases pass in 11.41 seconds. Full unchanged qubit vocabulary gate, architecture
boundaries, Ruff, Black and whitespace checks pass. All twelve old files are
absent, both target packages are discovered by production package discovery,
and complete relocation/retired-import validators return no findings. No frozen
contract files changed. This does not qualify incoming-only rendering, final
integrated wheel/sdist, full rendered documentation or remote CI timing.
