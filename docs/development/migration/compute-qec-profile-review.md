# Compute lazy imports and QEC profile refusal

Before implementation: publish only two independently reviewed changes from the
incoming rehearsal. Compute resolves its three fixed child modules with literal
relative imports under unchanged guards. QEC optional-SDK absence test selects
the SDK-only profile before replacing the SDK loader; embedded builds correctly
bypass that loader. Preserve all exception assertions, APIs and dependencies.

Integrated rehearsal324platform/realtime/compatibility and146embedded QEC cases
pass. SDK-only bridge34cases pass. Execute publication-tree tests separately.
Keep running35d39CI observable; no merge or forcepush.

Publication tree platform/realtime/SDK-bridge110passed3.49s. Ruff, Black and
diffcheck pass. Commit is prepared locally; remote35d39CI remains unchanged
until its current checks are resolved.
