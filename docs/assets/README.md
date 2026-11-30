# Documentation images

This directory owns the versioned brand image and README evidence figures. It
does not own downloaded example checkpoints, packaged Drawer resources or a new
benchmark execution. Existing numerical figures retain their original bytes and
scientific meaning. Their exact move hashes are recorded in the repository's
existing relocation ledger. Product modules do not import this directory.

Update current Markdown/HTML references when changing a documentation asset.
Keep historical scientific figures immutable; record a separately named figure
for a different measured result rather than replacing its evidence. Respect the
original source/license and review the visual meaning of deliberate image edits.
The current root README uses `docs/assets/logo_flagquantum.png`.

From the repository root, the shortest ownership/link check is:

```sh
python tools/docs/check_docs_links.py
python -m pytest tests/unit/test_repository_hygiene.py tests/unit/test_source_relocations.py -q
```

A successful check reports resolving links, a single physical image owner and
valid source hashes. It does not make a new hardware or scalability claim.
