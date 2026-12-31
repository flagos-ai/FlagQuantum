# Package version release identity for 0.4.0

## Purpose and scope

The source tree identifies the next distribution as `0.4.0` through
`flagquantum.version.__version__` and records a `final` release level in
`VERSION_INFO`. This document makes that identity explicit while the release
notes, compatibility statement and migration guidance are updated together.

It is a release-preparation record. It does not claim that a `v0.4.0` tag, PyPI
artifact or GitHub release exists. Those steps remain subject to the release
owner and the checks below.

## Contract boundary

`fq.__version__` remains a stable root export and a string. The release literal
is `0.4.0`; its name, type, import path and purpose are unchanged.

`flagquantum.version.__version__` remains the single distribution-version
source. Setuptools reads it for package metadata, and release verification must
compare the built wheel and source archive with that value. This record does not
authorize changing another public contract or regenerating a historical API
baseline.

The [0.4.0 release notes](../reference/RELEASE_NOTES.md) define the compatible
and incompatible changes. The [QEC migration guide](../guides/QEC_PACKAGE_LAYOUT.md),
[namespace cutover table](../development/migration/post-1084-structure-qualification.md#direct-namespace-cutover)
and individual API-change records are part of the release documentation and
must ship with the same revision.

## Release gate

Before publication, the exact revision selected for `v0.4.0` must:

1. pass every required check on the release branch and the protected branch;
2. build and validate the supported Python 3.10 through 3.12 wheels on Linux
   x86_64, macOS Apple Silicon and Windows amd64, plus the source archive;
3. install the built artifacts in clean environments and exercise their package
   metadata, stable exports, migration boundaries and documented examples;
4. add the actual publication date to the `0.4.0` release-note heading without
   changing the technical scope retroactively;
5. tag the verified revision and publish the verified artifacts; and
6. update `CITATION.cff`, the README release-line guidance and any synchronized
   external documentation after the registry artifact exists.

A local build, source checkout or pending status in the release notes is not
evidence that a registry distribution is available. Do not change
`CITATION.cff` from the last published release until publication is complete.
