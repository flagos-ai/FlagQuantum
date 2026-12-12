# ARCH-015: Release wheel size budget

Status: Approved
Date: 2026-12-09
Approval: The user explicitly approved a release-wheel ceiling of 20 MB on
this date.
Scope: Release artifact validation only. This decision does not change runtime
dependencies, the supported platform matrix, source-distribution limits, or the
compiler contract.

## Context

The integrated FlagQuantum wheel packages the legacy C/C++ extension, the Rust
compiler extension, and the Python compiler implementation in one distribution.
Platform-specific native metadata makes the compressed wheel exceed the former
10,000,000-byte ceiling even though the wheel remains well below the approved
20 MB limit. The artifact validator should retain a finite growth bound while
admitting the required native payload.

## Decision

The maximum accepted wheel size is 20,000,000 bytes. The source-distribution
budget remains 8,000,000 bytes. The release validator continues to require the
supported native extensions and package layout before it applies either size
budget.

## Consequences

A wheel at or below 20,000,000 bytes is accepted by the size check. A wheel
above that threshold is rejected. The limit applies to the compressed
distribution artifact and does not permit unbounded growth in unpacked files,
dependencies bundled for other platforms, or source distributions.

## Acceptance evidence

The package-policy test fixes the wheel ceiling at 20,000,000 bytes and checks
both sides of the boundary. The release verifier must accept the current
multi-extension wheel and reject an otherwise valid wheel that exceeds the new
ceiling.
