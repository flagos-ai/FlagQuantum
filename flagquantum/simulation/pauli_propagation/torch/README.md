# Pauli Propagation: torch

Reserved for torch-specific numerical implementation of pauli_propagation.

Status: reserved layout only. This directory does not register a backend, enable
a route, or certify hardware support. Existing implementations remain at their
current paths until a separately tested migration moves them.

Consume Core semantics; keep device activation in Compute and execution
lifecycle in Runtime. Do not add forwarding modules or public exports just to
populate this directory. See the [layout policy](../../README.md#backend-
implementation-locations) for ownership and verification requirements.
