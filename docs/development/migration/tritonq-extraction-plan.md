# TritonQ extraction plan

`flagquantum/simulation/kernels/triton/` is the source from which the future
`tritonq` Python package will be extracted. Organize that subtree around its
standalone package boundary now. `statevector/`, `mps/`, and the other Simulation
domains continue to own their algorithms and call the implementations through
FlagQuantum's kernel dispatch.

## Source layout

The following paths are relative to `kernels/triton/` and to the future
`tritonq/` package root after extraction.

| Path | Source to place there |
| --- | --- |
| `statevector/` | `gates.py`, `adjoint.py`, `measurement.py`, `diagonal.py`, `pauli_rotation.py`, `reversible_3q.py`, `swap.py`, `cx_fp64.py`, `ry_fp64.py`, `single_qubit_loop.py`, `two_qubit_pauli_tangent.py`, and `hva_forward_tangent.py`. |
| `mps/` | `one_site.py`, `two_site.py`, `environment.py`, `observable_adjoint.py`, `wire_probabilities.py`, and `sampling_collapse.py`. |
| `numerics/` | Shared Triton tensor primitives, starting with `complex_bmm.py`. |
| `extensions/tle/statevector/` | `gates.py`, `adjoint.py`, and `transport.py` for FlagTree TLE. |
| `__init__.py`, `_jit.py` | Lazy exports and typed Triton launch helpers. Put launch limits in the subpackage whose address calculations they protect. |

Use package names for the method and file names for the operation or
specialization. Examples include `statevector.gates`, `mps.environment`, and
`extensions.tle.statevector.transport`. Keep qualifiers such as `fp64` when
they distinguish a specialization within the same family.

## Dependency and ownership boundary

The source subtree takes tensors, scalar parameters, layouts and addressing
data. It may use the standard library, PyTorch, Triton and documented optional
extension APIs. Use relative imports inside the subtree, including lazy imports.
Keep tensor validation, launch guards and self-contained PyTorch fallbacks that
already belong to individual wrappers with those wrappers. These behaviors are
part of their callable contracts and are covered by existing evidence.

FlagQuantum owns the catalog and its semantic and implementation IDs, backend
selection, simulator and distributed execution policy, and fallbacks selected
by dispatch. `kernels/native_cpu/`, the root `kernels/complex_bmm.py` catalog
adapter, and `kernels/real_imag.py` stay in FlagQuantum. The FlagTree adapter
stays here too. It validates distribution provenance and extension admission
before loading the optional TLE implementation. A standard Triton install
must support loading the ordinary kernel families independently of TLE.

## Work sequence

1. **Organize the source.** Move the existing files into the families above and
   replace absolute self-imports in the lazy loader. Update catalog locators,
   consumers and source-based tests together. Keep implementation IDs, wrapper
   signatures, fallback behavior and evidence links stable. Keep one copy of
   each implementation in the repository.
2. **Concentrate provider loading.** Use the existing dispatch and catalog
   boundary to make implementation lookup use one stock Triton loader. Route
   current direct Runtime and Simulation imports through it. Keep FlagTree
   admission in its provider adapter, with the same source-root selection for
   locating the TLE implementation. Cover the change by substituting a provider
   at that boundary with consumer code unchanged. Catalog-only imports must
   continue to load metadata without importing Triton or initializing CUDA.
3. **Rehearse extraction in CI.** Copy only the source subtree into a temporary
   `tritonq/` package in a clean environment outside the checkout, with FlagQuantum
   absent. Check imports and validate representative calls with the extracted
   package. Exercise stock Triton and FlagTree TLE in their respective device
   lanes. Run FlagQuantum's existing tests against the in-tree implementation
   and the rehearsed package through the same dispatch path.
4. **Cut over when TritonQ is released.** Move the rehearsed subtree and its
   kernel-level tests into TritonQ. Point the FlagQuantum provider loader and
   catalog locators to the released package, declare the compatible optional
   dependency, and remove the in-tree implementation in the same cutover.
   Keep end-to-end FlagQuantum tests and the catalog's evidence mapping in
   FlagQuantum.

## Extraction acceptance

- The copied subtree imports as `tritonq` with no Python imports or dynamic
  lookups into `flagquantum`. Its package import remains lazy. Ordinary kernel
  families load with stock Triton, and TLE uses its separate FlagTree lane.
- All catalog entries resolve to the intended implementation and callable in
  the extracted package. A provider substitution leaves engine consumers and
  semantic IDs unchanged. Missing optional dependencies follow the existing
  fallback and error paths.
- Real-device tests compare forward results, gradients, layout and addressing
  behavior, and fallback cases to the current references. Include a statevector
  gate or measurement, an MPS contraction, shared batched complex multiplication,
  and the existing TLE conformance cases. An import test alone establishes only
  package independence.

The [kernel catalog README](../../../flagquantum/simulation/kernels/README.md)
defines the registration and evidence conventions. The source layout and the
CPU-only import rehearsal land together. Provider consolidation and real-device
validation of the extracted package are follow-up work.
