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

## Future kernel inventory

The first TritonQ release should cover the families already exercised by
FlagQuantum. Add new families when a concrete caller and reference operation
identify what the kernel needs to do. The candidate paths below describe
ownership when implementations exist.

| Home | Future contents | Boundary |
| --- | --- | --- |
| `statevector/` | Flat or sharded amplitude kernels for gate application, measurement, reductions, adjoints, and fused gate or tangent sequences. Move rank-local packing, unpacking, and transpose application into `transport.py` when those operations need an independent interface. | Callers supply bit positions, local layouts, and buffers. FlagQuantum chooses the rank layout, issues communication, and assembles global results. |
| `mps/` | Site and bond contractions, environment transfer, local observable gradients, probabilities, and collapse. A new bond kernel can own a fused local update with a caller-supplied rank or mask. | FlagQuantum owns canonicalization, sweep order, truncation policy, and trajectory scheduling. |
| `numerics/` | Shared tensor primitives with representation-independent contracts. Besides complex BMM, candidates include layout-aware contractions and split real/imaginary operations when a Triton implementation has demonstrated reuse. | Reuse these primitives from multiple methods. Shape, strides, accumulation dtype, and differentiability belong to the kernel contract. |
| `density_matrix/` | Representation-specific left/right density-operator application, trace reductions, and dissipator actions if measured workloads justify specialized implementations. | Reuse shared BMM for generic matrix products. Lindblad problem construction, time integration, and Rydberg or Ising program semantics stay in FlagQuantum. |
| `tensor_network/` | Specialized low-level contractions over an explicit tensor layout, if a reusable numerical primitive cannot already cover the call. | FlagQuantum chooses contraction paths, slicing, execution order, and placement. Route representation-independent operators through `numerics/`. |
| `extensions/tle/<method>/` | Kernels that use FlagTree TLE primitives, grouped by the state representation and operation they accelerate. | The ordinary provider remains independently usable. Admit TLE on a supported backend and qualify it in the dedicated FlagTree GPU lane. |

### How to place a new kernel

1. Start from the tensor representation and operation. A flat-state gate goes
   in `statevector.gates`, a site transfer in `mps.environment`, and a general
   strided matrix multiply in `numerics.complex_bmm`. Group adjoints and
   tangents with the representation they operate on. Keep a backward kernel
   next to its forward wrapper when they form a single autograd operation.
2. Group dtype, layout, and backend tuning variants under the same operation.
   Use an internal helper or a qualified filename when a specialization needs
   its own implementation or test boundary. Use the existing semantic ID when
   only the implementation changes. Workload names can identify a fused
   operation, as in HVA forward tangents, without becoming directory families.
3. Define the launch contract before promoting a prototype. Record tensor
   shapes and strides, dtype and accumulation precision, device and addressing
   constraints, aliasing or in-place behavior, gradient directions, and the
   supported fallback. For sampling, accept the needed data or draws through
   the callable contract. FlagQuantum owns seeds and replay across trajectories.
4. Require an existing caller, a reference comparison, and meaningful device
   evidence. Include backward and boundary cases when the wrapper claims them.
   A dedicated folder is warranted by a distinct representation with real
   kernels, or an optional provider with distinct dependencies. Create it with
   its first implementation and tests.

### What ships with TritonQ

| TritonQ | FlagQuantum |
| --- | --- |
| Kernel bodies, launch wrappers, shared JIT and validation helpers, and optional TLE source. | Circuit and program IR, numerical drivers, target and resource selection, dispatch, and cross-device orchestration. |
| Direct numerical tests and benchmarks over tensors for each supported kernel and provider. | Simulator integration tests, application benchmarks, catalog IDs, and the mapping from those IDs to validation evidence. |
| Package dependencies and supported compiler/device combinations documented for its release. | The optional dependency declaration for TritonQ, the provider adapter, and fallback selection. |

Before release, expose a small set of documented launch callables selected from
the exercised contracts. Keep JIT bodies and tuning helpers private so tuning
can evolve independently of the API. The copied source can use the same module
layout before and after release. Choose any package-level exports at the point
where their launch signatures and supported combinations have evidence.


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
