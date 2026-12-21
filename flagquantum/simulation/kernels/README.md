# FlagQuantum kernel catalog

`flagquantum.simulation.kernels` owns quantum-computing operations whose performance,
memory traffic, or distributed addressing justify a specialized implementation.
It separates the mathematical operation from the backend that executes it.

This directory is an internal implementation boundary. Public user APIs remain
in their existing simulation, runtime, and algorithm modules. Callers should
reach kernels through those APIs unless they are developing or validating a
kernel.

FlagQuantum keeps the complete Triton implementations in-tree and is the
source of truth for the standalone TritonQ repository. The
[TritonQ synchronization plan](../../../docs/development/migration/tritonq-extraction-plan.md)
defines the source layout and downstream sync from FlagQuantum to TritonQ.

## Standalone operation entry points

The mirrored numerical API exposes `statevector.diagonal.apply`,
`mps.one_site.apply_gate`, `numerics.complex_bmm.matmul`, and
`numerics.complex_bmm.matmul_layout`. The catalog keeps the existing exact
launcher records. Precision-aware matching uses the operand and output types
with compute and accumulator types for the requested direction. MPS declares
FP32 forward arithmetic; its existing PyTorch backward has no fixed
accumulator declaration.

With a local TritonQ checkout, run
`python tests/unit/tritonq_package_check.py /path/to/tritonq` to build a
source distribution and install its wheel in isolation. Add `--cuda` in a
PyTorch/Triton CUDA environment to validate the installed operations against
PyTorch references. The check uses the downstream packaging metadata and does
not modify either checkout.

## Catalog model

The catalog has two layers:

- A **semantic** is a stable, provider-neutral mathematical operation. For
  example, `statevector.apply.matrix_1q.local` describes what is computed.
- An **implementation** is one executable realization of that semantic. It
  records its provider, Python entry point, device, dtype, layout, derivative
  directions, addressing mode, maturity, and fallback behavior.

One semantic may have several implementations. This is intentional: a PyTorch
reference, a direct Triton kernel, and a future FlagTree implementation may all
implement the same contract without creating three meanings for the operation.

The machine-readable records live in [`catalog/`](catalog). Importing
`flagquantum.simulation.kernels.catalog` is metadata-only and must not import Triton,
initialize CUDA, or load an implementation module.

Each implementation also has one **evidence record**. Evidence records link the
implementation ID to repository test nodes, optional checked-in benchmark
artifacts, and the validation lane that must execute device-bound tests. A test
reference is a coverage obligation, not a claim that every pull request ran it.

## Semantic naming

Semantic IDs follow this shape:

```text
<domain>.<operation>.<specialization>.<addressing>
```

Use only components that change the mathematical contract. Provider and tuning
details belong to implementation records. In particular, semantic IDs must not
contain:

- provider names: `triton`, `flagtree`, `cuda`, or `cpu`;
- storage policy such as `complex64`;
- optimization claims such as `fused`, `fast`, or `optimized`;
- lifecycle suffixes such as `v2`;
- application umbrellas such as `qml`.

`qml` is too broad to identify an operator. Quantum machine learning is instead
recorded as the workload tag `quantum_machine_learning`. For example, the
operation used by a variational classifier is
`statevector.apply.rx_rz_sequence.local`; its QML use is discoverable through
metadata without coupling the operator's identity to one application.

Stable catalog IDs such as `FQK-SV-001` are review handles. They do not encode a
version and are never reused for a different semantic.

## Current inventory

The catalog describes the code that already exists. It contains 32 semantics,
34 Triton implementation entry points, and five FlagTree TLE implementation
entry points; no planned kernel appears as an empty machine record.

| Catalog ID | Semantic ID | Implementation symbols |
| --- | --- | --- |
| FQK-SV-001 | `statevector.apply.matrix_1q.local` | `apply_complex64_local_1q`, `single_qubit_matrix`, `apply_complex64_local_1q_tle` (FlagTree TLE) |
| FQK-SV-002 | `statevector.apply.cnot.local` | `apply_complex64_local_cx_inplace` |
| FQK-SV-003 | `statevector.apply.cnot_sequence.local` | `apply_complex64_local_cx_segment`, `cx_sequence` |
| FQK-SV-004 | `statevector.apply.ry_rz_pair.local` | `ry_rz_pair` |
| FQK-SV-005 | `statevector.apply.rx_rz_sequence.local` | `repeated_rx_rz` |
| FQK-SV-006 | `statevector.distributed.transpose_apply_1q` | `apply_complex64_transpose_1q_inplace`, `apply_complex64_transpose_1q_tle_inplace` (FlagTree TLE) |
| FQK-SV-007 | `statevector.transport.control_subspace_pack` | `pack_complex64_control_one`, `pack_complex64_control_one_tle` (FlagTree TLE) |
| FQK-SV-008 | `statevector.transport.control_subspace_unpack` | `unpack_complex64_control_one`, `unpack_complex64_control_one_tle` (FlagTree TLE) |
| FQK-SV-009 | `statevector.apply.matrix_2q.local` | `apply_complex64_local_2q` |
| FQK-SV-010 | `statevector.apply.diagonal.local` | `apply_complex64_local_diagonal` |
| FQK-SV-011 | `statevector.apply.pauli_rotation_2q.local` | `apply_complex64_local_pauli_rotation_2q` |
| FQK-SV-013 | `statevector.apply.reversible_permutation_3q.local` | `apply_complex64_local_reversible_3q` |
| FQK-SV-014 | `statevector.apply.swap_sequence.local` | `apply_complex64_local_swap_sequence` |
| FQK-GR-001 | `gradient.vjp.adjoint_1q.local` | `fused_complex64_local_1q_vjp_adjoint` |
| FQK-GR-002 | `gradient.vjp.reversible_1q.local` | `fused_complex64_local_1q_reversible_vjp` |
| FQK-GR-003 | `gradient.vjp.adjoint_1q.sharded` | `fused_complex64_sharded_1q_vjp_adjoint`, `fused_complex64_sharded_1q_vjp_adjoint_tle` (FlagTree TLE) |
| FQK-GR-004 | `gradient.jacobian.rx_rz_sequence` | `repeated_rx_rz_tangents` |
| FQK-GR-005 | `gradient.jacobian.pauli_rotation_sequence_2q` | `repeated_rxx_ryy_rzz_tangents` |
| FQK-GR-006 | `gradient.forward_tangent.heisenberg_hva` | `heisenberg_hva_forward_tangents` |
| FQK-MPS-001 | `mps.contract.two_site_gate` | `fused_mps_two_site` |
| FQK-MPS-002 | `mps.contract.two_site_gate_projected` | `fused_mps_range_projection` |
| FQK-MPS-003 | `mps.contract.one_site_gate` | `fused_mps_one_site` |
| FQK-MPS-004 | `mps.environment.transfer_identity_z` | `fused_mps_environment_transfer` |
| FQK-MPS-005 | `mps.environment.transfer_channels` | `fused_mps_environment_channels` |
| FQK-MPS-006 | `mps.gradient.hermitian_observable_adjoint.local` | `fused_mps_hermitian_observable_adjoint` |
| FQK-MPS-007 | `mps.measurement.wire_probabilities.local` | `fused_mps_qubit_probabilities` |
| FQK-MPS-008 | `mps.sampling.collapse_wire.local` | `fused_mps_sampling_collapse` |
| FQK-MPS-009 | `mps.factorization.reduced_qr.local` | `reduced_pair_qr` |
| FQK-MPS-010 | `mps.contract.two_site_gate_qr.local` | `fused_gate_qr` |
| FQK-MPS-011 | `mps.factorization.svd_statistics.local` | `svd_bond_statistics` |
| FQK-MPS-012 | `mps.gates.ry_rz.local` | `trainable_rotations` |
| FQK-MPS-013 | `mps.factorization.frozen_projection.local` | `frozen_projection` |
| FQK-MEAS-001 | `measurement.probabilities.statevector` | `statevector_probabilities` |
| FQK-MEAS-002 | `measurement.expectation.pauli_product.statevector` | `statevector_pauli_expectation` |
| FQK-MEAS-003 | `measurement.probabilities.marginal.statevector` | `statevector_marginal_probabilities` |
| FQK-NUM-001 | `numerics.matmul.complex_batched` | `fused_complex_bmm` |
| FQK-NUM-002 | `numerics.matmul.complex_batched_layout` | `fused_complex_layout_bmm` |

Some current wrappers contain an internal PyTorch path for unsupported devices,
dtypes, or shapes. The implementation record marks this with
`internal_fallback=True`. This describes existing behavior; it does not mean
that a fallback is a second specialized implementation.

## Provider roles

The provider field records execution ownership, not semantic ownership:

- **PyTorch** is the correctness reference and the universal fallback.
- **Triton** is the direct in-repository GPU implementation line. It can evolve
  without waiting for another project and is the primary path for
  quantum-specific fusion and layout work.
- **FlagTree** is the shared compiler/kernel provider for operations that are
  useful across FlagOS projects and can satisfy the same semantic contract.
- **Torch-FL** may remain an auxiliary integration route, but it is not required
  between FlagQuantum and FlagTree. A direct provider adapter can implement the
  same catalog contract.

Provider selection belongs in dispatch policy outside this catalog. The catalog
describes capabilities and evidence; it does not choose a backend at import
time.

FlagTree also provides a Triton-compatible compiler substitution. Shared source
that runs unchanged under that substitution remains one `triton` implementation
record; it is not duplicated under `kernels/flagtree/` or counted twice in the
inventory. A `flagtree` implementation record is reserved for FlagTree-owned
source, required FlagTree extensions such as TLE, or a materially distinct
support matrix. The real-device compatibility lane in
[`tests/gpu/flagtree/`](../../../tests/gpu/flagtree) verifies distribution
ownership, active CUDA backend identity, dispatch provenance, and all current
shared Triton kernel families under FlagTree.

`FQKI-FLAGTREE-SV-001-A` is the first provider-owned FlagTree record. It reuses
the `statevector.apply.matrix_1q.local` semantic but requires FlagTree 0.7.0's
TLE `load` primitive. Vector state loads use TLE async annotations; the eight
matrix scalars deliberately use ordinary `tl.load`, because FlagTree 0.7.0's
NVIDIA lowering crashes when a scalar load is marked async. The wrapper verifies
that the installed `flagtree` distribution owns the `triton` namespace and maps
the CUDA runtime target to FlagTree's `nvidia` TLE whitelist before importing or
launching the extension. It is an explicit internal entry point and is not
selected by the default runtime.

The checked-in
[`flagtree_tle_local_1q_a800.json`](../../../artifacts/benchmarks/local/flagtree_tle_local_1q_a800.json)
artifact records 30 synchronized groups of 10 invocations for four fixed
complex64 state sizes on `jp-a800-171` and `jp-a800-172` with FlagTree 0.7.0.
The TLE wrapper reaches `0.866x` to `0.942x` the speed of the same gate using
shared Triton source, while reaching `1.016x` to `11.536x` the speed of the
PyTorch reference. Maximum absolute and relative L2 errors are `9.84e-7` and
`3.92e-8`. The canonical decision is `retain_explicit`: this proves a direct
FlagTree-owned provider slice and its fail-closed capability boundary, but does
not authorize default dispatch. It is bounded single-device development
evidence, not a release gate or scalability claim. Reproduce or validate it
with
[`benchmarks/flagtree_tle_local_1q.py`](../../../benchmarks/flagtree_tle_local_1q.py).

The same two-host artifact also establishes the dispatch window for
`FQKI-TRITON-SV-001-A`, the shared Triton forward implementation used by the
distributed statevector executor. Without an override, contiguous CUDA
`complex64` shards select it only for batch-one shapes with `2**10`, `2**16`,
`2**20`, or `2**24` amplitudes. Set `FQ_STATEVECTOR_TRITON_LOCAL_1Q=0` to use
the PyTorch route, or set it to `1` to opt into the catalog implementation for
other supported contiguous shapes. Across both A800 hosts, shared Triton is
`1.160x` to `12.247x` faster than the same-semantic PyTorch reference and wins
every measured case. The catalog route and its kill switch are covered by
runtime integration tests, so SV-001-A is `provisional` within this exact
default window. This is bounded single-device development evidence, not a
multi-rank scalability or release claim.

`FQKI-TRITON-SV-002-A` applies a fully local CNOT in place without allocating
basis indices or a dense gate matrix. Runtime dispatch is enabled by default
only for a contiguous CUDA `complex64` shard with shape `(1, 2**24)`. Set
`FQ_STATEVECTOR_TRITON_LOCAL_CX=0` to use the PyTorch path, or set it to `1` to
opt into the catalog implementation for another supported shape. The checked-in
[`statevector_local_cx_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_local_cx_dispatch_a800.json)
artifact records 30 synchronized groups of 10 invocations for three CNOT
addressing patterns in the default window, plus an excluded `2**20` boundary
case, on `jp-a800-171` and `jp-a800-172` under stock Triton 3.7.1 and FlagTree
0.7.0. The default window is bitwise exact and reaches `2.814x` to `4.697x`
the speed of a conservative same-semantic PyTorch indexed update across all 12
host, compiler, and addressing combinations. The excluded boundary records why
dispatch is shape-gated: FlagTree reaches only `0.830x` to `0.857x` there.
The runner rejects any default-eligible case below its `1.0x` floor, so SV-002-A
is `provisional` inside the measured window. This is bounded single-device
development evidence, not a multi-rank scalability or release claim. Reproduce
or validate it with
[`benchmarks/statevector_local_cx_dispatch.py`](../../../benchmarks/statevector_local_cx_dispatch.py).

`FQKI-TRITON-SV-003-A` composes a contiguous local CNOT sequence into one
out-of-place amplitude permutation. Immutable control and target positions are
cached per CUDA device and sequence, avoiding repeated device metadata
allocation. Automatic dispatch additionally requires dependency scheduling to
have changed the instruction order and is enabled only for a contiguous CUDA
`complex64` shard with shape `(1, 2**24)`; the fused path itself requires at
least two adjacent local CNOTs. Set `FQ_STATEVECTOR_TRITON_CX_SEGMENT=0` to
disable it, or set it to `1` to opt into another supported shape.

The checked-in
[`statevector_local_cx_segment_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_local_cx_segment_dispatch_a800.json)
artifact records 30 synchronized groups of 10 invocations for 2-, 4-, and
8-CNOT sequences in the default window, plus an excluded four-CNOT `2**20`
boundary, on `jp-a800-171` and `jp-a800-172` under stock Triton 3.7.1 and
FlagTree 0.7.0. Every case is bitwise exact. The default window reaches
`1.486x` to `1.772x` the speed of a conservative same-semantic PyTorch gather,
while the excluded boundary reaches only `0.360x` to `0.506x`. The runner
rejects any default-eligible case below its `1.0x` floor, so SV-003-A is
`provisional` inside this exact measured window. This is bounded single-device
development evidence, not a multi-rank scalability or release claim. Reproduce
or validate it with
[`benchmarks/statevector_local_cx_segment_dispatch.py`](../../../benchmarks/statevector_local_cx_segment_dispatch.py).

`FQKI-TRITON-SV-004-A` fuses a local RY followed by RZ into one out-of-place
statevector pass. Automatic dispatch is enabled only for contiguous CUDA
`complex64` states with shape `(1, 2**20)` or `(1, 2**24)`. Set
`FQ_TRITON_RY_RZ_PAIR=0` to disable it, or set it to `1` to opt into another
supported shape.

The checked-in
[`statevector_ry_rz_pair_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_ry_rz_pair_dispatch_a800.json)
artifact records 30 synchronized groups of 10 invocations for three wire
positions at `2**20` amplitudes and one at `2**24`, plus an excluded `2**8`
boundary, on `jp-a800-171` and `jp-a800-172` under stock Triton 3.7.1 and
FlagTree 0.7.0. Maximum absolute error is below `5.4e-7`. The default window
reaches `2.201x` to `11.896x` the speed of the same fused matrix through the
PyTorch layout-and-batched-matmul path. The excluded boundary shows why
dispatch is shape-gated: FlagTree reaches only `0.685x` to `0.694x` there.
The runner rejects any default-eligible case below its `1.0x` floor, so SV-004-A
is `provisional` inside this exact measured window. This is bounded
single-device development evidence, not a multi-rank scalability or release
claim. Reproduce or validate it with
[`benchmarks/statevector_ry_rz_pair_dispatch.py`](../../../benchmarks/statevector_ry_rz_pair_dispatch.py).

`FQKI-TRITON-SV-005-A` keeps an alternating local RX/RZ sequence inside one
persistent kernel launch. Circuit IR fusion selects it for contiguous CUDA
`complex64` statevectors whenever a wire has at least two complete RX/RZ pairs;
`FQ_TRITON_SINGLE_QUBIT_LOOP=0` disables the path. The implementation preserves
the existing PyTorch fallback and supports forward and backward execution.

The checked-in
[`statevector_rx_rz_sequence_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_rx_rz_sequence_dispatch_a800.json)
artifact records 30 synchronized groups of 10 invocations across six fixed
shapes: the absolute one-amplitude-pair boundary, shallow and deep sequences,
large pair counts, and a batched deep sequence. It covers `jp-a800-171` and
`jp-a800-172` under stock Triton 3.7.1 and FlagTree 0.7.0. Maximum absolute
error is below `2.2e-6`. Across the complete matrix, catalog dispatch reaches
`5.704x` to `28.868x` the speed of PyTorch eager and `9.576x` to `40.191x` the
speed of `torch.compile`. The runner rejects any case below either `1.0x`
floor, so SV-005-A is `provisional` under its structural dispatch gate.
This is bounded single-device development evidence, not a multi-rank
scalability or release claim. Reproduce or validate it with
[`benchmarks/statevector_rx_rz_sequence_dispatch.py`](../../../benchmarks/statevector_rx_rz_sequence_dispatch.py).

`FQKI-TRITON-SV-006-A` fuses the received half-shard transpose with a
one-qubit gate for contiguous CUDA `complex64` sharded statevectors. The
statevector runtime selects this shared Triton path by default when Triton is
available; `FQ_STATEVECTOR_TRITON_TRANSPOSE_1Q=0` retains the PyTorch fallback.

The checked-in
[`statevector_transpose_1q_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_transpose_1q_dispatch_a800.json)
artifact records 30 synchronized groups of 10 invocations across six fixed
cases: the two-amplitude boundary, small and large shards, both exchanged bit
values, varied bit positions, and a batched large shard. It covers
`jp-a800-171` and `jp-a800-172` under stock Triton 3.7.1 and FlagTree 0.7.0.
Maximum absolute error is below `3.4e-7`. Across the complete default window,
catalog dispatch reaches at least `1.297x` the speed of PyTorch eager and
`5.082x` the speed of `torch.compile`. The runner rejects any case below
either `1.0x` floor, so the shared SV-006-A implementation is `provisional`.
This is bounded single-device development evidence for the local compute
stage, not a multi-rank communication, scalability, or release claim.
Reproduce or validate it with
[`benchmarks/statevector_transpose_1q_dispatch.py`](../../../benchmarks/statevector_transpose_1q_dispatch.py).

`FQKI-FLAGTREE-SV-006-A` applies the same explicit provider boundary to the
fused distributed transpose and one-qubit gate. TLE async annotations cover
both the retained local half-shard and the received remote half-shard; matrix
scalars retain ordinary `tl.load` for the FlagTree 0.7.0 limitation above. The
wrapper validates the exact contiguous `[B, 2**n]` state and `[B, 2**(n-1)]`
received layouts before probing FlagTree, and default distributed dispatch
continues to select the shared Triton implementation.

The checked-in
[`flagtree_tle_transpose_1q_a800.json`](../../../artifacts/benchmarks/local/flagtree_tle_transpose_1q_a800.json)
artifact records 30 synchronized groups of 10 invocations for both exchanged
bit values and four fixed state sizes from `2**10` through `2**24` amplitudes
on `jp-a800-171` and `jp-a800-172` with FlagTree 0.7.0. TLE reaches `0.875x`
to `0.968x` the speed of the shared Triton implementation and `1.472x` to
`12.499x` the speed of the PyTorch reference. Maximum absolute and relative L2
errors are `4.81e-7` and `3.70e-8`. The canonical decision is
`retain_explicit`: the provider is correct and directly measurable but lacks a
cross-matrix performance win, so it does not authorize default dispatch. This
is single-device development evidence, not distributed scalability or release
evidence. Reproduce or validate it with
[`benchmarks/flagtree_tle_transpose_1q.py`](../../../benchmarks/flagtree_tle_transpose_1q.py).

`FQKI-TRITON-SV-007-A` packs the control-one subspace used by cross-shard CX
transport without materializing an address tensor. The distributed
statevector runtime selects it by default for contiguous CUDA `complex64`
statevectors when the catalog and compiler capability checks pass, while
preserving the indexed PyTorch fallback.

The checked-in
[`statevector_control_subspace_pack_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_control_subspace_pack_dispatch_a800.json)
artifact records 30 synchronized groups of 10 invocations across six fixed
cases: the one-element boundary, full and offset compressed ranges, varied
control-bit positions, state sizes through `2**24`, and a batched large state.
It covers `jp-a800-171` and `jp-a800-172` under stock Triton 3.7.1 and
FlagTree 0.7.0. Every result is exact against the indexed reference. Across
the complete default window, catalog dispatch reaches at least `1.366x` the
speed of PyTorch eager and `1.820x` the speed of `torch.compile`. The runner
rejects any case below either `1.0x` floor, so the shared SV-007-A
implementation is `provisional`. This is bounded single-device development
evidence for the local packing stage, not a multi-rank communication,
scalability, or release claim. Reproduce or validate it with
[`benchmarks/statevector_control_subspace_pack_dispatch.py`](../../../benchmarks/statevector_control_subspace_pack_dispatch.py).

`FQKI-TRITON-SV-008-A` scatters the received packed control-one subspace back
into a preallocated flat statevector without materializing an address tensor.
The distributed statevector runtime selects it by default for matching
contiguous CUDA `complex64` buffers when the catalog and compiler capability
checks pass, while preserving the indexed PyTorch fallback.

The checked-in
[`statevector_control_subspace_unpack_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_control_subspace_unpack_dispatch_a800.json)
artifact records 30 synchronized groups of 10 invocations across the same six
fixed boundary, offset, large-state, and batched cases as SV-007. It covers
`jp-a800-171` and `jp-a800-172` under stock Triton 3.7.1 and FlagTree 0.7.0.
Every result is exact against the indexed in-place scatter reference. Across
the complete default window, catalog dispatch reaches at least `1.679x` the
speed of PyTorch eager and `1.879x` the speed of `torch.compile`. The runner
rejects any case below either `1.0x` floor, so the shared SV-008-A
implementation is `provisional`. This is bounded single-device development
evidence for the local unpacking stage, not a multi-rank communication,
scalability, or release claim. Reproduce or validate it with
[`benchmarks/statevector_control_subspace_unpack_dispatch.py`](../../../benchmarks/statevector_control_subspace_unpack_dispatch.py).

`FQKI-FLAGTREE-SV-007-A` and `FQKI-FLAGTREE-SV-008-A` extend the same explicit
provider boundary to distributed-CX control-subspace pack and unpack. Their TLE
source uses async loads for the non-contiguous state gather and packed-buffer
read while preserving the established `flat_statevector` ↔ `packed_subspace`
semantic contract. The wrappers require contiguous CUDA `complex64` tensors,
validate the address range before probing FlagTree, and remain outside default
dispatch.

The checked-in
[`flagtree_tle_control_transport_a800.json`](../../../artifacts/benchmarks/local/flagtree_tle_control_transport_a800.json)
artifact records the same 30 synchronized groups of 10 invocations for pack and
unpack across four fixed state sizes from `2**10` through `2**24` amplitudes on
`jp-a800-171` and `jp-a800-172` with FlagTree 0.7.0. Against the existing shared
Triton source, TLE reaches `0.867x` to `0.921x` for pack and `0.828x` to
`0.972x` for unpack; all measured values are exact against the indexed
reference. The canonical decision is therefore `retain_explicit`: this
establishes a direct FlagTree transport provider and a reproducible optimization
surface, but does not authorize default dispatch. This is single-device
development evidence only, not a distributed scalability or release claim.
Reproduce or validate it with
[`benchmarks/flagtree_tle_control_transport.py`](../../../benchmarks/flagtree_tle_control_transport.py).

`FQKI-TRITON-SV-009-A` applies an arbitrary dense 4-by-4 matrix directly to
the four amplitudes addressed by two ordered local state bits. It avoids the
general PyTorch path's full-state permutation, contiguous materialization,
batched matrix multiplication, and inverse permutation. The wrapper accepts
contiguous CUDA `complex64` statevectors, a constant 4-by-4 matrix, two
distinct local bit positions, and an optional matching output buffer. Exact
input/output aliasing is supported because each Triton program loads its
complete disjoint four-amplitude group before storing any result. Public
statevector dispatch matches the input device and dtype against the catalog
and loads the selected implementation's registered launcher. Its default
rollout admits a contiguous CUDA `complex64` state, a contiguous same-device
constant 4-by-4 `complex64` matrix, batch size one or
four, and `2**16` through `2**24` amplitudes per state. Requests with gradients,
views, other dtypes, other batch sizes, or inputs outside that bounded window
keep the general PyTorch layout/BMM path. Set
`FQ_TRITON_TWO_QUBIT_MATRIX=0` to disable the route explicitly.

The checked-in
[`statevector_local_2q_a800.json`](../../../artifacts/benchmarks/local/statevector_local_2q_a800.json)
artifact records 30 counterbalanced, synchronized groups of 10 invocations for
five fixed shapes spanning 65,536 through 16,777,216 amplitudes, adjacent and
distant ordered bit pairs, and batch sizes one and four. It covers
`jp-a800-171` and `jp-a800-172` under stock Triton 3.7.1 and FlagTree 0.7.0.
Maximum absolute and relative L2 errors are `1.92e-6` and `7.45e-8`. Across
all 20 host/compiler/shape cases the direct wrapper reaches `1.374x` to
`6.099x` the speed of the exact PyTorch layout/BMM reference. The aggregate
decision is `eligible_for_dispatch_evaluation`, so SV-009-A is provisional
within this measured CUDA `complex64` window. This is bounded single-device
development evidence, not a framework-wide, distributed, or release claim.
Reproduce or validate it with
[`benchmarks/internal/evidence/statevector_local_2q_probe.py`](../../../benchmarks/internal/evidence/statevector_local_2q_probe.py).

The public-path
[`statevector_local_2q_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_local_2q_dispatch_a800.json)
artifact repeats that five-shape matrix through `_apply_matrix`, including
catalog authorization and rollout checks, against the exact public fallback.
It records 30 counterbalanced, synchronized groups of 10 invocations on both
A800 hosts and both compiler lanes. All 20 cases win at `1.046x` through
`6.963x`; maximum absolute and relative L2 errors are `1.94e-6` and `7.22e-8`.
This authorizes the bounded default route above, while remaining single-device
development evidence rather than a distributed scalability or release claim.
Reproduce or validate it with
[`benchmarks/statevector_local_2q_dispatch.py`](../../../benchmarks/statevector_local_2q_dispatch.py).

`FQKI-TRITON-SV-010-A` applies one- or two-qubit diagonal operators directly
to a flat statevector. It derives the operator-basis index from each
amplitude's local address, then performs one complex multiply without a
full-state permutation, contiguous materialization, or dense batched matrix
multiplication. The ordered qubit tuple defines the diagonal basis order. The
wrapper supports a shared diagonal or one diagonal per batch, contiguous CUDA
`complex64` states, and an optional matching output buffer; exact input/output
aliasing is safe because every amplitude is independent. It rejects gradient
inputs rather than silently detaching them.

The checked-in
[`statevector_local_diagonal_a800.json`](../../../artifacts/benchmarks/local/statevector_local_diagonal_a800.json)
artifact records 30 counterbalanced, synchronized groups of 10 invocations for
five fixed shapes spanning 65,536 through 16,777,216 amplitudes, one- and
two-qubit operators, distant ordered qubits, shared and batch-resolved
diagonals, and batch sizes one and four. It covers `jp-a800-171` and
`jp-a800-172` under stock Triton 3.7.1 and FlagTree 0.7.0. Maximum absolute and
relative L2 errors are `5.34e-7` and `3.63e-8`. Across all 20
host/compiler/shape cases the direct wrapper reaches `1.084x` to `7.617x` the
speed of the current PyTorch product reference. The aggregate decision is
`eligible_for_dispatch_evaluation`, so SV-010-A is provisional within this
measured CUDA `complex64` window. This is bounded single-device development
evidence, not a distributed or release claim. Reproduce or validate it with
[`benchmarks/internal/evidence/statevector_local_diagonal_probe.py`](../../../benchmarks/internal/evidence/statevector_local_diagonal_probe.py).

The public statevector path now selects SV-010-A by default for forward-only,
contiguous CUDA `complex64` states from `2**16` through `2**24` amplitudes,
batches one and four, and one- or two-qubit diagonal matrices. Shared matrices
and batch-resolved matrices are supported. Requests outside that measured
window, including gradient-bearing inputs, retain the established PyTorch path;
`FQ_TRITON_DIAGONAL_MATRIX=0` is the rollout kill switch. The checked-in
[`statevector_local_diagonal_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_local_diagonal_dispatch_a800.json)
artifact exercises the real catalog-authorized public call across both A800
hosts and both compiler lanes. All 20 cases meet the `1.0x` performance floor,
with public speedups from `1.431x` through `7.083x`; maximum absolute and
relative L2 errors remain `5.34e-7` and `3.63e-8`. Reproduce it with
[`benchmarks/statevector_local_diagonal_dispatch.py`](../../../benchmarks/statevector_local_diagonal_dispatch.py).

The semantic serves diagonal gates including Z, S, T, RZ, phase, CZ,
controlled phase, and RZZ in circuit simulation, QFT/QPE, QAOA, Hamiltonian
simulation, and variational workloads.

`FQKI-TRITON-SV-011-A` applies the structured rotations
`exp(-i theta XX / 2)`, `exp(-i theta YY / 2)`, and
`exp(-i theta ZZ / 2)` without materializing a dense four-by-four matrix or
permuting the statevector. XX and YY partition the state into disjoint paired
amplitudes, so each pair is loaded once and both outputs are written together;
ZZ uses its diagonal parity directly. The wrapper accepts a shared or
batch-resolved `cos(theta / 2) + i sin(theta / 2)` coefficient, two distinct
local qubits, contiguous CUDA `complex64` statevectors, and an optional
distinct output buffer. It is forward-only and fails closed for gradient
inputs.

The checked-in
[`statevector_pauli_rotation_2q_a800.json`](../../../artifacts/benchmarks/local/statevector_pauli_rotation_2q_a800.json)
artifact records 30 counterbalanced, synchronized groups of 10 invocations for
five fixed cases on `jp-a800-171` and `jp-a800-172` under stock Triton 3.7.1
and FlagTree 0.7.0. It covers XX, YY, and ZZ; adjacent, reversed, and distant
qubits; shared and batch-resolved parameters; and state sizes from `2**16`
through `2**24`. Maximum absolute and relative L2 errors are below `3.4e-7`
and `4.1e-8`. The four `2**16` measurements remain in the artifact as an
explicit excluded boundary: wrapper and launch overhead make that case reach
only about `0.69x` to `1.00x` the current product reference. The default
dispatch candidate window therefore begins at 20 qubits, where all 16
host/compiler/shape cases reach at least `1.62x` and as much as `7.13x` the
product reference. The aggregate decision is
`eligible_for_bounded_dispatch_evaluation`; runtime dispatch remains a
separate review step and must preserve the reference route below the measured
window. This is bounded single-device development evidence, not a distributed
or release claim. Reproduce or validate it with
[`benchmarks/internal/evidence/statevector_pauli_rotation_2q_probe.py`](../../../benchmarks/internal/evidence/statevector_pauli_rotation_2q_probe.py).

The public local-statevector executor now selects SV-011-A for isolated RXX,
RYY, and RZZ gates inside the exact measured CUDA `complex64` window:
`(batch, amplitudes)` equal to `(1, 2**20)`, `(1, 2**24)`, or
`(4, 2**20)`, with shared or batch-resolved `float32` angles. Unsupported
devices, dtypes, shapes, gradient inputs, and fused multi-gate steps preserve
the existing dense-matrix route. Set `FQ_TRITON_PAULI_ROTATION_2Q=0` to
disable the route without changing circuit semantics.

The checked-in
[`statevector_pauli_rotation_2q_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_pauli_rotation_2q_dispatch_a800.json)
artifact records the public catalog dispatch against the product path starting
from the same angle inputs. It contains 30 counterbalanced, synchronized groups
of 10 invocations for four fixed cases on both A800 hosts under stock Triton
3.7.1 and FlagTree 0.7.0. All 16 host/compiler/shape cases meet the `1.0x`
performance floor: observed speedups range from `1.450x` through `6.636x`,
maximum absolute error is below `3.4e-7`, and maximum relative L2 error is below
`4.1e-8`. The aggregate decision is `default_dispatch_enabled`. This remains
bounded single-device development evidence, not a release or distributed
scalability claim. Reproduce or validate it with
[`benchmarks/statevector_pauli_rotation_2q_dispatch.py`](../../../benchmarks/statevector_pauli_rotation_2q_dispatch.py).

This semantic is used by Ising interactions, Trotter and qDrift Hamiltonian
simulation, VQE and QAOA ansatz layers, quantum machine-learning circuits, and
spin-model or many-body dynamics.

`FQKI-TRITON-SV-013-A` applies CCX and controlled-SWAP as fixed
three-qubit permutations without materializing an eight-by-eight matrix,
permuting the complete state, or launching a batched matrix multiplication.
Each Triton program owns a disjoint eight-amplitude group and loads it in full
before storing, so exact input/output aliasing is safe. The wrapper accepts
three distinct ordered local qubits and contiguous CUDA `complex64`
statevectors. It is forward-only and fails closed for gradient-bearing inputs.

The checked-in
[`statevector_reversible_3q_a800.json`](../../../artifacts/benchmarks/local/statevector_reversible_3q_a800.json)
artifact records 30 counterbalanced, synchronized groups of 10 invocations for
five fixed cases on `jp-a800-171` and `jp-a800-172` under stock Triton 3.7.1
and FlagTree 0.7.0. It covers CCX and controlled-SWAP, adjacent, reversed, and
distant qubits, batches one and four, and state sizes from `2**16` through
`2**24`. Every output is bitwise identical to the exact layout/BMM reference.
The four `2**16` measurements remain as an explicit excluded boundary because
one FlagTree lane reaches only `0.770x`; the bounded default window therefore
begins at 20 qubits. All 16 direct-wrapper cases inside that window win by at
least `1.142x` and as much as `4.918x`.

The public statevector route is enabled by default only for the evidenced
`[1, 2**20]`, `[1, 2**24]`, and `[4, 2**20]` CUDA `complex64` shapes, with
distinct in-range qubits, no gradient-bearing state, and opcode `ccx` or
`cswap`. `FQ_TRITON_REVERSIBLE_3Q=0` restores the dense reference path. The
checked-in
[`statevector_reversible_3q_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_reversible_3q_dispatch_a800.json)
artifact applies the same 30-by-10 counterbalanced protocol to four public
dispatch cases on both hosts and compiler lanes. All 16 comparisons are
bitwise exact and win by `1.571x` through `5.125x`; its aggregate decision is
`default_dispatch_enabled`. This is bounded single-device development
evidence, not a release or distributed scalability claim. Reproduce or
validate the direct wrapper with
[`benchmarks/internal/evidence/statevector_reversible_3q_probe.py`](../../../benchmarks/internal/evidence/statevector_reversible_3q_probe.py).
Reproduce the public route with
[`benchmarks/statevector_reversible_3q_dispatch.py`](../../../benchmarks/statevector_reversible_3q_dispatch.py).

This semantic serves reversible arithmetic, Grover and amplitude-amplification
oracles, multi-controlled logic, Shor-style arithmetic blocks, and circuit
interoperability involving Toffoli or Fredkin gates.

`FQKI-TRITON-SV-014-A` fuses four through eight ordered local SWAP gates into
one statevector traversal. It computes the inverse composite bit permutation
for every output amplitude and therefore avoids the full-state materialization
performed after every individual PyTorch transpose. The wrapper accepts a
contiguous CUDA `complex64` statevector and a bounded ordered SWAP sequence.
It is forward-only, requires a distinct output buffer, and rejects shorter
sequences because the measured launch overhead does not beat the product path.

The checked-in
[`statevector_swap_sequence_a800.json`](../../../artifacts/benchmarks/local/statevector_swap_sequence_a800.json)
artifact records 30 counterbalanced, synchronized groups of 10 invocations for
five fixed cases on `jp-a800-171` and `jp-a800-172` under stock Triton 3.7.1
and FlagTree 0.7.0. It covers four, five, six, and eight ordered SWAPs,
state sizes from `2**16` through `2**24`, and batches one and four. All 20
host/compiler/shape cases are bitwise identical to repeated PyTorch SWAP
materialization and reach `1.293x` to `2.514x` its speed. The aggregate
decision is `eligible_for_dispatch_evaluation`.

The public statevector compiler now forms a fused step only for four through
eight adjacent SWAPs. Default dispatch additionally requires an evidenced
`[1, 2**16]`, `[1, 2**20]`, `[1, 2**24]`, or `[4, 2**20]` contiguous CUDA
`complex64` state with no gradient-bearing input. Shorter and longer sequences
retain the existing gate-by-gate route, and `FQ_TRITON_SWAP_SEQUENCE=0`
disables both the compiler fusion and kernel selection. The checked-in
[`statevector_swap_sequence_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_swap_sequence_dispatch_a800.json)
artifact applies the same 30-by-10 counterbalanced protocol to the five public
dispatch cases on both hosts and compiler lanes. All 20 comparisons are
bitwise exact and win by `1.234x` through `2.438x`; its aggregate decision is
`default_dispatch_enabled`.

This is bounded single-device development evidence, not a release or
distributed scalability claim. Reproduce or validate the direct wrapper with
[`benchmarks/internal/evidence/statevector_swap_probe.py`](../../../benchmarks/internal/evidence/statevector_swap_probe.py).
Reproduce the public route with
[`benchmarks/statevector_swap_sequence_dispatch.py`](../../../benchmarks/statevector_swap_sequence_dispatch.py).

This semantic serves QFT bit reversal, routing and layout permutations,
compiled-circuit canonicalization, and repeated SWAP networks emitted by
hardware-aware circuit transforms.

`FQKI-TRITON-GR-001-A` fuses a scalar gate-parameter VJP with the local
one-qubit adjoint update. The default reverse-mode runtime supplies a
preallocated adjoint output, while the kernel computes both that output and
the reduced real gradient without materializing the derivative state.

The checked-in
[`statevector_local_adjoint_vjp_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_local_adjoint_vjp_dispatch_a800.json)
artifact records 30 synchronized groups of 10 invocations across six fixed
cases: the one-pair boundary, varied local-bit positions, state sizes through
`2**24`, and a batched large state. It covers `jp-a800-171` and
`jp-a800-172` under stock Triton 3.7.1 and FlagTree 0.7.0. Maximum adjoint
absolute error is `5.34e-7`; maximum gradient absolute and relative errors are
`1.23e-4` and `3.79e-5`. Across the complete default window, catalog dispatch
reaches at least `2.049x` the speed of PyTorch eager and `5.771x` the speed of
`torch.compile`. The runner rejects any case below either `1.0x` performance
floor or the established adjoint/gradient tolerances, so the shared GR-001-A
implementation is `provisional`. This is bounded single-device development
evidence for the local reverse-mode kernel, not a distributed scalability or
release claim. Reproduce or validate it with
[`benchmarks/statevector_local_adjoint_vjp_dispatch.py`](../../../benchmarks/statevector_local_adjoint_vjp_dispatch.py).

`FQKI-TRITON-GR-002-A` combines the same scalar gate-parameter VJP with the
reversible local one-qubit step used by the in-place reverse-mode executor. In
one launch it restores the pre-gate ket, advances the adjoint state in place,
and reduces the real gradient, avoiding separate inverse-gate and derivative
state materialization.

The checked-in
[`statevector_reversible_vjp_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_reversible_vjp_dispatch_a800.json)
artifact records 30 synchronized single invocations across the same six fixed
boundary, local-bit, large-state, and batched cases as GR-001. Because this is
an in-place operator, every sample restores its ket and adjoint work buffers
from immutable inputs and synchronizes before timing; the restore is excluded
from the timed region. The matrix covers `jp-a800-171` and `jp-a800-172` under
stock Triton 3.7.1 and FlagTree 0.7.0. Maximum restored-ket absolute error is
`4.92e-7`, the next adjoint is exact for the measured rotation, and maximum
gradient absolute error is `6.72e-4`. Across the complete default window,
catalog dispatch reaches at least `1.890x` the speed of PyTorch eager and
`5.038x` the speed of `torch.compile`. The runner rejects any case below either
`1.0x` performance floor or the established state/gradient tolerances, so the
shared GR-002-A implementation is `provisional`. This is bounded single-device
development evidence for the reversible local reverse-mode kernel, not a
distributed scalability or release claim. Reproduce or validate it with
[`benchmarks/statevector_reversible_vjp_dispatch.py`](../../../benchmarks/statevector_reversible_vjp_dispatch.py).

`FQKI-TRITON-GR-003-A` fuses one rank's sharded one-qubit adjoint VJP after
the peer ket and adjoint chunks have arrived. It reads the local and remote
chunks once, emits the next local adjoint, and reduces that rank's real
gradient contribution without materializing the reconstructed two-row state.

The checked-in
[`statevector_sharded_adjoint_vjp_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_sharded_adjoint_vjp_dispatch_a800.json)
artifact records five fixed chunk shapes, both rank-basis branches, a batched
large chunk, both A800 hosts, and both stock Triton 3.7.1 and FlagTree 0.7.0.
Maximum next-adjoint absolute error is `5.34e-7` and maximum local-gradient
absolute error is `4.89e-4`. Across the complete default window, catalog
dispatch reaches at least `1.888x` the speed of PyTorch eager and `5.166x` the
speed of `torch.compile`. The runner rejects any case below either `1.0x`
performance floor or the established adjoint/gradient tolerances, so the
shared GR-003-A implementation is `provisional`. This is bounded single-device
development evidence for one rank's local post-exchange compute, not evidence
of communication overlap, multi-rank scalability, or release readiness.
Reproduce or validate it with
[`benchmarks/statevector_sharded_adjoint_vjp_dispatch.py`](../../../benchmarks/statevector_sharded_adjoint_vjp_dispatch.py).

`FQKI-FLAGTREE-GR-003-A` extends the explicit provider boundary to one rank's
sharded one-qubit adjoint VJP. The four complex local and remote ket/adjoint
streams use TLE async loads, while the selected matrix and derivative scalars
remain ordinary `tl.load` operations for the FlagTree 0.7.0 scalar-lowering
limitation. The wrapper validates matching nonempty contiguous CUDA `complex64`
chunks and a binary rank basis before probing FlagTree. Default distributed
reverse execution continues to select the shared Triton implementation.

The checked-in
[`flagtree_tle_sharded_adjoint_a800.json`](../../../artifacts/benchmarks/local/flagtree_tle_sharded_adjoint_a800.json)
artifact records 30 synchronized groups of 10 invocations for both rank-basis
values and four fixed chunk sizes from `2**10` through `2**24` elements on
`jp-a800-171` and `jp-a800-172` with FlagTree 0.7.0. TLE reaches `0.903x` to
`0.952x` the speed of shared Triton and `1.708x` to `17.375x` the speed of the
PyTorch reference. Maximum adjoint absolute and relative L2 errors are
`4.77e-7` and `4.08e-8`; maximum gradient absolute and relative errors are
`3.66e-4` and `7.42e-7`. The canonical decision is `retain_explicit`: the
provider establishes a directly measurable FlagTree gradient slice but lacks a
cross-matrix win, so it does not authorize default dispatch. This rank-local,
single-device result is development evidence, not distributed scalability or
release evidence. Reproduce or validate it with
[`benchmarks/flagtree_tle_sharded_adjoint.py`](../../../benchmarks/flagtree_tle_sharded_adjoint.py).

`FQKI-TRITON-GR-004-A` propagates every RX/RZ parameter tangent for a repeated
local rotation sequence in one persistent, parameter-major launch. This is the
Jacobian building block used by QNG-style metric construction and by other
workflows that need explicit tangents rather than one reverse-mode VJP.

The checked-in
[`statevector_rx_rz_tangent_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_rx_rz_tangent_dispatch_a800.json)
artifact records six fixed batch, pair-count, and depth shapes, including the
depth-one boundary, depth 64, and a batched large case, on `jp-a800-171` and
`jp-a800-172` under stock Triton 3.7.1 and FlagTree 0.7.0. The independent
baseline propagates the same parameter-major analytic tangents with ordinary
PyTorch operations and is also compiled with `torch.compile`. Maximum tangent
absolute and relative L2 errors are `1.92e-6` and `4.81e-7`. Across the full
default window, catalog dispatch reaches at least `9.641x` the speed of
PyTorch eager and `18.005x` the speed of `torch.compile`. The runner rejects
any case below either `1.0x` performance floor or the tangent tolerances, so
GR-004-A is `provisional` for this measured CUDA `complex64` window. This is
bounded single-device development evidence, not a framework-wide QNG or
distributed scalability claim. Reproduce or validate it with
[`benchmarks/statevector_rx_rz_tangent_dispatch.py`](../../../benchmarks/statevector_rx_rz_tangent_dispatch.py).

`FQKI-TRITON-GR-005-A` propagates every parameter tangent through repeated
RXX, RYY, and RZZ rotations in one persistent, parameter-major launch. It is
the explicit-Jacobian building block for two-qubit Pauli ansatz layers used by
Hamiltonian simulation, VQE-family workflows, and quantum geometric methods.

The checked-in
[`statevector_pauli_rotation_tangent_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_pauli_rotation_tangent_dispatch_a800.json)
artifact records six fixed batch, group-count, and depth shapes, including the
depth-one boundary, depth 32, a `2**14`-group case, and a batched case, on
`jp-a800-171` and `jp-a800-172` under stock Triton 3.7.1 and FlagTree 0.7.0.
The independent baseline analytically propagates the same RXX/RYY/RZZ tangents
with ordinary PyTorch operations, is checked against finite differences, and
is also compiled with `torch.compile`. Maximum tangent absolute and relative
L2 errors are `1.50e-6` and `4.50e-7`. Across the full default window, catalog
dispatch reaches at least `14.840x` the speed of PyTorch eager and `23.775x`
the speed of `torch.compile`. The runner rejects any case below either `1.0x`
performance floor or the tangent tolerances, so GR-005-A is `provisional` for
this measured CUDA `complex64` window. This is bounded single-device
development evidence, not a framework-wide algorithm or distributed
scalability claim. Reproduce or validate it with
[`benchmarks/statevector_pauli_rotation_tangent_dispatch.py`](../../../benchmarks/statevector_pauli_rotation_tangent_dispatch.py).

`FQKI-TRITON-GR-006-A` propagates the state and every parameter tangent through
the bond-resolved-phase Heisenberg HVA. The fused augmented-state path supplies
the explicit Jacobian used by quantum natural-gradient metric construction
without replaying one reverse-mode pass per parameter.

The checked-in
[`heisenberg_hva_forward_tangent_dispatch_a800.json`](../../../artifacts/benchmarks/local/heisenberg_hva_forward_tangent_dispatch_a800.json)
artifact records six fixed wire-count and depth shapes from the two-wire,
depth-one boundary through ten wires on `jp-a800-171` and `jp-a800-172` under
stock Triton 3.7.1 and FlagTree 0.7.0. The independent baseline propagates the
same state and parameter-major analytic tangents with ordinary PyTorch
operations, is checked against finite differences, and is also compiled with
`torch.compile`. Maximum state and tangent absolute errors are `1.20e-7` and
`1.50e-7`; their maximum relative L2 errors are `3.80e-7` and `3.69e-7`.
Across the full measured window, catalog dispatch reaches at least `4.194x`
the speed of PyTorch eager and `6.416x` the speed of `torch.compile`. The
runner rejects any case below either `1.0x` performance floor or the state and
tangent tolerances, so GR-006-A is `provisional` for this measured CUDA
`complex64` window. This is bounded single-device development evidence, not a
framework-wide QNG, HVA, or distributed scalability claim. Reproduce or
validate it with
[`benchmarks/heisenberg_hva_forward_tangent_dispatch.py`](../../../benchmarks/heisenberg_hva_forward_tangent_dispatch.py).

MPS canonical-transfer absorption is lowered to rank-three batched matrix
multiplication before provider selection. Its current runtime path uses
`torch.bmm`: A800 measurements show that the experimental NUM-001 Triton
implementation is not yet competitive for these shapes. NUM-001 must establish
a repeatable forward and backward win over this baseline before MPS dispatch
selects it. This keeps the mathematical lowering stable while allowing a later
Triton or FlagTree provider change without altering the MPS API.

[`benchmarks/complex_bmm_dispatch.py`](../../../benchmarks/complex_bmm_dispatch.py)
defines that promotion gate directly against `torch.bmm`, rather than against
the older `torch.einsum` development comparison. It records a fixed matrix of
canonical-transfer shapes, counterbalances baseline and candidate order, and
measures forward and forward-plus-backward paths independently. The canonical
aggregate authorizes runtime dispatch only when every shape wins on both
`jp-a800-171` and `jp-a800-172` under both stock Triton and FlagTree compiler
lanes. A partial forward win is diagnostic evidence, not dispatch authority.

The checked-in
[`complex_bmm_dispatch_a800.json`](../../../artifacts/benchmarks/local/complex_bmm_dispatch_a800.json)
artifact records 30 synchronized groups of 10 invocations after 20 warmups for
ten fixed right- and left-going canonical-transfer shapes. It covers both A800
hosts under stock Triton 3.7.1 and FlagTree 0.7.0. Maximum forward and gradient
absolute errors are `3.06e-5` and `6.11e-5`. Across the complete matrix, the
experimental Triton implementation reaches `0.186x` to `0.903x` the
`torch.bmm` forward speed and `0.278x` to `0.546x` its forward-plus-backward
speed. The canonical aggregate therefore records
`runtime_dispatch_authorized=false`: NUM-001 remains experimental and MPS
continues to use `torch.bmm`. This is bounded single-device development
evidence, not a release gate or scalability claim. Reproduce or validate it
with the runner above.

`FQKI-TRITON-MEAS-001-A` computes the full flat-statevector probability tensor
and its first-order complex gradient. Runtime dispatch is enabled by default
only for contiguous CUDA `complex64` statevectors with shape `(1, 2**24)`, no
conjugate or negative view bits, and the complete canonical wire order. Set
`FQ_TRITON_STATEVECTOR_PROBABILITIES=0` to use the PyTorch reference path
explicitly. All other shapes, layouts, devices, dtypes, and wire orders return
to the existing reference path before importing Triton. The checked-in
[`statevector_probability_kernel_a800.json`](../../../artifacts/benchmarks/local/statevector_probability_kernel_a800.json)
artifact records 30 synchronized groups of 10 invocations for five fixed
complex64 shapes from 1,024 through 16,777,216 amplitudes on `jp-a800-171` and
`jp-a800-172` with stock Triton 3.7.1. Maximum probability and gradient absolute
errors are `9.32e-10` and `3.34e-8`. Triton reaches `0.564x` to `2.999x` the
PyTorch forward speed and `0.886x` to `3.078x` the PyTorch forward/backward
speed. The approximately `3x` win is confined to the 16,777,216-amplitude case;
smaller cases remain at parity or slower, so the canonical decision is
`retain_experimental`; this direct evidence alone does not authorize broader
dispatch. Reproduce or validate the direct kernel evidence with
[`benchmarks/statevector_probability_kernel.py`](../../../benchmarks/statevector_probability_kernel.py).

The checked-in
[`statevector_probability_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_probability_dispatch_a800.json)
artifact measures the complete public full-probability path for the exact
default window on `jp-a800-171` and `jp-a800-172`, under stock Triton 3.7.1 and
FlagTree 0.7.0. Across all four host/compiler runs, public forward dispatch is
`1.732x` to `1.742x` faster than the identical public path with the kernel
disabled, and forward plus backward is `1.586x` to `1.605x` faster. Maximum
probability and gradient absolute errors are `1.14e-13` and `5.21e-10`; maximum
relative L2 errors are `6.65e-8` and `4.82e-8`. The runner rejects any host,
compiler, or direction below its `1.0x` floor. The canonical aggregate records
`eligible_for_default`, so MEAS-001 is now a `provisional` implementation with
default dispatch inside this exact measured window and the explicit kill switch
above. This is bounded single-device development evidence against the identical
public PyTorch path, not a release gate, framework-wide comparison, or
scalability claim. Reproduce or validate it with
[`benchmarks/statevector_probability_dispatch.py`](../../../benchmarks/statevector_probability_dispatch.py).

`FQKI-TRITON-MEAS-002-A` evaluates exact Pauli-product expectations directly
from a batched flat statevector. It fuses basis-index permutation, X/Y/Z phase,
and complex inner-product work, and its explicit backward computes the complex
gradient of the real expectation. Wire zero addresses the most-significant
statevector bit, matching the simulation contract. Runtime dispatch is enabled
by default only for contiguous CUDA `complex64` statevectors. The dispatched
shape is exactly `(1, 2**24)`, the state must have no conjugate or negative view
bits, and the Pauli product must be exactly `X0 * Y12 * Z23`. Set
`FQ_TRITON_STATEVECTOR_PAULI_EXPECTATION=0` to use the PyTorch reference path
explicitly. All other shapes, layouts, devices, dtypes, and Pauli products
return to the existing reference path before importing Triton. The checked-in
[`statevector_pauli_expectation_kernel_a800.json`](../../../artifacts/benchmarks/local/statevector_pauli_expectation_kernel_a800.json)
artifact records 30 synchronized groups of 10 invocations for five fixed
three-factor Pauli products over complex64 shapes from 1,024 through 16,777,216
amplitudes on `jp-a800-171` and `jp-a800-172` with stock Triton 3.7.1. Maximum
expectation absolute and relative L2 errors are `5.59e-9` and `2.75e-7`; the
explicit gradient matches exactly for this matrix. Against FlagQuantum's
current sequential PyTorch Pauli-product reference, Triton reaches `5.239x` to
`36.581x` the forward speed and `4.627x` to `37.859x` the forward/backward
speed. The evidence covers one operator pattern and two development hosts, so
the canonical decision remains `retain_experimental`; this direct evidence
alone does not authorize broader dispatch. Reproduce or validate the direct
kernel evidence with
[`benchmarks/statevector_pauli_expectation_kernel.py`](../../../benchmarks/statevector_pauli_expectation_kernel.py).

The checked-in
[`statevector_pauli_expectation_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_pauli_expectation_dispatch_a800.json)
artifact measures the complete public `Circuit.expectation_ps` path for the
exact default window on `jp-a800-171` and `jp-a800-172`, under stock Triton
3.7.1 and FlagTree 0.7.0. Across all four host/compiler runs, public forward
dispatch is `39.313x` to `40.997x` faster than the identical public path with
the kernel disabled, and forward plus backward is `41.350x` to `54.467x`
faster. Maximum expectation absolute and relative L2 errors are `5.83e-11` and
`1.58e-7`; the explicit gradient matches exactly. The runner rejects any host,
compiler, or direction below its `1.0x` floor. The canonical aggregate records
`eligible_for_default`, so MEAS-002 is now a `provisional` implementation with
default dispatch inside this exact measured window and the explicit kill switch
above. This is bounded single-device development evidence against the identical
public PyTorch path, not a release gate, framework-wide comparison, or
scalability claim. Reproduce or validate it with
[`benchmarks/statevector_pauli_expectation_dispatch.py`](../../../benchmarks/statevector_pauli_expectation_dispatch.py).

`FQKI-TRITON-MEAS-003-A` computes a joint marginal distribution directly from
a batched flat statevector without materializing the full probability tensor.
Wire zero addresses the most-significant statevector bit, and output bits retain
the exact order requested by the caller. The direct Triton path accepts
contiguous CUDA `complex64` statevectors with at most 30 wires and selections of
at most eight wires. The measured Triton window requires at least `2**16`
amplitudes per statevector and `2**20` amplitudes across the batch; other valid
inputs retain an exact differentiable PyTorch fallback. Runtime dispatch is
enabled by default only for a contiguous CUDA `complex64` statevector with
shape `(1, 2**24)` and exactly four selected wires. Set
`FQ_TRITON_STATEVECTOR_MARGINAL_PROBABILITIES=0` to use the PyTorch reference
path explicitly. All other shapes, devices, dtypes, and selections return to
the existing reference path before importing Triton. The checked-in
[`statevector_marginal_probability_kernel_a800.json`](../../../artifacts/benchmarks/local/statevector_marginal_probability_kernel_a800.json)
artifact records 30 synchronized groups of 10 invocations for five fixed
complex64 workloads from 1,048,576 through 16,777,216 total amplitudes on
`jp-a800-171` and `jp-a800-172` with stock Triton 3.7.1. Maximum probability
and gradient absolute errors are `1.49e-8` and `5.27e-9`. Against the exact
same-semantic eager PyTorch reference, Triton reaches `1.080x` to `2.724x` the
forward speed and `1.014x` to `3.625x` the forward/backward speed; every fixed
host/workload result must remain at or above the runner's `1.0x` performance
floor. The evidence covers one dtype and two development hosts, so the
canonical decision remains `retain_experimental`; it does not authorize
broader default dispatch or a release claim. Reproduce or validate the direct
kernel evidence with
[`benchmarks/statevector_marginal_probability_kernel.py`](../../../benchmarks/statevector_marginal_probability_kernel.py).

The checked-in
[`statevector_marginal_probability_dispatch_a800.json`](../../../artifacts/benchmarks/local/statevector_marginal_probability_dispatch_a800.json)
artifact measures the complete public marginal-probability path for the exact
default window on `jp-a800-171` and `jp-a800-172`, under stock Triton 3.7.1 and
FlagTree 0.7.0. Across all four host/compiler runs, public forward dispatch is
`1.93x` to `2.17x` faster than the identical public path with the kernel
disabled, and forward plus backward is `1.67x` to `2.05x` faster. Maximum
probability and gradient absolute errors are `7.45e-9` and `2.61e-10`. The
runner rejects any host, compiler, or direction below its `1.0x` floor. The
canonical aggregate records `eligible_for_default`, so MEAS-003 is now a
`provisional` implementation with default dispatch inside this exact measured
window and the explicit kill switch above. This is bounded single-device
development evidence, not a release gate, framework-wide comparison, or
scalability claim. Reproduce or validate it with
[`benchmarks/statevector_marginal_probability_dispatch.py`](../../../benchmarks/statevector_marginal_probability_dispatch.py).

The density-matrix simulator's operator products are the same rank-three batched
complex matrix multiplication as NUM-001, and it is the first wired consumer of
that semantic. `flagquantum/simulation/density_matrix/dispatch.py` asks the route
question once, from the operands' own declared device and precision, and the
simulator contracts through `torch.bmm` only where the catalog declares no
implementation. No measured comparison against `torch.bmm` is claimed for the
density-matrix shapes, so the route is recorded rather than described as faster:
both routes are counted and `density_matmul_route_stats()` reports how many
products took each, which makes a change of route observable without a benchmark.
The MPS canonical-transfer path above is unchanged and still uses `torch.bmm`.

The shared helpers in `flagquantum/simulation/kernels/dispatch.py` derive the
device and dtype from the operands and return an evidenced catalog entry. The
execution path carries that entry through to the loader, which reads its module
and symbol. Each caller owns its rollout window, input layout, and fallback.
Density matmul and layout BMM prefer their existing implementation IDs among
compatible entries. The density matmul forward path also requires backward
support when autograd tracks either operand.

Runtime's statevector decisions keep the selected catalog record for local
gates, transpose, transport, and adjoints. The record supplies the launcher
and the identifier reported in execution evidence. Rank ownership, exchanges,
and rollout policy stay in Runtime. A layout BMM implementation can raise
`LayoutBMMRankError` when a valid layout exceeds its addressable rank;
Simulation owns the reference contraction in that case.

The MPS-001 two-site gate-contraction route is opt-in through
`FQ_TRITON_MPS_TWO_SITE=1`. The single-pair path authorizes the exact catalog
entry for contiguous CUDA `complex64` tensors outside reverse execution once
the contraction contains at least `2**12` elements. The optimized route is
inference-forward-only: calls requiring gradients retain the differentiable
PyTorch contraction because the current custom autograd backward recomputes an
intermediate and does not provide a repeatable speedup. Equal-shape spatial
buckets use the same catalog route from `2**18` elements when none of their
inputs requires gradients. Calls outside those contracts retain the existing
PyTorch contraction, and both routes feed the unchanged downstream SVD or QR
factorization. Catalog authorization is cached by device and dtype, and the
Triton launch is autotuned by contraction shape and gate batching.

The checked-in
[`mps_two_site_dispatch_a800.json`](../../../artifacts/benchmarks/local/mps_two_site_dispatch_a800.json)
artifact preserves 50 synchronized groups of 10 invocations for each of four
fixed contraction shapes after 100 warmups on `jp-a800-171` and
`jp-a800-172`, under stock Triton 3.7.1 and FlagTree 0.7.0. Across all 16 host,
compiler, and shape combinations, the catalog-authorized forward contraction
ranges from `1.03x` to `1.73x` versus eager PyTorch and from `3.78x` to `5.02x`
versus its warm compiled reference. The direct wrapper ranges from `1.10x` to
`1.81x` versus eager. Forward plus backward remains a diagnostic measurement,
ranging from `0.98x` to `1.30x` versus eager; it is not runtime-eligible and is
not part of the performance gate. Maximum forward
absolute and relative L2 error are `4.20e-9` and `2.95e-7`; maximum gradient
absolute and relative L2 error are `3.49e-7` and `3.33e-7`. The v2 evidence
contract rejects any runtime-eligible forward case at or below `1.0x`; the
canonical aggregate records `performance_gate_passed`. MPS-001 is therefore
`provisional`, while dispatch remains `retain_opt_in` because this
microbenchmark excludes the downstream MPS factorization. The warm compiled complex baseline
also carries PyTorch Inductor's warning that complex code generation may be
worse than eager, so it is a compatibility baseline rather than evidence of an
optimized complex kernel. This is bounded development hardware evidence, not a
release gate or scalability claim. Reproduce or validate it with
[`benchmarks/mps_two_site_dispatch.py`](../../../benchmarks/mps_two_site_dispatch.py).

MPS-002 projects a gated two-site update into the deterministic fixed-rank QR
range without first materializing the complete two-site matrix. The higher
fixed-rank algorithm remains opt-in through `FQ_MPS_FIXED_RANK_QR=1`, and its
Triton projection is enabled by default once that algorithm is selected. Set
`FQ_TRITON_MPS_PROJECTED_TWO_SITE=0` to disable only the projected kernel.
Eligible calls are contiguous CUDA `complex64` inference inputs; training
retains the differentiable eager projection because MPS-002 is forward-only.
The public fixed-rank path performs the same QR and reduced contraction after
either projection implementation.

The checked-in
[`mps_projected_two_site_dispatch_a800.json`](../../../artifacts/benchmarks/local/mps_projected_two_site_dispatch_a800.json)
artifact preserves 30 synchronized groups of 10 invocations for each of four
fixed shapes and ranks on `jp-a800-171` and `jp-a800-172`, under stock Triton
3.7.1 and FlagTree 0.7.0. Version 2 times all seven paths in alternating forward
and reverse order for every repeat, with peak-memory collection isolated from
timing, so launch order and allocator probes cannot systematically favor one
implementation. Across all 16 host, compiler, and shape combinations, the
direct projected kernel ranges from `1.63x` to `5.49x` versus the eager
non-materializing projection and from `1.21x` to `2.38x` versus materialized
PyTorch. The catalog path ranges from `1.61x` to `5.02x` versus eager and from
`5.81x` to `8.42x` versus the warm compiled projection. The complete opt-in
fixed-rank factorization ranges from `1.0009x` to `1.29x` versus eager.

The kernel's incremental peak allocation is lower in every measured case, by
`5x` to `41x` versus the eager non-materializing projection and by `12x` versus
the materialized baseline. Maximum sample absolute and relative L2 error are
`1.04e-8` and `5.08e-7`; maximum factorized reconstruction absolute and
relative L2 error are `2.11e-8` and `1.20e-6`, and maximum
subspace-projector absolute and relative L2 error are `9.59e-7` and `1.98e-6`.
The canonical aggregate records `eligible_for_default` for the projected
kernel inside the fixed-rank path, with no dispatch blockers, so MPS-002 is
`provisional`. Fixed-rank QR itself remains `retain_opt_in` because it is
approximate and does not measure discarded weight. The weakest complete-path
margin is only `1.0009x`, so future environment changes must revalidate the
all-case gate before broadening the fixed-rank rollout. The warm compiled
complex baseline carries PyTorch Inductor's warning that complex code
generation may be worse than eager. This is bounded development hardware
evidence, not a release gate or scalability claim. Reproduce or validate it with
[`benchmarks/mps_projected_two_site_dispatch.py`](../../../benchmarks/mps_projected_two_site_dispatch.py).

The MPS-003 one-site gate route is enabled by default inside its measured
support window. Set `FQ_TRITON_MPS_ONE_SITE=0` to disable it explicitly. Direct
single-site calls and compiled site buckets authorize the exact catalog entry
for contiguous CUDA `complex64` tensors and two-by-two gates once the flattened
batch-by-bond contraction contains at least `2**12` elements. The custom
autograd boundary preserves tensor and gate gradients; disabled or unsupported
calls retain the existing eager or compiled real/imaginary PyTorch contraction.

The checked-in
[`mps_one_site_dispatch_a800.json`](../../../artifacts/benchmarks/local/mps_one_site_dispatch_a800.json)
artifact preserves 30 synchronized groups of 10 invocations for each of five
fixed site-bucket shapes on `jp-a800-171` and `jp-a800-172`, under stock Triton
3.7.1 and FlagTree 0.7.0. Across all 20 host, compiler, and shape combinations,
the complete public dispatch path is `1.09x` to `1.46x` faster than eager
PyTorch and `1.61x` to `2.53x` faster than its warm compiled reference for the
forward direction. Forward plus backward is `1.22x` to `2.80x` faster than
eager and `1.34x` to `2.27x` faster than warm compiled, with maximum forward
absolute error `1.06e-8` and exact gradients for the measured inputs. The
direct wrapper ranges from `0.55x` to `5.25x` for forward and `0.88x` to
`1.13x` for forward plus backward, so the artifact does not claim a direct
microbenchmark win on every shape. The canonical aggregate nevertheless
records `eligible_for_default` because the complete public path wins in both
directions against both public baselines. MPS-003 is therefore the first
`provisional` catalog implementation and uses default dispatch within the
measured support window, with the explicit environment kill switch above. The
result is bounded development hardware evidence, not a release gate or
scalability claim. Reproduce or validate it with
[`benchmarks/mps_one_site_dispatch.py`](../../../benchmarks/mps_one_site_dispatch.py).

The MPS-004 identity/Pauli-Z environment-transfer route is enabled by default
inside its measured support window. Set `FQ_TRITON_MPS_ENVIRONMENT=0` to disable
it explicitly. Dispatch authorizes the exact catalog entry before importing
Triton and selects it only for contiguous CUDA `complex64` forward inputs
without gradients, bond dimensions at most 32, and contraction work at most
`2**22`. Other inputs remain on the existing PyTorch eager or compiled path,
and route counts are exposed through `site_kernel_stats()`.

The checked-in
[`mps_environment_dispatch_a800.json`](../../../artifacts/benchmarks/local/mps_environment_dispatch_a800.json)
artifact preserves 30 synchronized groups of 10 invocations for each Identity
and Pauli-Z case on `jp-a800-171` and `jp-a800-172`, under stock Triton 3.7.1
and FlagTree 0.7.0. Across the fixed eight-case support matrix, the direct
kernel wrapper is `1.39x` to `8.90x` faster than the equivalent PyTorch einsum.
The complete public dispatch path is `3.08x` to `10.60x` faster than the eager
reference and `2.09x` to `7.09x` faster than its warm compiled reference, with
maximum absolute error `2.53e-8`. The canonical aggregate records
`eligible_for_default`, and MPS-004 is now a `provisional` implementation with
default dispatch inside the measured window and the explicit kill switch above.
The result is bounded development hardware evidence, not a release gate or
scalability claim. Reproduce or validate it with
[`benchmarks/mps_environment_dispatch.py`](../../../benchmarks/mps_environment_dispatch.py).

MPS-005 groups as many as eight observable channels in each Triton program so
the channels reuse site-tensor loads. The route is enabled by default inside
its measured support window and shares the explicit
`FQ_TRITON_MPS_ENVIRONMENT=0` kill switch with MPS-004. Its implementation
supports contiguous CUDA `complex64` forward inputs without gradients, at most
32 channels, bond dimensions at most 16, and contraction work at most `2**23`.
The wrapper keeps the exact PyTorch contraction as its explicit fallback
outside that measured window. Eligible multi-channel transfers authorize the
exact MPS-005 catalog entry and are reported separately through
`site_kernel_stats()`.

The checked-in
[`mps_environment_channels_dispatch_a800.json`](../../../artifacts/benchmarks/local/mps_environment_channels_dispatch_a800.json)
artifact preserves 30 synchronized groups of 10 invocations for each of five
fixed channel-transfer shapes on `jp-a800-171` and `jp-a800-172`, under stock
Triton 3.7.1 and FlagTree 0.7.0. Across all 20 host, compiler, and shape
combinations, the complete public dispatch path is `1.03x` to `4.21x` faster
than eager PyTorch and `3.69x` to `8.48x` faster than its warm compiled
reference, with maximum absolute error `3.22e-8`. The direct kernel wrapper is
`0.79x` to `6.76x` the speed of the direct einsum: FlagTree 0.7.0 loses that
microbenchmark at the largest `16 x 8 x 16 x 16` boundary shape on both hosts,
while the public dispatch path still wins against both public baselines. The
canonical aggregate records `eligible_for_default`, and MPS-005 is now a
`provisional` implementation with default dispatch inside the measured window
and the explicit shared kill switch above. The result is bounded development
hardware evidence, not a release gate or scalability claim. Reproduce or
validate it with
[`benchmarks/mps_environment_channels_dispatch.py`](../../../benchmarks/mps_environment_channels_dispatch.py).

MPS-006 evaluates the local tensor VJP of a Hermitian observable contribution
without constructing a per-site autograd graph. Hermitian left and right
environments and a Hermitian two-by-two operator make the two Wirtinger terms
equal, so the implementation computes one contraction and scales it by two.
The Triton path supports contiguous CUDA `complex64` inputs, bond dimensions at
most 64, and at most `2**25` scalar contraction work; its wrapper uses the same
closed-form PyTorch contraction outside that measured window. Runtime dispatch
is enabled by default inside that window and additionally requires the caller
to establish the Hermitian semantic invariant. Set
`FQ_TRITON_MPS_OBSERVABLE_ADJOINT=0` to use the reference path explicitly.
Other inputs retain the existing per-site autograd path. Route and fallback
counts are exposed by `site_kernel_stats()`, while catalog-route events report
the exact semantic and implementation IDs plus the active Triton or FlagTree
compiler provenance.
The checked-in
[`mps_observable_adjoint_dispatch_a800.json`](../../../artifacts/benchmarks/local/mps_observable_adjoint_dispatch_a800.json)
artifact preserves all 30 synchronized samples per case, peak memory, accuracy,
compiler identity, and environment metadata from `jp-a800-171` and
`jp-a800-172`. Its fixed four-shape matrix records a `5.20x` to `24.84x`
speedup over the same PyTorch autograd semantic with stock Triton 3.7.1 and a
`3.13x` to `9.97x` speedup with FlagTree 0.7.0. The canonical aggregate records
`eligible_for_default`, and MPS-006 is now a `provisional` implementation with
default dispatch inside the measured window and the explicit kill switch
above. This is bounded development hardware evidence, not a release gate or
scalability claim. Reproduce or validate it with
[`benchmarks/mps_observable_adjoint_dispatch.py`](../../../benchmarks/mps_observable_adjoint_dispatch.py).

MPS-007 fuses the complex magnitude, left/right bond reduction, and
normalization needed to obtain the two physical-index probabilities at one MPS
site. Its implementation supports contiguous CUDA `complex64` tensors without
gradients and at most `2**12` left-by-right bond elements; the wrapper retains
the exact PyTorch reduction for other inputs. Runtime dispatch is enabled by
default inside that measured window. Set
`FQ_TRITON_MPS_WIRE_PROBABILITIES=0` to use the reference path explicitly.
Eligible calls from the public MPS sampling path authorize the exact MPS-007
catalog entry before importing Triton. Route and fallback counts are exposed
through `site_kernel_stats()`, and the first catalog-route event in each
statistics window includes the active stock Triton or FlagTree compiler
provenance. The Triton result is already normalized, so the public path returns
it directly and enqueues finite-value validation with `torch._assert_async`
instead of synchronizing the host for every wire.

The checked-in
[`mps_wire_probability_dispatch_a800.json`](../../../artifacts/benchmarks/local/mps_wire_probability_dispatch_a800.json)
artifact preserves 30 synchronized groups of 100 invocations for each case on
`jp-a800-171` and `jp-a800-172`, under stock Triton 3.7.1 and FlagTree 0.7.0.
Across the fixed sequential-sampling shape matrix, the direct kernel wrapper is
`2.14x` to `3.42x` faster than the equivalent PyTorch reduction, with maximum
absolute error `8.94e-8`. After removing redundant normalization and replacing
per-qubit host synchronization with device-side asynchronous validation, the
complete public dispatch path is `1.27x` to `1.40x` faster across all 16
host/compiler/shape cases. The canonical aggregate records
`eligible_for_default`, and MPS-007 is now a `provisional` implementation with
default dispatch inside the measured window and the explicit kill switch
above. This is bounded development-hardware evidence, not a release gate or
scalability claim.
Reproduce or validate it with
[`benchmarks/mps_wire_probability_dispatch.py`](../../../benchmarks/mps_wire_probability_dispatch.py).

MPS-008 is the forward-only sampled-wire update that follows MPS-007 in
sequential MPS sampling. It selects the measured physical slice, normalizes the
resulting right boundary, contracts that boundary into the next site, and
materializes the collapsed basis tensor. Runtime dispatch is enabled by default
for non-terminal sampling steps with contiguous CUDA `complex64` inputs, no
gradients, and both bond dimensions at most 64. Set
`FQ_TRITON_MPS_SAMPLING_COLLAPSE=0` to retain the exact PyTorch update. Terminal
wires and unsupported inputs stay on that reference path. Eligible calls
authorize the exact MPS-008 catalog entry before importing Triton, and route
and fallback counts are exposed through `site_kernel_stats()`.

The checked-in
[`mps_sampling_collapse_a800.json`](../../../artifacts/benchmarks/local/mps_sampling_collapse_a800.json)
artifact preserves 30 synchronized groups of 10 invocations for five fixed
sampling-step shapes on `jp-a800-171` and `jp-a800-172`, under stock Triton
3.7.1 and FlagTree 0.7.0. Across all 20 host, compiler, and shape cases, the
direct wrapper is `1.435x` to `1.785x` faster than the exact PyTorch semantic.
Maximum absolute and relative L2 error are `1.20e-6` and `1.97e-7`. The
aggregate decision is `eligible_for_dispatch_evaluation`: this authorizes a
separate public-path benchmark and dispatch review, not by itself default
routing, a release gate, or a scalability claim. Reproduce or validate it with
[`benchmarks/internal/evidence/mps_sampling_collapse_probe.py`](../../../benchmarks/internal/evidence/mps_sampling_collapse_probe.py).

The checked-in
[`mps_sampling_collapse_dispatch_a800.json`](../../../artifacts/benchmarks/local/mps_sampling_collapse_dispatch_a800.json)
artifact measures the direct wrapper and complete `_collapse_sampled_wire`
route with a balanced Latin-square order across all four measured operations.
It preserves 32 synchronized groups of 10 invocations for the same five shapes
on `jp-a800-171` and `jp-a800-172`, under stock Triton 3.7.1 and FlagTree 0.7.0.
Across all 20 host, compiler, and shape cases, the complete public dispatch path
is `1.337x` to `1.624x` faster than the identical public path with MPS-008
disabled; the direct wrapper is `1.419x` to `1.765x` faster than its exact
PyTorch semantic. Maximum absolute and relative L2 error are `1.20e-6` and
`1.97e-7`. The canonical aggregate records `eligible_for_default`, so MPS-008
is now a `provisional` implementation with default dispatch inside the measured
window and the explicit kill switch above. This remains bounded single-device
development evidence, not a release gate or scalability claim. Reproduce or
validate it with
[`benchmarks/mps_sampling_collapse_dispatch.py`](../../../benchmarks/mps_sampling_collapse_dispatch.py).

NUM-002 contracts the explicit non-view layout `azcb,czdb->zad` as a strided
complex batched matrix multiplication, avoiding canonical input
materialization. The checked-in
[`tn_layout_contraction_a800.json`](../../../artifacts/benchmarks/local/tn_layout_contraction_a800.json)
artifact preserves 30 synchronized groups of 10 invocations for each of four
fixed contraction shapes on `jp-a800-171` and `jp-a800-172`, under stock
Triton 3.7.1 and FlagTree 0.7.0. Each six-sample cycle uses a balanced Latin
square across the six measured operations: every operation occupies every
position once and every directed adjacent pair occurs once. This removes the
fixed-order bias that affected the preceding v2 artifact. Runtime dispatch
selects the catalog kernel
only for forward-only complex64 CUDA calls with that exact equation, explicit
input shapes `(64, 16, 64, 16)` by `(64, 16, 64, 16)`, and logical BMM shape
`(16, 64, 1024, 64)`. Requests outside that measured signature, including all
gradient-bearing calls, return directly to native `torch.einsum` before layout
analysis.

The public path caches its immutable catalog authorization and the
shape/stride-specific materialization decision. Across the four selected
host/compiler cases, public dispatch is `1.040x` to `1.537x` faster than native
einsum. Across the 12 fallback cases its independent-median ratio is `0.919x`
to `1.064x`. Because the v3 design counterbalances the operations within each
repeat, the absolute-overhead gate uses the median paired per-repeat
public-minus-native difference; the maximum is `4.55 us`. The evidence contract
accepts a fallback only when it retains at least `0.95x` relative performance
or adds no more than `5 us` paired absolute overhead. Direct forward plus
backward ranges from `0.294x` to `0.935x` and does not win across the matrix, so
training remains on the native path. Direct forward reaches `1.347x` to `1.348x`
for the selected shape under stock Triton, but only `0.845x` to `0.850x` under
FlagTree; the authorized public-path result is therefore bounded to the exact
measured inference signature. Maximum forward absolute and relative L2
error are `2.22e-4` and `8.31e-7`; maximum gradient absolute and relative L2
error are `6.10e-5` and `4.27e-7`.

The canonical aggregate records `retain_current_policy` for the exact narrow
window. It does not authorize shape extrapolation or training dispatch. NUM-002
remains `experimental`; the result does not authorize maturity promotion, a
release gate, or a scalability claim.
Reproduce or validate it with
[`benchmarks/tn_layout_contraction.py`](../../../benchmarks/tn_layout_contraction.py).

## Capability matching

`catalog.match_kernel_implementations` answers which cataloged implementations
declare support for a request. A request identifies the semantic, device,
dtype, layout, derivative direction, addressing requirements, and optional
provider and maturity filters.

```python
from flagquantum.simulation.kernels.catalog import (
    KernelRequest,
    match_kernel_implementations,
)

result = match_kernel_implementations(
    KernelRequest(
        semantic_id="statevector.apply.matrix_1q.local",
        device="cuda",
        dtype="complex64",
        layout="flat_statevector",
        direction="backward",
        addressing=("local",),
    )
)
```

The matcher returns every compatible, evidenced implementation in catalog
order, plus structured reasons for each rejected implementation. It does not:

- rank Triton, FlagTree, or PyTorch providers;
- import implementation modules or probe whether optional packages are loaded;
- inspect live hardware or initialize CUDA;
- execute an internal fallback;
- turn a declared capability into observed execution evidence.

An internal PyTorch fallback therefore does not make a Triton implementation a
CPU specialization. A CPU request rejects an implementation whose cataloged
device is CUDA. Runtime policy may use matcher output as one input to provider
selection, but loading, live availability checks, priorities, and fallback
execution remain separate responsibilities.

### Execution device axis

The device axis is a closed vocabulary, declared once as `KernelDevice` in
`schema.py` and re-exported as the runtime set `KERNEL_DEVICES`:

| Device | Meaning |
| --- | --- |
| `cpu` | PyTorch CPU execution |
| `cuda` | PyTorch CUDA execution |
| `flagos` | Domestic-accelerator execution through the FlagOS platform runtime |

The catalog declares this axis itself instead of importing
`flagquantum.compute`, because the protected boundaries in `config/architecture.toml`
forbid `flagquantum.simulation.kernels` from importing `compute` (`kernel_forbidden`
includes `compute`). To keep the declaration from becoming a second source of
truth, `tests/unit/test_kernel_catalog.py` asserts that `KERNEL_DEVICES` equals
the device types reported by `flagquantum.compute.list_platform_status()`. A
divergence fails the unit tier, so the duplicate cannot drift silently.

Validation refuses an implementation record that declares an undeclared device.
A request naming an undeclared device is a **malformed request** and raises at
`KernelRequest` construction, which is deliberately different from the
capability mismatch reported when a declared device simply has no implementation
for the semantic:

```python
KernelRequest(semantic_id="statevector.apply.rx_rz_sequence.local", device="gpu", ...)
# ValueError: undeclared kernel request device: gpu; declared devices are cpu, cuda, flagos

KernelRequest(semantic_id="statevector.apply.rx_rz_sequence.local", device="cpu", ...)
# constructs; matching then reports one rejection per CUDA implementation with code "device"
```

Without the closed axis the two cases are indistinguishable, so a misspelled
device would read as an unsupported device — a silent degradation instead of a
fail-closed refusal.

> The axis currently has no `flagos` implementation record. That is the correct
> representation: the catalog states what exists, and the FlagOS route to
> statevector execution today lives in `flagquantum.runtime.execution`, not in
> the catalog. Recording a device with no executable symbol would be a planning
> item masquerading as a machine record.

## Target inventory: 100 semantics and 800 implementations

The program target is **100 semantic families** represented by approximately
**800 implementation records**. An implementation is a verified combination of
provider, device, dtype, layout, addressing mode, and derivative direction. It
is not a promise of 800 unrelated handwritten source files.

### Foundation layer: 70 semantics / 560 implementations

| Domain | Semantics | Implementations | Typical operations | Application coverage |
| --- | ---: | ---: | --- | --- |
| Statevector evolution | 18 | 144 | dense and diagonal gates, controlled gates, Pauli rotations, gate sequences | circuit simulation, QFT, QPE, Grover, variational circuits |
| Tensor networks | 12 | 96 | MPS/MPO contraction, canonicalization, truncation, environment updates | MPS state preparation, DMRG, many-body simulation |
| Differentiation | 10 | 80 | adjoint VJP, reversible VJP, JVP, parameter-shift reduction, tangent propagation | VQE, QAOA, VQC, VQLS, QCBM, quantum Fisher information |
| Complex numerics | 10 | 80 | batched matmul, reductions, normalization, eigensolver/SVD support | statevector and tensor-network backends, chemistry |
| Measurement and sampling | 8 | 64 | probability reduction, marginal sampling, expectation and variance | circuit sampling, shadows, mitigation, observable estimation |
| Distributed data movement | 7 | 56 | pack/unpack, transpose, shard exchange, collective-ready reductions | multi-GPU statevector and MPS training |
| Representation transforms | 5 | 40 | basis permutation, bit indexing, sparse/dense and Pauli transforms | compilation, Hamiltonian simulation, interoperability |
| **Foundation total** | **70** | **560** |  |  |

### Application layer: 30 semantics / 240 implementations

Application-layer kernels fuse recurring structures only after a foundation
implementation and an end-to-end workload establish the contract.

| Application family | Semantics | Implementations | Candidate fused structures | Workloads served |
| --- | ---: | ---: | --- | --- |
| Algorithm primitives and search | 5 | 40 | QFT stages, phase kickback, reflection and amplitude amplification | QFT, QPE, Hadamard test, Grover, amplitude estimation, Shor, Simon |
| Linear systems and Hamiltonian simulation | 5 | 40 | block encoding, LCU select/prepare, Trotter layers, qDrift batches | HHL, VQLS, QSVT, QSP, LCU, Trotter-Suzuki, qDrift |
| Variational computing and QML | 5 | 40 | hardware-efficient layers, QAOA mixers, covariance/Fisher reductions | VQE, VQD, QAOA, VQC, QCBM, CVQNN |
| State preparation and many-body | 4 | 32 | Möttönen stages, isometry blocks, MPS sweeps, lattice layers | state preparation, DMRG, Fermi-Hubbard and Ising models |
| Chemistry and optimization | 3 | 24 | Pauli-term batching, fermionic excitation blocks, objective reduction | molecular VQE, SQD, QSVM, QUBO and constrained optimization |
| Error mitigation and correction | 3 | 24 | noisy-shot aggregation, syndrome extraction, decoder primitives | ZNE, REM, PEC, CDR, surface code, qLDPC, BP+LSD |
| Open systems and control | 3 | 24 | trajectory batches, Lindblad updates, pulse propagation | TJM, driven-system gradients, non-Markovian dynamics, pulse control |
| Photonics and quantum networks | 2 | 16 | interferometer transforms, Fock reductions, link-event batches | linear optics, photonic learning, link loss and entanglement protocols |
| **Application total** | **30** | **240** |  |  |

These counts are portfolio envelopes. A candidate enters the machine catalog
only when it has an executable symbol, a reference contract, and validation
evidence. Until then it remains a planning item in this README.

The error-mitigation row is the one family carrying workloads that already run
without a fused kernel of its own: zero-noise extrapolation is a sequence of
exact expectation reads at scaled noise strengths, probabilistic error
cancellation is a sequence of exact programs with one Pauli conjugation inserted
per inverted channel, and Clifford data regression measures exact expectations of
Clifford training circuits and of the target they were snapped from, so the
foundation measurement and expectation kernels serve all three and the units live
in `flagquantum.algorithms` rather than here. None adds a numerical kernel this
package owns: the Pauli transfer matrix is a dense matrix product over the
channel's own operators, its inverse is applied through the existing Kraus path,
and the regression is one two-column least-squares solve over the point count.
Readout-error mitigation remains a planning item with no implementation.

## Status and maturity

Planning and implementation use separate status vocabularies:

- **candidate**: a workload trace suggests a useful semantic, but its contract
  or value is not yet established;
- **planned**: the contract, reference, owner, and benchmark shape are agreed;
- **implemented**: at least one executable implementation is cataloged and
  passes required validation.

Implementation maturity is independent:

- **experimental**: correct on a bounded support matrix; API and tuning may
  change;
- **provisional**: dispatch and support matrix are exercised by integration and
  performance tests;
- **stable**: compatibility, fallback, accuracy, and performance regression
  policies are maintained.

The current 32 semantics and 39 implementations are implemented. The 30 direct
Triton `-A` implementations from SV-001 through SV-011, SV-013, SV-014,
GR-001 through GR-006, MPS-001 through MPS-008, and MEAS-001 through MEAS-003
are provisional after evidenced support-window validation. Provisional maturity
does not itself imply public default dispatch: MPS-001 remains opt-in for the
end-to-end reason above, SV-011 has an evidenced bounded default route, and the
other listed routes have evidenced default-dispatch promotions. The two
generic-autograd Triton `-B` implementations, the two NUM implementations, and
the five explicit FlagTree implementations remain experimental, for nine
experimental implementations in total.
The rest of the 100/800 portfolio is planned or candidate work, not shipped
capability.

## Validation contract

Every new implementation must provide evidence in four dimensions:

1. **Correctness** against the PyTorch reference over representative shapes,
   parameters, addressing cases, and deterministic seeds.
2. **Gradient correctness** for every declared backward, VJP, JVP, or Jacobian
   direction, including complex-number conventions.
3. **Capability behavior** for unsupported devices, dtypes, shapes, layouts,
   and optional dependencies. Fallback or refusal must be explicit.
4. **Performance evidence** after correctness is established: warm-up policy,
   synchronization, compiler identity, shape matrix, memory use, and baseline
   must be recorded.

GPU validation can use `jp-a800-171` and `jp-a800-172`. Cross-machine evidence
must record GPU, CUDA, PyTorch, Triton or FlagTree identity, commit, command,
shape matrix, warm-up, repetitions, and raw results. A speedup is meaningful
only for the same semantic, dtype, layout, accuracy tolerance, and synchronization
policy.

Catalog validation is intentionally CPU-only and dependency-light. It checks
identity, references, naming, and metadata without importing an accelerator
provider.

FlagTree wheel validation must use the pinned container lane documented in
[`tests/gpu/flagtree/`](../../../tests/gpu/flagtree). The A800 hosts currently
provide GLIBC 2.35, while the published NVIDIA FlagTree wheels require GLIBC
2.38 or newer. A host import failure at that boundary is an environment
incompatibility, not kernel evidence and not authorization to relabel stock
Triton as FlagTree.

The evidence catalog enforces these minimums:

- every implementation has correctness evidence;
- every implementation that declares backward, VJP, JVP, or Jacobian support
  has gradient evidence;
- every wrapper with an internal fallback has capability/fallback evidence;
- every referenced test node and checked-in artifact exists;
- device tests name an explicit required lane, currently `gpu_scheduled` for
  Triton implementations.

The ordinary PR lanes validate the catalog and its references. An executed GPU
lane, or a recorded run on `jp-a800-171` or `jp-a800-172`, is required before a
device result is described as observed hardware evidence.

## Adding a kernel

1. Identify a repeated workload bottleneck and state the provider-neutral
   mathematical contract.
2. Reuse an existing semantic if the inputs, outputs, addressing, and numerical
   meaning match. Add a semantic only when the contract is genuinely new.
3. Add the executable implementation under the appropriate provider directory.
4. Register its support matrix in `catalog/implementations.py`; never encode
   provider, dtype, tuning, or maturity in the semantic ID.
5. Add correctness, derivative, fallback, and capability tests.
6. Run catalog validation and provider-specific tests.
7. Add benchmark evidence only after correctness gates pass.
8. Connect runtime dispatch in a separate, reviewable change when possible.

A kernel PR should normally cover one semantic family or one coherent provider
slice. It should not combine catalog design, broad runtime dispatch changes, and
unrelated numerical refactors.

## Near-term sequence

The next development sequence is:

1. keep this catalog synchronized with the existing Triton entry points;
2. attach each implementation to its correctness and benchmark evidence;
3. introduce capability-based dispatch without changing user-facing APIs;
4. expand direct FlagTree implementations only where TLE or FlagTree-owned
   source provides cross-project value;
5. expand foundation semantics from measured workload traces;
6. promote recurring application structures only after end-to-end evidence.

This keeps the direct FlagQuantum kernel line primary and independently usable,
while FlagTree and Torch-FL remain compatible provider and integration paths
rather than mandatory ownership layers.

## Shared kernel primitives

`dispatch.py` owns common fail-closed catalog matching and operand-axis checks.
`complex_bmm.py` admits the existing layout-aware complex matrix product.
`real_imag.py` owns eager/compiled complex contraction, layout preparation and
its cache. Statevector, MPS, tensor-network and Runtime callers use these
implementations directly; resource selection and execution lifecycle stay with
their established owners. The package initializer remains metadata-only and
does not eagerly import these Torch-dependent modules.

For a small change, run `tests/unit/test_complex_bmm_catalog_dispatch.py` and
`tests/unit/test_real_imag_kernels.py`. Their mocked catalog/compiled paths test
selection and numerical behavior; physical accelerator qualification still
requires the existing separate gates.

### Experimental MPS pair QR

Set `FQ_TRITON_MPS_QR=1` to opt into forward CUDA complex64 reduced QR
on local, untruncated MPS circuits. The maximum matrix size is 64 by 64.
A positive cutoff or a bond cap below the maximum possible Schmidt rank
keeps the original solver, since a different basis can change later truncation.
Run `python -m pytest tests/unit/test_mps_pair_qr.py` to check this route.

### Experimental local MPS forward execution

These additional switches default to off. They target complex64 CUDA states.

- `FQ_MPS_PACK_ROTATIONS=1` constructs independent scalar RY followed by RZ
  pairs in a batch. It handles single-sample Python floats and non-trainable
  CUDA float32 scalars. Each run reads current values. Other inputs use the
  existing instruction path.
- `FQ_TRITON_MPS_GATE_QR=1` together with `FQ_TRITON_MPS_TWO_SITE=1` and
  `FQ_TRITON_MPS_QR=1` combines forward contraction, gate application and
  reduced QR for eligible untruncated pairs. The external bond dimensions
  must match and be 1, 2, 4, 8 or 16. The shared bond is at most 32.
- `FQ_MPS_SVD_STATS=1` combines factor checks and truncation diagnostics
  for one sample per bond and factorization inputs up to 64 by 64.
  The configured SVD driver and retry policy remain in force. The FP32
  tail reduction can differ from PyTorch by rounding.

Run `python -m pytest tests/unit/test_mps_gate_qr.py` to exercise the
dispatch conditions, rank selection, nonfinite checks and dense comparisons.

### Experimental local MPS training

Both switches default to off and target complex64 CUDA states with gradients.

- `FQ_MPS_TRAINING_ROTATIONS=torch` batches trainable RY then RZ pairs with
  the original PyTorch primitives. Set the value to `triton` for fused
  gate construction and a first-order pullback that preserves the two
  complex matrix products of PyTorch backward. Higher derivatives use
  PyTorch. Both modes require float32 CUDA angles and either an exact
  configuration or explicit authorization of projected gradients below.
- `FQ_MPS_TRAINING_Z_ZZ=1` batches the coefficient upload while preserving
  the contraction order for Python real weights and bonds up to 128.
  The experimental `fast` value batches the contractions instead. This
  changes accumulation order and can cause Adam to amplify roundoff
  in near-zero gradients, especially for final RZ angles.

For exact local VQE, pass the following policy and a Z/ZZ Hamiltonian to
`fq.Module`. Both `module()` and `module.execute()` use live parameter bindings.

```python
policy = fq.RuntimePolicy(
    options=fq.ExecutionOptions(backend="pytorch", method="mps"),
    observable="hamiltonian",
)
```

Run `python -m pytest tests/unit/test_mps_training_rotations.py` for
gradient and optimizer checks. On CUDA, run
`python benchmarks/mps_vqe_triton_runtime.py --json-output result.json`
to compare synchronized Adam updates, including gradients and parameters,
with eager MPS. The benchmark and sweep use exact evolution only. Check
multi-step agreement on each target device before relying on this path.

### Truncated local MPS training

For native `run_mps`, the default gradient policy continues to refuse backward
through a truncating split. With explicit
`truncated_gradient="projected_stop_subspace"`, the gradient is approximate.
It holds the retained singular vectors fixed. The projection computes
`U_r.mH @ A` and its input gradient is `U_r @ grad`. Neither the SVD solver
nor the rank selection changes.

- `FQ_MPS_SVD_PROJECTION=torch` combines the projections for at least two
  bonds of equal shape and retained rank, with one unbind for backward.
- `FQ_MPS_SVD_PROJECTION=triton` adds a complex64 CUDA first-order pullback
  for matrices up to 32 by 32 with retained rank up to 16. Other dimensions
  and higher derivatives use PyTorch. Mixed ranks retain per-bond execution.
  Both options default to off.

Run `python benchmarks/mps_truncated_training.py --n-wires 64 --max-bond 8`
on CUDA. Each method evaluates the same parameters at each SGD step, following
the baseline trajectory. Step zero warms up the kernels. Both optimized modes
also enable Triton rotations and batched coefficient upload. The reported
deltas compare the same projected rule and do not measure error relative to
an exact gradient. Different accumulation orders may affect optimizer updates.

### Concurrent SVD for large local MPS bonds

Set `FQ_MPS_SVD_STREAMS=1` to split independent spatial bonds across up to
eight CUDA streams. The default is off. This uses the same cuSOLVER
`gesvd` decomposition through PyTorch. The finite checks and isolated retry
still run on the original bucket. Each chunk waits for the caller's input,
and the caller waits for all chunks before using their outputs.

This path requires at least eight single-sample complex64 CUDA matrices
of the same square size (64, 128 or 256) outside graph capture and inference
mode. The solver runs on detached inputs for frozen-subspace splits. Direct
requests for gradients through the SVD itself keep serial execution. It uses
additional host threads, CUDA solver workspaces and temporary factor
storage. Explicit alternative drivers and other shapes keep their existing
execution path.

Run `python benchmarks/mps_large_bond_training.py --n-wires 256 --max-bond 64`
to compare two independent SGD trajectories with identical initialization,
Triton rotations, batched PyTorch projection and the explicitly approximate
projected gradient. Only the SVD scheduling changes. The benchmark checks
that the requested cap is reached, truncation occurs and workers are used.
Step zero is excluded from timing medians.

### Opt-in automatic local MPS selection

Set `FQ_MPS_AUTO=1` on an NVIDIA A800 to select the following paths when
their existing shape, precision and gradient checks permit them. This is
a static policy based on local measurements. It performs no startup timing.

| Operation | Automatic choice | Override |
| --- | --- | --- |
| Trainable RY then RZ | Triton if installed, otherwise batched PyTorch | `FQ_MPS_TRAINING_ROTATIONS` |
| Z/ZZ energy | Batch the coefficient copy, preserve contraction order | `FQ_MPS_TRAINING_Z_ZZ` |
| Frozen projection | Batched PyTorch for one complex64 sample, matrix dimensions up to 64 and retained rank up to 32. Larger projections stay per bond. | `FQ_MPS_SVD_PROJECTION` |
| Large independent SVD solves | Concurrent gesvd for eligible buckets | `FQ_MPS_SVD_STREAMS` |

An explicit override takes precedence, including `0` to disable a single
operation. Automatic selection is off by default, on other devices, during
inference mode and during CUDA graph capture. It never authorizes truncated
gradients, enables the reordered energy contractions or changes the SVD
driver. To compare baseline and automatic training on an A800, run
`python benchmarks/mps_large_bond_training.py --auto --n-wires 32 --max-bond 32 --iterations 99`.
The output includes warmup step zero, per-step loss, gradient and parameter
differences, worker task counts and PyTorch allocator measurements.

### Balanced local MPS forward splits

Capped pure forward runs default to `FQ_MPS_BALANCED_SVD=auto`. When
a split may exceed the cap, `run_mps` under `torch.no_grad()` with a finite
`max_bond` and zero `cutoff` uses the factors `U sqrt(S)` and `sqrt(S) Vh` at each
two-site split. Applying the convention before the first rank reduction
matters because a later local SVD depends on the neighboring tensor bases.
The symmetric factors need not be isometries, so the canonical center is
invalidated. Additional decompositions can increase runtime.

This change can alter approximate states, truncation records and execution
time. Use `FQ_MPS_BALANCED_SVD=0` for the previous asymmetric convention
or `1` to force balanced splits even when the cap cannot bind. Standalone
state updates have no full circuit plan and conservatively assume the cap
can bind. This policy does not select the fixed-rank QR
approximation, change the training gradient policy or imply an exact
truncated simulation. It is inactive with gradients enabled, nonzero
cutoff, no bond cap or explicit fixed-rank QR. Compare normalized overlaps
against an independent reference and report norms separately when comparing
different MPS implementations.

With `FQ_MPS_BALANCED_SVD=auto`, local `run_mps` propagates bond sizes
through adjacent gates and the forward and reverse routing swaps. If every
full split fits, the regular exact path (including eligible QR kernels)
can run. Otherwise the entire circuit uses balanced splits. After return,
new gates use the conservative balanced policy. This check concerns factor
sizes only and cannot certify floating-point error.

### Paired single-GPU forward benchmark

Run with one visible GPU, PyTorch, Triton and cuQuantum Python installed.

```sh
python -m benchmarks.mps_forward_parity --output first.json
python -m benchmarks.mps_forward_parity --baseline first.json --output repeat.json
```

Use `--defaults` for a separate run with all MPS overrides cleared and
generic matrix gates. This cannot be combined with native controls.
Without that switch the script selects its own MPS flags. It compares prebuilt complex64 gates
with cuTensorNet NetworkState MPS (gesvd, gesvdj, gesvdp). It times run_mps
and compute_output_state with synchronization, excluding circuit creation,
operator registration, validation and output conversion. The fixed suite
uses one warmup and five timed rounds per qualifying backend by default.
Small circuits use a complex128 dense reference. Large circuits use an
uncompressed complex128 expansion of adjacent controlled-X gates.
References start from the same rounded inputs. For truncated cases, matching
gesvd does not guarantee high fidelity to the uncompressed reference.

Each case ranks the fastest qualifying cuQuantum driver. Missing cases
invalidate the geometric mean. The command fails below 1.5x or when any
paired FlagQuantum median exceeds 105% of the supplied baseline. Use at
least five timed samples for regression checks. A repeat on one GPU is
local evidence only. It cannot establish distributed scalability.

Run the separate stress suite with
`python -m benchmarks.mps_forward_parity --suite stress --output stress.json`.
It adds other seeds, tighter caps, an odd bond cap and nonlocal gates under
truncation. A missing or inaccurate case invalidates the entire suite's
geometric mean. Regression comparisons require matching suites. Reports
without a suite label refer to the original core suite.

Use `--suite long` for two 512-site brickwork circuits and one 1024-site
circuit at caps 16 and 32. This suite has its own eligibility and speed
gates. Supply both `--long` and `--long-baseline` to
`benchmarks.mps_forward_audit` to check it alongside core and stress.
A report with tuning overrides cannot serve as a default-path baseline.

The `fq_validation` fields describe the untimed check run. Peak delta is
the PyTorch CUDA allocator high-water mark above live allocations just
before FlagQuantum execution. It excludes other allocators and does not
measure cuQuantum memory. Output bytes count logical tensor elements.
The SVD stream policy now includes complex64 32-by-32 spatial batches of
at least 12 bonds under no_grad. It keeps the gesvd driver and the existing
stream opt-out. Odd batches can use an additional worker up to eight.

Balanced forward execution routes nonadjacent pairs to the central bond
at floor((left + right) / 2) and restores the original wire order. Each
intermediate swap can incur truncation, so this can change approximate
outputs. The automatic planner first tries to prove that one-sided routing
fits the cap. When it succeeds that same one-sided route is retained.

#### Short-bond numerical policy

In balanced no-gradient forward execution, complex64 CPU and CUDA splits
with a bond cap of at most eight and matrix dimensions at most 16 use
complex128 inside the SVD. On the library path, factors return to the input precision before
validation, truncation and square-root scaling. This includes untruncated
intermediate splits on a capped trajectory. The solver fallback uses the
same precision. The input gates, contraction and stored sites stay at the
configured precision. Benchmark reports should disclose this internal
promotion when comparing with a complex64 cuTensorNet run. On the same
short-bond balanced route, internal SWAPs exchange the physical axes before
the split, avoiding the dense permutation gate. Neither operation removes a
routing split or changes the configured cap.

For single-sample matrices in this window with the default
`gesvd` driver and zero cutoff, `FQ_MPS_AUTO=1`
on A800 selects a one-warp Triton Jacobi solver when Triton is installed.
Set `FQ_TRITON_MPS_JACOBI=0` to disable it or `=1` to request it explicitly
on compatible CUDA devices. Graph capture, gradient tracking and batched
samples bypass this solver. The kernel uses FP64 real and imaginary parts
through rotation, truncation and square-root scaling, then writes complex64
sites. It checks the last sweep's off-diagonal residual and conservation of
squared Frobenius norm. Invalid results or ambiguous nonzero singular values
at the truncation boundary request the library solver. Reading the gap,
weight and validity flag synchronizes the device stream once per split.

#### Parallel balanced splits

The same Jacobi switch also controls spatial buckets of equal-shaped
independent bonds in one circuit. Each program owns one bond and writes
both complex64 sites. FP64 rotations, scaling and diagnostics use one warp
through 16, four through 32 and eight through 64. The dispatch requires
balanced no-gradient execution, one sample, zero cutoff, the default
`gesvd` driver and an explicit bond cap from 1 through 64. Both matrix
dimensions must be at most 64. For the largest tile, at least eight bonds
are required to amortize the solver cost. Smaller tiles require two bonds.
One host read retrieves diagnostics for the entire bucket. If any bond
fails validation, the original library path recomputes the full bucket.
The single-bond window above is unchanged.

For tiles of size 32 or 64, a small absolute spectral gap also passes
when the discarded Frobenius norm is at most 1e-9 of the input norm
and at most 1/16 of the last retained singular value. This accepts a
well-separated numerical tail in a nearly rank-deficient matrix while
preserving the residual, energy and nonzero tie checks.

In A800 auto mode a single complex64 forward sample uses the existing
eager contraction when any of the three virtual dimensions is below 16.
This avoids the first-use scratch allocation of the scalar two-site
autotuner. The tiled path and gradient-enabled dispatch are unchanged.

#### Offline comparison

Run the audit from the repository root using both current and baseline
reports. It checks gate counts, solver coverage, accuracy, timing samples,
median rankings and the 5% latency gate. It reports unsupported and rejected
drivers separately for each case. Both suites must reach 1.5x individually.
The result is local evidence only.

```bash
python -m benchmarks.mps_forward_audit --core core.json --stress stress.json \
  --core-baseline core-p14.json --stress-baseline stress-p14.json
```

Add `--combined` to audit the pooled core and stress cases. Include
`--long long.json --long-baseline long-base.json` for all 19 cases.
The pooled audit requires the same physical device token, software versions,
tuning flags and repeat count across every report, including baselines.
Each suite must still pass separately. The output includes the slowest
relative speedup, worst latency ratio and geometric mean with the largest
speedup removed. Only the full set contributes to the pass decision.
