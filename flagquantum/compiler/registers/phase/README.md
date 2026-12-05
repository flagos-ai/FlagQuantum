# Register phase operations

This package owns phase gradients, programmable rotations, phase costs and measured QFT.

Core, shared Compiler facilities and the register components used by these
implementations are allowed dependencies. Backend selection and numerical
execution belong to Runtime and Simulation. Public APIs and IR schemas follow
their existing change-proposal process.

Start with [phase_gradient.py](phase_gradient.py). Preserve register order, feedback slots and caller-owned
workspace. From the repository root, run the focused scenario tests.

```bash
python -m pytest tests/unit/test_register_phase_gradient.py -q
```

The [register package guide](../README.md) provides executable consumer examples,
source-parity requirements, resource-counting boundaries and the relocation map.

`generalized_qsp.py` interleaves concrete SU2 phases with a bound coherent
unitary's zero/one controls and adjoint, following the pinned GQSP signal order.
Simulation retains numerical phase ownership. The [finite emission guide](../../../../docs/development/GENERALIZED_QSP_EMISSION.md)
gives the append example, workspace obligations, source-stage parity boundary
and separate measured instruction counts versus source component estimates.

The shared [fermionic Fourier pair](fermionic_fourier.py) owns the literal
fifteen-call recipe and exact inverse. Algorithms and interchange constructors
consume this same implementation; caller x/y ports require no scratch or
measurement feedback. Its independent source model lives in the resource owner.

`complex_phase_component.complex_phase_oracle_program` composes explicit positive
encoder, lookup and signed-phase owners when a controlled dependency context is
provided. It threads control through each actual source child, preserves private
target ownership and returns the caller control without a target-name collision.
Exact inverse construction consumes explicit child pairs. Run
`tests/unit/test_mean_estimation_multiple_controls.py` for recursive bit operands,
complex operators, integer powers and all small raw measurement histories. The
[mean dependency audit](../../../../docs/development/MEAN_ESTIMATION_COMPONENT_AUDIT.md)
keeps native bounded lookup emission separate from opaque-source resource models.

`generalized_qsp_component.py` composes explicit forward, inverse, controlled and
SU2 owners. Logical source leaves may remain typed declarations; binding requires
complete bodies for every definition included in the bound module. Unused owner
inputs can remain unimported; bodyless definitions cannot be included in a
physical module. `hamiltonian_gqsp_component.py` preserves the actual
Always wrappers around PREPARE and its explicit inverse, owns only private junk,
and records its allocation/release without proving numerical cleanup. Numerical
phase computation stays in Simulation. Run the generalized and Hamiltonian
`test_*gqsp_component_library.py` scenarios plus
`test_gqsp_logical_source_closure.py` for constructor, complete-call and binding
boundaries. `controlled_gqsp_component_program` threads an outer positive control
through explicit controlled child Programs, preserving source-selected walk
predicates. The Hamiltonian constructor leaves both Always preparations outside
that control. Run `test_controlled_hamiltonian_gqsp_source.py` for both default
polarities, measured execution and the symbolic declaration refusal.

`programmable_rotation_array_ir` keeps XOR-delta QROM updates and final unload
separate from local rotation/interleaver callbacks. A zero-width target uses
scalar rotation phases on the load controls. Local stages may borrow only the
explicit `rotation_workspace` and its feedback slots, restoring it before the
next stage; this includes a scalar interleaver's existing phase carrier. No new
Core operation or SDK static-conversion contract is involved. Run
`tests/unit/test_programmable_array_source_binding.py` for source-local matrix
leaves, empty targets, complete complex operators and measured cleanup. Named
one/two-target synthesis remains separate from matrix-leaf source fidelity.

## Shared construction recipes

This package owns the shared QFT instruction recipe used by construction lowering
and Algorithms. It builds Core instructions without executing them, choosing a
backend or submitting jobs. Numerical execution belongs to Simulation.

`_fourier_kernels.py` depends on the standard library and Core Instruction.
Preserve register order, controlled-phase angles and final reversal swaps.
Existing public QFT and synthesis entry points compose this internal recipe.

From the repository root, run the contributor scenario:

```bash
python -m pytest tests/unit/test_algorithms_qft.py tests/integration/test_synthesis_native_fourier.py -q
```

The [register guide](../README.md) explains the construction workflow and the
separate arithmetic and lookup owners.
