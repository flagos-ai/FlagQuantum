# Circuit optimization

This directory owns target-independent circuit rewrites, optimization levels,
pass and analysis declarations, and fixed-point optimization. Target routing and
execution belong to the topology and runtime domains.

- `pass_registry.py` binds built-in passes and their analysis requirements.
- `pipeline.py` resolves optimization levels and admitted passes, then delegates
  convergence to `PassManager` in `pass_manager.py`.
- Individual rewrite modules own their numerical and measurement semantics.
  The local-run pass reuses admitted numeric products only during its current
  traversal; see [product reuse and validation](../../../docs/development/COMPILER_ONE_QUBIT_PRODUCT_REUSE.md).
- `_cz_blocks.py` owns verified native CZ block proposals. Its private
  `_cz_local_cleanup.py` adapts Cirq local-run merging for arbitrary-angle
  RX/RZ targets; raw budgets and independent whole-block acceptance remain in
  `_cz_blocks.py`. The stage then reuses structural commutation to merge
  generated rotations across CZ gates; see [admission and tests](../../../docs/development/COMPILER_CZ_COMMUTING_ROTATIONS.md).
  See also the [source and evidence record](../../../docs/development/COMPILER_CZ_CIRQ_REUSE.md).
- `_linear_cnot.py` adapts Qiskit's PMH elimination behind the existing explicit
  pass hook. It verifies exact binary maps, guards complete-program depth and
  can decline nonlocal proposals. It is not a default policy; see
  [scope and controls](../../../docs/development/COMPILER_LINEAR_CNOT.md).

Dependencies may include Core IR and operator semantics, compiler register and
lowering primitives required by a rewrite, and the circuit math those transforms
use. This directory must not choose runtime backends, submit jobs, or execute
simulation kernels.

The supported expert entries are `flagquantum.compiler.optimize`,
`default_pass_registry`, and the pass-manager exports. The root
`compiler/pipeline.py` preserves their entry signatures and forwards replacement
registries used by existing compiler consumers.

For a typical change, edit a rewrite and its focused semantic tests. Changes to
pass composition also require the level and admission tests.

```bash
python -m examples.circuits.compiler.compiler_optimize
python -m pytest -q tests/hybrid_compiler/test_passes.py tests/unit/test_compiler_pass_manager.py tests/unit/test_compiler_pass_plugins.py tests/team/compiler/test_optimization_levels.py
```

The example checks numerical equivalence and the recorded optimization level.
The tests exercise analyses, admitted passes, convergence, and failure behavior.

## State-preparation angle transform

`state_preparation_synthesis.py` uses a normalized Walsh butterfly for the
uniformly controlled rotation ladders. It preserves natural Walsh index order;
the existing ladder emitter supplies Gray order. For N branch angles the
classical transform uses O(N log N) arithmetic and O(N) temporary storage.
The real-state path retains signed amplitudes and their absolute global phase.
The complex target-basis path retains its existing global-phase convention.

```bash
python -m pytest -q tests/team/compiler/test_real_state_preparation_transform.py tests/team/compiler/test_state_preparation_synthesis.py tests/integration/test_synthesis_native_preparation_bindings.py
```

The tests compare independent character sums, an 8192-entry Walsh character,
signed complete states on permuted ports, target-basis conformance and native
preparation ownership/budget checks. A local diagnostic of private 14-qubit
real-state lowering retained 32765 instructions and a maximum absolute state
error below 1.2e-15. It measured construction at 10.60 seconds before and 0.092
seconds with the butterfly while other acceptance jobs ran. These are diagnostic
observations, not an isolated benchmark or a public capacity claim. The native
frontend's protected 256-entry preparation profile is unchanged; admitting
larger user vectors requires a separate approved contract.

The [shared CZ synthesis experiment](../../../docs/development/COMPILER_SHARED_CZ_SYNTHESIS.md)
was withdrawn after failing its fixed complete-workflow resource admission.

The [bounded commutation pair experiment](../../../docs/development/COMPILER_BOUNDED_COMMUTATION_PAIRS.md)
was withdrawn after its first complete-workflow resource control failed the
prospective improvement threshold. The retained regressions protect partition
semantics without requiring a cache.

During built-in fixed-point optimization, the two-qubit fold indexes open
pairs by wire and remembers blocks that could not be shortened in the previous
round. Keys preserve gate order, operand positions and exact scalar spellings.
Matrices and tensor parameters bypass reuse. No result survives the optimization
call, and admitted passes disable reuse across rounds.
