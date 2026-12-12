# Simulation Numerics

This package owns reusable numerical primitives used by simulation engines.
It contains backend-portable complex arithmetic and the experimental
Double-Single FP32 representation, arithmetic, and conformance runner.

It does not select devices, authorize precision modes, schedule execution, or
claim hardware support. Core owns precision requirements and plans; Runtime
owns selection and evidence. Start in `complex_arithmetic.py` for portable
complex operations or `double_single.py` for extended-precision arithmetic,
and run `tests/unit/test_double_single.py` plus
`tests/test_double_single_conformance.py`.

## Dense unitary inspection

`unitary_polynomial.evaluate_polynomial_of_unitary_matrix` evaluates ascending
coefficients with an integer power offset. `unitary_distance` owns the explicitly
phase-insensitive comparison metric. These NumPy inspection functions do not
synthesize operations, estimate resources, select execution paths, or provide
PyTorch gradients. Full complex-amplitude checks remain authoritative for exact
and controlled-operation conformance. See
[the runnable example and source boundaries](../../../docs/development/UNITARY_NUMERICS.md).

With the pinned reference environment, check the adapted functions against
unchanged upstream implementations:

```bash
python -m pytest tests/unit/test_unitary_polynomial.py tests/unit/test_unitary_distance.py -q
```

## Random real symmetric inspection matrices

`random_hermitian.random_hermitian_matrix(dimension, random_state)` consumes an
explicit NumPy `RandomState`, accepts an integer seed, or uses the global RNG
when passed `None`, and reproduces the source's real orthogonal QR and
symmetrization sequence. It does not sample an arbitrary complex ensemble.
See [source conditions, runnable example, and refusal behavior](../../../docs/development/RANDOM_HERMITIAN.md).
Run `python -m pytest tests/unit/test_random_hermitian.py -q` with the reference
environment. This adds no production Cirq dependency or new execution engine.

## Jacobi-Anger approximation

`jacobi_anger_coefficients` owns cosine/sine Laurent coefficients;
`jacobi_anger_degree` owns the source threshold search and its symbolic formula.
Both accept explicit Bessel evaluators or use a lazy optional SciPy jv import
when omitted. The symbolic path reuses Core's parameter classifier and does not
load SciPy. Missing optional dependencies remain explicit import failures.
See [the executable composition and exact adaptation boundaries](../../../docs/development/JACOBI_ANGER.md).
Run `python -m pytest tests/unit/test_jacobi_anger_coefficients.py tests/unit/test_jacobi_anger_degree.py -q`
with the pinned reference environment for source comparisons.

## Sampled QSP polynomial checks

`qsp_sampling` owns explicit-RNG QSP coefficient draws and sampled GQSP pair
consistency. `qsp_grid` owns FFT-grid maxima, scaling, and assertions through a
caller-owned FFT provider or, when omitted, a lazy optional SciPy FFT import.
Neither a random check nor a finite grid certifies
the entire unit circle; a source counterexample is retained. See
[the executable example, source failures, and resource boundaries](../../../docs/development/QSP_POLYNOMIAL_CHECKS.md).
Run `python -m pytest tests/unit/test_qsp_sampling.py tests/unit/test_qsp_grid.py -q`
with the pinned reference environment. These are numerical inspection helpers,
not a QSP circuit synthesis implementation.

## Matrix assertions

`matrix_assertions` owns phase-sensitive default-norm comparison and the separate
unitary assertion that ignores global phase. The latter reuses `unitary_distance`
and must not replace full-amplitude conformance. See
[the executable example and source assumptions](../../../docs/development/MATRIX_ASSERTIONS.md).
Run `python -m pytest tests/unit/test_matrix_assertions.py -q` in the reference
environment to compare both assertions with unchanged upstream functions.

## QSP complements and phases

`qsp_complement` owns root-based complementary coefficients; `qsp_phases` owns
numerical phase recursion. Neither emits a GeneralizedQSP circuit. The phase
recursion uses the source rotation definition without importing Compiler.
See [the runnable numerical chain and retained source failures](../../../docs/development/QSP_COMPLEMENT_PHASES.md).
Run `python -m pytest tests/unit/test_qsp_complement.py tests/unit/test_qsp_phases.py -q`
with the pinned reference environment for coefficient, matrix and rotation checks.


## Whole-source closure

The polynomial evaluator and both matrix assertions retain upstream NumPy
operation order, dtype/subclass dispatch, failures and source test behavior.
See [module acceptance and resource interpretation](../../../docs/development/POLYNOMIAL_ASSERTION_CLOSURE.md).
With pinned references, run the two focused test files named there. These
helpers do not synthesize circuits or claim that phase-insensitive distance
certifies exact amplitude equivalence.

## Optimized and FFT QSP complements

`qsp_optimization.fast_complementary_polynomial` owns the explicit-RNG SciPy
convolution optimizer. `qsp_fft_complement.fft_complementary_polynomial` owns the
scaled NumPy FFT method. Both return ascending coefficients consumed by the
existing `GeneralizedQSP` append operation. Read the
[optimization acceptance and source precision counterexamples](../../../docs/development/QSP_OPTIMIZATION_FILE_AUDIT.md)
and [FFT source mapping and approximation boundary](../../../docs/development/QSP_FFT_COMPLEMENT_FILE_AUDIT.md).
Run `python -m pytest tests/unit/test_qsp_optimization.py tests/unit/test_qsp_fft_complement.py -q`
in the pinned reference environment.

## Hubbard preparation coefficients

`hubbard_coefficients` owns the original normalization and two preparation
angles, including floor division, integer-before-float evaluation and the
source's distinct math/NumPy square roots. It owns no circuit, allocation,
resource model or backend selection. Algorithms and Ecosystem retain their
separate validators and pass resulting angles to Compiler. See
[the source and replacement evidence](../../../docs/development/HUBBARD_COEFFICIENT_OWNER.md).
Run `python -m pytest tests/unit/test_hubbard_coefficients.py -q` with the pinned
reference dependencies for literal source rotation and numerical failure checks.

## Hamiltonian QSP coefficients

`hamiltonian_qsp_coefficients` owns the source Jacobi-Anger sign, half-precision
degree, grid normalization and Issue860 safety margin. Symbolic interpretation
retains a shape without inventing coefficients. Algorithms delegates its existing
finite coefficients to this same owner, retaining its cached degree and public
finite-input validation. Compiler consumes the resulting Programs and performs
no numerical derivation. Run
`python -m pytest tests/unit/test_hamiltonian_qsp_coefficient_owner.py tests/unit/test_hamiltonian_gqsp.py -q`
with the pinned dependencies; the complete constructor audit records remaining
upstream numerical limitations separately from source fidelity.

`finite_differences.py` owns the single shared central-difference quotient and
the displacement derived from delivered precision. Public gradient requests and
conformance oracles reuse these functions; neither Core contracts nor this module
select a different method or claim the quotient is exact. Run
`tests/unit/test_finite_differences.py` and `tests/test_gradient_api.py` for the
reported method, step, scalar objective and parameter-shape behavior.

`probabilities.py` owns shared dense probability extraction, ordered joint
reduction, normalization and parity reconstruction. It consumes existing
tensors and retains the delivered arithmetic, tolerance and allocation rules.
Runtime selects backend/catalog paths and admits requested marginal sizes.
Run `tests/unit/test_measurements_marginal_reduction.py` and
`tests/test_modern_measurements.py` for the local readout workflow.

## Pauli readout draws

`probabilities.py` owns Pauli sampling normalization and draw/bit reconstruction.
The two numerical calls preserve normalization before Runtime creates its
generator. Request resolution, generator ownership and result metadata stay
in Runtime.

## Dense result moments

`probabilities.py` also owns raw Statevector probabilities and ordered dense Z
expectation values used by existing JAX result adapters. It does not reconstruct
rank state, normalize the input or admit optional Runtime dependencies.

## JAX gate preparation

`jax.py` owns successive gate composition and operator batch materialization
used by Runtime MPS lowering. These lazy JAX primitives preserve multiplication
order, dtype, matmul precision and autodifferentiation. Circuit grouping and
fast-path admission remain in Runtime. Run
`tests/unit/test_jax_mps_preparation_ownership.py` with optional JAX installed.
