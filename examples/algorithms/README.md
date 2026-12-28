# Algorithm examples

The [FTQC example test inventory](../../tests/fixtures/ftqc_algorithm_examples.json)
lists additional register, resource and source-backed demonstrations and their
owning tests. Examples without an existing domain caller run through
`tests/integration/test_ftqc_algorithm_examples.py`.

Runnable demonstrations of the Phase 2 algorithm units in
`flagquantum.algorithms`, one per unit of that phase, plus a private constrained
arithmetic synthesis workflow trial and native fermion workflows.
[`docs/guides/ALGORITHMS.md`](../../docs/guides/ALGORITHMS.md) is the per-unit
reference they follow, and the place each unit's advantage premise is recorded in
full.

Run them from the repository root:

```bash
python -m examples.algorithms.pca
python -m examples.algorithms.kmedians
python -m examples.algorithms.quantum_kernel
python -m examples.algorithms.feature_selection
python -m examples.algorithms.qarm
python -m examples.algorithms.svd
python -m examples.algorithms.error_mitigation
python -m examples.algorithms.pec
python -m examples.algorithms.cdr
python -m examples.algorithms.readout_mitigation
python -m examples.algorithms.folding
python -m examples.algorithms.variational_solvers
python -m examples.algorithms.vqe_solvers
python -m examples.algorithms.spsa_optimizer
python -m examples.algorithms.nelder_mead_optimizer
python -m examples.algorithms.cobyla_optimizer
python -m examples.algorithms.trotter
python -m examples.algorithms.block_encoding
python -m examples.algorithms.linear_combination
python -m examples.algorithms.pauli_lcu_block_encoding
python -m examples.algorithms.sparse_select
python -m examples.algorithms.logical_resources
python -m examples.algorithms.arithmetic
python -m examples.algorithms.fermion_tapering
python -m examples.algorithms.fermion_fourier
python -m examples.algorithms.fermion_energy
python -m examples.algorithms.fermion_chemistry
python -m examples.algorithms.fermion_orbital_rotation
python -m examples.algorithms.fermion_fcidump
python -m examples.synthesis.tutorials.getting_started.trial.main
python -m tools.synthesis_import_examples.source_trial.main
```

[`tests/test_algorithm_examples.py`](../../tests/test_algorithm_examples.py) runs
every script in this directory as a subprocess and asserts on what it printed, so
a script that stops working fails the test lane instead of going stale.

What they show:

- [`fermion_fcidump.py`](fermion_fcidump.py): real closed-shell FCIDUMP input
  mapped to three native encodings and measured on its reference determinant.
- [`fermion_energy.py`](fermion_energy.py): the same occupation-state energy
  through Jordan-Wigner, parity and Bravyi-Kitaev encodings using exact simulation.
- [`fermion_chemistry.py`](fermion_chemistry.py): fixed STO-3G hydrogen reference
  energies, low-rank integral reconstruction and differentiable approximate evolution.
- [`pca.py`](pca.py): the eigenvalue readout of a 2x2 data matrix's density
  matrix, by phase estimation over its exponential.
- [`kmedians.py`](kmedians.py): one k-medians assignment step, each point's
  nearest centroid found by a Grover-style minimum search, then the classical
  median update.
- [`quantum_kernel.py`](quantum_kernel.py): a kernel matrix estimated by swap
  test, and a classical kernel ridge classifier fitted on the estimated entries.
- [`feature_selection.py`](feature_selection.py): one feature-selection objective
  built and evaluated. It runs no circuit, because the unit has no quantum part.
- [`qarm.py`](qarm.py): the fraction of a database's items whose support meets a
  threshold, by amplitude estimation over a support register.
- [`svd.py`](svd.py): a matrix's singular values read off the phase of its
  Hermitian embedding's exponential, plus the boundary of a one-qubit counting
  register.
- [`error_mitigation.py`](error_mitigation.py): an observable continued to zero
  noise by polynomial least squares and by Richardson extrapolation over four
  scaled models, with the residual of an underfit, of a square fit, and of a
  non-polynomial family printed beside the estimate.
- [`pec.py`](pec.py): a declared Pauli channel inverted from its Pauli transfer
  matrix and inserted after the channel it inverts, with the cost that composes
  over locations printed beside the estimate, and the four channel families whose
  transfer matrix is not diagonal refused by name together with a channel whose
  transfer eigenvalue reaches zero.
- [`cdr.py`](cdr.py): the noise's effect on a target fitted as an affine
  relation over Clifford training circuits built by snapping each rotation to its
  nearest quarter turn, with the residual that exposes a premise which did not
  hold printed beside a two-point fit's residual reported as absent and a
  three-point fit's reported as a measurement.
- [`readout_mitigation.py`](readout_mitigation.py): a declared readout confusion
  inverted off a measured distribution, one block per readout rule, with the
  amplification the correction costs printed beside the corrected vector, the
  negative mass a corrected vector is allowed to carry summed and reported rather
  than clipped away, a correlated pair shown inverted as one block rather than as
  two marginals, and three refusals printed by measured quantity: a singular
  value against the floor, a block width against the ceiling, and a bit-string
  length against the plan's width.
- [`folding.py`](folding.py): one program folded by both strategies, with the
  requested factor printed beside the ratio each strategy actually realized, the
  instructions each spent to reach it, the amplitude gap that shows the fold is
  an identity rather than an approximation, and the pair's own location shown to
  decide which observables can see the noise the fold added. A second model names
  one instruction of the five, and both placements are folded against it at one
  request: the default rule's curve is printed as one number at every abscissa,
  because its pair lands on an instruction the model does not name, while the
  placed rule's curve moves — and the placed estimate is printed as the farther
  one from the noiseless value, so what a placement buys is shown to be reach
  rather than accuracy.
- [`variational_solvers.py`](variational_solvers.py): a weighted MaxCut
  instance solved by QAOA at three layer counts from one constant start, with the
  cost operator checked against the cut spectrum enumerated in Python, the
  gradient at the uniform superposition printed as exactly zero so the saddle is
  shown rather than asserted, and the maximum cut decoded from the optimized
  circuit's own probability distribution rather than read off the energy.
- [`vqe_solvers.py`](vqe_solvers.py): one two-qubit operator minimized by all four
  VQE entry points rather than by one, so the fixed-ansatz, the operator-growing,
  the scheduled and the deepening descents are read side by side against the
  operator's own ground energy. The ADAPT screen is printed as the exact
  derivative it is -- measured from `|00>` at `-1.0, 0.0, -0.0` over three pool
  directions -- and the same pool run from the stationary `|++>` state is shown
  selecting nothing and still reporting `converged=True`, which is the premise
  the unit cannot check rather than a defect. `converged` is then read against
  three runs that reach it for three different reasons, and the one reporting
  `False` is the one furthest from the ground energy, so the flag is an exit test
  and not an arrival test. Two refusals close it: an objective with no gradient
  and a pool element with none, each naming the entry point and the cause instead
  of the torch backward error that names neither.
- [`spsa_optimizer.py`](spsa_optimizer.py): a Pauli energy minimized from samples
  at two evaluations per step, with the parameter-shift gradient's own evaluation
  count measured beside it.

- [`nelder_mead_optimizer.py`](nelder_mead_optimizer.py): the same Pauli energy
  minimized with no gradient, no parameter-shift rule and no random draw, with
  SPSA run beside it at the *same evaluation budget* so the two optimizer units
  are compared on one objective rather than each being merely present, and the
  two-well quartic printed to measure what a converged flag does not mean.
- [`cobyla_optimizer.py`](cobyla_optimizer.py): that Pauli energy again, this time
  under a constraint that binds, with the unconstrained run beside it so the cost
  of the bound is a number, and one quadratic under one affine constraint solved
  twice at two prices so the second half of the unit's premise is measured rather
  than asserted: the cheaper price returns a point that violates the constraint
  and still scores better than the feasible optimum, which is why `feasible` is
  printed beside `value`.
- [`trotter.py`](trotter.py): a transverse-field Ising Hamiltonian turned into the
  circuit a product formula applies, with the defect at two step counts per order
  measured against `torch.matrix_exp`, the primitive's own emitted gates printed
  for six words, and the resulting circuit run through the static resource
  estimator and the gradient path.
- [`block_encoding.py`](block_encoding.py): a Hermitian matrix encoded into the
  flagged block of a unitary, with the block read back out of the circuit one
  basis state at a time and checked against both the matrix over `alpha` and the
  matrix itself, the walk step's eigenphases matched against the matrix's own
  spectrum from a different routine, a second implementation that holds no matrix
  read by the same consumer, and the ten construction and three register refusals
  printed by name.
- [`sparse_select.py`](sparse_select.py): runs sparse chemistry SELECT with dynamic sampling and checks the unitary gate decomposition against the dense reference.
- [`pauli_lcu_block_encoding.py`](pauli_lcu_block_encoding.py): verifies the target block and eigenphases of a gate-level qubitization walk.
- [`linear_combination.py`](linear_combination.py): a six-term Pauli sum block
  encoded from its coefficients alone, with `alpha` printed beside the spectral
  and Frobenius norms it deliberately is not, the block read back out of the
  circuit and checked against the signed sum and against the same sum with the
  signs dropped, the walk step's cosines matched on the ladder-zero subspace
  where the identity is claimed rather than on the whole register, and the
  encoding's own non-Hermiticity printed as the reason the adjoint reverses the
  select's terms instead of reusing them.
- [`logical_resources.py`](logical_resources.py): a Clifford+T program costed on a
  rotated surface code, with the compiler's own resource record printed beside the
  report's copy of it so a second T rule would show, the distance sweep tabulated
  against the model's closed form, the one-layer charge for a measurement record
  shown against the same program without one, and the two refused opcode families,
  a lowered channel, and six refused arguments each printed by name.
- [`arithmetic.py`](arithmetic.py): a reversible adder built at seven widths and
  then run on the statevector path, with the sum decoded back out of the runtime's
  own state vector, the two ancillas' behaviour off the contract measured over
  every input rather than described, the T-cost read from the compiler's own
  Toffoli rule, and the conversion bound shown to be a bound the caller can raise.

- [`synthesis_trial.py`](../synthesis/tutorials/getting_started/trial/main.py): the maintained synthesis candidate
  synthesizes `x*x+y` with named basis and uniform input preparation, executes
  its checked bound Program, and reads named UInt tuples without
  user-written gates, physical indices or bitstring decoding. It also executes
  a constrained line-topology example. Finite candidate selection and exact
  local CPU statevectors are supported. There is no optimality claim; independent
  developer trials and final release review remain pending.

## These scripts use the subpackage surface

The algorithm units are reachable at `flagquantum.algorithms.<unit>` and carry no
root-level `fq.` name, with one exception. The algorithm scripts import from the
subpackage -- `from flagquantum.algorithms.pca import principal_components` --
rather than through `import flagquantum as fq`. `spsa_optimizer.py` imports both:
the optimizer from the subpackage, and `flagquantum` itself for the `fq.Circuit`
and `fq.run` calls its objective makes. `nelder_mead_optimizer.py` imports both as
well, for one more reason: it imports `SPSAOptimizer` beside
`NelderMeadOptimizer` from the subpackage, so the comparison it prints is run
through the two shipped units rather than reimplemented in the script.
`cobyla_optimizer.py` imports both as well: the constrained optimizer from the
subpackage, and `flagquantum` itself for the `fq.Circuit` and `fq.run` calls the
energy it constrains is built from.
`trotter.py` needs no root alias either:
the circuit it builds is a `flagquantum.circuit.Circuit`, and the readout it takes
is the package's own `expectation_ps`. `block_encoding.py` needs no root alias
either: it composes `flagquantum.circuit.Circuit` and reads the unitary back with
the package's own `get_unitary`. `linear_combination.py` needs no root alias
either, and for the same reason: it builds the encoding from
`flagquantum.algorithms.core.Hamiltonian`, composes `flagquantum.circuit.Circuit`,
and reads the step back with `flagquantum.simulation.unitary.get_unitary`.
`logical_resources.py` imports both: the estimator
and the patch-size helper from the subpackage, and `flagquantum` itself for the
`fq.Circuit` programs it costs. `arithmetic.py` imports both as well: the
constructor and the register map from the subpackage, and `flagquantum` itself for
the `fq.Circuit` register the adder is run on. `folding.py` needs no root alias
either: it composes `flagquantum.circuit.Circuit`, wraps the programs it compares
through `flagquantum.core.ir`, and reaches the fold itself from the subpackage
with `from flagquantum.algorithms import fold_program`. `variational_solvers.py`
needs no root alias either: it builds its basis states with
`flagquantum.circuit.Circuit` and reaches the operator, the ansatz, and the solver
from the subpackage, because the energy it reports is an expectation of a
`flagquantum.algorithms.core.Hamiltonian` rather than a root-level object.
`vqe_solvers.py` needs no root alias either, and for the same reason as
`variational_solvers.py`: every object it touches -- the operator, the ansatz,
the four entry points and the circuit it builds the reference state from -- comes
from `flagquantum.circuit` or the `flagquantum.algorithms` subpackage, and the
energy it reports is an expectation of a subpackage `Hamiltonian` rather than a
root-level object. `examples/README.md` records that boundary.

Each script prints the premise its unit rests on, because the premise is the part
that is easiest to lose: quantum PCA's density matrix, its exponential and the
purification's amplitudes are all built classically here, quantum k-medians
compares a distance table built classically and synthesizes its oracle from a
truth table, quantum kernel estimation builds each feature state gate by gate
from a classical vector, feature selection runs no solver, the frequent-item
fractions iterate the transactions in Python, the singular values come from a
state built out of the classical `torch.linalg.svd` the readout estimates,
zero-noise extrapolation rests on a polynomial-in-the-scale-factor assumption
that is not checkable from the measurements it fits, probabilistic error
cancellation rests on the noise being exactly the channel the model declares at
the location it declares it and pays for the inversion in programs rather than
shots, gate and circuit folding rests on the noise being local to the instruction
that carries it -- so repeating a gate with its own inverse repeats its error --
and reports the length ratio it realized rather than any estimate of the noise it
amplified, the QAOA solver pairs one checked edge list with both the circuit that
rotates by it and the operator it is scored against, turns the uniform
superposition's stationary point into a required start, and reports an energy
that is a cost to compare rather than a bound, the SPSA update is built from a finite-difference estimate that is an
estimate rather than a gradient, the Nelder-Mead search decides every step by
ranking two objective values against each other, so a stochastic objective turns
those decisions into a coin toss and the flag it ends on reports a collapsed
simplex rather than a global minimum, and the product formula approximates the
evolution with a defect that is measured rather than bounded, because a bound
needs a commutator norm the caller has to supply, and the block encoding is
built from a dense exact eigendecomposition whose cost is diagonalising the
matrix with nothing here bounding the error of an approximate one, and the logical
resource report counts rather than measures -- no circuit runs, no wall-clock time
or memory is read, and the failure rate is absent because a logical error rate
needs a device's threshold fit, so that number belongs to the device rather than to
the unit. The adder is a construction and its T-cost is the compiler's own Toffoli
rule rather than a second expansion of it written beside the circuit, and it is
Cuccaro's ripple rather than the smaller Gidney-Ekera construction, because
uncomputing by measurement and feedforward needs a mid-circuit measurement path
this repository does not have in a circuit it can cost. The guide holds the full
boundary for each.

## Reversible register examples

These examples exercise compiler register components on small circuits and report
the resulting states, workspace cleanup, or primitive resource counts. Run any
example from the repository root with `python -m examples.algorithms.<module>`.
For instance, `python -m examples.algorithms.register_phase_gradient` checks a
controlled phase and confirms that its inverse restores the input and clean work.

- [`binary_field_arithmetic.py`](binary_field_arithmetic.py)
- [`register_bitonic_sort.py`](register_bitonic_sort.py)
- [`register_compare_exchange.py`](register_compare_exchange.py)
- [`register_comparison.py`](register_comparison.py)
- [`register_constant_addition.py`](register_constant_addition.py)
- [`register_controlled_add_or_subtract.py`](register_controlled_add_or_subtract.py)
- [`register_controlled_addition.py`](register_controlled_addition.py)
- [`register_controlled_comparison.py`](register_controlled_comparison.py)
- [`register_controlled_modular_adjoint.py`](register_controlled_modular_adjoint.py)
- [`register_controlled_modular_arithmetic.py`](register_controlled_modular_arithmetic.py)
- [`register_equality.py`](register_equality.py)
- [`register_greater.py`](register_greater.py)
- [`register_half_comparison.py`](register_half_comparison.py)
- [`register_hamming_weight.py`](register_hamming_weight.py)
- [`register_hamming_weight_gradient_phasing.py`](register_hamming_weight_gradient_phasing.py)
- [`register_hamming_weight_phasing.py`](register_hamming_weight_phasing.py)
- [`register_inverse_addition.py`](register_inverse_addition.py)
- [`register_inverse_algorithm.py`](register_inverse_algorithm.py)
- [`register_inverse_flags.py`](register_inverse_flags.py)
- [`register_inverse_iteration.py`](register_inverse_iteration.py)
- [`register_inverse_selection.py`](register_inverse_selection.py)
- [`register_inverse_updates.py`](register_inverse_updates.py)
- [`register_less_equal.py`](register_less_equal.py)
- [`register_modular_arithmetic.py`](register_modular_arithmetic.py)
- [`register_modular_constant_adjoint.py`](register_modular_constant_adjoint.py)
- [`register_modular_doubling.py`](register_modular_doubling.py)
- [`register_modular_inverse.py`](register_modular_inverse.py)
- [`register_modular_multiplication.py`](register_modular_multiplication.py)
- [`register_modular_negation.py`](register_modular_negation.py)
- [`register_modular_scaled_addition.py`](register_modular_scaled_addition.py)
- [`register_permutation.py`](register_permutation.py)
- [`register_phase_addition.py`](register_phase_addition.py)
- [`register_phase_gradient.py`](register_phase_gradient.py)
- [`register_phase_gradient_rotations.py`](register_phase_gradient_rotations.py)
- [`register_qvr_phase_gradient.py`](register_qvr_phase_gradient.py)
- [`register_qvr_zpow.py`](register_qvr_zpow.py)
- [`register_scaled_phase_addition.py`](register_scaled_phase_addition.py)
- [`register_select_swap_qrom.py`](register_select_swap_qrom.py)
- [`register_signed_difference_sign.py`](register_signed_difference_sign.py)
- [`register_sorted_duplicates.py`](register_sorted_duplicates.py)
- [`register_subtraction.py`](register_subtraction.py)
- [`register_windowed_mod_mul.py`](register_windowed_mod_mul.py)

[`fermion_fcidump_training.py`](fermion_fcidump_training.py) reads the small
[H2 STO-3G FCIDUMP](data/h2_sto3g.fcidump) and trains the existing UCCSD circuit
through native expectations and PyTorch Adam. Run
`python -m examples.algorithms.fermion_fcidump_training`, or pass a two-orbital,
two-electron restricted FCIDUMP path as its positional argument. The bundled
example lowers the energy to approximately -1.1372701747 Ha, below the reference
determinant's -1.1166843871 Ha. It measures gradients against central differences,
an actual parameter update and particle number 2. Its dense N=2 diagonalization
only supplies a reference energy; no eigenvector initializes the ansatz. Add
`--encoding parity` or `--encoding bravyi_kitaev` to use the same UCCSD angles and Adam loop in the matching full-register basis. See
[the three-encoding H2 guide](../../docs/development/FERMION_H2_UCCSD_ENCODINGS.md)
for the state, gradient and update comparisons.

The circuit state uses complex128, but existing UCCSD angle ingestion uses
float32. The fixed example demonstrates convergence only for this input; other
accepted integral files need not converge or fit the ansatz. This is a full-register CPU
inspection path with an exponential dense reference, without geometry/SCF
gradients, hardware execution or scalability claims. OpenFermion, Cirq, PySCF,
SciPy and HDF5 are unnecessary; PyTorch optimizer initialization may import NumPy.
The bundled data was generated by native `create_molecular_hamiltonian` for
`[("H", (0, 0, 0)), ("H", (0, 0, 0.7414))]` with the default STO-3G basis;
the integration test regenerates the integrals and verifies producer replacement.

- [`fermion_hdf5.py`](fermion_hdf5.py): optional MolecularData HDF5 input and
  three native encoding measurements; install the chemistry-hdf5 extra and run
  `python -m examples.algorithms.fermion_hdf5`. The reference is not a ground-state claim.

- [`fermion_fourier.py`](fermion_fourier.py): four-mode JW fermionic Fourier
  transform, uniform single-particle occupations of 0.25 and inverse amplitude
  recovery below 1e-12. Adjacent routing costs O(n_modes**2) gates.

- [`fermion_tapering.py`](fermion_tapering.py): an explicitly selected H2 sector
  reduced from four qubits to two, with a signed X/Y symmetry, native energy and
  particle-number measurements, and state lifting. Dense diagonalization is a
  small reference step, not a scalable eigensolver.
- [`fermion_controlled_evolution.py`](fermion_controlled_evolution.py): fixed
  H2 in unreduced JW order, a controlled low-rank second-order product formula,
  and a measured control interferometer that retains the constant energy phase.
  The overlap defect is measured against a small dense reference, not bounded.

- [`fermion_orbital_rotation.py`](fermion_orbital_rotation.py): fixed H2 real orbital
  gradients, finite-difference verification and one closed-shell energy descent step.

[`fermion_hubbard_training.py`](fermion_hubbard_training.py), run with
`python -m examples.algorithms.fermion_hubbard_training`, composes native Hubbard
assembly, JW measurement, `fq.Circuit`, `fq.run` and PyTorch Adam. Three real
angles prepare exactly one up and one down particle on two sites. The example
checks autograd against central differences and lowers the energy toward the
analytic N=2 value -0.8284271247 without preparing a dense eigenvector. This is
CPU sector preparation, not gatewise particle conservation or a scalable solver;
it does not establish a general molecular ansatz or hardware training support.
No OpenFermion, Cirq, PySCF, SciPy or HDF5 import is needed. PyTorch optimizer
initialization may import NumPy through Dynamo; the training example does not
claim NumPy-free execution.

[`fermion_hubbard.py`](fermion_hubbard.py), run with
`python -m examples.algorithms.fermion_hubbard`, constructs a spinful two-site
open chain with `fermi_hubbard_chain`, prepares a fixed-N=2 dense reference and
measures energy -0.8284271247 and particle number 2 through JW, parity and BK.
The dense inspection and state preparation have exponential cost; this example
makes no many-body scalability claim.

[`fermion_active_space_training.py`](fermion_active_space_training.py), run with
`python -m examples.algorithms.fermion_active_space_training`, freezes occupied
orbital 1, retains `(2, 0)` and discards virtual orbital 3 in explicitly synthetic
static integrals. Existing native UCCSD and PyTorch Adam lower the projected energy
from approximately -3.3726869663 to -3.7347567967 Ha in 24 updates. The two active
electrons use an occupied-first reference; constants enter the observable once.
This is bounded CPU training of a fixed-occupancy projection, not an ab initio
calculation or unrestricted full-space ground energy. See the
[chemistry domain golden path](../../flagquantum/algorithms/chemistry/models/README.md#frozen-core-training-golden-path)
for the independent projection/gradient checks and static-input limitations.

The existing Hubbard example also accepts
`python -m examples.algorithms.fermion_hubbard --periodic`. It replaces only the
model producer with a three-site spinful ring, retaining the encoding, explicit
state mapping and measurement consumer. At t=1, U=4, mu=0 the N=2 energy is
-3.1231056256 and the measured particle number is 2 in all three encodings.
The constructor counts each ring bond once and rejects fewer than three sites.
See the [periodic-ring scope](../../docs/development/FERMION_HUBBARD_RING.md);
dense reference preparation has exponential inspection cost.

[`fermion_hubbard_graph.py`](fermion_hubbard_graph.py), run with
`python -m examples.algorithms.fermion_hubbard_graph`, builds a four-site star
from explicit edges and trains a fixed determinant pair through native CPU
expectations and PyTorch SGD. Select `--encoding parity` or
`--encoding bravyi_kitaev` to replace its encoding and explicitly matched pair
preparation while keeping the same measurement and optimization loop. JW remains
the default; this is not a general ansatz conversion. A down-spin spectator reverses the nonlocal-hop
sign. Only the circuit angle is trainable; no dense eigenstate is prepared and
the pair minimum is not the full graph ground energy. See the
[graph contributor path](../../docs/development/FERMION_HUBBARD_GRAPH.md).

[`fermion_one_body_density.py`](fermion_one_body_density.py), run with
`python -m examples.algorithms.fermion_one_body_density --encoding parity`,
measures a complex one-particle density tensor and reconstructs energy
0.4520082847 with angle gradient -0.5016897975. JW and BK use the same
measurement/tensor consumer with explicitly matched preparations. The native
density module owns observables and assembly only; execution stays with
`fq.run`. Exact CPU expectations retain circuit-angle gradients without
OpenFermion or Cirq. Statevector memory remains exponential. See the
[density contributor path](../../docs/development/FERMION_ONE_BODY_DENSITY.md).

[`fermion_two_body_density.py`](fermion_two_body_density.py), run with
`python -m examples.algorithms.fermion_two_body_density --encoding parity`,
combines native one- and two-body densities to reconstruct the energy of a
four-mode H2 determinant pair. It reports -0.8766911918 Ha and an angle
gradient of 0.5945439485 Ha/rad. The matched JW and BK preparations give the
same result. See the [two-body density guide](../../docs/development/FERMION_TWO_BODY_DENSITY.md)
for the index convention and O(n^4) dense output cost. Add `--project` to
compare raw and projected [fixed-particle densities](../../docs/development/FERMION_RDM_PROJECTION.md)
after a deterministic perturbation.

[`fermion_hubbard_ring_training.py`](fermion_hubbard_ring_training.py), run with
`python -m examples.algorithms.fermion_hubbard_ring_training`, composes the
three-site Hubbard ring with existing six-mode UCCSD and 60 PyTorch Adam updates.
It reports initial/final energy, gradient residual, parameter movement and one
particle of each spin. The analytic ground energy -3.1231056256 is an inspection
lower bound, not a convergence promise. Angles remain float32, coefficients
remain static, and verification is bounded CPU/full JW. This example adds no
solver, accelerator or distributed claim.

[`fermion_spinless.py`](fermion_spinless.py), run with
`python -m examples.algorithms.fermion_spinless [--periodic]`, measures a
three-site spinless t-V model with two particles. At t=1, V=2, mu=0, JW, parity
and BK give -0.7320508076 for the chain and 1.0000000000 for the ring, each with
particle number 2. One mode represents each site; the nearest-neighbor V term
uses unshifted densities. Dense reference preparation has exponential inspection
cost and makes no many-body scalability claim. See the
[spinless contributor guide](../../docs/development/FERMION_SPINLESS.md).

[`fermion_spinless_training.py`](fermion_spinless_training.py), run with
`python -m examples.algorithms.fermion_spinless_training [--periodic]`, trains
two real circuit angles for the three-site N=2 chain or ring. It reuses native
single-excitation circuits and PyTorch Adam, with no reference-state
diagonalization. The fixed 160-step CPU runs reach approximately -0.7320507169
and 1.0000001488 respectively and retain particle number 2. This is bounded
full-JW circuit-angle training, not coefficient differentiation, a general
convergence guarantee or scalability evidence. See the
[training golden path](../../docs/development/FERMION_SPINLESS.md#training-golden-path).


[`fermion_parity_discovery.py`](fermion_parity_discovery.py), run with
`python -m examples.algorithms.fermion_parity_discovery`, discovers diagonal
symmetries of a two-site Hubbard model. An explicit total-parity candidate
restricts discovery to the constraint fixed by N=2, then the existing reduction
and native measurement consumer give even-sector energy -0.8284271247 on three
qubits. Even parity includes N=0 and N=4; this is not an exact number projection.
Dense reduced-state diagonalization is bounded correctness inspection, not a
scalable solver. See the
[discovery guide](../../docs/development/FERMION_PARITY_DISCOVERY.md).


[`fermion_parity_training.py`](fermion_parity_training.py), run with
`python -m examples.algorithms.fermion_parity_training`, composes total-parity
discovery, an explicit +1 sector and native one-qubit angle training for a fixed
two-mode pairing Hamiltonian. Energy falls from -0.5653208730 to -1.2206555611
in 200 Adam steps; the analytic even-sector minimum is -sqrt(1.49).
The lifted state has zero odd-parity support but a noninteger particle-number
expectation. Only the circuit angle is trainable. Dense lifting checks a bounded
CPU example; this is not a general convergence or scalability claim.


[`fermion_pauli_discovery.py`](fermion_pauli_discovery.py), run with
`python -m examples.algorithms.fermion_pauli_discovery`, discovers Y0 and X1Z2
for a fixed three-qubit encoded Pauli model. Explicit +1/-1 eigenvalues reduce
the register to one qubit. Native measurement gives -1.1770329614, agreeing with
the selected-sector analytic minimum -0.1-sqrt(1.16), and lifting checks the
original eigenvector residual below 1e-12. Dense state preparation is bounded
inspection. Discovery chooses no sector, particle number or ground state, and
returns a commuting subgroup rather than an anticommuting centralizer basis.


[`fermion_pauli_training.py`](fermion_pauli_training.py), run with
`python -m examples.algorithms.fermion_pauli_training`, trains a float64 RY angle
in the explicitly selected Y0=+1, X1Z2=-1 joint sector of the same fixed model.
Native one-qubit expectations feed 120 PyTorch SGD steps, without a dense
eigensolver or reference-state preparation. Static full-register lifting checks
the final energy and both generator eigenvalues under `torch.no_grad()`; it is
not a differentiable lifting API. Only circuit angles are trainable. See the
[training scope](../../docs/development/FERMION_PAULI_TRAINING.md) for independent
gradient/sector tests and the bounded CPU qualification.

[`h2_geometry_vqe.py`](h2_geometry_vqe.py), run with
`python -m examples.algorithms.h2_geometry_vqe`, builds an H2 Hamiltonian at
0.74 angstrom in the STO-3G basis. A single angle mixes two closed-shell
determinants. The VQE energy should match the fixed-sector FCI reference
near -1.137284 hartree, including nuclear repulsion.

[`fermion_h2_tapered_uccsd.py`](fermion_h2_tapered_uccsd.py), run with
`python -m examples.algorithms.fermion_h2_tapered_uccsd`, trains all three H2
UCCSD angles on two qubits in an explicit physical spin-parity sector. Use
`--encoding parity` or `--encoding bravyi_kitaev` to replace the default JW
encoding. All three reuse the full-register Adam loop and reach about
-1.1372701747 Ha for the fixture.
See the [tapered UCCSD guide](../../docs/development/FERMION_H2_TAPERED_UCCSD.md)
for the comparison with four-qubit training.

[`fermion_h2_sector_training.py`](fermion_h2_sector_training.py), run with
`python -m examples.algorithms.fermion_h2_sector_training`, reads the fixed H2
FCIDUMP fixture and explicitly selects odd alpha/beta spin parities. The register
shrinks from four qubits to two; a manually specified determinant pair feeds
native expectations and 120 PyTorch SGD steps. The default JW preparation uses
RY/CX; `--encoding parity` and `--encoding bravyi_kitaev` prepare the same physical
pair with RY on the other reduced wire. Candidate symmetries, representative signs
and population observables use the selected convention. Energy falls from
-1.0649609749 to -1.1372701747 Ha, with exactly one electron per spin block in
this two-orbital fixture. Only the circuit angle is trainable. Static lifting
checks the final state; this is no larger-molecule or scalability qualification.
See the [H2 training guide](../../docs/development/FERMION_H2_SECTOR_TRAINING.md).
