"""Public workflow examples remain executable and free of external effects."""

import ast
import doctest
import importlib
import inspect
from pathlib import Path
from types import MethodType

import pytest

import flagquantum as fq
import flagquantum.algorithms.statistics as statistics
from flagquantum import synth
from flagquantum.algorithms.adjoint import adjoint_gradient as expectation_gradient
from flagquantum.algorithms.chemistry import (
    coupler_hardware_efficient_ansatz,
    double_excitation,
    excitation_operator,
    single_excitation,
    uccsd_ansatz,
    uccsd_excitations,
    uccsd_factors,
)
from flagquantum.algorithms.chemistry.molecular import (
    HartreeFockSolution,
    MolecularHamiltonian,
    create_molecular_hamiltonian,
)
from flagquantum.algorithms.chemistry.molecular.integrals import (
    MolecularGeometry,
    MolecularIntegrals,
    molecular_integrals,
)
from flagquantum.algorithms.error_mitigation.folding import fold_program
from flagquantum.algorithms.fermion.density import (
    one_body_density_observables,
    two_body_density_observables,
)
from flagquantum.algorithms.fermion.hubbard import fermi_hubbard_chain
from flagquantum.algorithms.fermion.lowering import fermionic_fourier_transform
from flagquantum.algorithms.fermion.preparation import prepare_slater
from flagquantum.algorithms.fermion.stabilizer import (
    discover_pauli_symmetries,
    reduce_stabilizers,
)
from flagquantum.algorithms.fermion.symmetry import discover_z_parities
from flagquantum.algorithms.logical_resources import (
    estimate_logical_resources,
    surface_code_qubits_per_logical,
)
from flagquantum.algorithms.many_body.trotter import (
    pauli_exponential_circuit,
    trotter_circuit,
)
from flagquantum.algorithms.optimization.classical.cobyla import CobylaOptimizer
from flagquantum.algorithms.optimization.classical.nelder_mead import (
    NelderMeadOptimizer,
)
from flagquantum.algorithms.optimization.classical.spsa import SPSAOptimizer
from flagquantum.algorithms.optimization.qaoa import (
    maxcut_hamiltonian,
    run_qaoa,
)
from flagquantum.algorithms.optimization.qng import quantum_natural_gradient
from flagquantum.algorithms.optimization.solvers import Ansatz, VQESolver, vqe_objective
from flagquantum.algorithms.primitives.arithmetic import (
    adder_circuit,
    adder_qubits,
)
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian
from flagquantum.algorithms.quantum_ml.encoding import (
    amplitude_encode,
    angular_encode,
)
from flagquantum.algorithms.quantum_ml.templates import append_entangling_layers
from flagquantum.compiler import Layout, LinkErrorRates, optimize
from flagquantum.compiler.construction.operator_registration import register_operator
from flagquantum.compiler.openqasm_import import (
    import_openqasm,
    import_openqasm_to_ir,
)
from flagquantum.compiler.resource_estimation import estimate_resources
from flagquantum.compiler.translate import translate
from flagquantum.core.ising import IsingBraidProgram
from flagquantum.core.operators.boson import BosonOperator
from flagquantum.core.operators.boson import position as boson_position
from flagquantum.core.operators.fermion import (
    FermionOperator,
    jordan_wigner,
    parity_encoding,
)
from flagquantum.core.operators.superoperator import SuperOperator
from flagquantum.drawer import ClassicalLayer, LatexFigure, draw_hybrid, draw_latex
from flagquantum.dynamic import DynamicCircuit
from flagquantum.ecosystem.cirq import run as run_cirq
from flagquantum.ecosystem.extensions.target_sdk import target_capability_snapshot
from flagquantum.ecosystem.pennylane import run as run_pennylane
from flagquantum.ecosystem.qcis import import_qcis
from flagquantum.ecosystem.qiskit import run as run_qiskit
from flagquantum.ecosystem.simulators import recommend as recommend_simulator
from flagquantum.experimental.qec import (
    estimate_surgery_resources,
    run_stim_matching_experiment,
    run_surgery,
)
from flagquantum.experimental.simulation import run_dmrg
from flagquantum.gradients import parameter_shift_hvp
from flagquantum.qec import (
    BeliefPropagationOsdDecoder,
    CssCode,
    CssCodeMatrices,
    FloquetCode,
    MeasurementPhase,
    PyMatchingDecoder,
    SubsystemCode,
    bivariate_bicycle_code,
    build_memory_circuit,
    compile_memory_sampler,
    qldpc_code,
    reed_muller_code,
    ring_floquet_code,
    tesseract_code,
    tesseract_column_swap,
    tesseract_free_cnot_pairs,
    toric_code,
    triangular_colour_code,
)
from flagquantum.qec.adapters.pymatching_graph import PyMatchingGraphDecoder
from flagquantum.qec.adapters.stim import (
    compile_stim_sampler,
    memory_to_stim_text,
    stim_circuit_to_dem_text,
)
from flagquantum.qec.decoders.batch import decode_batch
from flagquantum.qec.decoders.matching_graph import MatchingGraph
from flagquantum.qec.dem import DetectorErrorModel
from flagquantum.qec.execution.dem_sampling import CompiledDemSampler
from flagquantum.qec.execution.detector_sampling import CompiledDetectorSampler
from flagquantum.qec.execution.experiments import run_memory_experiment
from flagquantum.qec.execution.measurement_conversion import (
    CompiledMeasurementsToDetectionEventsConverter,
    compile_m2d_converter,
    convert_measurement_records,
)
from flagquantum.qec.execution.shot_data import (
    iter_shot_data_file,
    read_shot_data_file,
    write_shot_data_file,
)
from flagquantum.runtime import planner
from flagquantum.runtime.evolution import plan as plan_lindblad_evolution
from flagquantum.runtime.executors.statevector import gather_distributed_statevector
from flagquantum.runtime.workflow import Workflow
from flagquantum.simulation.dynamics.lindblad.adjoint import adjoint_gradient
from flagquantum.simulation.dynamics.lindblad.evolution import evolve_density_matrix
from flagquantum.simulation.pauli import exponential_pauli_operator
from flagquantum.simulation.stabilizer import pauli_readout
from flagquantum.simulation.unitary import get_unitary

pytestmark = pytest.mark.unit

REFERENCE_DOCTEST_MODULES = (
    "flagquantum.algorithms.optimization.kxor.instance",
    "flagquantum.runtime.evolution.dqme",
    "flagquantum.algorithms.primitives.phase_estimation_window",
    "flagquantum.algorithms.primitives.prepared_state_reflection",
    "flagquantum.compiler.resource_analysis.logical_width",
    "flagquantum.drawer.resources.call_graph",
    "flagquantum.drawer.resources.flame_graph",
    "flagquantum.drawer.registers.register_score_data",
    "flagquantum.simulation.mps.dmrg",
    "flagquantum.simulation.numerics.qsp_fft_complement",
    "flagquantum.simulation.numerics.qsp_optimization",
    "flagquantum.simulation.qudit",
)

# Every entry whose docstrings carry examples. `fq.plan` and `planner.plan` are
# different functions that document different things, so both are listed. The
# Lindblad planner and the density-matrix integrator are two more distinct entry
# points; translation, unitary access, and static resource counting are three
# more. The fermionic operator and its Jordan-Wigner mapping are two functions
# in one module, and both of their docstrings carry an example, while the
# superoperator class documents its three constructors, its two views, and its
# accumulation protocol in one example. The bosonic operator class and the
# bosonic position operator are two more, and the position operator is listed
# under a module-local name because `fq.position` does not exist. The exponential
# of a Pauli product is the fourth entry from a module that is not a documented
# workflow namespace. The chemistry
# module contributes seven: the generator, the excitation census, the two
# circuit builders, and the UCCSD and hardware-efficient products, each of which
# documents a different workflow step. The Trotter module contributes two more: the
# exponential of one Pauli word, and the product formula built from a Hamiltonian's
# terms. The logical resource module contributes two: the reporting entry point,
# whose example is the whole footprint of one program at one distance, and the patch
# size helper, whose example is that figure at three distances without a program.
# The data-encoding module contributes two: the amplitude encoder, whose example is
# the prepared two-amplitude state, and the angle encoder, whose example is the
# product state of two zero rotations. The arithmetic module contributes two: the
# adder's constructor, whose example is that circuit's wire count and its gate
# census at three bits, and the register map, whose example is the four wire
# groups that census is read through. The Nelder-Mead optimizer contributes
# one: its example is the same two-qubit Pauli energy the SPSA entry beside it
# minimizes, so the two optimizer units are compared on one objective rather
# than each being merely present. The trust-region optimizer contributes one: its
# example minimizes that same Pauli energy under two constraints, and the two
# numbers it asserts are the energy the constraints allow and the boundary point
# they pin the run to, so the constrained unit is distinguished from the
# unconstrained one it sits beside rather than merely present next to it. The
# folding module contributes one: its
# example is the shortest statement that separates the two quantities a plan
# reports, so a reader sees the realized instruction count beside the factor
# that was asked for rather than a single number standing for both. The adjoint
# route into the Lindblad engine is
# listed beside the forward integrator because its example is the same kind of
# statement about a different capability: the cotangent's shape is the shape of
# the state the trajectory started from, which is what distinguishes a reverse
# pass over the trajectory from a derivative of a returned trajectory. The
# integral module contributes three: the geometry, whose example is the basis it
# expands into, the integral set, whose example is the one- and two-electron
# values a Hartree-Fock solve consumes, and the entry point that builds one. The
# driver module contributes three more: the Hartree-Fock solution, the returned
# Hamiltonian with its energies, and the geometry-to-Hamiltonian entry point. The
# error-correction package contributes fifteen: the code record a caller
# constructs, the triangular colour patch, whose example is the patch's own
# data, ancilla and distance census rather than a matrix written by hand, and
# the square-lattice torus, whose example is the first record in the package
# whose matrices leave k = 2,
# the matrices that record is read back as, the bivariate-bicycle family, whose
# example is the smallest member of the family rather than the published one,
# because the published instance spends its time in the distance search and an
# example is not evidence of a distance, the punctured Reed-Muller family, whose
# example is its smallest member and whose two numbers are the two family
# distances rather than the code's distance alone, the subsystem record, whose
# example is the two-by-two Bacon-Shor code because that is the smallest member of
# a family whose matrices are not enough to state it, the published tesseract,
# whose example is the five numbers that separate its reading of sixteen data
# qubits from the Calderbank-Shor-Steane reading of the same check rows, the
# permutation of that family's free-CNOT gadget, whose example is the whole
# sixteen-wire tuple because the tuple is the fact rather than a summary of it,
# the protected pairs that gadget couples, whose two pairs are the declared action
# the permutation is checked against, and the
# route that derives the
# same record from a caller's check matrices, whose example is the Steane code
# written as its three checks rather than as a record, and the hyperedge decoder's
# model constructor, whose example is the name the registry reaches it by, since
# that name is what the constructor exists for. The dynamic-code record contributes
# three more: the record itself, whose example states a schedule of four phases by
# hand and reads a period of two back off it, the measurement phase the schedule is
# built from, whose example is a named round and the two numbers a round reports
# about its own operators, and the published two-phase ring, whose example is the
# six numbers that separate a schedule which protects qubits from one that does not.
# Four entries are listed for the support-library surface rather than for an
# algorithm workflow: the memory-circuit builder, whose example is the three
# numbers a repetition-code round reports about its own schedule, the compiler
# entry point, whose example is the identity the pass ladder preserves, and the
# density matrix and entanglement-entropy reads, whose examples show the two
# figures a caller takes from one run rather than a second execution.

ENTRIES = (
    run_dmrg,
    parameter_shift_hvp,
    synth.qdrift,
    synth.Program.numeric_probabilities,
    read_shot_data_file,
    iter_shot_data_file,
    write_shot_data_file,
    DetectorErrorModel.compile_sampler,
    CompiledDemSampler,
    CompiledDetectorSampler,
    fq.Circuit.compile_detector_sampler,
    fq.Circuit.detector_error_model,
    fq.save,
    fq.load,
    run_memory_experiment,
    estimate_surgery_resources,
    run_stim_matching_experiment,
    run_surgery,
    convert_measurement_records,
    compile_m2d_converter,
    CompiledMeasurementsToDetectionEventsConverter,
    LatexFigure,
    ClassicalLayer,
    draw_latex,
    draw_hybrid,
    Ansatz,
    adder_circuit,
    adder_qubits,
    adjoint_gradient,
    amplitude_encode,
    angular_encode,
    append_entangling_layers,
    BeliefPropagationOsdDecoder.from_detector_error_model,
    BosonOperator,
    CobylaOptimizer,
    CssCode,
    CssCodeMatrices,
    DynamicCircuit.conditional,
    FermionOperator,
    FloquetCode,
    Hamiltonian,
    HartreeFockSolution,
    IsingBraidProgram,
    Layout,
    LinkErrorRates,
    MeasurementPhase,
    MolecularGeometry,
    MolecularHamiltonian,
    MolecularIntegrals,
    NelderMeadOptimizer,
    SuperOperator,
    SPSAOptimizer,
    SubsystemCode,
    VQESolver,
    boson_position,
    bivariate_bicycle_code,
    build_memory_circuit,
    compile_memory_sampler,
    compile_stim_sampler,
    coupler_hardware_efficient_ansatz,
    create_molecular_hamiltonian,
    decode_batch,
    expectation_gradient,
    exponential_pauli_operator,
    double_excitation,
    estimate_logical_resources,
    estimate_resources,
    evolve_density_matrix,
    excitation_operator,
    fold_program,
    fq.Circuit,
    fq.Circuit.compile_sampler,
    fq.Module,
    fq.Observable,
    fq.compile,
    fq.density_matrix,
    fq.expectation,
    fq.experimental.simulation.run_dmrg,
    fq.vn_entropy,
    fq.from_openqasm,
    fq.gradient,
    fq.plan,
    fq.run,
    fq.train,
    gather_distributed_statevector,
    Workflow,
    get_unitary,
    import_openqasm,
    import_openqasm_to_ir,
    import_qcis,
    jordan_wigner,
    maxcut_hamiltonian,
    memory_to_stim_text,
    statistics.variance,
    statistics.purity,
    statistics.mutual_info,
    molecular_integrals,
    optimize,
    pauli_exponential_circuit,
    pauli_readout,
    prepare_slater,
    fermi_hubbard_chain,
    one_body_density_observables,
    two_body_density_observables,
    fermionic_fourier_transform,
    reduce_stabilizers,
    discover_pauli_symmetries,
    discover_z_parities,
    PyMatchingDecoder.decode_batch,
    PyMatchingGraphDecoder,
    MatchingGraph,
    parity_encoding,
    plan_lindblad_evolution,
    importlib.import_module("flagquantum.algorithms.transforms").transform,
    planner.plan,
    qldpc_code,
    quantum_natural_gradient,
    reed_muller_code,
    recommend_simulator,
    register_operator,
    ring_floquet_code,
    run_cirq,
    run_pennylane,
    run_qaoa,
    run_qiskit,
    single_excitation,
    surface_code_qubits_per_logical,
    stim_circuit_to_dem_text,
    tesseract_code,
    tesseract_column_swap,
    tesseract_free_cnot_pairs,
    target_capability_snapshot,
    toric_code,
    triangular_colour_code,
    translate,
    trotter_circuit,
    uccsd_ansatz,
    uccsd_excitations,
    uccsd_factors,
    vqe_objective,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _modules_with_examples() -> set[str]:
    """Return the importable module names whose docstrings carry an example."""
    modules = set()
    for path in sorted((_REPOSITORY_ROOT / "flagquantum").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(
                node,
                (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
            ):
                continue
            docstring = ast.get_docstring(node)
            if docstring and ">>>" in docstring:
                relative = path.relative_to(_REPOSITORY_ROOT).with_suffix("")
                parts = list(relative.parts)
                if parts[-1] == "__init__":
                    parts.pop()
                modules.add(".".join(parts))
                break
    return modules


def test_primary_public_docstring_examples() -> None:
    runner = doctest.DocTestRunner()
    finder = doctest.DocTestFinder()

    for entry in ENTRIES:
        name = f"{entry.__module__}.{entry.__name__}"
        for example in finder.find(entry, name=name):
            runner.run(example)

    failures, _ = runner.summarize()
    assert failures == 0


def test_every_module_with_examples_is_covered() -> None:
    """Fail when an example appears in a module this gate does not run.

    The list of entries above is what makes an example executable, so a
    docstring written in a module outside that list would look tested while
    nothing ran it. Adding the module's public entry to ``ENTRIES`` is the fix.
    """
    covered = {entry.__module__ for entry in ENTRIES} | set(REFERENCE_DOCTEST_MODULES)
    batch_owner = importlib.import_module("flagquantum.qec.adapters.pymatching")
    assert batch_owner.__file__ is not None
    assert batch_owner.PyMatchingDecoder.decode_batch is PyMatchingDecoder.decode_batch
    assert (
        Path(PyMatchingDecoder.decode_batch.__code__.co_filename).resolve()
        == Path(batch_owner.__file__).resolve()
    )
    covered.add(batch_owner.__name__)
    dem_entry = DetectorErrorModel.compile_sampler
    assert dem_entry in ENTRIES
    dem_owner = importlib.import_module("flagquantum.qec.dem.model")
    assert dem_owner.__file__ is not None
    assert dem_owner.DetectorErrorModel.compile_sampler is dem_entry
    assert (
        Path(dem_entry.__code__.co_filename).resolve()
        == Path(dem_owner.__file__).resolve()
    )
    covered.add(dem_owner.__name__)
    link_owner = importlib.import_module(
        "flagquantum.compiler.topology.link_error_rates"
    )
    assert LinkErrorRates in ENTRIES
    assert link_owner.__file__ is not None
    assert link_owner.LinkErrorRates is LinkErrorRates
    assert (
        Path(LinkErrorRates.__init__.__code__.co_filename).resolve()
        == Path(link_owner.__file__).resolve()
    )
    covered.add(link_owner.__name__)
    qng_owner = importlib.import_module("flagquantum.algorithms.optimization.qng")
    assert qng_owner.__file__ is not None
    assert qng_owner.quantum_natural_gradient is quantum_natural_gradient
    assert (
        Path(quantum_natural_gradient.__code__.co_filename).resolve()
        == Path(qng_owner.__file__).resolve()
    )
    covered.add(qng_owner.__name__)
    # Historical pickle modules differ from physical owners after relocation.
    # Map only existing executable entries, checking their actual source files.
    for entry, owner_name in (
        (build_memory_circuit, "circuits.memory"),
        (CssCodeMatrices, "codes.matrices"),
        (CssCode, "codes.css"),
        (FloquetCode, "codes.floquet"),
        (SubsystemCode, "codes.subsystem"),
        (bivariate_bicycle_code, "codes.bicycle"),
        (qldpc_code, "codes.qldpc"),
        (reed_muller_code, "codes.reed_muller"),
        (toric_code, "codes.toric"),
        (triangular_colour_code, "codes.colour"),
    ):
        assert entry in ENTRIES
        owner = importlib.import_module("flagquantum.qec." + owner_name)
        assert owner.__file__ is not None
        assert getattr(owner, entry.__name__) is entry
        definition = entry.__post_init__ if inspect.isclass(entry) else entry
        assert (
            Path(definition.__code__.co_filename).resolve()
            == Path(owner.__file__).resolve()
        )
        covered.add(owner.__name__)
    decoder_entry = BeliefPropagationOsdDecoder.from_detector_error_model
    assert isinstance(decoder_entry, MethodType)
    assert decoder_entry in ENTRIES
    owner = importlib.import_module("flagquantum.qec.decoders.bposd")
    assert owner.__file__ is not None
    assert owner.BeliefPropagationOsdDecoder is BeliefPropagationOsdDecoder
    owner_entry = owner.BeliefPropagationOsdDecoder.from_detector_error_model
    assert isinstance(owner_entry, MethodType)
    assert decoder_entry.__func__ is owner_entry.__func__
    assert (
        Path(decoder_entry.__func__.__code__.co_filename).resolve()
        == Path(owner.__file__).resolve()
    )
    covered.add(owner.__name__)
    import json

    manifest = json.loads(
        (
            _REPOSITORY_ROOT
            / "docs/development/migration/independent-structure-moves.json"
        ).read_text()
    )
    for entry in ENTRIES:
        for row in manifest["moves"]:
            previous = Path(row["old"]).with_suffix("").parts
            previous_module = ".".join(
                previous[:-1] if previous[-1] == "__init__" else previous
            )
            if entry.__module__ != previous_module or entry.__name__ not in row.get(
                "symbols", ()
            ):
                continue
            current = Path(row["new"]).with_suffix("").parts
            owner = importlib.import_module(
                ".".join(current[:-1] if current[-1] == "__init__" else current)
            )
            assert getattr(owner, entry.__name__) is entry
            assert owner.__file__ is not None
            if inspect.isclass(entry):
                tree = ast.parse(Path(owner.__file__).read_text())
                assert any(
                    isinstance(node, ast.ClassDef) and node.name == entry.__name__
                    for node in tree.body
                )
            else:
                assert (
                    Path(entry.__code__.co_filename).resolve()
                    == Path(owner.__file__).resolve()
                )
            covered.add(owner.__name__)
    uncovered = sorted(_modules_with_examples() - covered)

    assert (
        uncovered == []
    ), f"docstring examples in modules that no doctest entry runs: {uncovered}"


@pytest.mark.ftqc_reference
@pytest.mark.parametrize("name", REFERENCE_DOCTEST_MODULES)
def test_reference_module_docstrings_execute(name: str) -> None:
    pytest.importorskip("numpy")
    module = importlib.import_module(name)
    result = doctest.testmod(module)
    assert result.attempted > 0
    assert result.failed == 0
