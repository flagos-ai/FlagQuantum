"""Compare the projectile cost graphs against the locked source."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from collections import Counter
from dataclasses import asdict

import pytest

from flagquantum.algorithms.chemistry.first_quantization.kinetic import (
    projectile_prepare_power_two_signature,
    projectile_prepare_t_signature,
)
from flagquantum.algorithms.chemistry.first_quantization.nu import (
    prepare_nu_signature,
    projectile_prepare_nu_leaf_signatures,
)
from flagquantum.algorithms.chemistry.first_quantization.nu_resource_model import (
    projectile_prepare_nu_adjoint_model,
    source_projectile_prepare_mu_cost,
    source_projectile_prepare_nu_adjoint_gate_cost,
    source_projectile_prepare_nu_cost,
)
from flagquantum.algorithms.chemistry.first_quantization.potential import (
    prepare_uv_signature,
)
from flagquantum.algorithms.chemistry.first_quantization.projectile import (
    projectile_prepare_signature,
    projectile_prepare_tuv_signature,
    projectile_select_signature,
    projectile_select_t_signature,
    projectile_select_uv_signature,
)
from flagquantum.algorithms.chemistry.first_quantization.projectile_resource_model import (
    projectile_prepare_first_quantization_adjoint_model,
    projectile_prepare_uv_adjoint_model,
    source_projectile_power_two_cost,
    source_projectile_prepare_first_quantization_adjoint_gate_cost,
    source_projectile_prepare_first_quantization_cost,
    source_projectile_prepare_t_cost,
    source_projectile_prepare_tuv_cost,
    source_projectile_prepare_uv_adjoint_gate_cost,
    source_projectile_prepare_uv_cost,
    source_projectile_select_first_quantization_cost,
    source_projectile_select_t_cost,
    source_projectile_select_uv_cost,
    source_projectile_select_uv_gate_cost,
)
from flagquantum.compiler.resource_analysis.call_graph import modeled_call_graph
from flagquantum.qec.resources.estimation import estimate_ftqc_resources
from tests.unit.test_first_quantization_nu_resource_model import _assert_signature
from tests.unit.test_first_quantization_resource_model import assert_source_model

pytestmark = pytest.mark.unit


def assert_projectile_signature(native, source):
    from qualtran import BQUInt, QAny, QBit

    def source_dtype(port):
        if port.dtype.encoding == "uint":
            return BQUInt(port.bitsize, dict(port.dtype.parameters)["bound"])
        if port.dtype.encoding == "bit":
            return QBit()
        assert port.dtype.encoding == "opaque"
        return QAny(port.bitsize)

    assert [
        (port.name, port.shape, port.side.value, source_dtype(port)) for port in native
    ] == [(port.name, port.shape, port.side.value, port.dtype) for port in source]


@pytest.mark.parametrize(
    ("p", "n", "eta", "precision"),
    [(1, 1, 2, 1), (2, 2, 3, 4), (2, 4, 5, 6), (6, 8, 10, 8)],
)
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.ftqc_reference
def test_projectile_kinetic_prepare(
    p: int, n: int, eta: int, precision: int, adjoint: bool
) -> None:
    pytest.importorskip("qualtran")
    from qualtran import DecomposeNotImplementedError
    from qualtran.bloqs.basic_gates import Toffoli
    from qualtran.bloqs.chemistry.pbc.first_quantization.projectile.prepare_t import (
        PreparePowerTwoStateWithProj,
        PrepareTFirstQuantizationWithProj,
    )

    power = PreparePowerTwoStateWithProj(n, p, is_adjoint=adjoint)
    source = PrepareTFirstQuantizationWithProj(p, n, eta, precision, is_adjoint=adjoint)
    model = source_projectile_prepare_t_cost(p, n, adjoint=adjoint)
    assert_source_model(source_projectile_power_two_cost(n, p, adjoint=adjoint), power)
    assert_source_model(model, source)
    _assert_signature(projectile_prepare_power_two_signature(n, p), power.signature)
    _assert_signature(projectile_prepare_t_signature(p, n), source.signature)
    assert source.bloq_counts() == {Toffoli(): 15 if adjoint else 31, power: 2}
    assert [call.repetitions for call in model.calls] == [15 if adjoint else 31, 2]
    for operation in (power, source):
        with pytest.raises(DecomposeNotImplementedError):
            operation.decompose_bloq()


def test_projectile_kinetic_roundtrip_and_width_validation() -> None:
    forward = estimate_ftqc_resources(source_projectile_prepare_t_cost(6, 8))
    reverse = estimate_ftqc_resources(
        source_projectile_prepare_t_cost(6, 8, adjoint=True)
    )
    assert forward.logical.gates.toffoli == 47
    assert reverse.logical.gates.toffoli == 27
    assert (
        forward.logical.peak_logical_qubits == reverse.logical.peak_logical_qubits == 20
    )
    assert forward.emitted is reverse.emitted is None
    with pytest.raises(ValueError, match="at least the electron width"):
        source_projectile_prepare_t_cost(8, 6)


@pytest.mark.parametrize("n", [1, 2, 8])
@pytest.mark.ftqc_reference
def test_projectile_select_t_cost(n: int) -> None:
    pytest.importorskip("qualtran")
    from qualtran import DecomposeNotImplementedError
    from qualtran.bloqs.chemistry.pbc.first_quantization.projectile.select_t import (
        SelectTFirstQuantizationWithProj,
    )

    source = SelectTFirstQuantizationWithProj(n, 32)
    assert_source_model(source_projectile_select_t_cost(n), source)
    _assert_signature(projectile_select_t_signature(n), source.signature)
    with pytest.raises(DecomposeNotImplementedError):
        source.decompose_bloq()


@pytest.mark.parametrize(
    ("p", "n", "atoms", "precision"),
    [
        (2, 2, 1, 1),
        (2, 4, 5, 4),
        (3, 6, 10, 8),
        (6, 8, 10, 16),
        (4, 2, 3, 5),
        (6, 9, 10, 18),
    ],
)
@pytest.mark.ftqc_reference
def test_projectile_select_uv_cost_graph(
    p: int, n: int, atoms: int, precision: int
) -> None:
    pytest.importorskip("qualtran")
    from qualtran import DecomposeNotImplementedError
    from qualtran.bloqs.chemistry.pbc.first_quantization.projectile.select_uv import (
        SelectUVFirstQuantizationWithProj,
    )
    from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value

    source = SelectUVFirstQuantizationWithProj(p, n, 10, atoms, precision)
    model = source_projectile_select_uv_cost(p, n, atoms, precision)
    assert_source_model(model, source)
    _assert_signature(
        projectile_select_uv_signature(p, n, atoms, precision), source.signature
    )
    assert model.qubits == source.signature.n_qubits()
    assert source_projectile_select_uv_gate_cost(p, n, atoms, precision) == (
        estimate_ftqc_resources(model).logical.gates
    )
    expected = Counter()
    for child, multiplicity in source.bloq_counts().items():
        counts = get_cost_value(child, QECGatesCost()).asdict()
        expected[
            (
                type(child).__name__,
                get_cost_value(child, QubitCount()),
                tuple(sorted(counts.items())),
            )
        ] += multiplicity
    actual = Counter()
    for (_, child), multiplicity in modeled_call_graph(
        model, max_depth=1
    ).direct_calls.items():
        counts = tuple(
            sorted((key, value) for key, value in asdict(child.gates).items() if value)
        )
        actual[(child.name, child.qubits, counts)] += multiplicity
    assert actual == expected
    with pytest.raises(DecomposeNotImplementedError):
        source.decompose_bloq()


@pytest.mark.parametrize(("p", "n"), [(1, 1), (1, 2), (2, 1)])
@pytest.mark.ftqc_reference
def test_projectile_select_uv_one_bit_source_failure(p: int, n: int) -> None:
    pytest.importorskip("qualtran")
    from qualtran.bloqs.chemistry.pbc.first_quantization.projectile.select_uv import (
        SelectUVFirstQuantizationWithProj,
    )
    from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value

    source = SelectUVFirstQuantizationWithProj(p, n, 10, 1, 8)
    _assert_signature(projectile_select_uv_signature(p, n, 1, 8), source.signature)
    gates = source_projectile_select_uv_gate_cost(p, n, 1, 8)
    assert {
        key: value for key, value in asdict(gates).items() if value
    } == get_cost_value(source, QECGatesCost()).asdict()
    with pytest.raises(RuntimeError, match="bitsize must be > 1"):
        get_cost_value(source, QubitCount())
    with pytest.raises(ValueError, match="at least two momentum bits"):
        source_projectile_select_uv_cost(p, n, 1, 8)


@pytest.mark.parametrize(
    ("p", "n", "m"), [(1, 1, 3), (2, 2, 5), (2, 4, 8), (3, 5, 9), (6, 8, 524288)]
)
@pytest.mark.ftqc_reference
def test_projectile_prepare_nu_forward_and_adjoint_boundary(
    p: int, n: int, m: int
) -> None:
    pytest.importorskip("qualtran")
    from qualtran import BloqError, DecomposeNotImplementedError, LeftDangle, Side
    from qualtran.bloqs.chemistry.pbc.first_quantization.projectile.prepare_nu import (
        PrepareMuUnaryEncodedOneHotWithProj,
        PrepareNuStateWithProj,
    )
    from qualtran.bloqs.state_preparation.prepare_uniform_superposition import (
        PrepareUniformSuperposition,
    )
    from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value

    mu = PrepareMuUnaryEncodedOneHotWithProj(n, p)
    for adjoint in (False, True):
        leaf = mu.adjoint() if adjoint else mu
        assert leaf.signature.get_right("flag").side == Side.RIGHT
        assert_source_model(
            source_projectile_prepare_mu_cost(p, n, adjoint=adjoint), leaf
        )
        with pytest.raises(DecomposeNotImplementedError):
            leaf.decompose_bloq()

    source = PrepareNuStateWithProj(p, n, m)
    signature = prepare_nu_signature(n, m)
    _assert_signature(signature, source.signature)
    leaves = projectile_prepare_nu_leaf_signatures(p, n, m)
    adjoint_leaves = projectile_prepare_nu_leaf_signatures(p, n, m, adjoint=True)
    assert_source_model(source_projectile_prepare_nu_cost(p, n, m), source)
    graph = source.decompose_bloq()
    composite = source_projectile_prepare_nu_cost(p, n, m, decomposed=True)
    assert_source_model(composite, graph)
    live = {edge for edge in graph.connections if edge.left.binst == LeftDangle}
    stages = {}
    for node, incoming, outgoing in graph.iter_bloqnections():
        live.difference_update(incoming)
        name = str(node.bloq)
        if isinstance(node.bloq, PrepareUniformSuperposition):
            assert incoming[0].left.reg.name == outgoing[0].right.reg.name == "m"
            name = f"PrepareUniformSuperposition({m})"
        else:
            _assert_signature(leaves[name], node.bloq.signature)
        if name == "TestNuInequality":
            assert {
                (type(edge.left.binst.bloq).__name__, edge.right.reg.name)
                for edge in incoming
                if edge.right.reg.name.startswith("flag_")
            } == {
                ("PrepareMuUnaryEncodedOneHotWithProj", "flag_mu_prep"),
                ("FlagZeroAsFailure", "flag_minus_zero"),
                ("TestNuLessThanMu", "flag_ineq"),
            }
            for edge in incoming:
                if not edge.right.reg.name.startswith("flag_"):
                    continue
                producer_name = type(edge.left.binst.bloq).__name__
                consumed = adjoint_leaves[producer_name].get_left(edge.left.reg.name)
                produced = adjoint_leaves[name].get_right(edge.right.reg.name)
                assert consumed.dtype == produced.dtype
                assert consumed.shape == produced.shape == ()
        stages[name] = sum(edge.shape for edge in live)
        live.update(outgoing)
    assert stages == {
        call.component.name: call.bystander_qubits for call in composite.calls
    }

    reverse = source.adjoint()
    with pytest.raises(BloqError, match="does not accept Soquets.*flag"):
        reverse.decompose_bloq()
    with pytest.raises(RuntimeError, match="does not accept Soquets.*flag"):
        get_cost_value(reverse, QubitCount())
    gates = source_projectile_prepare_nu_adjoint_gate_cost(p, n)
    assert {
        key: value for key, value in asdict(gates).items() if value
    } == get_cost_value(reverse, QECGatesCost()).asdict()
    corrected = projectile_prepare_nu_adjoint_model(p, n, m)
    assert estimate_ftqc_resources(corrected).logical.gates == gates
    expanded = projectile_prepare_nu_adjoint_model(p, n, m, decomposed=True)
    assert expanded.qubits == signature.n_qubits()
    assert [
        (edge.component.name, edge.bystander_qubits) for edge in expanded.calls
    ] == [
        (edge.component.name, edge.bystander_qubits)
        for edge in reversed(composite.calls)
    ]
    result = estimate_ftqc_resources(expanded)
    assert result.emitted is None
    assert result.logical.peak_logical_qubits == max(
        int(signature.n_qubits()) + 3,
        stages[f"PrepareUniformSuperposition({m})"]
        + get_cost_value(PrepareUniformSuperposition(m), QubitCount()),
    )


def test_projectile_prepare_nu_rejects_unbound_dimensions() -> None:
    with pytest.raises(ValueError, match="at least the electron width"):
        source_projectile_prepare_nu_cost(4, 2, 8)
    with pytest.raises(ValueError, match="m_param >= 2"):
        source_projectile_prepare_nu_cost(2, 4, 1)


@pytest.mark.parametrize(
    ("p", "n", "atoms", "m", "charge"),
    [(2, 2, 1, 5, 0), (3, 5, 4, 9, 4), (6, 8, 10, 524288, 10)],
)
@pytest.mark.ftqc_reference
def test_projectile_prepare_uv_source_graph(
    p: int, n: int, atoms: int, m: int, charge: int
) -> None:
    pytest.importorskip("qualtran")
    from qualtran import BloqError, LeftDangle, RightDangle
    from qualtran.bloqs.chemistry.pbc.first_quantization.projectile.prepare_nu import (
        PrepareNuStateWithProj,
    )
    from qualtran.bloqs.chemistry.pbc.first_quantization.projectile.prepare_uv import (
        PrepareUVFirstQuantizationWithProj,
    )
    from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value

    source = PrepareUVFirstQuantizationWithProj(p, n, 10, atoms, m, charge, 8)
    model = source_projectile_prepare_uv_cost(p, n, atoms, m, charge)
    signature = prepare_uv_signature(n, atoms, m)
    _assert_signature(signature, source.signature)
    assert_source_model(model, source)
    assert model.qubits == source.signature.n_qubits()
    graph = source.decompose_bloq()
    assert_source_model(model, graph)
    live = {edge for edge in graph.connections if edge.left.binst == LeftDangle}
    stages = []
    for node, incoming, outgoing in graph.iter_bloqnections():
        live.difference_update(incoming)
        assert all(edge.left.binst == LeftDangle for edge in incoming)
        assert all(edge.right.binst == RightDangle for edge in outgoing)
        assert {(edge.left.reg.name, edge.left.idx) for edge in incoming} == {
            (edge.right.reg.name, edge.right.idx) for edge in outgoing
        }
        names = {edge.left.reg.name for edge in incoming}
        assert names == (
            {"l"}
            if str(node.bloq) == "PrepareZetaState"
            else {"mu", "nu", "m", "flag_nu"}
        )
        stages.append((str(node.bloq), sum(edge.shape for edge in live)))
        live.update(outgoing)
    assert stages == [
        (call.component.name, call.bystander_qubits) for call in model.calls
    ]

    adjoint = source.adjoint()
    _assert_signature(signature, adjoint.signature)
    adjoint_graph = adjoint.decompose_bloq()
    corrected = projectile_prepare_uv_adjoint_model(p, n, atoms, m, charge)
    reversed_bindings = []
    live = {edge for edge in adjoint_graph.connections if edge.left.binst == LeftDangle}
    for node, incoming, outgoing in adjoint_graph.iter_bloqnections():
        live.difference_update(incoming)
        assert all(edge.left.binst == LeftDangle for edge in incoming)
        assert all(edge.right.binst == RightDangle for edge in outgoing)
        expected = {(edge.left.reg.name, edge.left.idx) for edge in incoming}
        assert expected == {(edge.right.reg.name, edge.right.idx) for edge in outgoing}
        if node.bloq == PrepareNuStateWithProj(p, n, m).adjoint():
            assert expected == {
                (reg.name, idx)
                for reg in prepare_nu_signature(n, m)
                for idx in reg.all_idxs()
            }
            with pytest.raises(BloqError, match="does not accept Soquets.*flag"):
                node.bloq.decompose_bloq()
        else:
            assert expected == {("l", ())}
        reversed_bindings.append((str(node.bloq), sum(edge.shape for edge in live)))
        live.update(outgoing)
    assert reversed_bindings == [
        (call.component.name, call.bystander_qubits) for call in corrected.calls
    ]
    with pytest.raises(RuntimeError, match="does not accept Soquets.*flag"):
        get_cost_value(adjoint, QubitCount())
    gates = source_projectile_prepare_uv_adjoint_gate_cost(p, n, atoms, charge)
    assert {
        key: value for key, value in asdict(gates).items() if value
    } == get_cost_value(adjoint, QECGatesCost()).asdict()
    result = estimate_ftqc_resources(corrected)
    assert result.logical.gates == gates
    assert result.emitted is None
    index_width = signature.get_left("l").bitsize
    nu_peak = estimate_ftqc_resources(
        projectile_prepare_nu_adjoint_model(p, n, m)
    ).logical.peak_logical_qubits
    assert result.logical.peak_logical_qubits == max(
        int(signature.n_qubits()) + max(0, 3 - int(index_width)),
        nu_peak + int(index_width),
    )


@pytest.mark.parametrize(
    ("p", "n", "eta", "atoms", "m", "precision"),
    [
        (2, 2, 2, 1, 1, 1),
        (2, 3, 3, 2, 17, 5),
        (3, 7, 5, 9, 8, 4),
        (6, 9, 10, 10, 256, 41),
    ],
)
@pytest.mark.ftqc_reference
def test_projectile_top_select_resource_schedule(p, n, eta, atoms, m, precision):
    pytest.importorskip("qualtran")
    from qualtran import LeftDangle
    from qualtran.bloqs.bookkeeping import Allocate, Free
    from qualtran.bloqs.chemistry.pbc.first_quantization.projectile.select_and_prepare import (
        ControlledMultiplexedCSwap3D,
        SelectFirstQuantizationWithProj,
    )

    source = SelectFirstQuantizationWithProj(
        p, n, eta, atoms, 10, m_param=m, num_bits_nuc_pos=precision
    )
    assert_projectile_signature(
        projectile_select_signature(p, n, eta, atoms, m), source.signature
    )
    model = source_projectile_select_first_quantization_cost(
        p, n, eta, atoms, m_param=m, num_bits_nuc_pos=precision
    )
    assert_source_model(model, source)
    assert model.qubits == source.signature.n_qubits()
    graph = source.decompose_bloq()
    live = {edge for edge in graph.connections if edge.left.binst == LeftDangle}
    calls = []
    allocated, freed = Counter(), Counter()
    for node, incoming, outgoing in graph.iter_bloqnections():
        live.difference_update(incoming)
        bystanders = sum(edge.shape for edge in live)
        if isinstance(node.bloq, Allocate):
            allocated[sum(edge.shape for edge in outgoing)] += 1
        elif isinstance(node.bloq, Free):
            freed[sum(edge.shape for edge in incoming)] += 1
        else:
            if isinstance(node.bloq, ControlledMultiplexedCSwap3D):
                assert node.bloq.cvs == (0,)
            calls.append(
                (
                    type(node.bloq).__name__,
                    sum(edge.shape for edge in incoming),
                    bystanders,
                )
            )
        live.update(outgoing)
    assert allocated == freed == Counter([p] * 3 + [n] * 3 + [precision])
    assert calls == [
        (call.component.name, call.component.qubits, call.bystander_qubits)
        for call in model.calls
    ]


@pytest.mark.parametrize(("bits", "adjoint"), [(1, False), (16, False), (16, True)])
@pytest.mark.ftqc_reference
def test_projectile_top_prepare_term_selection(bits, adjoint):
    pytest.importorskip("qualtran")
    from qualtran import DecomposeNotImplementedError
    from qualtran.bloqs.chemistry.pbc.first_quantization.projectile.select_and_prepare import (
        PrepareTUVSuperpositions,
    )

    source = PrepareTUVSuperpositions(bits, 10, 10, is_adjoint=adjoint)
    _assert_signature(projectile_prepare_tuv_signature(), source.signature)
    assert_source_model(
        source_projectile_prepare_tuv_cost(bits, adjoint=adjoint), source
    )
    assert [
        (register.name, register.total_bits()) for register in source.signature.lefts()
    ] == [("tuv", 1), ("tepm", 2), ("uv", 2), ("flags", 4)]
    with pytest.raises(DecomposeNotImplementedError):
        source.decompose_bloq()


@pytest.mark.parametrize(
    ("p", "n", "eta", "atoms", "charge", "m", "term_bits", "rotation_bits"),
    [
        (1, 1, 2, 1, 0, 3, 1, 1),
        (2, 4, 3, 3, 4, 5, 7, 2),
        (6, 8, 10, 10, 10, 524288, 16, 8),
    ],
)
@pytest.mark.ftqc_reference
def test_projectile_top_prepare_resources_and_ports(
    p, n, eta, atoms, charge, m, term_bits, rotation_bits
):
    pytest.importorskip("qualtran")
    from qualtran import LeftDangle, RightDangle
    from qualtran.bloqs.chemistry.pbc.first_quantization.projectile.select_and_prepare import (
        PrepareFirstQuantizationWithProj,
    )
    from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value

    source = PrepareFirstQuantizationWithProj(
        p,
        n,
        eta,
        atoms,
        charge,
        m_param=m,
        num_bits_t=term_bits,
        num_bits_rot_aa=rotation_bits,
    )
    model = source_projectile_prepare_first_quantization_cost(
        p,
        n,
        eta,
        atoms,
        charge,
        m_param=m,
        num_bits_t=term_bits,
        num_bits_rot_aa=rotation_bits,
    )
    signature = projectile_prepare_signature(n, eta, atoms, m)
    assert_projectile_signature(signature, source.signature)
    assert_source_model(model, source)
    assert model.qubits == source.signature.n_qubits()
    graph = source.decompose_bloq()
    live = {edge for edge in graph.connections if edge.left.binst == LeftDangle}
    assert [
        (edge.left.reg.name, edge.right.reg.name)
        for edge in live
        if edge.right.binst == RightDangle
    ] == [("plus_t", "plus_t")]
    calls = []
    for node, incoming, outgoing in graph.iter_bloqnections():
        live.difference_update(incoming)
        calls.append((type(node.bloq).__name__, sum(edge.shape for edge in live)))
        if str(node.bloq) == "PrepareUVFirstQuantizationWithProj":
            assert {
                (edge.left.reg.name, edge.right.idx)
                for edge in incoming
                if edge.right.reg.name == "nu"
            } == {("nu_x", (0,)), ("nu_y", (1,)), ("nu_z", (2,))}
            assert any(
                edge.left.reg.name == "succ_nu" and edge.right.reg.name == "flag_nu"
                for edge in incoming
            )
        live.update(outgoing)
    assert calls == [
        (call.component.name, call.bystander_qubits) for call in model.calls
    ]

    reverse = source.adjoint()
    assert_projectile_signature(signature, reverse.signature)
    native = projectile_prepare_first_quantization_adjoint_model(
        p,
        n,
        eta,
        atoms,
        charge,
        m_param=m,
        num_bits_t=term_bits,
        num_bits_rot_aa=rotation_bits,
    )
    reverse_graph = reverse.decompose_bloq()
    live = {edge for edge in reverse_graph.connections if edge.left.binst == LeftDangle}
    reverse_calls = []
    for node, incoming, outgoing in reverse_graph.iter_bloqnections():
        live.difference_update(incoming)
        reverse_calls.append((str(node.bloq), sum(edge.shape for edge in live)))
        live.update(outgoing)
    assert reverse_calls == [
        (call.component.name, call.bystander_qubits) for call in native.calls
    ]
    with pytest.raises(RuntimeError, match="does not accept Soquets.*flag"):
        get_cost_value(reverse, QubitCount())
    gates = source_projectile_prepare_first_quantization_adjoint_gate_cost(
        p, n, eta, atoms, charge, num_bits_rot_aa=rotation_bits
    )
    assert {
        key: value for key, value in asdict(gates).items() if value
    } == get_cost_value(reverse, QECGatesCost()).asdict()
    assert estimate_ftqc_resources(native).logical.gates == gates
