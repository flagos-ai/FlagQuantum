"""Compare sparse Heisenberg operators to independent dense gate products."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.pauli_propagation.sparse import SparsePauliPlan

pytest.importorskip("numpy")

pytestmark = pytest.mark.unit

_DEVICES = [
    pytest.param("cpu", marks=pytest.mark.unit),
    pytest.param("cuda", marks=pytest.mark.gpu),
]


def _matrix(word: str) -> torch.Tensor:
    matrices = {
        "I": [[1, 0], [0, 1]],
        "X": [[0, 1], [1, 0]],
        "Z": [[1, 0], [0, -1]],
        "Y": [[0, -1j], [1j, 0]],
    }
    result = torch.ones((1, 1), dtype=torch.complex128)
    for c in word:
        result = torch.kron(result, torch.tensor(matrices[c], dtype=result.dtype))
    return result


def _operator(terms: dict[str, float]) -> torch.Tensor:
    return torch.stack([value * _matrix(word) for word, value in terms.items()]).sum(0)


@pytest.mark.parametrize("device", _DEVICES)
def test_mixed_adjoint_against_dense(device: str) -> None:
    if device == "cuda":
        pytest.importorskip("cupy")

    def circuit(index: int) -> fq.Circuit:
        c = fq.Circuit(2)
        for q in range(2):
            if index & (2 >> q):
                c.x(q)
        return (
            c.h(0)
            .ry(1, 0.25)
            .t(0)
            .cx(1, 0)
            .rxx(0, 1, 0.91)
            .tdg(1)
            .rx(0, -0.41)
            .ryy(1, 0, -0.3)
            .rz(1, 0.8)
            .iswap(0, 1)
            .rzz(0, 1, 0.35)
            .phase(0, 0.41)
            .dcx(1, 0)
            .sdg(1)
        )

    unitary = torch.stack([circuit(i).state().reshape(-1) for i in range(4)], dim=1).to(
        torch.complex128
    )
    plan = SparsePauliPlan(circuit(0).to_ir(), device=device)
    for letters in itertools.product("IXYZ", repeat=2):
        word = "".join(letters)
        result = plan.readout(word, return_terms=True)
        assert result.terms is not None and result.discarded_l1 == 0
        expected = unitary.mH @ _matrix(word) @ unitary
        torch.testing.assert_close(
            _operator(result.terms), expected, rtol=1e-5, atol=1e-5
        )
        assert result.expectation == pytest.approx(expected[0, 0].real.item(), abs=1e-5)
        approx = plan.readout(word, max_terms=3, cutoff=0.03, return_terms=True)
        assert approx.terms is not None and approx.term_count <= 3
        error = torch.linalg.matrix_norm(
            _operator(result.terms) - _operator(approx.terms), ord=2
        )
        assert error <= approx.discarded_l1 + 1e-12


@pytest.mark.parametrize("device", _DEVICES)
def test_cancellation_budget_and_top_wire(device: str) -> None:
    if device == "cuda":
        pytest.importorskip("cupy")
    cancel = SparsePauliPlan(
        fq.Circuit(1).ry(0, 0.3).ry(0, -0.3).to_ir(), device=device
    )
    assert cancel.readout("X", return_terms=True).terms == pytest.approx(
        {"X": 1.0}, abs=1e-14
    )
    plan = SparsePauliPlan(fq.Circuit(32).ry(31, 0.1).to_ir(), device=device)
    word = "I" * 31 + "X"
    exact = plan.readout(word)
    assert exact.expectation == pytest.approx(math.sin(0.1))
    approx = plan.readout(word, max_terms=1, error_budget=0.1)
    assert approx.expectation == 0 and approx.discarded_l1 == pytest.approx(
        math.sin(0.1)
    )
    with pytest.raises(CapabilityError, match="budget"):
        plan.readout(word, cutoff=0.2, error_budget=0.05)
    assert plan.readout(word, cutoff=2).term_count == 0
    assert plan.readout("I" * 32).expectation == 1.0


@pytest.mark.unit
def test_reject_invalid_inputs() -> None:
    with pytest.raises(CapabilityError):
        SparsePauliPlan(fq.Circuit(1025).to_ir())
    with pytest.raises(CapabilityError):
        SparsePauliPlan(fq.Circuit(3).ccx(0, 1, 2).to_ir())
    plan = SparsePauliPlan(fq.Circuit(1).to_ir())
    assert plan.readout("Z").expectation == 1
    with pytest.raises(ValidationError):
        plan.readout("X", max_terms=0)
    with pytest.raises(ValidationError):
        plan.readout("X", cutoff=float("nan"))
    with pytest.raises(ValidationError):
        plan.readout("A")


@pytest.mark.parametrize("device", _DEVICES)
def test_adaptive_budget_and_multiqubit_generator(device: str) -> None:
    if device == "cuda":
        pytest.importorskip("cupy")
    # R_XYZ(theta) implemented in canonical gates by a parity ladder.
    theta = 0.04
    c = (
        fq.Circuit(3)
        .h(0)
        .sdg(1)
        .h(1)
        .cx(0, 2)
        .cx(1, 2)
        .rz(2, theta)
        .cx(1, 2)
        .cx(0, 2)
        .h(1)
        .s(1)
        .h(0)
    )
    plan = SparsePauliPlan(c.to_ir(), device=device)
    result = plan.readout("ZII", return_terms=True)
    assert result.terms == pytest.approx(
        {"ZII": math.cos(theta), "YYZ": math.sin(theta)}
    )
    approx = plan.readout("ZII", error_budget=0.05)
    assert approx.term_count == 1
    assert approx.discarded_l1 == pytest.approx(math.sin(theta))
    assert plan.readout("ZII", error_budget=0.01).term_count == 2


@pytest.mark.unit
def test_custom_matrix_cannot_be_mistaken_for_named_gate() -> None:
    from flagquantum.core.ir import Instruction

    ir = fq.CircuitIR(
        n_wires=1, instructions=(Instruction("x", (0,), matrix=torch.eye(2)),)
    )
    with pytest.raises(CapabilityError, match="static named gate"):
        SparsePauliPlan(ir)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("width", [33, 64, 128, 513, 1024])
def test_cross_word_rotations_match_small_circuit(device: str, width: int) -> None:
    """Embedding the same three active wires must preserve every signed term."""
    if device == "cuda":
        pytest.importorskip("cupy")

    def plan(n: int, a: int, b: int, c: int) -> SparsePauliPlan:
        ir = (
            fq.Circuit(n)
            .h(a)
            .cx(a, c)
            .ry(c, 0.12)
            .rxx(b, c, 0.9)
            .swap(a, b)
            .rz(c, 0.3)
            .ryy(c, a, -0.7)
            .cz(c, b)
            .rzz(a, c, 0.31)
            .rx(a, -0.3)
            .rx(a, 0.4)
            .to_ir()
        )
        return SparsePauliPlan(ir, device=device)

    def embed(word: str) -> str:
        return word[0] + "I" * 30 + word[1] + "I" * (width - 33) + word[2]

    small = plan(3, 0, 1, 2)
    large = plan(width, 0, 31, width - 1)
    for label in ("XYZ", "ZIX", "IIY", "XZX"):
        base = small.readout(label, return_terms=True)
        wide = large.readout(embed(label), return_terms=True)
        assert base.terms is not None
        assert wide.terms == pytest.approx(
            {embed(k): v for k, v in base.terms.items()}, abs=1e-13
        )
        assert wide.expectation == pytest.approx(base.expectation, abs=1e-13)


@pytest.mark.parametrize("device", _DEVICES)
def test_high_word_partner_cancellation(device: str) -> None:
    if device == "cuda":
        pytest.importorskip("cupy")
    c = fq.Circuit(128)
    for q in range(116, 128):
        c.ry(q, 0.25)
    for q in reversed(range(116, 128)):
        c.ry(q, -0.25)
    plan = SparsePauliPlan(c.to_ir(), device=device)
    label = "I" * 116 + "X" * 12
    result = plan.readout(label, cutoff=1e-14, return_terms=True)
    assert result.terms == pytest.approx({label: 1.0}, abs=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("size", [1, 7, 255, 256, 257, 1025, 2048])
def test_cuda_selection_matches_stable_reference(size: int) -> None:
    cp = pytest.importorskip("cupy")
    import numpy as np

    from flagquantum.simulation.kernels.pauli_sparse import select_terms

    values = (
        np.random.default_rng(size).integers(-32, 33, size=size).astype(np.float64) / 64
    )
    magnitude = np.abs(values)
    cap = max(1, size // 3)
    keep = magnitude >= 0.125
    keep[np.argsort(-magnitude, kind="stable")[cap:]] = False
    actual = select_terms(cp.asarray(values), 0.125, cap, 0.0)
    np.testing.assert_array_equal(actual.get(), keep)
    order = np.argsort(magnitude, kind="stable")
    keep[order] = np.cumsum(magnitude[order]) > 1.25
    adaptive = select_terms(cp.asarray(values), 0.0, None, 1.25)
    np.testing.assert_array_equal(adaptive.get(), keep)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("width", [3, 33, 65, 129, 257, 1024])
def test_scalar_paths_match_explicit_expansion(device: str, width: int) -> None:
    if device == "cuda":
        pytest.importorskip("cupy")
    q = width - 1
    circuit = fq.Circuit(width).x(q).h(q).s(q).h(0).cx(0, q).ry(1, 0.21).rzz(0, q, 0.43)
    plan = SparsePauliPlan(circuit.to_ir(), device=device)
    for letters in itertools.product("IXZY", repeat=3):
        label = "".join(letters[:2]) + "I" * (width - 3) + letters[-1]
        expected = plan.readout(label, return_terms=True)
        actual = plan.readout(label)
        assert actual.term_count == expected.term_count
        assert actual.expectation == pytest.approx(expected.expectation, abs=1e-14)


@pytest.mark.unit
def test_native_merge_and_truncation() -> None:
    pytest.importorskip("flagquantum.simulation.kernels.native_cpu._C")
    circuit = fq.Circuit(65).x(64).h(64).s(64).h(0)
    for angle in (0.31, -0.13, 0.13):
        circuit.ry(0, angle).rz(64, angle).rxx(0, 64, angle)
    plan = SparsePauliPlan(circuit.to_ir())
    assert plan._native is not None
    for letters in itertools.product("IXZY", repeat=2):
        label = letters[0] + "I" * 63 + letters[1]
        for cap, cutoff, budget in (
            (None, 0.0, None),
            (3, 1e-7, None),
            (None, 0.0, 0.1),
        ):
            results = [
                plan.readout(
                    label,
                    max_terms=cap,
                    cutoff=cutoff,
                    error_budget=budget,
                    return_terms=terms,
                )
                for terms in (False, True)
            ]
            actual, expected = results
            assert actual.term_count == expected.term_count
            assert actual.expectation == pytest.approx(expected.expectation, abs=1e-13)
            assert actual.discarded_l1 == pytest.approx(
                expected.discarded_l1, abs=1e-13
            )


@pytest.mark.unit
def test_idle_letters_and_native_limb_boundaries() -> None:
    for width in (33, 65, 129, 257, 513, 1024):
        circuit = fq.Circuit(width)
        for q in range(width):
            circuit.h(q)
        plan = SparsePauliPlan(circuit.rzz(0, width - 1, 0.3).to_ir())
        label = "X" * (width - 1) + "I"
        assert plan.readout(label).expectation == pytest.approx(math.cos(0.3))
        assert plan.readout(label).term_count == 2

    plan = SparsePauliPlan(fq.Circuit(1024).ry(1023, 0.2).to_ir())
    for letter in "IXZY":
        result = plan.readout(letter + "I" * 1022 + "X")
        assert result.term_count == 2
        expected = math.sin(0.2) if letter in "IZ" else 0.0
        assert result.expectation == pytest.approx(expected)


@pytest.mark.gpu
@pytest.mark.parametrize("active", [9, 10, 11, 13])
def test_cuda_frontier_handoff(active: int) -> None:
    pytest.importorskip("cupy")
    circuit = fq.Circuit(65)
    for i in range(active):
        circuit.h(i)
    for i in range(4):
        circuit.cz(i, 64).rz(i, 0.23).rz(64, -0.17)
    sites = [*range(active - 1), 64]
    for i, q in enumerate(sites):
        circuit.rz(q, 0.15 + 0.003 * i)
    label = "".join("X" if i in sites else "I" for i in range(65))
    plan = SparsePauliPlan(circuit.to_ir(), device="cuda")
    reference = SparsePauliPlan(circuit.to_ir(), device="cuda")
    assert plan._frontier is not None
    reference._frontier = None
    for cap, cutoff, budget in (
        (None, 0.0, None),
        (None, 1e-5, None),
        (None, 0.0, 0.01),
        (512, 0.0, None),
        (1024, 1e-6, None),
        (1025, 0.0, None),
    ):
        actual, expected = [
            p.readout(
                label,
                max_terms=cap,
                cutoff=cutoff,
                error_budget=budget,
                return_terms=True,
            )
            for p in (plan, reference)
        ]
        assert actual.term_count == expected.term_count
        assert actual.expectation == pytest.approx(expected.expectation, abs=1e-12)
        assert actual.discarded_l1 == pytest.approx(expected.discarded_l1, abs=1e-12)
        assert actual.terms == pytest.approx(expected.terms, abs=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("size", [8192, 8193, 33017])
def test_cuda_tiled_compaction(size: int) -> None:
    cp = pytest.importorskip("cupy")
    import numpy as np

    from flagquantum.simulation.kernels.pauli_radix import compact

    rng = np.random.default_rng(size)
    keys = rng.integers(0, 2**63, size=(size, 4), dtype=np.uint64)
    change = np.array([1, 0, 1, 2**63], dtype=np.uint64)
    weights = rng.integers(-128, 129, size=2 * size).astype(np.float64) / 4096
    weights[::11] = 0
    expanded = np.concatenate((keys, keys ^ change))
    for cutoff, allowance in (
        (0.0, 0.0),
        (0.015625, 0.0),
        (1.0, 0.0),
        (0.0, 3.125),
        (0.0, 1e4),
    ):
        mag = np.abs(weights)
        keep = (mag != 0) & (mag >= cutoff)
        if allowance:
            order = np.argsort(mag, kind="stable")
            keep[order] = np.cumsum(mag[order]) > allowance
        actual, values, loss = compact(
            cp.asarray(keys), cp.asarray(weights), cp.asarray(change), cutoff, allowance
        )
        np.testing.assert_array_equal(actual.get(), expanded[keep])
        np.testing.assert_array_equal(values.get(), weights[keep])
        assert loss == pytest.approx(mag[~keep].sum(), abs=1e-13)


@pytest.mark.gpu
def test_cuda_radix_extremes_and_ties() -> None:
    cp = pytest.importorskip("cupy")
    import numpy as np

    from flagquantum.simulation.kernels.pauli_radix import radix_keep

    values = np.tile(np.array([2.0**-110, -(2.0**-80), 0.25, -0.25, 0.5, 1.0]), 4096)
    mag = np.abs(values)
    order = np.argsort(mag, kind="stable")
    for allowance in (2.0**-102, 2.0**-75, 0.625, 37.125, 3000.125):
        keep = np.empty(len(values), dtype=bool)
        keep[order] = np.cumsum(mag[order]) > allowance
        np.testing.assert_array_equal(
            radix_keep(cp.asarray(values), allowance).get(), keep
        )


@pytest.mark.gpu
def test_cuda_large_rotation_matches_general_path() -> None:
    pytest.importorskip("cupy")
    c = fq.Circuit(32)
    for q in range(16):
        c.h(q).rz(q, 0.12 + 0.007 * q)
    for q in reversed(range(16)):
        c.rz(q, -0.17)
    plan = SparsePauliPlan(c.to_ir(), device="cuda")
    for cutoff in (0.0, 1e-9):
        exact = plan.readout("X" * 16 + "I" * 16, cutoff=cutoff)
        reference = plan.readout("X" * 16 + "I" * 16, cutoff=cutoff, max_terms=2**18)
        assert exact.term_count == reference.term_count
        assert exact.expectation == pytest.approx(reference.expectation, abs=1e-12)
        assert exact.discarded_l1 == pytest.approx(reference.discarded_l1, abs=1e-12)


@pytest.mark.gpu
def test_partial_stride_hint_with_high_word_mismatches() -> None:
    cp = pytest.importorskip("cupy")
    import numpy as np

    from flagquantum.simulation.kernels.pauli_sparse import merge_partners

    n = 16384
    keys = np.zeros((n, 4), dtype=np.uint64)
    keys[:, 0] = np.arange(n, dtype=np.uint64)
    # Row zero predicts a stride of eight. Shuffle some partners and
    # remove others by changing only their most significant word.
    keys[[17, 33, 576, 8129]] = keys[[33, 17, 8129, 576]]
    keys[43::23, 3] = 7
    change = np.array([8, 0, 0, 0], dtype=np.uint64)
    a = np.arange(n, dtype=np.float64)
    b = 1.0 + a
    primary, secondary = cp.asarray(a), cp.asarray(b)
    merge_partners(cp.asarray(keys), cp.asarray(change), primary, secondary)
    positions = {tuple(k): i for i, k in enumerate(keys)}
    for i, key in enumerate(keys):
        target = positions.get(tuple(key ^ change))
        if target is not None:
            a[target] += b[i]
            b[i] = 0
    np.testing.assert_array_equal(primary.get(), a)
    np.testing.assert_array_equal(secondary.get(), b)
