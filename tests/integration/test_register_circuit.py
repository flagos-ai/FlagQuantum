"""End-to-end checks of the register and raw dimension circuit entry points."""

import math

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError

pytestmark = pytest.mark.integration


def test_register_circuit() -> None:
    spin = fq.Register(2, name="spin")
    atom = fq.Register(2, dim=3, name="atom")
    photon = fq.Register(1, dim=4, name="photon")
    c = fq.Circuit(spin, atom, photon)
    assert c.registers == (spin, atom, photon)
    assert c.dimensions == (2, 2, 3, 3, 4)
    assert c.dimension == 144 and c.n_subsystems == 5 and not c.is_qubit
    with pytest.raises(CapabilityError):
        _ = c.n_qubits
    c.h(spin[0]).cx(spin[0], spin[1]).fourier(atom[0]).sum_gate(atom[0], atom[1]).shift(
        photon[0]
    )
    assert len(c) == 5
    result = fq.run(
        c,
        outputs=[fq.probabilities(), fq.samples()],
        options=fq.ExecutionOptions(shots=100, seed=1),
    )
    expected = torch.zeros((1, 144), dtype=torch.float64)
    expected[0, [1, 17, 33, 109, 125, 141]] = 1 / 6
    torch.testing.assert_close(result.probabilities, expected)
    samples = result.require_samples()
    assert samples.shape == (1, 100, 5)
    assert torch.equal(samples[:, :, 0], samples[:, :, 1])
    assert torch.equal(samples[:, :, 2], samples[:, :, 3])
    assert samples[:, :, 4].eq(1).all()
    assert result.runtime["dimensions"] == c.dimensions
    torch.testing.assert_close(c.state(), result.statevector())
    assert c.sample(5).shape == (1, 5, 5)
    assert c.sample(5, format="index").shape == (1, 5)


def test_register_identity_and_reuse() -> None:
    a, b = fq.Register(1, 3), fq.Register(2)
    first, second = fq.Circuit(a, b), fq.Circuit(b, a)
    assert first.index(a[0]) == 0 and second.index(a[0]) == 2
    first.shift(a[0])
    copied = first.copy().shift(a[0])
    assert first.probabilities().argmax() == 4 and copied.probabilities().argmax() == 8
    with pytest.raises(ValidationError):
        first.shift(fq.Register(1, 3)[0])
    with pytest.raises(IndexError):
        _ = a[-1]
    with pytest.raises(IndexError):
        _ = a[1]


def test_qubit_registers_use_v2_without_changing_plain_ir() -> None:
    left, right = fq.Register(1), fq.Register(1)
    expected = fq.Circuit(2).h(0).cx(0, 1)
    built = fq.Circuit(left, right).fourier(left[0]).sum_gate(left[0], right[0])
    for c in (built, built.copy(), fq.Circuit(dimensions=(2, 2)).h(0).cx(0, 1)):
        assert c.is_qubit and c.n_qubits == 2
        ir = c.to_ir()
        if c.registers:
            assert ir.version == "2.0"
            assert (
                ir.to_dict()["registers"] == [{"size": 1, "dim": 2, "name": None}] * 2
            )
            assert "registers" not in ir.metadata
            clone = fq.Circuit.from_ir(fq.CircuitIR.from_json(ir.to_json()))
            assert len(clone.registers) == 2
            assert clone.to_ir().content_hash == ir.content_hash
            torch.testing.assert_close(clone.state(), expected.state())
        else:
            assert ir.version == "1.0"
            assert ir.content_hash == expected.to_ir().content_hash
            assert ir.to_json() == expected.to_ir().to_json()
        torch.testing.assert_close(fq.run(c).statevector(), expected.state())
    assert built.copy().index(right[0]) == 1


def test_mixed_entanglement_and_marginal() -> None:
    a, b = fq.Register(1, 3), fq.Register(1)
    c = fq.Circuit(a, b).h(b[0])
    matrix = torch.eye(6, dtype=torch.complex128)
    matrix[[3, 5]] = matrix[[5, 3]]
    c.unitary(b[0], a[0], matrix=matrix)
    result = c.run(outputs=fq.probabilities([c.index(b[0]), c.index(a[0])]))
    torch.testing.assert_close(
        result.probabilities,
        torch.tensor([[0.5, 0, 0, 0, 0, 0.5]], dtype=torch.float64),
    )
    torch.testing.assert_close(
        c.run(outputs=fq.probabilities(0)).probabilities,
        torch.tensor([[0.5, 0, 0.5]], dtype=torch.float64),
    )


def test_mixed_gradient() -> None:
    angle = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    spin, atom = fq.Register(1), fq.Register(1, 3)
    c = (
        fq.Circuit(spin, atom)
        .ry(spin[0], angle)
        .rxy(atom[0], levels=(0, 2), theta=angle)
    )
    for _ in range(2):
        p = fq.run(c, outputs=fq.probabilities()).probabilities[0, 5]
        (grad,) = torch.autograd.grad(p, angle)
        torch.testing.assert_close(grad, 2 * (angle / 2).sin() ** 3 * (angle / 2).cos())


def test_large_layout_without_state_allocation() -> None:
    spin, atom, photon = fq.Register(50), fq.Register(30, 3), fq.Register(20, 8)
    c = fq.Circuit(spin, atom, photon).h(spin[0]).fourier(atom[2]).shift(photon[5])
    assert c.dimension == 2**50 * 3**30 * 8**20 and c.index(photon[5]) == 85
    assert c.to_ir().state_bytes == c.dimension * 16
    with pytest.raises(CapabilityError, match="storage"):
        fq.run(c)
    with pytest.raises(CapabilityError, match="storage"):
        fq.plan(c)


def test_refuse_ambiguous_layouts_and_unsupported_routes() -> None:
    reg = fq.Register(1, 3, name="a")
    for args in [(reg, reg), (reg, fq.Register(1, name="a")), (reg, 2), (2, reg)]:
        with pytest.raises((TypeError, ValueError)):
            fq.Circuit(*args)
    with pytest.raises(ValueError):
        fq.Circuit(2, dimensions=(2, 2))
    with pytest.raises(ValueError):
        fq.Circuit(reg, dimensions=(3,))
    c = fq.Circuit(dimensions=(2, 3))
    with pytest.raises(ValueError):
        c.h(1)
    with pytest.raises(ValueError):
        c.sum_gate(0, 1)
    for op in (
        c.to_qir,
        lambda: fq.run(c, target="hardware"),
        lambda: c.run(options=fq.ExecutionOptions(method="stabilizer")),
    ):
        with pytest.raises(CapabilityError):
            op()


@pytest.mark.parametrize(
    "size,dim", [(0, 2), (1, 1), (True, 3), (1, False), (1, math.inf)]
)
def test_invalid_register(size: int, dim: int) -> None:
    with pytest.raises(ValueError):
        fq.Register(size, dim)


def test_explicit_dimensions_and_registers_match() -> None:
    first = fq.Register(1, dim=2)
    second = fq.Register(1, dim=3)
    c = fq.Circuit(first, second).h(first[0]).shift(second[0]).clock(second[0])
    raw = fq.Circuit(dimensions=(2, 3)).h(0).shift(1).clock(1)
    torch.testing.assert_close(c.state(), raw.state())
    opts = fq.ExecutionOptions(shots=20, seed=2026)
    assert torch.equal(
        c.run(options=opts, outputs=fq.samples()).require_samples(),
        raw.run(options=opts, outputs=fq.samples()).require_samples(),
    )
    with pytest.raises(ValidationError):
        c.n_qubits = 2
    with pytest.raises(ValidationError):
        c.run(outputs=fq.samples())
    assert c.run(outputs=fq.density_matrix()).measurement(0).value.shape == (1, 6, 6)


def test_qubit_and_mixed_rotation_conventions_agree() -> None:
    qubit = fq.Circuit(1, dtype=torch.complex128)
    mixed = fq.Circuit(dimensions=(2, 3))
    for circuit in (qubit, mixed):
        circuit.rxy(0, levels=(1, 0), theta=0.55, phi=0.23)
    torch.testing.assert_close(qubit.state(), mixed.state()[:, ::3])
