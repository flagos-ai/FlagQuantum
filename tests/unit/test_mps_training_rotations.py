"""Trainable MPS rotation and nearest-neighbor energy regression checks."""

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.matrices import ry_mat, rz_mat
from flagquantum.simulation.mps import run_mps, training_rotations
from flagquantum.simulation.mps.observables import _training_z_zz_chain
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_training_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_TRAINING_ROTATIONS", "triton")
    monkeypatch.setenv("FQ_MPS_TRAINING_Z_ZZ", "1")
    theta = torch.tensor(0.5, requires_grad=True)
    circuit = fq.Circuit(2).ry(0, theta=theta).rz(0, theta=theta).cx(0, 1)
    before = training_rotations._training_launcher.cache_info()
    state = run_mps(circuit)
    assert training_rotations._training_launcher.cache_info() == before
    torch.testing.assert_close(state.to_statevector(), circuit.state())


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize(
    "z,zz",
    [({0: 0.2, 1: -0.5, 2: 1.0}, {0: -0.4, 1: 0.5}), ({2: 0.5}, {}), ({}, {1: -0.75})],
)
def test_z_zz_channels_preserve_gradients(
    batch: int, z: dict[int, float], zz: dict[int, float]
) -> None:
    rng = torch.Generator().manual_seed(47)
    sites = [
        torch.randn(
            batch,
            left,
            2,
            right,
            dtype=torch.complex128,
            generator=rng,
            requires_grad=True,
        )
        for left, right in ((1, 2), (2, 3), (3, 1))
    ]
    actual = _training_z_zz_chain(sites, z, zz)
    expected = MPSState(sites).expectation_z_zz_chain(
        z_coefficients=z, zz_coefficients=zz
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), sites),
        torch.autograd.grad(expected.sum(), sites),
    )


@cuda
@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("pairs,batch", [(1, 1), (65, 2), (128, 4)])
def test_rotation_pullback(pairs: int, batch: int) -> None:
    x = torch.randn(pairs, 2, batch, device="cuda", requires_grad=True).transpose(1, 2)
    actual = training_rotations._training_launcher()(x)
    expected = rz_mat(x[..., 1:]) @ ry_mat(x[..., :1])
    weight = torch.randn_like(expected).conj()
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    for higher in (False, True):
        a = torch.autograd.grad(
            actual, x, weight, create_graph=higher, retain_graph=True
        )[0]
        e = torch.autograd.grad(
            expected, x, weight, create_graph=higher, retain_graph=True
        )[0]
        torch.testing.assert_close(a, e, atol=2e-6, rtol=2e-6)
        if higher:
            torch.testing.assert_close(
                torch.autograd.grad(a.sum(), x),
                torch.autograd.grad(e.sum(), x),
                atol=2e-6,
                rtol=2e-6,
            )


@cuda
@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("mode", ["torch", "triton"])
def test_exact_training_step(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    torch.manual_seed(12)
    initial = torch.randn(2, 3, 6, 2, device="cuda") * 0.3
    p = torch.nn.Parameter(initial.clone())
    ref = torch.nn.Parameter(initial.clone())
    opts = [
        (
            torch.optim.Adam([x], lr=0.01)
            if mode == "torch"
            else torch.optim.SGD([x], lr=0.01)
        )
        for x in (p, ref)
    ]
    before = training_rotations._training_launcher.cache_info()
    for _ in range(3):
        losses = []
        for active, params, opt in zip((True, False), (p, ref), opts, strict=True):
            monkeypatch.setenv("FQ_MPS_TRAINING_ROTATIONS", mode if active else "off")
            monkeypatch.setenv(
                "FQ_MPS_TRAINING_Z_ZZ", "fast" if active and mode == "triton" else "0"
            )
            opt.zero_grad(set_to_none=True)
            c = fq.Circuit(6, bsz=2, device="cuda")
            for layer in range(3):
                for i in range(6):
                    c.ry(i, theta=params[:, layer, i, 0]).rz(
                        i, theta=params[:, layer, i, 1]
                    )
                for i in range(layer % 2, 5, 2):
                    c.cx(i, i + 1)
            state = run_mps(c, device="cuda", max_bond=8)
            assert not state.truncation_records
            energy = state.expectation_z_zz_chain(
                z_coefficients=dict.fromkeys(range(6), 0.1),
                zz_coefficients=dict.fromkeys(range(5), -1.0),
            ).mean()
            energy.backward()
            opt.step()
            losses.append(energy.detach())
        torch.testing.assert_close(losses[0], losses[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p.grad, ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p, ref, atol=1e-5, rtol=1e-5)
    assert (before != training_rotations._training_launcher.cache_info()) == (
        mode == "triton"
    )


@cuda
@pytest.mark.gpu
@pytest.mark.triton
def test_shared_angles_and_truncation_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_TRAINING_ROTATIONS", "triton")
    theta = torch.tensor(0.37, device="cuda", requires_grad=True)
    z = torch.tensor([0.11, 0.42], device="cuda", requires_grad=True)
    c = (
        fq.Circuit(3, bsz=2, device="cuda")
        .ry(0, theta=theta)
        .rz(0, theta=z)
        .ry(1, theta=theta)
        .rz(1, theta=z)
        .cx(0, 1)
    )
    out = run_mps(c, device="cuda").to_statevector()
    dense = c.state()
    torch.testing.assert_close(out.flatten(), dense.flatten())
    torch.testing.assert_close(
        torch.autograd.grad(out.real.sum(), (theta, z)),
        torch.autograd.grad(dense.real.sum(), (theta, z)),
        atol=1e-5,
        rtol=1e-5,
    )
    before = training_rotations._training_launcher.cache_info()
    run_mps(c, device="cuda", max_bond=1)
    run_mps(c, device="cuda", cutoff=1e-6)
    assert training_rotations._training_launcher.cache_info() == before


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=[cuda, pytest.mark.gpu, pytest.mark.triton])],
)
def test_module_adam_live_bindings(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    from flagquantum.algorithms.many_body.spin import zz_chain_hamiltonian

    def ansatz(p: torch.Tensor) -> fq.Circuit:
        circuit = fq.Circuit(4, bsz=2, device=p.device)
        for layer in range(2):
            for wire in range(4):
                circuit.ry(wire, theta=p[:, layer, wire, 0])
                circuit.rz(wire, theta=p[:, layer, wire, 1])
            circuit.cx(layer, layer + 1)
        return circuit

    torch.manual_seed(23)
    initial = 0.3 * torch.randn(2, 2, 4, 2, device=device)
    modules = [
        fq.Module(
            ansatz,
            tuple(initial.shape),
            init=initial.clone(),
            device=initial.device,
            hamiltonian=zz_chain_hamiltonian(4, coupling=-1.0, field=0.1),
            policy=fq.RuntimePolicy(
                options=fq.ExecutionOptions(backend="pytorch", method="mps"),
                observable="hamiltonian",
            ),
        )
        for _ in range(2)
    ]
    optimizers = [torch.optim.Adam(m.parameters(), lr=0.01) for m in modules]
    before = training_rotations._training_launcher.cache_info()
    for step in range(4):
        losses = []
        for index, (module, optimizer) in enumerate(
            zip(modules, optimizers, strict=True)
        ):
            monkeypatch.setenv(
                "FQ_MPS_TRAINING_ROTATIONS", "triton" if index else "off"
            )
            monkeypatch.setenv("FQ_MPS_TRAINING_Z_ZZ", str(index))
            optimizer.zero_grad(set_to_none=True)
            if step % 2:
                value = module()
            else:
                result = module.execute()
                assert result.runtime["executor"] == "pytorch_native_mps"
                value = result.value
            losses.append(value.detach())
            value.mean().backward()
            optimizer.step()
        ref, actual = (next(m.parameters()) for m in modules)
        torch.testing.assert_close(losses[1], losses[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual.grad, ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
    after = training_rotations._training_launcher.cache_info()
    calls = after.hits + after.misses - before.hits - before.misses
    assert calls == (4 if device == "cuda" else 0)
