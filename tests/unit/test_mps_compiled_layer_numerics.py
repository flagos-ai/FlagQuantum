import pytest
import torch

from flagquantum.core.ir import Instruction
from flagquantum.simulation.mps.compiled_layers import (
    apply_compiled_mps_one_site_bucket,
    apply_compiled_mps_two_site_bucket,
    apply_mps_one_site_bucket,
)
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.rank_local import (
    apply_one_mps_tensor,
    apply_rank_local_mps_instruction,
)

pytestmark = pytest.mark.unit


def _site(bit: int) -> torch.Tensor:
    tensor = torch.zeros((1, 1, 2, 1), dtype=torch.complex128)
    tensor[0, 0, bit, 0] = 1
    return tensor


def test_compiled_one_site_bucket_matches_independent_rank_local_steps() -> None:
    instructions = (
        Instruction("ry", (0,), params={"theta": 0.25}),
        Instruction("ry", (2,), params={"theta": -0.75}),
    )
    tensors = (_site(0), _site(1))

    actual = apply_compiled_mps_one_site_bucket(
        instructions,
        tensors,
        bsz=1,
        device="cpu",
        dtype=torch.complex128,
        compiled=False,
    )

    for instruction, tensor, output in zip(instructions, tensors, actual, strict=True):
        (expected,), split = apply_rank_local_mps_instruction(
            instruction,
            (tensor,),
            MPSConfig(),
            bsz=1,
            device="cpu",
            dtype=torch.complex128,
        )
        torch.testing.assert_close(output, expected)
        assert split is None


def test_mixed_one_site_bucket_matches_independent_rank_local_steps() -> None:
    instructions = (Instruction("x", (0,)), Instruction("h", (2,)))
    tensors = (_site(0), _site(1))

    actual = apply_mps_one_site_bucket(
        instructions,
        tensors,
        bsz=1,
        device="cpu",
        dtype=torch.complex128,
        compile_ry=True,
    )

    for instruction, tensor, output in zip(instructions, tensors, actual, strict=True):
        (expected,), _ = apply_rank_local_mps_instruction(
            instruction,
            (tensor,),
            MPSConfig(),
            bsz=1,
            device="cpu",
            dtype=torch.complex128,
        )
        torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_generic_prebuilt_one_site_bucket_matches_independent_contractions(
    dtype: torch.dtype,
) -> None:
    generator = torch.Generator().manual_seed(20261227)
    tensors = tuple(
        torch.randn((3, 3, 2, 4), dtype=dtype, generator=generator) for _ in range(4)
    )
    matrices = tuple(
        torch.randn((2, 2), dtype=dtype, generator=generator) for _ in range(4)
    )
    instructions = tuple(
        Instruction("prebuilt", (site,), matrix=matrix)
        for site, matrix in enumerate(matrices)
    )

    actual = apply_mps_one_site_bucket(
        instructions,
        tensors,
        bsz=3,
        device="cpu",
        dtype=dtype,
        compile_ry=False,
    )

    tolerance = 1e-5 if dtype == torch.complex64 else 1e-12
    for tensor, matrix, output in zip(tensors, matrices, actual, strict=True):
        torch.testing.assert_close(
            output,
            apply_one_mps_tensor(tensor, matrix),
            atol=tolerance,
            rtol=tolerance,
        )


def test_generic_one_site_bucket_supports_heterogeneous_tensor_shapes() -> None:
    generator = torch.Generator().manual_seed(20261229)
    tensors = (
        torch.randn((2, 1, 2, 3), dtype=torch.complex128, generator=generator),
        torch.randn((2, 4, 2, 2), dtype=torch.complex128, generator=generator),
    )
    matrices = tuple(
        torch.randn((2, 2), dtype=torch.complex128, generator=generator)
        for _ in tensors
    )
    instructions = tuple(
        Instruction("prebuilt", (site,), matrix=matrix)
        for site, matrix in enumerate(matrices)
    )

    actual = apply_mps_one_site_bucket(
        instructions,
        tensors,
        bsz=2,
        device="cpu",
        dtype=torch.complex128,
        compile_ry=False,
    )

    for tensor, matrix, output in zip(tensors, matrices, actual, strict=True):
        torch.testing.assert_close(
            output,
            apply_one_mps_tensor(tensor, matrix),
            atol=1e-12,
            rtol=1e-12,
        )


def test_generic_one_site_bucket_preserves_input_and_matrix_gradients() -> None:
    generator = torch.Generator().manual_seed(20261228)
    inputs = [
        torch.randn((2, 3, 2, 4), dtype=torch.complex128, generator=generator)
        for _ in range(3)
    ]
    raw_matrices = [
        torch.randn((2, 2), dtype=torch.complex128, generator=generator)
        for _ in range(3)
    ]
    actual_inputs = [tensor.clone().requires_grad_() for tensor in inputs]
    expected_inputs = [tensor.detach().clone().requires_grad_() for tensor in inputs]
    actual_matrices = [
        tensor.detach().clone().requires_grad_() for tensor in raw_matrices
    ]
    expected_matrices = [
        tensor.detach().clone().requires_grad_() for tensor in actual_matrices
    ]
    instructions = tuple(
        Instruction("prebuilt", (site,), matrix=matrix)
        for site, matrix in enumerate(actual_matrices)
    )
    cotangents = tuple(
        torch.randn(tensor.shape, dtype=torch.complex128, generator=generator)
        for tensor in inputs
    )

    actual = apply_mps_one_site_bucket(
        instructions,
        tuple(actual_inputs),
        bsz=2,
        device="cpu",
        dtype=torch.complex128,
        compile_ry=False,
    )
    expected = tuple(
        apply_one_mps_tensor(tensor, matrix)
        for tensor, matrix in zip(expected_inputs, expected_matrices, strict=True)
    )
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    actual_loss = sum(
        output.mul(weight).real.sum()
        for output, weight in zip(actual, cotangents, strict=True)
    )
    expected_loss = sum(
        output.mul(weight).real.sum()
        for output, weight in zip(expected, cotangents, strict=True)
    )
    actual_loss.backward()
    expected_loss.backward()

    for actual_input, expected_input in zip(
        actual_inputs, expected_inputs, strict=True
    ):
        assert actual_input.grad is not None
        assert bool(torch.isfinite(actual_input.grad).all())
        torch.testing.assert_close(
            actual_input.grad,
            expected_input.grad,
            atol=1e-12,
            rtol=1e-12,
        )
    for actual_matrix, expected_matrix in zip(
        actual_matrices, expected_matrices, strict=True
    ):
        assert actual_matrix.grad is not None
        assert bool(torch.isfinite(actual_matrix.grad).all())
        torch.testing.assert_close(
            actual_matrix.grad,
            expected_matrix.grad,
            atol=1e-12,
            rtol=1e-12,
        )


def test_compiled_two_site_bucket_matches_independent_rank_local_steps() -> None:
    instructions = (
        Instruction("rxx", (0, 1), params={"theta": 0.2}),
        Instruction("ryy", (2, 3), params={"theta": -0.4}),
    )
    lefts = (_site(0), _site(1))
    rights = (_site(0), _site(1))
    config = MPSConfig()

    actual = apply_compiled_mps_two_site_bucket(
        instructions,
        lefts,
        rights,
        config,
        bsz=1,
        device="cpu",
        dtype=torch.complex128,
        isolate_factorizations=False,
        svd_driver=None,
        compiled=False,
    )

    for instruction, left, right, output in zip(
        instructions, lefts, rights, actual, strict=True
    ):
        expected_tensors, expected_info = apply_rank_local_mps_instruction(
            instruction,
            (left, right),
            config,
            bsz=1,
            device="cpu",
            dtype=torch.complex128,
        )
        actual_state = torch.einsum("blsm,bmtr->blstr", output[0], output[1])
        expected_state = torch.einsum(
            "blsm,bmtr->blstr", expected_tensors[0], expected_tensors[1]
        )
        torch.testing.assert_close(actual_state, expected_state)
        assert output[2]["discarded_weight"] == expected_info["discarded_weight"]


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("count,batch", [(1, 1), (1, 3), (3, 3)])
@pytest.mark.parametrize("name", ["rxx", "ryy", "rzz"])
def test_saved_rotation_vjp_matches_replay(dtype, count, batch, name):
    from flagquantum.simulation.mps.compiled_layers import contract_mps_two_site_bucket
    from flagquantum.simulation.mps.reverse import mps_rotation_saved_vjp

    real = torch.float64 if dtype == torch.complex128 else torch.float32
    theta = torch.tensor(0.43, dtype=real, requires_grad=True)
    angles = torch.linspace(-0.9, 0.3, batch, dtype=real, requires_grad=True)
    params = (theta, angles)
    gates = tuple(
        Instruction(name, (2 * i, 2 * i + 1), params={"theta": v})
        for i, v in enumerate((theta * angles, theta, angles + theta)[:count])
    )
    rng = torch.Generator().manual_seed(8931)
    inputs = tuple(
        torch.randn(batch, *shape, dtype=dtype, generator=rng, requires_grad=True)
        for shape in ((3, 2, 4), (4, 2, 5)) * count
    )
    pairs = contract_mps_two_site_bucket(
        gates,
        inputs[::2],
        inputs[1::2],
        bsz=batch,
        device="cpu",
        dtype=dtype,
        compiled=False,
    )
    incoming = torch.randn(*pairs.shape, 2, dtype=dtype, generator=rng)[..., 1]
    expected = torch.autograd.grad(
        pairs, inputs + params, grad_outputs=incoming, retain_graph=True
    )
    actual = mps_rotation_saved_vjp(
        gates, inputs, params, pairs.detach().unbind(), incoming.unbind()
    )
    assert actual is not None
    for ref, value in zip(expected, actual, strict=True):
        assert not value.requires_grad
        torch.testing.assert_close(
            value,
            ref,
            rtol=2e-5 if dtype == torch.complex64 else 1e-12,
            atol=2e-5 if dtype == torch.complex64 else 1e-12,
        )
    custom = Instruction(name, (0, 1), params={"theta": theta}, matrix=torch.eye(4))
    assert mps_rotation_saved_vjp((custom,), inputs, params, (), ()) is None


@pytest.mark.parametrize("name", ["rx", "ry", "rz", "rxx", "ryy", "rzz"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("shared", [False, True])
def test_rotation_packing_values_and_gradients_across_updates(name, dtype, shared):
    from flagquantum.simulation.mps.compiled_layers import packed_rotation_matrices
    from flagquantum.simulation.mps.rank_local import instruction_matrix_for_mps

    real = torch.float64 if dtype == torch.complex128 else torch.float32
    leaf = torch.linspace(-1.0, 1.0, 9, dtype=real, requires_grad=True)
    angles = tuple(leaf[i : i + 3] for i in range(0, 9, 3))
    wires = (0,) if len(name) == 2 else (0, 1)
    gates = tuple(
        Instruction(name, wires, params={"theta": angle})
        for angle in ((angles[0],) * 3 if shared else angles)
    )
    opts = dict(bsz=3, device="cpu", dtype=dtype)
    for _ in range(2):
        actual = packed_rotation_matrices(gates, **opts)
        expected = torch.stack([instruction_matrix_for_mps(g, **opts) for g in gates])
        torch.testing.assert_close(actual, expected)
        if shared:
            assert actual.stride(0) == 0
        weights = (
            torch.arange(expected.numel(), dtype=real).view_as(expected)
            / expected.numel()
        )
        weights = torch.complex(weights, weights.square())
        (got,) = torch.autograd.grad(actual, leaf, weights, retain_graph=True)
        (ref,) = torch.autograd.grad(expected, leaf, weights, retain_graph=True)
        torch.testing.assert_close(got, ref)
        with torch.no_grad():
            leaf.add_(0.07)


def test_rotation_packing_preserves_custom_matrices_and_mixed_fallback():
    from flagquantum.simulation.mps.compiled_layers import packed_rotation_matrices

    opts = dict(bsz=1, device="cpu", dtype=torch.complex64)
    gate = Instruction("ry", (0,), params={"theta": 0.3})
    for other in (
        Instruction("ry", (1,), params={"theta": 0.2}, matrix=torch.eye(2)),
        Instruction("rx", (1,), params={"theta": 0.4}),
        Instruction("ry", (1,), params={"theta": 0.1}, metadata={"is_channel": True}),
    ):
        assert packed_rotation_matrices((gate, other), **opts) is None


@pytest.mark.parametrize("name", ["rxx", "ryy", "rzz"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_pauli_product_split_matches_full_pair_and_gradient(name, dtype):
    from flagquantum.simulation.mps.rank_local import (
        apply_pauli_product_site,
        instruction_matrix_for_mps,
    )

    real = torch.float64 if dtype == torch.complex128 else torch.float32
    angles = torch.tensor([0.0, -0.63, 1.27], dtype=real, requires_grad=True)
    gate = Instruction(name, (1, 0), params={"theta": angles})
    matrix = instruction_matrix_for_mps(gate, bsz=3, device="cpu", dtype=dtype)
    gen = torch.Generator().manual_seed(439)
    left = torch.randn(3, 4, 2, 2, generator=gen, dtype=dtype, requires_grad=True)
    right = torch.randn(3, 2, 2, 5, generator=gen, dtype=dtype, requires_grad=True)
    a = apply_pauli_product_site(left, gate, left=True)
    b = apply_pauli_product_site(right, gate, left=False)
    actual = torch.einsum("blsm,bmtr->blstr", a, b)
    expected = torch.einsum(
        "blsm,bmtr,buvst->bluvr", left, right, matrix.view(3, 2, 2, 2, 2)
    )
    torch.testing.assert_close(actual, expected)
    grad = torch.randn(actual.shape, dtype=dtype, generator=gen)
    inputs = (left, right, angles)
    got = torch.autograd.grad(actual, inputs, grad, retain_graph=True)
    ref = torch.autograd.grad(expected, inputs, grad)
    for value, target in zip(got, ref, strict=True):
        torch.testing.assert_close(
            value,
            target,
            rtol=2e-5 if real == torch.float32 else 1e-12,
            atol=2e-5 if real == torch.float32 else 1e-12,
        )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("capacity", [1, 2, 8])
def test_local_rotation_columns_preserve_order_and_vjp(dtype, capacity):
    from flagquantum.simulation.mps.compiled_layers import apply_local_rotation_run
    from flagquantum.simulation.mps.rank_local import instruction_matrix_for_mps

    generator = torch.Generator().manual_seed(2483)
    angles = torch.randn(
        7, dtype=torch.float64, generator=generator, requires_grad=True
    )
    vector = torch.tensor([0.23, -0.18], requires_grad=True)
    initial = {
        i: torch.randn(
            2,
            3,
            2,
            4 if i != 5 else 1,
            dtype=dtype,
            generator=generator,
            requires_grad=True,
        )
        for i in range(1, 7)
    }
    gates = []
    for i in range(7):
        for name, t in (
            ("ry", angles[i]),
            ("rz", 0.17 * i),
            ("rx", vector),
            ("ry", angles[1]),
        ):
            gates.append(Instruction(name, (i,), params={"theta": t}))
    gates.append(Instruction("rx", (6,), params={"theta": 0.9}))
    got = dict(initial)
    entry = (initial[1].numel() + 8) * initial[1].element_size()
    count, packed = apply_local_rotation_run(gates, got, max_bytes=entry * capacity)
    assert count == 25 and packed == (capacity > 1)
    expected = dict(initial)
    for gate in gates:
        i = gate.wires[0]
        if i in expected:
            matrix = instruction_matrix_for_mps(gate, bsz=2, device="cpu", dtype=dtype)
            expected[i] = apply_one_mps_tensor(expected[i], matrix)
    for i in initial:
        torch.testing.assert_close(got[i], expected[i])
    seeds = tuple(
        torch.randn(site.shape, dtype=dtype, generator=generator)
        for site in initial.values()
    )
    inputs = (angles, vector, *initial.values())
    grads = torch.autograd.grad(tuple(got.values()), inputs, seeds)
    ref = torch.autograd.grad(tuple(expected.values()), inputs, seeds)
    for a, b in zip(grads, ref, strict=True):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("name", ["rxx", "ryy", "rzz"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("vector", [False, True])
def test_product_run_owned_sides_and_gradients(name, dtype, vector):
    from flagquantum.simulation.mps.compiled_layers import apply_local_product_run
    from flagquantum.simulation.mps.rank_local import apply_pauli_product_site

    gen = torch.Generator().manual_seed(456)
    params = torch.randn(
        (4, 3) if vector else (4,),
        generator=gen,
        dtype=torch.float64,
        requires_grad=True,
    )
    gates = [
        Instruction(name, (i * 2 + 1, i * 2), params={"theta": params[i % 4]})
        for i in range(6)
    ]
    # Sites 0 and 11 are held by other ranks. Each side has two full
    # chunks and one singleton. The first and last local angles are shared.
    sites = {
        i: torch.randn(3, 2, 2, 2, dtype=dtype, generator=gen, requires_grad=True)
        for i in range(1, 11)
    }
    packed = dict(sites)
    apply_local_product_run(
        gates, packed, max_bytes=2 * (24 + 3) * sites[1].element_size()
    )
    reference = [
        apply_pauli_product_site(site, gates[i // 2], left=i % 2 == 0)
        for i, site in sites.items()
    ]
    assert packed.keys() == sites.keys()
    inputs = (*sites.values(), params)
    grad = [torch.randn(t.shape, dtype=dtype, generator=gen) for t in reference]
    for x, y in zip(packed.values(), reference, strict=True):
        torch.testing.assert_close(x, y)
    actual = torch.autograd.grad(
        tuple(packed.values()), inputs, grad, retain_graph=True
    )
    expected = torch.autograd.grad(reference, inputs, grad)
    for x, y in zip(actual, expected, strict=True):
        torch.testing.assert_close(x, y)


def test_saved_rotation_vjp_declines_mixed_and_overridden_gates(monkeypatch):
    from flagquantum.simulation import matrices
    from flagquantum.simulation.mps.reverse import mps_rotation_saved_vjp

    theta = torch.tensor(0.42, requires_grad=True)
    yy = Instruction("ryy", (0, 1), params={"theta": theta})
    zz = Instruction("rzz", (2, 3), params={"theta": theta})
    assert mps_rotation_saved_vjp((yy, zz), (), (theta,), (), ()) is None
    monkeypatch.setattr(matrices, "gate_entry", lambda name: matrices.rxx_mat)
    assert mps_rotation_saved_vjp((zz,), (), (theta,), (), ()) is None


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("count,batch", [(1, 1), (1, 3), (4, 2)])
@pytest.mark.parametrize("project", [False, True])
def test_ry_adjoint_matches_eager_replay(
    dtype: torch.dtype, count: int, batch: int, project: bool
) -> None:
    from flagquantum.simulation.mps.reverse import mps_ry_vjp, mps_vjp

    theta = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    phi = torch.tensor(-0.21, dtype=torch.float64, requires_grad=True)
    parameters = (theta, phi)
    gates = tuple(
        Instruction("ry", (i,), params={"theta": value})
        for i, value in enumerate((theta, theta * phi, phi, theta)[:count])
    )
    rng = torch.Generator().manual_seed(8801)
    inputs = tuple(
        torch.randn(batch, 3, 2, 5, 2, dtype=dtype, generator=rng)[
            ..., 0
        ].requires_grad_()
        for _ in gates
    )
    incoming = tuple(
        torch.randn(
            batch,
            4 if project else 3,
            2,
            2 if project else 5,
            2,
            dtype=dtype,
            generator=rng,
        )[..., 1]
        for _ in gates
    )
    outputs = apply_mps_one_site_bucket(
        gates, inputs, bsz=batch, device="cpu", dtype=dtype, compile_ry=False
    )
    expected = mps_vjp(outputs, inputs, parameters, incoming)
    actual = mps_ry_vjp(gates, inputs, parameters, incoming)
    assert actual is not None
    tol = 2e-5 if dtype == torch.complex64 else 1e-12
    for value, ref in zip(actual, expected, strict=True):
        if ref is None:
            assert value is None
        else:
            assert value is not None and not value.requires_grad
            torch.testing.assert_close(value, ref, rtol=tol, atol=tol)


def test_ry_adjoint_declines_nonstandard_angles_and_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation import matrices
    from flagquantum.simulation.mps.reverse import mps_ry_vjp

    theta = torch.tensor(0.42, requires_grad=True)
    gate = Instruction("ry", (0,), params={"theta": theta})
    custom = Instruction("ry", (0,), params={"theta": theta}, matrix=torch.eye(2))
    batched = Instruction("ry", (0,), params={"theta": theta.expand(1)})
    other = Instruction("rx", (0,), params={"theta": theta})
    site = _site(0)
    for item in (custom, batched, other):
        assert mps_ry_vjp((item,), (site,), (theta,), (site,)) is None
    assert mps_ry_vjp((gate,), (site,), (), (site,)) is None
    monkeypatch.setattr(matrices, "gate_entry", lambda name: matrices.rx_mat)
    assert mps_ry_vjp((gate,), (site,), (theta,), (site,)) is None


@pytest.mark.parametrize("name", ["rxx", "ryy", "rzz"])
@pytest.mark.parametrize("count,batch", [(1, 1), (3, 2)])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_shared_scalar_rotation_pullback(
    name: str, count: int, batch: int, dtype: torch.dtype
) -> None:
    from flagquantum.simulation.mps.compiled_layers import contract_mps_two_site_bucket
    from flagquantum.simulation.mps.reverse import mps_rotation_saved_vjp

    real = torch.float64 if dtype == torch.complex128 else torch.float32
    theta = torch.tensor(0.33, dtype=real, requires_grad=True)
    calls: list[torch.Tensor] = []

    def scale(grad: torch.Tensor) -> torch.Tensor:
        calls.append(grad)
        return grad * 0.75

    theta.register_hook(scale)
    gates = tuple(
        Instruction(name, (2 * i, 2 * i + 1), params={"theta": theta})
        for i in range(count)
    )
    rng = torch.Generator().manual_seed(743)
    inputs = tuple(
        torch.randn(batch, *shape, dtype=dtype, generator=rng, requires_grad=True)
        for shape in ((2, 2, 3), (3, 2, 4)) * count
    )
    pairs = contract_mps_two_site_bucket(
        gates,
        inputs[::2],
        inputs[1::2],
        bsz=batch,
        device="cpu",
        dtype=dtype,
        compiled=False,
    )
    seeds = torch.randn(pairs.shape, dtype=dtype, generator=rng)
    expected = torch.autograd.grad(pairs, (*inputs, theta), grad_outputs=seeds)
    actual = mps_rotation_saved_vjp(
        gates, inputs, (theta,), pairs.detach().unbind(), seeds.unbind()
    )
    assert actual is not None and len(calls) == 2
    tol = 2e-5 if dtype == torch.complex64 else 1e-12
    for value, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("fits", [True, False])
def test_mixed_rotation_shapes_share_columns_within_budget(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, batch: int, fits: bool
) -> None:
    from flagquantum.simulation.mps import compiled_layers as layers
    from flagquantum.simulation.mps.rank_local import instruction_matrix_for_mps

    gen = torch.Generator().manual_seed(163)
    angles = torch.randn(4, generator=gen, dtype=torch.float64, requires_grad=True)
    vector = torch.randn(batch, generator=gen, dtype=torch.float64, requires_grad=True)
    shapes = ((1, 2), (2, 4), (4, 1), (2, 4))
    initial = {
        q: torch.randn(batch, right, 2, left, dtype=dtype, generator=gen)
        .transpose(1, 3)
        .requires_grad_()
        for q, (left, right) in enumerate(shapes)
    }
    gates = [
        Instruction(name, (q,), params={"theta": theta})
        for q in initial
        for name, theta in (("ry", angles[q]), ("rz", vector), ("rx", angles[0]))
    ]
    expected = dict(initial)
    for gate in gates:
        q = gate.wires[0]
        matrix = instruction_matrix_for_mps(gate, bsz=batch, device="cpu", dtype=dtype)
        expected[q] = apply_one_mps_tensor(expected[q], matrix)

    widths: list[int] = []
    column = layers._rotation_column

    def record(gates: tuple[Instruction, ...], sample: torch.Tensor) -> torch.Tensor:
        widths.append(len(gates))
        return column(gates, sample)

    monkeypatch.setattr(layers, "_rotation_column", record)
    budget = sum(t.nbytes + 4 * batch * t.element_size() for t in initial.values())
    actual = dict(initial)
    assert layers.apply_local_rotation_run(
        gates, actual, max_bytes=budget - int(not fits)
    ) == (12, True)
    assert widths == ([4] * 3 if fits else [2] * 3)
    torch.testing.assert_close(actual, expected)
    seeds = tuple(
        torch.randn(x.shape, dtype=dtype, generator=gen) for x in initial.values()
    )
    inputs = (angles, vector, *initial.values())
    # Parameter gradients accumulate in the real precision of the site operations.
    tol = 2e-6 if dtype == torch.complex64 else 1e-12
    torch.testing.assert_close(
        torch.autograd.grad(tuple(actual.values()), inputs, seeds),
        torch.autograd.grad(tuple(expected.values()), inputs, seeds),
        atol=tol,
        rtol=tol,
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("name", ["rxx", "ryy", "rzz"])
@pytest.mark.parametrize("reverse", [False, True])
def test_packed_owned_pairs_follow_live_scalar_inputs(dtype, name, reverse):
    from flagquantum.simulation.mps.compiled_layers import pack_owned_pair_rotations
    from flagquantum.simulation.mps.rank_local import (
        _contract_pair_matrix,
        instruction_matrix_for_mps,
    )

    left = torch.randn(1, 3, 2, 5, dtype=dtype)
    right = torch.randn(1, 5, 2, 4, dtype=dtype)
    angles = torch.linspace(-1.0, 1.0, 5, dtype=torch.float64)
    gates = [
        Instruction(name, (1, 0) if reverse else (0, 1), params={"theta": a})
        for a in angles
    ]
    for _ in range(2):
        packed = pack_owned_pair_rotations(gates, [1, 3, 4], left)
        assert set(packed) == {1, 3, 4}
        for index, matrix in packed.items():
            expected = instruction_matrix_for_mps(
                gates[index], bsz=1, device="cpu", dtype=dtype
            )
            torch.testing.assert_close(
                _contract_pair_matrix(left, right, matrix, reverse=reverse),
                _contract_pair_matrix(left, right, expected, reverse=reverse),
            )
        angles.add_(0.19)


def test_packed_pair_bounds_and_vector_fallback():
    from flagquantum.simulation.mps.compiled_layers import pack_owned_pair_rotations

    gate = Instruction("rzz", (0, 1), params={"theta": 0.5})
    vector = Instruction("rzz", (0, 1), params={"theta": torch.ones(1)})
    assert pack_owned_pair_rotations([gate] * 257, list(range(257)), _site(0)) == {}
    assert pack_owned_pair_rotations([gate], [0], _site(0)) == {}
    assert pack_owned_pair_rotations([vector] * 2, [0, 1], _site(0)) == {}


@pytest.mark.parametrize("local_sites", [(1,), (0, 1)])
def test_rotation_layout_survives_partition_of_shape_bucket(local_sites):
    from flagquantum.simulation.mps.compiled_layers import apply_local_rotation_run

    dims = (1, 8, 8, 8, 1)
    gen = torch.Generator().manual_seed(407)
    sites = {
        q: torch.randn(1, dims[q], 2, dims[q + 1], dtype=torch.complex64, generator=gen)
        for q in range(4)
    }
    gates = [
        Instruction(name, (q,), params={"theta": torch.randn((), generator=gen)})
        for q in sites
        for name in ("rx", "ry")
    ]
    shard = {q: sites[q] for q in local_sites}
    apply_local_rotation_run(gates, sites, max_bytes=8192)
    apply_local_rotation_run(gates, shard, max_bytes=8192, dimensions=dims)
    for q, value in shard.items():
        torch.testing.assert_close(value, sites[q], rtol=0, atol=0, check_stride=True)
