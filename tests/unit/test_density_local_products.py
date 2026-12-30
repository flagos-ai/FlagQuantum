"""Compare local products with explicit embeddings and their derivatives."""

import pytest
import torch

from flagquantum.simulation.density_matrix import (
    apply_kraus_density,
    apply_unitary_density,
    expand_operator,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
@pytest.mark.parametrize("targets", [(0,), (3,), (3, 1), (1, 0, 3), (2, 0, 3, 1)])
@pytest.mark.parametrize("channel", [False, True])
def test_local_products_and_gradients(
    dtype: torch.dtype, targets: tuple[int, ...], channel: bool
) -> None:
    generator = torch.Generator().manual_seed(812)
    width = 1 << len(targets)
    rho = torch.randn(2, 16, 16, dtype=dtype, generator=generator).mT.requires_grad_()
    op = torch.randn(2, width, width, dtype=dtype, generator=generator)
    op = (op / width**0.5).requires_grad_()
    full = expand_operator(op, targets, 4, dtype=dtype)
    expected = full @ rho @ full.mH
    if channel:
        shared = op[:1].conj()
        other = expand_operator(shared, targets, 4, dtype=dtype)
        expected = expected + other @ rho @ other.mH
        actual = apply_kraus_density(rho, (op, shared), targets, 4)
    else:
        actual = apply_unitary_density(rho, op, targets, 4)
    torch.testing.assert_close(actual, expected)
    weight = torch.randn(actual.shape, dtype=dtype, generator=generator)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (rho, op), weight),
        torch.autograd.grad(expected, (rho, op), weight),
    )


def test_sparse_kraus_pairs_respect_distinct_batch_permutations() -> None:
    generator = torch.Generator().manual_seed(13)
    rho = torch.randn(2, 8, 8, generator=generator, dtype=torch.complex128)
    op = torch.eye(4, dtype=rho.dtype)[[[2, 0, 1, 3], [1, 3, 2, 0]], :]
    full = expand_operator(op, (2, 0), 3, dtype=rho.dtype)
    actual = apply_kraus_density(rho, (op,), (2, 0), 3)
    torch.testing.assert_close(actual, full @ rho @ full.mH)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("targets", [(0,), (3,), (0, 3), (3, 1), (2, 0)])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_cuda_local_sandwich(
    dtype: torch.dtype,
    targets: tuple[int, ...],
    count: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.density_matrix.torch import local

    def reject_bmm(*args: object) -> None:
        pytest.fail("eligible inference did not reach the local density kernel")

    generator = torch.Generator().manual_seed(523)
    width = 1 << len(targets)
    rho = torch.randn(3, 16, 16, dtype=dtype, generator=generator)
    ops = tuple(
        torch.randn(batch, width, width, generator=generator, dtype=rho.dtype) / width
        for batch in (3, 1)[:count]
    )
    expected = torch.zeros_like(rho)
    for operator in ops:
        full = expand_operator(operator, targets, 4, dtype=rho.dtype)
        expected += full @ rho @ full.mH
    monkeypatch.setattr(local, "_density_bmm", reject_bmm)
    device_rho = rho.cuda()
    actual = apply_kraus_density(device_rho, tuple(m.cuda() for m in ops), targets, 4)
    torch.testing.assert_close(actual.cpu(), expected)
    torch.testing.assert_close(device_rho.cpu(), rho)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_density_gradient_fallback() -> None:
    rho = torch.randn(1, 8, 8, dtype=torch.complex64, device="cuda", requires_grad=True)
    op = torch.eye(2, dtype=rho.dtype, device="cuda", requires_grad=True)
    actual = apply_unitary_density(rho, op, (1,), 3)
    full = torch.kron(torch.eye(2, device="cuda"), op)
    full = torch.kron(full, torch.eye(2, device="cuda"))
    expected = full @ rho @ full.mH
    weight = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (rho, op), weight),
        torch.autograd.grad(expected, (rho, op), weight),
    )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("host", [True, False])
def test_density_replay_freezes_inputs_and_returns_independent_outputs(
    host: bool,
) -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import density_matrix_from_ir
    from flagquantum.simulation.density_matrix.torch.replay import (
        prepare_density_replay,
    )

    ops = torch.tensor([[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=torch.complex64)
    ir = CircuitIR(
        3,
        (
            Instruction("ry", (0,), params={"theta": 0.87}),
            Instruction("cx", (0, 2)),
            Instruction(
                "kraus", (2,), matrix=tuple(ops), metadata={"is_channel": True}
            ),
        ),
    )
    expected = density_matrix_from_ir(ir, bsz=2, dtype=torch.complex64)
    replay = prepare_density_replay(ir, bsz=2, return_cpu=host)
    ops.zero_()
    first = replay()
    assert first.is_cuda != host
    torch.testing.assert_close(first.cpu(), expected)
    first.zero_()
    second = replay()
    torch.testing.assert_close(second.cpu(), expected)
    assert first.count_nonzero().item() == 0


def test_density_replay_rejects_unsupported_inputs_before_device_access() -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import prepare_density_replay

    with pytest.raises(ValueError, match="complex64"):
        prepare_density_replay(CircuitIR(2, (), dtype="float32"))
    with pytest.raises(ValueError, match="static"):
        prepare_density_replay(
            CircuitIR(2, (Instruction("reset", (0,), metadata={"is_dynamic": True}),))
        )
    with pytest.raises(ValueError, match="CUDA"):
        prepare_density_replay(CircuitIR(2, ()), device="cpu")


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_density_replay_updates_angles_and_fuses_channels() -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import (
        density_matrix_from_ir,
        prepare_density_replay,
    )

    ops = torch.tensor([[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=torch.complex64)
    channel = Instruction(
        "kraus", (0,), matrix=tuple(ops), metadata={"is_channel": True}
    )

    def build(angles: torch.Tensor) -> CircuitIR:
        return CircuitIR(
            3,
            (
                Instruction("ry", (1,), params={"theta": angles[2]}),
                Instruction("ry", (2,), params={"theta": angles[3]}),
                Instruction("rz", (2,), params={"theta": angles[1]}),
                Instruction("cx", (2, 0)),
                Instruction("rx", (0,), params={"theta": angles[0]}),
                channel,
                channel,
                Instruction("h", (0,)),
                Instruction("x", (2,)),
                Instruction("h", (1,)),
            ),
        )

    source = build(torch.zeros(4))
    replay = prepare_density_replay(source, bsz=2, parameter_indices=(4, 2, 0, 1))
    assert len(replay.steps) == 7
    for angles in (
        torch.arange(4) * 0.4,
        torch.arange(8).reshape(4, 2) * -0.3,
        torch.zeros(4),
    ):
        expected = density_matrix_from_ir(build(angles), bsz=2, dtype=torch.complex64)
        torch.testing.assert_close(replay(angles.cuda()).cpu(), expected)
    with pytest.raises(ValueError, match="shape"):
        replay(torch.zeros(3, device="cuda"))
    with pytest.raises(ValueError, match="non-trainable"):
        replay(torch.zeros(4, device="cuda", requires_grad=True))


def test_replay_parameter_positions_are_checked_before_cuda() -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import prepare_density_replay

    ir = CircuitIR(2, (Instruction("x", (0,)),))
    for positions in ((0, 0), (-1,), (1,), (0,)):
        with pytest.raises(ValueError):
            prepare_density_replay(ir, parameter_indices=positions)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("count", [3, 4])
def test_density_many_terms_and_cached_launch_alignment(count: int) -> None:
    generator = torch.Generator().manual_seed(854)
    rho = torch.randn(2, 8, 8, generator=generator, dtype=torch.complex64)
    matrices = torch.randn(count, 2, 2, 2, generator=generator, dtype=rho.dtype) / 3
    for wire, offset in ((0, 0), (2, 1), (1, 0), (0, 1)):
        storage = torch.empty(rho.numel() + offset, dtype=rho.dtype, device="cuda")
        state = storage[offset:].view_as(rho).copy_(rho)
        ops = tuple(matrices.cuda())
        result = apply_kraus_density(state, ops, (wire,), 3)
        expected = apply_kraus_density(rho, tuple(matrices), (wire,), 3)
        torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batched_literal_rotations_return_host_density() -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import density_matrix_from_ir

    ir = CircuitIR(
        3,
        tuple(
            Instruction(name, (q,), params={"theta": 0.37 * (q + 1)})
            for q in (0, 2, 1)
            for name in ("ry", "rx", "rz")
        ),
    )
    expected = density_matrix_from_ir(ir, bsz=3, dtype=torch.complex64)
    actual = density_matrix_from_ir(
        ir, device="cuda", bsz=3, dtype=torch.complex64, return_cpu=True
    )
    assert actual.is_pinned()
    torch.testing.assert_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("targets", [(0,), (3,), (3, 1), (0, 2)])
@pytest.mark.parametrize("higher_order", [False, True])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_density_fused_vjp(
    dtype: torch.dtype, targets: tuple[int, ...], higher_order: bool
) -> None:
    """Exercise both sides of the derivative on non-Hermitian complex inputs."""
    generator = torch.Generator().manual_seed(829)
    width = 1 << len(targets)

    def sample(*shape: int) -> torch.Tensor:
        x = torch.randn(shape, dtype=dtype, generator=generator)
        return (x / 4).requires_grad_()

    inputs = (
        sample(2, 16, 16),
        sample(2, width, width),
        sample(width, width),
        sample(1, width, width),
    )
    rho, a, b, c = inputs
    matrices = (a, b, c) if width == 2 else (a, b)
    ref = torch.zeros_like(rho)
    for matrix in matrices:
        full = expand_operator(matrix, targets, 4, dtype=rho.dtype)
        ref = ref + full @ rho @ full.mH
    weight = sample(2, 16, 16).detach().mT.conj()
    cpu = (rho, *matrices)
    gpu = tuple(x.detach().cuda().requires_grad_() for x in cpu)
    out = apply_kraus_density(gpu[0], gpu[1:], targets, 4)
    assert type(out.grad_fn).__name__ == "_DensityProductBackward"
    torch.testing.assert_close(out.cpu(), ref)
    wanted = torch.autograd.grad(ref, cpu, weight, create_graph=higher_order)
    actual = torch.autograd.grad(out, gpu, weight.cuda(), create_graph=higher_order)
    torch.testing.assert_close(
        tuple(x.cpu() for x in actual),
        wanted,
        rtol=3e-5 if dtype == torch.complex64 else 1e-11,
        atol=3e-6 if dtype == torch.complex64 else 1e-12,
    )
    if higher_order:
        wanted2 = torch.autograd.grad(sum(x.abs().square().sum() for x in wanted), cpu)
        actual2 = torch.autograd.grad(sum(x.abs().square().sum() for x in actual), gpu)
        torch.testing.assert_close(
            tuple(x.cpu() for x in actual2),
            wanted2,
            rtol=5e-5 if dtype == torch.complex64 else 1e-11,
            atol=1e-5 if dtype == torch.complex64 else 1e-12,
        )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_density_state_only_backward_does_not_save_density() -> None:
    rho = torch.randn(
        1, 16, 16, device="cuda", dtype=torch.complex64, requires_grad=True
    )
    gate = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=rho.dtype)
    out = apply_unitary_density(rho, gate, (1,), 4)
    assert out.grad_fn.saved_tensors[0] is None
    weight = torch.randn_like(rho)
    (grad,) = torch.autograd.grad(out, rho, weight)
    torch.testing.assert_close(grad, apply_unitary_density(weight, gate, (1,), 4))


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_density_private_workspace_preserves_public_input() -> None:
    from flagquantum.simulation.density_matrix.torch.local import _local_density

    rho = torch.randn(1, 64, 64, device="cuda", dtype=torch.complex64)
    before = rho.clone()
    ops = tuple(torch.randn(2, 4, 4, device="cuda", dtype=rho.dtype))
    expected = apply_kraus_density(rho, ops, (5, 0), 6)
    torch.testing.assert_close(rho, before)
    result = _local_density(rho, ops, (5, 0), 6, channel=True, reuse=True)
    assert result.data_ptr() == rho.data_ptr()
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("interval", [1, 2, 5])
def test_density_checkpoint_gradients(interval: int) -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import density_matrix_from_ir

    angle = torch.tensor(0.63, dtype=torch.float64, requires_grad=True)
    matrices = torch.tensor(
        [[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]],
        dtype=torch.complex128,
        requires_grad=True,
    )
    ir = CircuitIR(
        3,
        (
            Instruction("ry", (2,), params={"theta": angle}),
            Instruction("cx", (2, 0)),
            Instruction(
                "kraus", (0,), matrix=tuple(matrices), metadata={"is_channel": True}
            ),
            Instruction("rx", (0,), params={"theta": angle}),
        ),
    )

    def run(size: int | None) -> tuple[torch.Tensor, ...]:
        out = density_matrix_from_ir(
            ir, dtype=torch.complex128, checkpoint_interval=size
        )
        first = torch.autograd.grad(
            out[0, 0, 0].real, (angle, matrices), create_graph=True
        )
        second = torch.autograd.grad(first[0], angle)
        return (out, *first, *second)

    torch.testing.assert_close(run(interval), run(None))


def test_checkpoint_rejects_dynamic_and_invalid_interval() -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import density_matrix_from_ir

    ir = CircuitIR(2, (Instruction("x", (0,), metadata={"conditions": ((0, 1),)}),))
    with pytest.raises(ValueError, match="positive integer"):
        density_matrix_from_ir(ir, checkpoint_interval=0)
    with pytest.raises(ValueError, match="static circuit"):
        density_matrix_from_ir(ir, checkpoint_interval=1)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mixed_replay_absorbs_pending_maps_in_wire_order() -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import (
        density_matrix_from_ir,
        prepare_density_replay,
    )

    ops = torch.tensor([[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=torch.complex64)
    ir = CircuitIR(
        3,
        (
            Instruction("ry", (0,), params={"theta": torch.tensor([0.3, 0.5])}),
            Instruction("h", (1,)),
            Instruction("h", (2,)),
            Instruction("cx", (2, 0)),
            Instruction(
                "kraus", (0,), matrix=tuple(ops), metadata={"is_channel": True}
            ),
            Instruction("cx", (0, 1)),
        ),
    )
    plan = prepare_density_replay(ir, bsz=2)
    assert len(plan.steps) == 2
    torch.testing.assert_close(
        plan().cpu(), density_matrix_from_ir(ir, bsz=2, dtype=torch.complex64)
    )


def test_fixed_density_planner_checks_structure_before_fusion() -> None:
    from flagquantum.simulation.density_matrix.torch.replay import (
        _parity_map,
        _prepare_noise,
        _Prepared,
        _specialize,
        _uniform_density,
    )

    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.complex64) / 2**0.5
    step = (False, (0,), (h,))
    assert _uniform_density([step, (False, (1,), (h,))], 2) == pytest.approx(0.25)
    assert _uniform_density([step, step], 2) is None
    assert (
        _uniform_density([step, (False, (1,), (h.T.conj() * 1j + torch.eye(2),))], 2)
        is None
    )
    assert _parity_map((True, (0,), (h,))) is None
    diag = torch.diag(torch.tensor([1.0, 1j], dtype=torch.complex64))
    assert _parity_map((True, (0,), (diag,))) is None
    assert isinstance(_specialize((False, (0,), (diag,))), _Prepared)
    diag[0, 1] = 1.0e-10
    assert isinstance(_specialize((False, (0,), (diag,))), tuple)
    c = (
        True,
        (1,),
        (
            torch.eye(2, dtype=torch.complex64) * 0.8,
            torch.tensor([[0, 0.6], [0.6, 0]], dtype=torch.complex64),
        ),
    )
    plan = _prepare_noise([c, c, c])
    assert len(plan) == 1 and isinstance(plan[0], _Prepared) and plan[0].kind == "noise"


@pytest.mark.triton
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("n", [2, 6])
def test_prepared_density_kernels_preserve_complex_blocks(n: int) -> None:
    from flagquantum.simulation.density_matrix.dispatch import _local_density_launcher
    from flagquantum.simulation.density_matrix.torch.replay import (
        _Prepared,
        _specialize,
    )

    launch = _local_density_launcher("cuda", "complex64")
    assert launch is not None
    x = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.complex64)
    eye = torch.eye(4, device="cuda", dtype=torch.complex64)
    phase = torch.diag(eye.new_tensor([1, 1j, -1, -1j]))
    cx = eye[[0, 1, 3, 2]]
    cz = eye.clone()
    cz[-1, -1] = -1
    rho = torch.randn(2, 1 << n, 1 << n, dtype=torch.complex64, device="cuda")
    for wires in ((0, n - 1), (n - 1, 0)):
        for kind, ops in [
            ("cx", (cx,)),
            ("cz", (cz,)),
            ("diag", (phase,)),
            ("phase", (phase[:2, :2],)),
            ("noise", (0.8 * eye[:2, :2], 0.6 * x)),
        ]:
            targets = wires if ops[0].shape[0] == 4 else wires[:1]
            entry = _specialize((kind == "noise", targets, ops))
            assert isinstance(entry, _Prepared) and entry.kind == kind
            expected = apply_kraus_density(
                rho.cpu(), tuple(m.cpu() for m in ops), targets, n
            )
            actual = rho.clone()
            result = launch(
                actual, (entry.coefficients,), targets, reuse=True, prepared=kind
            )
            assert result is actual
            torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.triton
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_replay_uniform_density_and_noise_chain() -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import (
        density_matrix_from_ir,
        prepare_density_replay,
    )

    ops = torch.tensor([[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=torch.complex64)
    noise = Instruction("kraus", (1,), matrix=tuple(ops), metadata={"is_channel": True})
    ir = CircuitIR(
        3, tuple(Instruction("h", (q,)) for q in (2, 0, 1)) + (noise, noise, noise)
    )
    plan = prepare_density_replay(ir)
    assert len(plan.steps) == 1
    expected = density_matrix_from_ir(ir, dtype=torch.complex64)
    for _ in range(2):
        torch.testing.assert_close(plan().cpu(), expected)


def test_replay_keeps_low_control_swaps_on_dense_route() -> None:
    from flagquantum.simulation.density_matrix.torch.replay import (
        _Prepared,
        _select_step,
    )

    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    assert isinstance(_select_step((False, (1, 2), (cx,)), 16), _Prepared)
    assert isinstance(_select_step((False, (15, 2), (cx,)), 16), tuple)


@pytest.mark.parametrize("n", [3, 4, 6])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_monomial_tables_match_ordered_density_products(
    n: int, dtype: torch.dtype
) -> None:
    from flagquantum.simulation.density_matrix.torch.monomial import (
        _blocks,
        compile_tables,
    )

    eye = torch.eye(4, dtype=dtype)
    cx = eye[[0, 1, 3, 2]]
    phase = torch.diag(eye.new_tensor([1, 1j, -1, -1j]))
    gates = [
        ((n - 1, 0), cx),
        ((0, 1), phase),
        ((1, 2), cx),
        ((2, 0), phase),
        ((0, n - 1), cx),
    ]
    assert len(_blocks(gates)[0][0]) == min(n, 4)
    tables = compile_tables(gates, n)
    assert len(tables) == 1
    table = tables[0][1]
    assert table.dtype == eye.real.dtype
    index = table[0].long()
    weight = torch.complex(table[1], table[2])
    rho = torch.randn(2, 1 << n, 1 << n, dtype=eye.dtype)
    expected = rho
    for wires, op in gates:
        expected = apply_unitary_density(expected, op, wires, n)
    actual = rho[:, index][:, :, index] * weight[:, None] * weight.conj()[None, :]
    torch.testing.assert_close(actual, expected)
    bad = cx.clone()
    bad[0, 1] = 1e-12
    assert not compile_tables([*gates, ((1, 0), bad)], n)


def test_monomial_involutions_compose_in_pullback_order() -> None:
    from flagquantum.simulation.density_matrix.torch.monomial import _reflections

    permutation = torch.tensor([0, 2, 3, 1, 5, 4, 7, 8, 9, 6])
    a, b = _reflections(permutation)
    for mirror in (a, b):
        assert torch.equal(mirror[mirror], torch.arange(len(mirror)))
    assert torch.equal(a[b], permutation)


@pytest.mark.triton
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ["diagonal", "gather", "swap", "weighted_swap"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_monomial_kernel_on_nonhermitian_batch(kind: str, dtype: torch.dtype) -> None:
    from flagquantum.simulation.density_matrix.dispatch import _local_density_launcher

    launch = _local_density_launcher(
        "cuda", "complex128" if dtype == torch.complex128 else "complex64"
    )
    assert launch is not None
    rho = torch.randn(2, 16, 16, device="cuda", dtype=dtype)
    p = torch.arange(16, device="cuda")
    if kind == "gather":
        p = (p + 5) % 16
    elif kind != "diagonal":
        p = torch.where(p < 8, 7 - p, p)
    phase = torch.exp(1j * torch.arange(16, device="cuda", dtype=rho.real.dtype) * 0.31)
    if kind == "swap":
        phase = torch.ones_like(phase)
    table = torch.stack((p.float(), phase.real, phase.imag))
    expected = rho[:, p][:, :, p] * phase[:, None] * phase.conj()[None, :]
    actual = launch(rho, (table,), (0, 1, 2, 3), reuse=True, prepared=kind)
    torch.testing.assert_close(actual, expected)
    assert (actual is rho) == (kind != "gather")


def test_packed_density_limits() -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import (
        packed_density_from_ir,
        prepare_density_training,
    )

    with pytest.raises(ValueError, match="17 wires"):
        packed_density_from_ir(CircuitIR(18, ()))
    with pytest.raises(ValueError, match="two-wire"):
        packed_density_from_ir(CircuitIR(3, (Instruction("ccx", (0, 1, 2)),)))
    with pytest.raises(ValueError, match="static"):
        packed_density_from_ir(
            CircuitIR(1, (Instruction("reset", (0,), metadata={"is_dynamic": True}),))
        )
    with pytest.raises(ValueError, match="at least one"):
        prepare_density_training(
            CircuitIR(1, ()), parameter_indices=(), loss_fn=lambda t: t.real.sum()
        )


def test_packed_rows_and_diagonal() -> None:
    from flagquantum.simulation.density_matrix import PackedDensity

    a = torch.randn(16, 16, dtype=torch.complex64)
    rho = a + a.mH
    state = PackedDensity(rho[torch.tril_indices(16, 16).unbind()], 4)
    torch.testing.assert_close(state.rows(2, 11), rho[2:11])
    torch.testing.assert_close(state.diagonal(), rho.diagonal().real)
    torch.testing.assert_close(state.to_dense()[0], rho)
    with pytest.raises(ValueError, match="range"):
        state.rows(-1, 3)


@pytest.mark.triton
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("wires", [(0,), (2,), (0, 2), (2, 0), (1, 2)])
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_packed_density_matches_dense(precision: str, wires: tuple[int, ...]) -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import (
        density_matrix_from_ir,
        packed_density_from_ir,
    )

    dtype = getattr(torch, precision)
    torch.manual_seed(913)
    width = 1 << len(wires)
    terms = 4 if width == 2 else 2
    ops = tuple(
        u / terms**0.5
        for u in torch.linalg.qr(torch.randn(terms, width, width, dtype=dtype)).Q
    )
    ir = CircuitIR(
        3,
        (
            Instruction("ry", (2,), params={"theta": 1.2}),
            Instruction("h", (0,)),
            Instruction("rz", (0,), params={"theta": 0.37}),
            Instruction("cx", (2, 1)),
            Instruction("kraus", wires, matrix=ops, metadata={"is_channel": True}),
            Instruction("cx", (0, 2)),
        ),
        dtype=precision,
    )
    packed = packed_density_from_ir(ir)
    expected = density_matrix_from_ir(ir, dtype=dtype)
    assert packed.storage.numel() == 36
    torch.testing.assert_close(
        packed.to_dense().cpu(),
        expected,
        rtol=2e-5 if precision == "complex64" else 1e-12,
        atol=2e-6 if precision == "complex64" else 1e-13,
    )
    torch.testing.assert_close(
        packed.diagonal().sum().cpu(), torch.tensor(1.0, dtype=expected.real.dtype)
    )


@pytest.mark.triton
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fuse", [True, False])
def test_density_training_plan_refreshes_every_angle(fuse: bool) -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import (
        density_matrix_from_ir,
        prepare_density_training,
    )

    ops = torch.tensor([[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=torch.complex64)

    def build(t: torch.Tensor) -> CircuitIR:
        return CircuitIR(
            2,
            (
                Instruction("ry", (0,), params={"theta": t[1]}),
                Instruction("cx", (0, 1)),
                Instruction("rx", (1,), params={"theta": t[2]}),
                Instruction(
                    "kraus", (1,), matrix=tuple(ops), metadata={"is_channel": True}
                ),
                Instruction("rz", (0,), params={"theta": t[0]}),
            ),
        )

    def objective(rho: torch.Tensor) -> torch.Tensor:
        return rho[0, 0, 0].real + rho[0, 0, 3].imag

    plan = prepare_density_training(
        build(torch.zeros(3)), parameter_indices=(4, 0, 2), loss_fn=objective, fuse=fuse
    )
    for scale in (0.5, -1.0, 0.2):
        params = torch.tensor([0.9, 0.7, -0.4], requires_grad=True)
        t = params * scale
        ref = objective(density_matrix_from_ir(build(t), dtype=torch.complex64))
        (grad,) = torch.autograd.grad(ref, t)
        value, g = plan(t.cuda())
        torch.testing.assert_close(value.cpu(), ref)
        torch.testing.assert_close(g.cpu(), grad)
        g.zero_()
    with pytest.raises(ValueError, match="vector"):
        plan(torch.zeros(4, device="cuda"))


@pytest.mark.triton
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("n", [3, 6, 9])
def test_packed_adjoint_matches_dense(n: int) -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import (
        density_matrix_from_ir,
        packed_probabilities,
    )

    def make(t: torch.Tensor) -> CircuitIR:
        channel = torch.tensor(
            [[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=torch.complex64
        )
        return CircuitIR(
            n,
            (
                Instruction("h", (0,)),
                Instruction("rz", (0,), params={"theta": t[1]}),
                Instruction("cx", (0, n - 1)),
                Instruction("rx", (n - 1,), params={"theta": t[0]}),
                Instruction(
                    "kraus",
                    (n - 1,),
                    matrix=tuple(channel),
                    metadata={"is_channel": True},
                ),
                Instruction("ry", (0,), params={"theta": t[2]}),
                Instruction("cx", (n - 1, 1)),
                Instruction("h", (1,)),
            ),
        )

    a = torch.tensor([0.4, 0.7, -0.89], device="cuda", requires_grad=True)
    b = a.detach().cpu().double().requires_grad_()
    p = packed_probabilities(make(b.detach()), a, parameter_indices=(3, 1, 5))
    expected = (
        density_matrix_from_ir(make(b), dtype=torch.complex128)[0].diagonal().real
    )
    weights = torch.linspace(-0.2, 1.5, 1 << n)
    (g,) = torch.autograd.grad((p.square() * weights.cuda()).sum(), a)
    (ref,) = torch.autograd.grad((expected.square() * weights).sum(), b)
    torch.testing.assert_close(p.cpu().double(), expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(g.cpu().double(), ref, atol=2e-6, rtol=2e-5)


@pytest.mark.distributed_cpu
def test_sharded_density_transfer_sectors() -> None:
    from flagquantum.simulation.density_matrix.torch.sharded import (
        _pauli,
        _sectors,
        _transfer,
    )

    basis = _pauli(torch.device("cpu"))
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    bit, transfer = _transfer(cx[None], (0, 4), 5)
    assert bit == 0
    controlled = [
        torch.eye(4, dtype=torch.complex64),
        torch.eye(4, dtype=torch.complex64)[[1, 0, 3, 2]],
    ]
    block = torch.randn(4, 4, dtype=torch.complex64)
    coeff = basis.flatten(1).conj() @ block.flatten() / 4
    for i in range(4):
        actual = torch.einsum("k,kij->ij", transfer[i] @ coeff, basis)
        expected = controlled[i // 2] @ block @ controlled[i % 2].mH
        torch.testing.assert_close(actual, expected)
    r, c = torch.tril_indices(17, 17)
    torch.testing.assert_close(
        _sectors(0, r.numel(), 4, torch.device("cpu")),
        2 * ((r >> 2) & 1) + ((c >> 2) & 1),
    )
    with pytest.raises(ValueError, match="high control"):
        _transfer(cx[None], (4, 0), 5)


def test_probability_replay_requires_angle_slots() -> None:
    from flagquantum.core.ir import CircuitIR
    from flagquantum.simulation.density_matrix import prepare_probability_replay

    with pytest.raises(ValueError, match="at least one rotation"):
        prepare_probability_replay(CircuitIR(3, ()), parameter_indices=())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_dynamic_probability_replay(precision: str) -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import (
        density_matrix_from_ir,
        prepare_probability_replay,
    )

    dtype = torch.float64 if precision == "complex128" else torch.float32
    tol = 2e-12 if dtype == torch.float64 else 2e-6
    noise = torch.tensor(
        [[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=torch.complex128
    )

    def make(t: torch.Tensor) -> CircuitIR:
        return CircuitIR(
            4,
            (
                Instruction("ry", (2,), params={"theta": t[1]}),
                Instruction("rx", (0,), params={"theta": t[0]}),
                Instruction("cx", (2, 0)),
                Instruction(
                    "kraus", (2,), matrix=tuple(noise), metadata={"is_channel": True}
                ),
                Instruction("rz", (0,), params={"theta": t[2]}),
                Instruction("h", (0,)),
            ),
            dtype=precision,
        )

    def loss(p: torch.Tensor) -> torch.Tensor:
        return p[2].square() + p[8] * 0.39

    ir = make(torch.zeros(3))
    slots = (1, 0, 4)
    forward = prepare_probability_replay(ir, parameter_indices=slots)
    train = prepare_probability_replay(ir, parameter_indices=slots, loss_fn=loss)
    for values in ([0.19, -0.73, 1.18], [-0.39, 0.83, -1.29], [0.19, -0.73, 1.18]):
        theta = torch.tensor(values, device="cuda", dtype=dtype)
        ref = theta.cpu().double().requires_grad_()
        p = density_matrix_from_ir(make(ref), dtype=torch.complex128)[0].diagonal().real
        (g,) = torch.autograd.grad(loss(p), ref)
        actual = forward(theta)
        assert isinstance(actual, torch.Tensor) and actual.dtype == dtype
        value, grad = train(theta)
        for a, b in ((actual, p), (value, loss(p)), (grad, g)):
            torch.testing.assert_close(a.cpu().double(), b, rtol=tol, atol=tol)
            a.zero_()
    with pytest.raises(ValueError, match="precision"):
        forward(theta.to(torch.int32))
    with pytest.raises(ValueError, match="detached"):
        train(theta.requires_grad_())
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        pytest.raises(RuntimeError, match="stream"),
    ):
        forward(theta.detach())


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("host", [True, False])
def test_double_density_maps(host: bool) -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import (
        density_matrix_from_ir,
        prepare_density_replay,
    )

    dt = torch.complex128
    k = tuple(torch.tensor([[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=dt))

    def circuit(theta: torch.Tensor) -> CircuitIR:
        return CircuitIR(
            3,
            (
                Instruction("rx", (0,), params={"theta": theta}),
                Instruction(
                    "ry",
                    (2,),
                    params={"theta": torch.tensor(0.64, dtype=torch.float64)},
                ),
                Instruction("cz", (2, 0)),
                Instruction(
                    "rz",
                    (2,),
                    params={"theta": torch.tensor(0.33, dtype=torch.float64)},
                ),
                Instruction("kraus", (0,), matrix=k, metadata={"is_channel": True}),
                Instruction("cx", (0, 1)),
                Instruction("kraus", (2,), matrix=k, metadata={"is_channel": True}),
                Instruction(
                    "ry",
                    (2,),
                    params={"theta": torch.tensor(0.48, dtype=torch.float64)},
                ),
            ),
            dtype="complex128",
        )

    replay = prepare_density_replay(
        circuit(torch.zeros(1)), parameter_indices=(0,), return_cpu=host
    )
    for angle in [0.39, -1.17]:
        t = torch.tensor([angle], dtype=torch.float64)
        ref = density_matrix_from_ir(circuit(t), dtype=dt)
        out = replay(t.cuda())
        assert out.is_cuda != host
        torch.testing.assert_close(out.cpu(), ref, rtol=1e-12, atol=1e-13)
        out.zero_()
    with pytest.raises(ValueError, match="float64"):
        replay(t.float().cuda())


@pytest.mark.parametrize("targets", [(0, 1), (3, 0), (1, 3)])
def test_absorb_dense_inputs(targets: tuple[int, int]) -> None:
    from flagquantum.simulation.density_matrix.torch.replay import _absorb_dense_inputs

    gen = torch.Generator().manual_seed(563)
    rho = torch.randn(3, 16, 16, generator=gen, dtype=torch.complex128)
    ops = [
        (False, (q,), (torch.randn(2, 2, generator=gen, dtype=rho.dtype),))
        for q in range(4)
    ]
    pair = torch.randn(4, 4, generator=gen, dtype=rho.dtype)
    ops.append((False, targets, (pair,)))
    fused = _absorb_dense_inputs(ops)
    assert len(fused) == 3
    expected = rho
    for _, wires, matrices in ops:
        expected = apply_unitary_density(expected, matrices[0], wires, 4)
    actual = rho
    for item in fused:
        assert isinstance(item, tuple)
        actual = apply_unitary_density(actual, item[2][0], item[1], 4)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    blocked = [
        ops[targets[0]],
        (True, (targets[0],), (torch.eye(2, dtype=rho.dtype),)),
        ops[-1],
    ]
    assert len(_absorb_dense_inputs(blocked)) == 3


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fuse", [False, True])
def test_packed_double_cpu_export(fuse: bool) -> None:
    from flagquantum.core.ir import CircuitIR, Instruction
    from flagquantum.simulation.density_matrix import (
        density_matrix_from_ir,
        packed_density_from_ir,
    )

    dtype = torch.complex128
    phase = torch.diag(torch.tensor([1, 1j, -1, 0.6 + 0.8j], dtype=dtype))
    k = tuple(torch.tensor([[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=dtype))
    ir = CircuitIR(
        7,
        tuple(Instruction("h", (i,)) for i in range(7))
        + (
            Instruction("kraus", (6,), matrix=k, metadata={"is_channel": True}),
            Instruction("unitary", (6, 0), matrix=phase),
            Instruction("cz", (2, 5)),
            Instruction("unitary", (0, 3), matrix=phase),
        ),
        dtype="complex128",
    )
    state = packed_density_from_ir(ir, fuse=fuse)
    host = state.to_dense(return_cpu=True)
    assert host.device.type == "cpu"
    expected = density_matrix_from_ir(ir, dtype=dtype)
    torch.testing.assert_close(host, expected, atol=1e-13, rtol=1e-12)
    host.zero_()
    assert state.copy_to_cpu(host) is host
    torch.testing.assert_close(host, expected, atol=1e-13, rtol=1e-12)
    with pytest.raises(ValueError, match="CPU buffer"):
        state.copy_to_cpu(host.mT)
    torch.testing.assert_close(
        state.rows(61, 66).cpu(), expected[0, 61:66], atol=1e-13, rtol=1e-12
    )
