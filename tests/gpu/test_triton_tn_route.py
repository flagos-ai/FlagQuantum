"""Exercise the public explicit route and named-input replay on NVIDIA CUDA."""

import string

import pytest
import torch

import flagquantum as fq

pytestmark = [pytest.mark.gpu, pytest.mark.triton]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_triton_tn_execution_and_gradient() -> None:
    pytest.importorskip("triton")
    c = fq.Circuit(2).ry(0, fq.Parameter("theta")).cx(0, 1)
    options = fq.ExecutionOptions(
        backend="triton",
        method="tensor_network",
        device="cuda:0",
        precision="complex64",
        require_gradients=True,
        allow_backend_fallback=False,
    )
    source = c
    for angle in [0.7, -1.2]:
        theta = torch.tensor(angle, requires_grad=True)
        result = fq.run(
            source, options=options if source is c else None, inputs={"theta": theta}
        )
        source = result.plan
        assert result.runtime["simulation_engine"] == "triton_cuda_tensor_network"
        assert result.runtime["tn_triton_pairs"] == 3
        assert result.runtime["tn_graph_phase"] == "autograd"
        assert result.runtime["tn_native_pairs"] == 0
        state = result.statevector().reshape(-1)
        assert state.is_cuda
        torch.testing.assert_close(state[3].real.cpu(), torch.sin(theta / 2))
        state[3].real.backward()
        torch.testing.assert_close(theta.grad, torch.cos(theta / 2) / 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_wide_bmm_grid_boundary() -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics.complex_bmm import matmul

    # One more column than 65,535 blocks of 32. Check the tail and batch offsets.
    left = torch.tensor([[[1 + 2j]], [[2 - 1j]]], device="cuda", dtype=torch.complex64)
    right = torch.randn((2, 1, 65535 * 32 + 1), device="cuda", dtype=torch.complex64)
    torch.testing.assert_close(
        matmul(left, right, compute_dtype=torch.float32), left * right
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_replay_updates_inputs_preserves_outputs_and_validates() -> None:
    pytest.importorskip("triton")
    from flagquantum.errors import ValidationError
    from flagquantum.runtime.executors.tensor_network.triton_replay import _cache

    _cache.entries.clear()
    c = (
        fq.Circuit(3)
        .ry(0, fq.Parameter("x"))
        .cx(0, 2)
        .rz(2, fq.Parameter("z"))
        .ry(1, fq.Parameter("x"))
    )
    options = fq.ExecutionOptions(
        backend="triton",
        device="cuda:0",
        method="tensor_network",
        precision="complex64",
        require_gradients=False,
    )
    states = []
    expected = []
    plan = c
    for i, (x, z) in enumerate([(0.1, 0.2), (-1.2, 0.5), (0.4, -0.8), (2.1, 0.7)]):
        inputs = {"x": x, "z": z}
        r = fq.run(plan, options=options if not i else None, inputs=inputs)
        plan = r.plan
        if i == 1:
            plan = fq.ExecutionPlan.from_json(plan.to_json())
        assert (
            r.runtime["tn_graph_phase"] == ("warmup", "capture", "replay", "replay")[i]
        )
        assert r.runtime["tn_constants_reused"] == (i >= 2)
        states.append(r.statevector())
        ref = fq.Circuit(3).ry(0, x).cx(0, 2).rz(2, z).ry(1, x)
        expected.append(
            fq.run(
                ref, options=fq.ExecutionOptions(device="cpu", method="statevector")
            ).statevector()
        )
    for state, reference in zip(states, expected, strict=True):
        torch.testing.assert_close(
            state.cpu().flatten(), reference.flatten(), rtol=2e-5, atol=2e-6
        )
    with pytest.raises(ValidationError):
        fq.run(plan, inputs={"x": float("nan"), "z": 0.2})
    with pytest.raises(ValidationError):
        fq.run(plan, inputs={"x": 1.0})
    with torch.cuda.stream(torch.cuda.Stream()):
        other = fq.run(plan, inputs={"x": 0.1, "z": 0.2})
        assert other.runtime["tn_graph_phase"] == "warmup"
        torch.testing.assert_close(
            other.statevector().cpu().flatten(), expected[0].flatten()
        )
    assert (
        fq.run(plan, inputs={"x": 0.4, "z": -0.8}).runtime["tn_graph_phase"] == "replay"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_static_plan_isolation_eviction_and_budget() -> None:
    pytest.importorskip("triton")
    from flagquantum.runtime.executors.tensor_network.triton_replay import _cache

    _cache.entries.clear()
    options = fq.ExecutionOptions(
        backend="triton",
        device="cuda:0",
        method="tensor_network",
        precision="complex64",
        require_gradients=False,
    )
    plans = []
    for angle in (0.5, 1.25, -0.7):
        c = fq.Circuit(2).ry(0, angle).cx(0, 1)
        plan = fq.plan(c, options=options)
        plans.append(plan)
        for phase in ("warmup", "capture", "replay"):
            r = fq.run(plan)
            assert r.runtime["tn_graph_phase"] == phase
            torch.testing.assert_close(
                r.statevector().flatten()[3].real.cpu(),
                torch.sin(torch.tensor(angle / 2)),
            )
    assert len(_cache.entries) == 2
    assert not fq.run(plans[0]).runtime["tn_schedule_hit"]
    from dataclasses import replace

    for _ in range(3):
        r = fq.run(c, options=replace(options, memory_limit_bytes=2**25))
        assert r.runtime["tn_graph_phase"] == "budget"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_capture_refusal_preserves_eager_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("triton")
    from flagquantum.runtime.executors.tensor_network import triton_replay

    triton_replay._cache.entries.clear()
    options = fq.ExecutionOptions(
        backend="triton",
        device="cuda:0",
        method="tensor_network",
        precision="complex64",
        require_gradients=False,
    )
    plan = fq.plan(fq.Circuit(2).h(0).cx(0, 1), options=options)
    reference = fq.run(plan).statevector()
    monkeypatch.setattr(
        triton_replay, "capture_cuda_graph", lambda *args, **kwargs: None
    )
    for _ in range(2):
        result = fq.run(plan)
        assert result.runtime["tn_graph_phase"] == "declined"
        assert result.runtime["tn_schedule_hit"]
        torch.testing.assert_close(result.statevector(), reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("m", "k", "n"),
    [
        (4, 4, 65539),
        (65539, 4, 4),
        (8, 8, 32769),
        (2, 2, 131073),
        (65536, 4, 4),
        (4, 4, 65536),
        (32768, 8, 8),
        (8, 32, 32768),
        (16384, 16, 16),
        (16, 4, 16384),
        (8192, 32, 32),
        (512, 4, 512),
        (1024, 8, 256),
        (4096, 16, 64),
        (515, 8, 517),
        (511, 4, 1027),
        (1025, 2, 259),
    ],
)
def test_narrow_pair_strides_and_tail(m: int, k: int, n: int) -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics.complex_bmm import tn_matmul

    a = torch.randn(1, k, m, device="cuda", dtype=torch.complex64).transpose(1, 2)
    b = torch.randn(1, n, k, device="cuda", dtype=torch.complex64).transpose(1, 2)
    actual = tn_matmul(a, b)
    expected = torch.bmm(a, b)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_direct_narrow_layout_product_does_not_materialize(dtype, monkeypatch) -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.tensor_network.triton import execution

    rng = torch.Generator(device="cuda").manual_seed(907)
    # Merging the two row axes requires a copy: their physical strides are not
    # in the logical row-major order.
    left = torch.randn(2, 4, 2, dtype=dtype, device="cuda", generator=rng).permute(
        2, 1, 0
    )
    right = torch.randn(2, 2, dtype=dtype, device="cuda", generator=rng)
    layout = (
        (0, 1, 2),
        (0, 1),
        (1, 8, 2),
        (2, 4, 2),
        (0, 1, 2),
        ((), (2, 4), (2,), (2,)),
    )
    monkeypatch.setattr(
        execution,
        "_group_axes",
        lambda *args: pytest.fail("layout product materialized an operand"),
    )

    actual = execution._pair(left, right, layout)
    reference = torch.bmm(left.reshape(1, 8, 2), right[None])[0].reshape(2, 4, 2)
    tolerance = 2e-5 if dtype == torch.complex64 else 2e-12
    torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_direct_wide_narrow_layout_product_is_targeted(monkeypatch) -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.real_imag import (
        _canonical_bmm_layout,
        _canonical_layout_requires_materialization,
        _group_axes,
    )
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm
    from flagquantum.simulation.tensor_network.triton import execution

    def make_operands(dtype, reduction):
        generator = torch.Generator(device="cuda").manual_seed(917)
        left = torch.randn(
            2, reduction, 2, dtype=dtype, device="cuda", generator=generator
        ).permute(0, 2, 1)
        right = torch.randn(
            reduction, 128, dtype=dtype, device="cuda", generator=generator
        )
        layout = _canonical_bmm_layout("abc,cd->abd", left, right)
        assert layout is not None
        assert _canonical_layout_requires_materialization(left, right, layout)
        return left, right, layout

    left, right, layout = make_operands(torch.complex128, 2)
    left_permutation, right_permutation, _, shape, order, _ = layout
    expected = (
        torch.bmm(
            _group_axes(left, left_permutation, (1, 4, 2)),
            _group_axes(right, right_permutation, (1, 2, 128)),
        )
        .reshape(shape)
        .permute(order)
    )
    calls = []
    original = complex_bmm._narrow_layout_product

    class KernelSpy:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid[0], args[10], kwargs["num_warps"]))
                return original[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(complex_bmm, "_narrow_layout_product", KernelSpy())
    monkeypatch.setattr(
        execution,
        "_group_axes",
        lambda *args: pytest.fail("wide narrow product materialized an operand"),
    )

    actual = execution._pair(left, right, layout)

    assert calls == [(2, 256, 4)]
    assert actual.stride() == expected.stride()
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("dtype", "reduction"),
    [(torch.complex64, 2), (torch.complex128, 4)],
)
def test_wide_narrow_layout_product_leaves_unmeasured_shapes_to_existing_route(
    dtype, reduction
) -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.real_imag import _canonical_bmm_layout
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm
    from flagquantum.simulation.tensor_network.triton import execution

    left = torch.randn(2, reduction, 2, dtype=dtype, device="cuda").permute(0, 2, 1)
    right = torch.randn(reduction, 128, dtype=dtype, device="cuda")
    layout = _canonical_bmm_layout("abc,cd->abd", left, right)
    assert layout is not None
    descriptors = execution._pair_layout_descriptors(left, right, layout)
    assert descriptors is not None

    assert complex_bmm.tn_matmul_layout(left, right, layout, descriptors) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_direct_tall_narrow_layout_product_handles_long_reduction(
    dtype, monkeypatch
) -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.tensor_network.triton import execution

    dim = 1024
    rng = torch.Generator(device="cuda").manual_seed(911)
    left = torch.randn(32, 32, dim, dtype=dtype, device="cuda", generator=rng).permute(
        1, 0, 2
    )
    right = torch.randn(dim, 1, dtype=dtype, device="cuda", generator=rng)
    layout = (
        (0, 1, 2),
        (0, 1),
        (1, dim, 1),
        (32, 32, 1),
        (0, 1, 2),
        ((), (32, 32), (dim,), (1,)),
    )
    monkeypatch.setattr(
        execution,
        "_group_axes",
        lambda *args: pytest.fail("layout product materialized an operand"),
    )

    actual = execution._pair(left, right, layout)
    reference = torch.bmm(left.reshape(1, dim, dim), right[None])[0]
    reference = reference.reshape(32, 32, 1)
    tolerance = 3e-5 if dtype == torch.complex64 else 2e-12
    torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fp64_three_m_layout_product_materializes_before_contraction(
    monkeypatch,
) -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.tensor_network.triton import execution

    dim = 1024
    rng = torch.Generator(device="cuda").manual_seed(919)
    left = torch.randn(
        1, 32, 32, dim, dtype=torch.complex128, device="cuda", generator=rng
    ).permute(0, 2, 1, 3)
    right = torch.randn(
        1, dim, dim, dtype=torch.complex128, device="cuda", generator=rng
    )
    layout = (
        (0, 1, 2, 3),
        (0, 1, 2),
        (1, dim, dim),
        (1, 32, 32, dim),
        (0, 1, 2, 3),
        ((1,), (32, 32), (dim,), (dim,)),
    )
    original = execution._group_axes
    groups = []

    def record(*args):
        groups.append(args)
        return original(*args)

    monkeypatch.setattr(execution, "_group_axes", record)

    actual = execution._pair(left, right, layout)
    assert len(groups) == 2
    reference = torch.bmm(left.reshape(1, dim, dim), right).reshape(1, 32, 32, dim)
    torch.testing.assert_close(actual, reference, rtol=2e-12, atol=2e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize(
    ("m", "k", "n", "strided"),
    [
        (1, 512, 1, False),
        (7, 1024, 5, False),
        (8, 8192, 8, False),
        (3, 2048, 5, True),
    ],
)
def test_split_dot_narrow_products_route_and_match(
    m, k, n, strided, dtype, monkeypatch
):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm as kernel

    rng = torch.Generator(device="cuda").manual_seed(881)
    if strided:
        left_storage = torch.randn(
            1, k, m + 2, dtype=dtype, device="cuda", generator=rng
        )
        right_storage = torch.randn(
            1, n + 2, k, dtype=dtype, device="cuda", generator=rng
        )
        a = left_storage[:, :, :m].transpose(1, 2)
        b = right_storage[:, :n, :].transpose(1, 2)
        assert not a.is_contiguous() and not b.is_contiguous()
    else:
        a = torch.randn(1, m, k, dtype=dtype, device="cuda", generator=rng)
        b = torch.randn(1, k, n, dtype=dtype, device="cuda", generator=rng)

    expected = torch.bmm(a.to(torch.complex128), b.to(torch.complex128)).to(dtype)
    original = kernel._split_dot_product
    calls = []

    def record(left, right, out, blocks):
        calls.append(blocks)
        return original(left, right, out, blocks)

    monkeypatch.setattr(kernel, "_split_dot_product", record)
    monkeypatch.setattr(
        kernel,
        "_apply_fused_bmm",
        lambda *args: pytest.fail("missed split-dot product"),
    )
    monkeypatch.setattr(
        kernel,
        "matmul",
        lambda *args, **kwargs: pytest.fail("missed split-dot product"),
    )
    actual = kernel.tn_matmul(a, b)

    assert calls == [min(128, (k + 511) // 512)]
    tol = 2e-5 if dtype == torch.complex64 else 2e-12
    torch.testing.assert_close(actual, expected, atol=tol / 10, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize(
    ("m", "n", "strided", "block", "fixed"),
    [
        (256, 4096, False, 256, 1),
        (32, 512, False, 256, 1),
        (17, 1031, True, 256, 1),
        (4, 8, False, 32, 0),
    ],
)
def test_wide_outer_products_route_to_narrow_product(
    m, n, strided, block, fixed, dtype, monkeypatch
) -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm as kernel

    rng = torch.Generator(device="cuda").manual_seed(953)
    if strided:
        left_storage = torch.randn(1, m, 5, dtype=dtype, device="cuda", generator=rng)
        right_storage = torch.randn(
            1, 3, n * 3, dtype=dtype, device="cuda", generator=rng
        )
        a = left_storage[:, :, :1]
        b = right_storage[:, :1, ::3]
        assert not a.is_contiguous() and not b.is_contiguous()
    else:
        a = torch.randn(1, m, 1, dtype=dtype, device="cuda", generator=rng)
        b = torch.randn(1, 1, n, dtype=dtype, device="cuda", generator=rng)

    expected = torch.bmm(a.to(torch.complex128), b.to(torch.complex128)).to(dtype)
    original = kernel._narrow_product
    calls = []

    class RecordNarrow:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, args[-2], args[-1], kwargs))
                return original[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(kernel, "_narrow_product", RecordNarrow())
    monkeypatch.setattr(
        kernel,
        "_apply_fused_bmm",
        lambda *args: pytest.fail("missed narrow outer product"),
    )
    monkeypatch.setattr(
        kernel,
        "matmul",
        lambda *args, **kwargs: pytest.fail("missed narrow outer product"),
    )
    actual = kernel.tn_matmul(a, b)

    assert len(calls) == 1
    grid, seen_block, seen_fixed, launch_kwargs = calls[0]
    assert grid == ((m * n + block - 1) // block,)
    assert (seen_block, seen_fixed) == (block, fixed)
    if fixed:
        assert launch_kwargs == {"num_warps": 8, "num_stages": 1}
    tol = 2e-5 if dtype == torch.complex64 else 2e-12
    torch.testing.assert_close(actual, expected, atol=tol / 10, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_split_dot_product_replays_in_cuda_graph() -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics.complex_bmm import tn_matmul

    rng = torch.Generator(device="cuda").manual_seed(887)
    left = torch.randn(
        1, 1, 16384, dtype=torch.complex128, device="cuda", generator=rng
    )
    right = torch.randn(
        1, 16384, 1, dtype=torch.complex128, device="cuda", generator=rng
    )
    tn_matmul(left, right)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = tn_matmul(left, right)
    graph.replay()
    torch.testing.assert_close(captured, torch.bmm(left, right), rtol=2e-12, atol=2e-12)

    left.normal_(generator=rng)
    right.normal_(generator=rng)
    graph.replay()
    torch.testing.assert_close(captured, torch.bmm(left, right), rtol=2e-12, atol=2e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_rotation_replay_and_gradients_against_cpu() -> None:
    pytest.importorskip("triton")
    from flagquantum.runtime.executors.tensor_network.triton_replay import _cache

    _cache.entries.clear()

    def build(p):
        return (
            fq.Circuit(4)
            .rx(0, p[0])
            .ry(1, p[1])
            .cx(0, 2)
            .rz(2, p[2])
            .rx(3, p[3])
            .ry(2, p[4])
            .cx(1, 3)
            .rz(1, p[1])
            .ry(3, p[5])
        )

    for train in (True, False):
        c = build([fq.Parameter(f"p{i}") for i in range(6)])
        opts = fq.ExecutionOptions(
            backend="triton",
            device="cuda:0",
            method="tensor_network",
            precision="complex64",
            require_gradients=train,
        )
        plan = None
        for step in range(4):
            x = torch.linspace(-0.9, 0.7, 6).add_(step * 0.18).requires_grad_(train)
            y = x.detach().clone().requires_grad_(train)
            values = {f"p{i}": v for i, v in enumerate(x.unbind())}
            actual = fq.run(
                c if plan is None else plan,
                options=opts if plan is None else None,
                inputs=values,
            )
            plan = actual.plan
            a = actual.statevector().flatten().cpu()
            b = (
                fq.run(
                    build(y),
                    options=fq.ExecutionOptions(
                        backend="pytorch",
                        device="cpu",
                        method="statevector",
                        require_gradients=train,
                    ),
                )
                .statevector()
                .flatten()
            )
            torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-6)
            if step >= 2:
                assert actual.runtime["tn_batched_rotations"] == 7
            if train:
                w = torch.linspace(-1.0, 1.0, 16)
                torch.testing.assert_close(
                    torch.autograd.grad((w * (a.real + a.imag)).sum(), x)[0],
                    torch.autograd.grad((w * (b.real + b.imag)).sum(), y)[0],
                    atol=4e-6,
                    rtol=4e-5,
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_direct_replay_validates_without_materializing(monkeypatch) -> None:
    from flagquantum.errors import CapabilityError, ValidationError
    from flagquantum.runtime._runtime_inputs import RotationInputs
    from flagquantum.runtime.executors.tensor_network.triton_replay import _cache

    _cache.entries.clear()
    x, y = fq.Parameter("x"), fq.Parameter("y")
    circuit = fq.Circuit(2).rx(0, x).cx(0, 1).rz(1, y).ry(1, x).rx(0, y)
    opts = fq.ExecutionOptions(
        backend="triton",
        device="cuda:0",
        method="tensor_network",
        precision="complex64",
        require_gradients=False,
    )
    values = {"x": 0.75, "y": -0.25}
    first = fq.run(circuit, inputs=values, options=opts)
    plan = first.plan
    second = fq.run(plan, inputs={"y": 0.5, "x": 0.125})
    assert second.runtime["tn_graph_phase"] == "capture"
    with monkeypatch.context() as patch:
        patch.setattr(
            RotationInputs,
            "materialize",
            lambda *args: pytest.fail("rebuilt instructions on replay"),
        )
        for bad in (
            {"x": 0.25},
            dict(values, z=0.0),
            dict(values, x=float("nan")),
            dict(values, x=1e100),
            dict(values, x=torch.tensor(0.75, dtype=torch.float64)),
        ):
            with pytest.raises(ValidationError):
                fq.run(plan, inputs=bad)
        with pytest.raises(CapabilityError):
            fq.run(plan, inputs=dict(values, x=torch.tensor(0.75, requires_grad=True)))
        actual = fq.run(plan, inputs=values)
        assert actual.runtime["tn_graph_phase"] == "replay"
        torch.testing.assert_close(actual.statevector(), first.statevector())
        assert not torch.allclose(actual.statevector(), second.statevector())
    _cache.entries.clear()
    cold = fq.run(plan, inputs=values)
    assert cold.runtime["tn_graph_phase"] == "warmup"
    torch.testing.assert_close(cold.statevector(), first.statevector())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("m", "n", "k", "offset"),
    [(512, 512, 64, 0), (8192, 512, 128, 0), (1024, 256, 256, 1)],
)
def test_packed_complex_product(m, n, k, offset, monkeypatch):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm as kernel

    rng = torch.Generator(device="cuda").manual_seed(732)

    def operand(h, w):
        return torch.randn(
            h * w + offset, dtype=torch.complex64, device="cuda", generator=rng
        )[offset:].view(1, h, w)

    a, b = operand(m, k), operand(k, n)
    monkeypatch.setattr(
        kernel, "matmul", lambda *a, **kw: pytest.fail("missed packed product")
    )
    actual = kernel.tn_matmul(a, b)
    reference = torch.bmm(a.cdouble(), b.cdouble())
    assert actual.dtype == torch.complex64
    assert float((actual - reference).norm() / reference.norm()) < 1e-6
    torch.testing.assert_close(actual.cdouble(), reference, atol=1e-4, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("dim", "expected_tile"),
    [
        (64, (16, 16, 16, 4, 3)),
        (256, (16, 16, 16, 4, 3)),
    ],
)
def test_packed_complex128_product_routes_by_tile(dim, expected_tile, monkeypatch):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm as kernel

    rng = torch.Generator(device="cuda").manual_seed(977)
    a = torch.randn(1, dim, dim, dtype=torch.complex128, device="cuda", generator=rng)
    b = torch.randn(1, dim, dim, dtype=torch.complex128, device="cuda", generator=rng)
    reference = torch.bmm(a, b)
    selected = []
    original = kernel._packed_complex_tile

    def record(rows, cols, reduction, dtype):
        result = original(rows, cols, reduction, dtype)
        selected.append(result)
        return result

    monkeypatch.setattr(kernel, "_packed_complex_tile", record)
    monkeypatch.setattr(
        kernel,
        "_apply_fused_bmm",
        lambda *args: pytest.fail("missed packed complex128 product"),
    )
    actual = kernel.tn_matmul(a, b)

    assert selected == [expected_tile]
    assert actual.dtype == torch.complex128
    assert float((actual - reference).norm() / reference.norm()) < 1e-12
    torch.testing.assert_close(actual, reference, rtol=2e-12, atol=2e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("dim", "expected_tile"),
    [
        (512, (16, 32, 16, 4, 3, 4)),
    ],
)
def test_four_dot_complex128_product_routes_by_tile(dim, expected_tile, monkeypatch):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm as kernel

    rng = torch.Generator(device="cuda").manual_seed(983)
    a = torch.randn(1, dim, dim, dtype=torch.complex128, device="cuda", generator=rng)
    b = torch.randn(1, dim, dim, dtype=torch.complex128, device="cuda", generator=rng)
    reference = torch.bmm(a, b)
    selected = []
    original = kernel._four_dot_complex128_tile

    def record(rows, cols, reduction, dtype):
        result = original(rows, cols, reduction, dtype)
        selected.append(result)
        return result

    monkeypatch.setattr(kernel, "_four_dot_complex128_tile", record)
    monkeypatch.setattr(
        kernel,
        "_apply_fused_bmm",
        lambda *args: pytest.fail("missed four-dot complex128 product"),
    )
    actual = kernel.tn_matmul(a, b)

    assert selected == [expected_tile]
    assert actual.dtype == torch.complex128
    assert float((actual - reference).norm() / reference.norm()) < 1e-12
    torch.testing.assert_close(actual, reference, rtol=2e-12, atol=2e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("dim", "expected_tile"),
    [
        (768, (32, 64, 16, 4, 3)),
        (1024, (32, 64, 16, 4, 3)),
    ],
)
def test_three_m_complex128_product_routes_by_tile(dim, expected_tile, monkeypatch):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm as kernel

    rng = torch.Generator(device="cuda").manual_seed(991)
    a = torch.randn(1, dim, dim, dtype=torch.complex128, device="cuda", generator=rng)
    b = torch.randn(1, dim, dim, dtype=torch.complex128, device="cuda", generator=rng)
    reference = torch.bmm(a, b)
    selected = []
    original = kernel._three_m_complex128_tile

    def record(rows, cols, reduction, dtype):
        result = original(rows, cols, reduction, dtype)
        selected.append(result)
        return result

    monkeypatch.setattr(kernel, "_three_m_complex128_tile", record)
    monkeypatch.setattr(
        kernel,
        "_apply_fused_bmm",
        lambda *args: pytest.fail("missed three-m complex128 product"),
    )
    actual = kernel.tn_matmul(a, b)

    assert selected == [expected_tile]
    assert actual.dtype == torch.complex128
    assert float((actual - reference).norm() / reference.norm()) < 1e-12
    torch.testing.assert_close(actual, reference, rtol=2e-12, atol=2e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("shape", "expected_tile"),
    [
        ((64, 4096, 4096), (16, 32, 16, 4, 3)),
        ((64, 16384, 1024), (32, 64, 16, 4, 3)),
        ((128, 4096, 1024), (64, 16, 16, 4, 3)),
    ],
)
def test_three_m_complex128_tall_skinny_products_route_by_tile(
    shape, expected_tile, monkeypatch
):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm as kernel

    rows, cols, reduction = shape
    rng = torch.Generator(device="cuda").manual_seed(1013)
    left = torch.randn(
        1,
        rows,
        reduction,
        dtype=torch.complex128,
        device="cuda",
        generator=rng,
    )
    right = torch.randn(
        1,
        reduction,
        cols,
        dtype=torch.complex128,
        device="cuda",
        generator=rng,
    )
    reference = torch.bmm(left, right)
    selected = []
    original = kernel._three_m_complex128_tile

    def record(rows, cols, reduction, dtype):
        result = original(rows, cols, reduction, dtype)
        selected.append(result)
        return result

    monkeypatch.setattr(kernel, "_three_m_complex128_tile", record)
    monkeypatch.setattr(
        kernel,
        "_apply_fused_bmm",
        lambda *args: pytest.fail("missed tall-skinny three-m product"),
    )
    actual = kernel.tn_matmul(left, right)

    assert selected == [expected_tile]
    assert actual.dtype == torch.complex128
    assert float((actual - reference).norm() / reference.norm()) < 1e-12
    torch.testing.assert_close(actual, reference, rtol=2e-12, atol=2e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_three_m_complex128_keeps_imag_dominant_precision(monkeypatch):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm as kernel

    dim = 768
    rng = torch.Generator(device="cuda").manual_seed(997)

    def randn(scale: float) -> torch.Tensor:
        return (
            torch.randn(1, dim, dim, dtype=torch.float64, device="cuda", generator=rng)
            * scale
        )

    a = torch.complex(randn(1e-8), randn(1.0))
    b = torch.complex(randn(1e-8), randn(1.0))
    reference = torch.bmm(a, b)
    actual = kernel.tn_matmul(a, b)
    difference = actual - reference
    assert float(torch.linalg.vector_norm(torch.view_as_real(difference)[..., 0])) < (
        1e-12 * float(torch.linalg.vector_norm(torch.view_as_real(reference)[..., 0]))
    )
    assert float(torch.linalg.vector_norm(torch.view_as_real(difference)[..., 1])) < (
        1e-12 * float(torch.linalg.vector_norm(torch.view_as_real(reference)[..., 1]))
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_grouped_three_m_matches_separate_complex128_products() -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics import (
        complex_bmm,
        complex_bmm_three_m,
    )

    matrices = 3
    dim = 768
    rng = torch.Generator(device="cuda").manual_seed(1009)
    left = torch.randn(
        (matrices, dim, dim),
        dtype=torch.complex128,
        device="cuda",
        generator=rng,
    )
    right = torch.randn(
        (matrices, dim, dim),
        dtype=torch.complex128,
        device="cuda",
        generator=rng,
    )
    separate = torch.empty_like(left)
    grouped = torch.empty_like(left)

    for index in range(matrices):
        complex_bmm._launch_three_m_complex_contiguous(
            left[index],
            right[index],
            separate[index],
            dim,
            dim,
            dim,
        )
    complex_bmm_three_m._launch_three_m_grouped_complex128(left, right, grouped, dim)
    torch.cuda.synchronize()

    assert torch.equal(grouped, separate)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ["strided", "tail", "autograd", "batch"])
def test_packed_product_fallback(kind, monkeypatch):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm as kernel

    m = 513 if kind == "tail" else 512
    batch = 2 if kind == "batch" else 1
    a = torch.randn(
        batch,
        m,
        128,
        dtype=torch.complex64,
        device="cuda",
        requires_grad=kind == "autograd",
    )
    b = torch.randn(batch, 128, 512, dtype=torch.complex64, device="cuda")
    if kind == "strided":
        b = b.transpose(1, 2).contiguous().transpose(1, 2)
    monkeypatch.setattr(kernel, "_packed_complex_product", None)
    out = kernel.tn_matmul(a, b)
    ref = torch.bmm(a.cdouble(), b.cdouble())
    assert float((out.detach() - ref.detach()).norm() / ref.detach().norm()) < 1e-6
    if kind == "autograd":
        grad = torch.randn_like(out)
        actual = torch.autograd.grad(out, a, grad)[0]
        expected = torch.autograd.grad(ref, a, grad.cdouble())[0]
        assert float((actual - expected).norm() / expected.norm()) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("train", [False, True])
def test_tn_fp64_named_roundtrip(train):
    from flagquantum.errors import ValidationError
    from flagquantum.runtime.executors.tensor_network.triton_replay import _cache

    _cache.entries.clear()

    def build(theta):
        return (
            fq.Circuit(2, dtype=torch.complex128)
            .ry(0, theta)
            .cx(0, 1)
            .rz(1, theta)
            .rx(0, theta)
            .ry(1, theta)
        )

    opts = fq.ExecutionOptions(
        backend="triton",
        method="tensor_network",
        device="cuda:0",
        precision="complex128",
        require_gradients=train,
        allow_backend_fallback=False,
    )
    first = fq.run(build(fq.Parameter("theta")), options=opts, inputs={"theta": 0.4})
    assert first.plan.state_bytes == (256 if train else 64)
    plan = fq.ExecutionPlan.from_json(first.plan.to_json())
    with pytest.raises(ValidationError):
        fq.run(plan, inputs={"theta": torch.tensor(0.4, dtype=torch.float32)})
    for step in range(3):
        x = torch.tensor(
            0.4 + (step + 1) * 2**-34, dtype=torch.float64, requires_grad=train
        )
        y = x.detach().clone().requires_grad_(train)
        actual = fq.run(plan, inputs={"theta": x})
        reference = fq.run(
            build(y),
            options=fq.ExecutionOptions(
                backend="pytorch",
                method="statevector",
                device="cpu",
                precision="complex128",
                require_gradients=train,
            ),
        )
        a, b = actual.statevector().cpu(), reference.statevector()
        assert (
            a.dtype == torch.complex128
            and actual.runtime["tn_compute_precision"] == "float64"
        )
        assert actual.runtime["tn_native_pairs"] == 0
        torch.testing.assert_close(a, b, rtol=2e-13, atol=2e-14)
        if train:
            torch.testing.assert_close(
                torch.autograd.grad(a.real.sum(), x)[0],
                torch.autograd.grad(b.real.sum(), y)[0],
                rtol=2e-13,
                atol=2e-14,
            )
        elif step == 2:
            assert actual.runtime["tn_graph_phase"] == "replay"
            assert actual.runtime["tn_batched_rotations"] == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tn_fp64_batch_and_adjoint(monkeypatch):
    from flagquantum.simulation.kernels.triton.numerics.complex_bmm import tn_matmul

    a = torch.randn(
        2, 13, 65, device="cuda", dtype=torch.complex128, requires_grad=True
    )
    b = (
        torch.randn(2, 19, 65, device="cuda", dtype=torch.complex128)
        .transpose(1, 2)
        .requires_grad_()
    )
    expected = torch.bmm(a, b)
    seed = torch.randn_like(expected)
    ref = torch.autograd.grad(expected, (a, b), seed)
    monkeypatch.setattr(
        torch, "bmm", lambda *args: pytest.fail("unexpected native BMM")
    )
    out = tn_matmul(a, b)
    torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)
    for got, want in zip(torch.autograd.grad(out, (a, b), seed), ref, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("m", "k", "n"), [(2, 2, 131073), (32768, 8, 8), (512, 128, 512), (512, 256, 512)]
)
def test_double_inference_products(m, k, n):
    from flagquantum.simulation.kernels.triton.numerics.complex_bmm import tn_matmul

    rng = torch.Generator(device="cuda").manual_seed(181)
    a = torch.randn(1, m, k, device="cuda", dtype=torch.complex128, generator=rng)
    b = torch.randn(1, k, n, device="cuda", dtype=torch.complex128, generator=rng)
    torch.testing.assert_close(tn_matmul(a, b), torch.bmm(a, b), rtol=2e-12, atol=2e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_direct_layout_pair_avoids_high_rank_materialization(dtype, monkeypatch):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.real_imag import (
        _canonical_bmm_layout,
        _canonical_layout_requires_materialization,
        _group_axes,
    )
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm
    from flagquantum.simulation.tensor_network.triton import execution

    labels = iter(string.ascii_letters)
    row_labels = [next(labels) for _ in range(16)]
    singleton_labels = [next(labels) for _ in range(9)]
    column_label = next(labels)
    reduced_label = next(labels)
    left_labels = reduced_label + "".join(list(reversed(row_labels)) + singleton_labels)
    right_labels = reduced_label + column_label
    output_labels = "".join(row_labels + singleton_labels) + column_label
    equation = f"{left_labels},{right_labels}->{output_labels}"
    left_shape = (4,) + (2,) * 16 + (1,) * 9
    right_shape = (4, 4)

    # Both the 26-dimensional left operand and its gaps exercise address
    # decoding that cannot rely on a contiguous canonical reshape.
    generator = torch.Generator(device="cuda").manual_seed(2718)
    contiguous_strides = [1] * len(left_shape)
    for axis in range(len(left_shape) - 2, -1, -1):
        contiguous_strides[axis] = contiguous_strides[axis + 1] * left_shape[axis + 1]
    storage = torch.randn(
        2 * left_shape[0] * 2**16 + 7,
        device="cuda",
        dtype=dtype,
        generator=generator,
    )
    left = torch.as_strided(
        storage,
        size=left_shape,
        stride=tuple(2 * stride for stride in contiguous_strides),
        storage_offset=3,
    )
    right = torch.randn(right_shape, device="cuda", dtype=dtype, generator=generator)
    layout = _canonical_bmm_layout(equation, left, right)
    assert layout is not None
    assert _canonical_layout_requires_materialization(left, right, layout)

    left_permutation, right_permutation, (_, rows, columns), shape, order, _ = layout
    a = _group_axes(left, left_permutation, (1, rows, 4))
    b = _group_axes(right, right_permutation, (1, 4, columns))
    expected = torch.bmm(a, b).reshape(shape).permute(order)

    calls = []
    direct = complex_bmm.tn_matmul_layout
    kernel_calls = {"pair_fma": 0, "legacy": 0}
    original_pair_fma = complex_bmm._interleaved_layout_product_pair_fma
    original_legacy = complex_bmm._interleaved_layout_product

    class KernelSpy:
        def __init__(self, kernel, name):
            self.kernel = kernel
            self.name = name

        def __getitem__(self, grid):
            kernel_calls[self.name] += 1
            return self.kernel[grid]

    def record(*args):
        calls.append(True)
        return direct(*args)

    monkeypatch.setattr(complex_bmm, "tn_matmul_layout", record)
    monkeypatch.setattr(
        complex_bmm,
        "_interleaved_layout_product_pair_fma",
        KernelSpy(original_pair_fma, "pair_fma"),
    )
    monkeypatch.setattr(
        complex_bmm,
        "_interleaved_layout_product",
        KernelSpy(original_legacy, "legacy"),
    )
    monkeypatch.setattr(
        execution,
        "_group_axes",
        lambda *args: pytest.fail("materialized a direct-layout operand"),
    )
    actual = execution._pair(left, right, layout)
    assert calls == [True]
    assert kernel_calls == {"pair_fma": 0, "legacy": 1}
    assert actual.stride() == expected.stride()
    tol = 2e-4 if dtype == torch.complex64 else 2e-10
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol / 10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_direct_layout_fp32_pair_fma_used_for_measured_tile(dtype, monkeypatch):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.real_imag import (
        _canonical_bmm_layout,
        _canonical_layout_requires_materialization,
        _group_axes,
    )
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm
    from flagquantum.simulation.tensor_network.triton import execution

    labels = iter(string.ascii_letters)
    row_labels = [next(labels) for _ in range(3)]
    reduction_labels = [next(labels) for _ in range(3)]
    column_labels = [next(labels) for _ in range(17)]
    left_labels = "".join(row_labels + reduction_labels)
    right_labels = "".join(reduction_labels + column_labels)
    output_labels = "".join(row_labels + column_labels)
    equation = f"{left_labels},{right_labels}->{output_labels}"
    left_shape = (2,) * 6
    right_shape = (2,) * 20

    generator = torch.Generator(device="cuda").manual_seed(3141)
    left = torch.randn(left_shape, device="cuda", dtype=dtype, generator=generator)
    right_storage = torch.randn(
        right_shape, device="cuda", dtype=dtype, generator=generator
    )
    right = right_storage.permute((1, 0, *range(2, len(right_shape))))
    layout = _canonical_bmm_layout(equation, left, right)
    assert layout is not None
    assert _canonical_layout_requires_materialization(left, right, layout)

    left_permutation, right_permutation, (_, rows, columns), shape, order, _ = layout
    assert (rows, columns) == (8, 2**17)
    a = _group_axes(left, left_permutation, (1, rows, 8))
    b = _group_axes(right, right_permutation, (1, 8, columns))
    expected = torch.bmm(a, b).reshape(shape).permute(order)

    kernel_calls = {"pair_fma": 0, "legacy": 0, "fp64_gluon": 0}
    original_pair_fma = complex_bmm._interleaved_layout_product_pair_fma
    original_legacy = complex_bmm._interleaved_layout_product
    original_fp64_gluon = complex_bmm._FP64_GLUON_LAYOUT_PRODUCT

    class KernelSpy:
        def __init__(self, kernel, name):
            self.kernel = kernel
            self.name = name

        def __getitem__(self, grid):
            kernel_calls[self.name] += 1
            return self.kernel[grid]

    monkeypatch.setattr(
        complex_bmm,
        "_interleaved_layout_product_pair_fma",
        KernelSpy(original_pair_fma, "pair_fma"),
    )
    monkeypatch.setattr(
        complex_bmm,
        "_interleaved_layout_product",
        KernelSpy(original_legacy, "legacy"),
    )
    if original_fp64_gluon is not None:
        monkeypatch.setattr(
            complex_bmm,
            "_FP64_GLUON_LAYOUT_PRODUCT",
            KernelSpy(original_fp64_gluon, "fp64_gluon"),
        )
    actual = execution._pair(left, right, layout)
    if dtype == torch.complex64:
        expected_kernel_calls = {"pair_fma": 1, "legacy": 0, "fp64_gluon": 0}
    elif original_fp64_gluon is not None:
        expected_kernel_calls = {"pair_fma": 0, "legacy": 0, "fp64_gluon": 1}
    else:
        expected_kernel_calls = {"pair_fma": 0, "legacy": 1, "fp64_gluon": 0}
    assert kernel_calls == expected_kernel_calls
    assert actual.stride() == expected.stride()
    tol = 2e-4 if dtype == torch.complex64 else 2e-10
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol / 10)


def test_wide_complex128_tile_is_limited_to_large_short_products() -> None:
    from flagquantum.simulation.kernels.triton.numerics.complex_bmm import (
        _wide_complex128_tile,
    )

    assert _wide_complex128_tile(2**18, 256, 8, torch.complex128) == (4, 128, 1, 1)
    assert _wide_complex128_tile(2**19, 512, 8, torch.complex128) == (4, 128, 1, 1)
    assert _wide_complex128_tile(2**19, 512, 8, torch.complex64) is None
    assert _wide_complex128_tile(2**19, 512, 16, torch.complex128) is None
    assert _wide_complex128_tile(2**18 - 1, 512, 8, torch.complex128) is None
    assert _wide_complex128_tile(2**19, 255, 8, torch.complex128) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("rows", "expected_kernel", "expected_grid", "expected_tile_m", "expected_warps"),
    [
        (2**19, "_interleaved_layout_product_pair_load_k8", 2**14, 32, 1),
        (2**17, "_interleaved_layout_product_two_dot_k8", 2**13, 16, 1),
        (2**18, "_interleaved_layout_product", 2**13, 32, 2),
    ],
)
def test_fp64_k8_direct_layout_launches_measured_plan(
    rows,
    expected_kernel,
    expected_grid,
    expected_tile_m,
    expected_warps,
    monkeypatch,
):
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm

    calls = []

    class KernelSpy:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append(
                    (
                        self.name,
                        grid[0],
                        args[10],
                        args[11],
                        kwargs["num_warps"],
                    )
                )

            return launch

    for name in (
        "_interleaved_layout_product",
        "_interleaved_layout_product_pair_load_k8",
        "_interleaved_layout_product_two_dot_k8",
    ):
        monkeypatch.setattr(complex_bmm, name, KernelSpy(name))

    row = torch.empty((1, 1, 8), dtype=torch.complex128, device="cuda")
    left = row.expand(1, rows, 8)
    right = torch.empty((1, 8, 32), dtype=torch.complex128, device="cuda")
    layout = (
        (0, 1, 2),
        (0, 1, 2),
        (1, rows, 32),
        (1, rows, 32),
        (0, 1, 2),
        ((1,), (1,), (8,), (8,)),
    )
    descriptors = ((1,), (1,), (1,), (1,))

    actual = complex_bmm.tn_matmul_layout(left, right, layout, descriptors)

    assert actual.shape == (1, rows, 32)
    assert calls == [
        (
            expected_kernel,
            expected_grid,
            expected_tile_m,
            32,
            expected_warps,
        )
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("m", "k", "n"),
    [
        (1, 2, 2),
        (2, 1, 2),
        (4, 4, 4),
        (4, 8, 64),
        (32, 16, 32),
        (257, 2, 3),
        (16, 4, 4096),
    ],
)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_small_pairs(m, k, n, dtype, monkeypatch):
    from flagquantum.simulation.kernels.triton.numerics import complex_bmm as kernel

    generator = torch.Generator(device="cuda").manual_seed(19)
    a = torch.randn(1, k, m, device="cuda", dtype=dtype, generator=generator).transpose(
        1, 2
    )
    b = torch.randn(1, n, k, device="cuda", dtype=dtype, generator=generator).transpose(
        1, 2
    )
    expected = torch.bmm(a.to(torch.complex128), b.to(torch.complex128)).to(dtype)
    monkeypatch.setattr(
        kernel,
        "_apply_fused_bmm" if dtype == torch.complex128 else "matmul",
        lambda *a, **kw: pytest.fail("missed small dispatch"),
    )
    tol = 1e-13 if dtype == torch.complex128 else 3e-6
    torch.testing.assert_close(kernel.tn_matmul(a, b), expected, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_triton_budget_isolation_avoids_unnecessary_slice(precision):
    from random import Random

    from flagquantum.runtime.executors.tensor_network.triton_replay import _cache

    _cache.entries.clear()
    rng = Random(42)
    c = fq.Circuit(16)
    for _ in range(6):
        for q in range(16):
            c.ry(q, 0.1).rz(q, -0.2)
        order = list(range(16))
        rng.shuffle(order)
        for q in range(0, 16, 2):
            c.cx(order[q], order[q + 1])
    size = 2**16 * getattr(torch, precision).itemsize

    def run(limit):
        return fq.run(
            c,
            options=fq.ExecutionOptions(
                backend="triton",
                method="tensor_network",
                device="cuda:0",
                precision=precision,
                memory_limit_bytes=limit,
                require_gradients=False,
                allow_backend_fallback=False,
            ),
        )

    full = run(8 * size)
    part = run(size)
    assert full.runtime["tn_slices"] == 1
    # Path search finds an order whose unsliced peak equals the output size,
    # so the tight budget needs no slicing workaround.
    assert part.runtime["tn_slices"] == 1
    assert part.runtime["tn_slice_batch"] == 1
    assert part.runtime["tn_triton_pairs"] == full.runtime["tn_triton_pairs"]
    assert part.runtime["tn_graph_phase"] == "budget"
    assert part.runtime["tn_peak_intermediate_elements"] == 2**16
    assert part.runtime["tn_unsliced_peak_elements"] == 2**16
    assert not part.runtime["tn_schedule_hit"]
    assert run(size).runtime["tn_schedule_hit"]
    torch.testing.assert_close(full.statevector(), part.statevector())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_packed_slice_groups_and_gradients(dtype, monkeypatch):
    from flagquantum.simulation.tensor_network.local import build_local_tensor_network
    from flagquantum.simulation.tensor_network.triton import execution as tn

    c = fq.Circuit(3).h(0).cx(0, 1).ry(2, 0.7).cx(1, 2).rz(1, 0.3)
    plan = build_local_tensor_network(c, device="cuda:0", dtype=dtype)
    inputs = tuple(n.tensor.detach().requires_grad_() for n in plan.nodes)
    path = ((3, 5), (3, 4)) + ((0, 1),) * (len(inputs) - 3)
    full = tn.prepare(plan, path)
    sliced = tn.prepare(plan, path, memory_limit=8 * dtype.itemsize)
    reference = full.contract(inputs)
    calls = []
    multiply = tn._multiply

    def record(left, right):
        calls.append(left.shape[0])
        return multiply(left, right)

    monkeypatch.setattr(tn, "_multiply", record)
    actual = sliced.contract(inputs)
    assert calls.count(8) >= 2
    assert len(calls) == sliced.pair_calls
    torch.testing.assert_close(reference, actual)
    da = torch.autograd.grad((reference.real + reference.imag).sum(), inputs)
    db = torch.autograd.grad((actual.real + actual.imag).sum(), inputs)
    for a, b in zip(da, db, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_reused_tn_products_change_shape_and_strides(dtype):
    from flagquantum.simulation.kernels.triton.numerics.complex_bmm import tn_matmul

    rng = torch.Generator(device="cuda").manual_seed(42)
    for m, n, k in [
        (1, 2, 2),
        (2, 8, 2),
        (4, 4, 4),
        (8, 1, 2),
        (32, 128, 4),
        (32, 64, 8),
        (32, 8192, 16),
        (64, 4096, 32),
    ]:
        a = torch.randn(1, k, m, device="cuda", dtype=dtype, generator=rng).transpose(
            1, 2
        )
        for transposed in [True, False]:
            shape = (1, n, k) if transposed else (1, k, n)
            b = torch.randn(shape, device="cuda", dtype=dtype, generator=rng)
            if transposed:
                b = b.transpose(1, 2)
            result = tn_matmul(a, b)
            expected = torch.bmm(a.to(torch.complex128), b.to(torch.complex128)).to(
                dtype
            )
            tol = 6e-6 if dtype == torch.complex64 else 2e-12
            torch.testing.assert_close(result, expected, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_outer_product_writes_directly_to_consumer_layout(dtype: torch.dtype) -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics.complex_bmm import (
        tn_matmul_outer_layout,
    )
    from flagquantum.simulation.tensor_network.triton.execution import (
        _pack_stride_layout,
    )

    rows, cols = 257, 263
    left = torch.randn(1, rows, 1, device="cuda", dtype=dtype)
    right = torch.randn(1, 1, cols, device="cuda", dtype=dtype)
    # Column-major physical storage lets the consumer's transpose be a
    # contiguous view even though the producer's logical shape is row-major.
    strides = (1, rows)
    packed = _pack_stride_layout((rows, cols), strides)
    assert packed is not None
    actual = tn_matmul_outer_layout(
        left,
        right,
        shape=(rows, cols),
        strides=strides,
        order=(0, 1),
        packed_layout=packed,
    )
    assert actual is not None
    assert actual.stride() == strides
    consumer_view = actual.permute(1, 0)
    assert consumer_view.is_contiguous()
    expected = torch.bmm(left, right).squeeze(0).T
    tolerance = 2e-5 if dtype == torch.complex64 else 2e-12
    torch.testing.assert_close(
        consumer_view, expected, atol=tolerance, rtol=tolerance * 10
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_large_outer_product_uses_physical_tile_plan(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics import (
        complex_bmm_outer_layout,
    )
    from flagquantum.simulation.kernels.triton.numerics.complex_bmm import (
        _outer_layout_tile_plan,
        tn_matmul_outer_layout,
    )
    from flagquantum.simulation.tensor_network.triton.execution import (
        _pack_stride_layout,
    )

    rows, cols = 4096, 256
    # Logical flat-index bits 0..7 select columns. Row bits 8, 9 live at
    # physical bits 12, 13, so a contiguous 1024-element physical block spans
    # four complete rows and 256 columns without strided output stores.
    logical_to_physical = (
        *range(8),
        12,
        13,
        8,
        9,
        *range(14, 20),
        10,
        11,
    )
    strides = tuple(
        1 << logical_to_physical[len(logical_to_physical) - axis - 1]
        for axis in range(20)
    )
    shape = (2,) * 20
    packed = _pack_stride_layout(shape, strides)
    assert packed is not None
    plan = _outer_layout_tile_plan(packed, rows * cols, cols)
    assert plan is not None
    assert (plan.tile_rows, plan.tile_cols) == (4, 256)

    left = torch.randn(1, rows, 1, device="cuda", dtype=dtype)
    right = torch.randn(1, 1, cols, device="cuda", dtype=dtype)
    monkeypatch.setattr(
        complex_bmm_outer_layout,
        "_narrow_outer_layout_product",
        lambda *args, **kwargs: pytest.fail("missed physical tile path"),
    )
    actual = tn_matmul_outer_layout(
        left,
        right,
        shape=shape,
        strides=strides,
        order=tuple(range(20)),
        packed_layout=packed,
    )
    assert actual is not None
    assert actual.shape == shape
    assert actual.stride() == strides
    expected = (left.reshape(-1)[:, None] * right.reshape(1, -1)).reshape(shape)
    tolerance = 2e-5 if dtype == torch.complex64 else 2e-12
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance * 10)


def _random_matching_network(
    width: int, depth: int, dtype: torch.dtype, *, seed: int = 90210
):
    import random

    from flagquantum.simulation.tensor_network.local import build_local_tensor_network

    device = "cuda:0"
    state = torch.zeros((1, 2**width), dtype=dtype, device=device)
    state[:, 0] = 1
    circuit = fq.Circuit(width, device=device, dtype=dtype, inputs=state)
    rng = random.Random(seed)
    for layer in range(depth):
        for qubit in range(width):
            circuit.ry(qubit, 0.13 * (qubit + 1) + 0.07 * layer).rz(
                qubit, -0.11 * (qubit + 1) + 0.05 * layer
            )
        wires = list(range(width))
        rng.shuffle(wires)
        for index in range(0, width - 1, 2):
            circuit.cx(wires[index], wires[index + 1])
    return build_local_tensor_network(circuit, device=device, dtype=dtype)


def _torch_contraction_reference(
    operands: tuple[torch.Tensor, ...],
    labels: list[list[int]],
    output_labels: list[int],
    path: tuple[tuple[int, int], ...],
) -> torch.Tensor:
    """Replay a saved path with dense torch matmuls only."""
    from math import prod

    live = list(operands)
    live_labels = [tuple(label) for label in labels]
    for i, j in path:
        left, right = live[i], live[j]
        left_labels, right_labels = live_labels[i], live_labels[j]
        right_set = set(right_labels)
        shared = [label for label in left_labels if label in right_set]
        shared_set = set(shared)
        left_keep = [label for label in left_labels if label not in shared_set]
        right_keep = [label for label in right_labels if label not in shared_set]
        dims = dict(zip(left_labels, left.shape, strict=True))
        dims.update(zip(right_labels, right.shape, strict=True))
        left_matrix = left.permute(
            [left_labels.index(label) for label in (*left_keep, *shared)]
        ).reshape(
            prod(dims[label] for label in left_keep),
            prod(dims[label] for label in shared),
        )
        right_matrix = right.permute(
            [right_labels.index(label) for label in (*shared, *right_keep)]
        ).reshape(
            prod(dims[label] for label in shared),
            prod(dims[label] for label in right_keep),
        )
        out_labels = tuple((*left_keep, *right_keep))
        result = (left_matrix @ right_matrix).reshape(
            tuple(dims[label] for label in out_labels)
        )
        for position in sorted((i, j), reverse=True):
            live.pop(position)
            live_labels.pop(position)
        live.append(result)
        live_labels.append(out_labels)
    assert len(live) == 1
    final, final_labels = live[0], live_labels[0]
    order = [final_labels.index(label) for label in output_labels]
    return final.permute(order)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("c2", [2, 4])
@pytest.mark.parametrize(
    "dtype,variants",
    [
        (
            torch.complex64,
            (
                (1, "n1x1_fma_u64"),
                (2, "n1x2_fma_u64"),
                (4, "n1x4_fma_u64"),
                (1, "n1x1_n2packed_u64"),
                (2, "n1x2_n2packed_u64"),
                (4, "n1x4_n2packed_u64"),
            ),
        ),
        (
            torch.complex128,
            (
                (1, "n1x1_fma_f64"),
                (2, "n1x2_fma_f64"),
                (4, "n1x4_fma_f64"),
                (1, "n1x1_n2packed_f64"),
                (2, "n1x2_n2packed_f64"),
                (4, "n1x4_n2packed_f64"),
            ),
        ),
    ],
)
def test_fused_disjoint_pair_kernel_matches_torch_einsum(c2, dtype, variants):
    pytest.importorskip("triton")
    import random

    from flagquantum.simulation.tensor_network.triton.gate_pair_kernel import (
        launch_fused_disjoint_pair,
    )
    from flagquantum.simulation.tensor_network.triton.plan_builder import (
        PairStepMeta,
        build_fused_pair_plan,
        canonical_output_view,
        contiguous_strides,
    )

    rng = random.Random(113 + c2 * (1 if dtype == torch.complex64 else 3))
    # The c2=2 FP64 case is exactly 16 MiB and exercises the evict-first path.
    # The other cases stay below the threshold and retain the default policy.
    outer = list(range(18 if dtype == torch.complex128 and c2 == 2 else 16))
    c1_label = 18
    c2_labels = [19, 20][: c2.bit_length() - 1]
    n1_labels = [30, 31]
    n2_labels = [32, 33]
    big_labels = [*outer, c1_label, *c2_labels]
    rng.shuffle(big_labels)
    gate1_labels = [c1_label, *n1_labels]
    rng.shuffle(gate1_labels)
    gate2_labels = [*c2_labels, *n2_labels]
    rng.shuffle(gate2_labels)
    mid_labels = (*outer, *n1_labels, *c2_labels)
    out_labels = (*outer, *n1_labels, *n2_labels)

    def permuted(rank: int, rotate: int) -> torch.Tensor:
        storage = torch.randn(
            (2,) * rank,
            dtype=dtype,
            device="cuda",
            generator=generator,
        )
        axes = list(range(rank))
        return storage.permute(axes[rotate:] + axes[:rotate])

    generator = torch.Generator(device="cuda").manual_seed(907 + c2)
    big = permuted(len(big_labels), 5)
    gate1 = permuted(len(gate1_labels), 1)
    gate2 = permuted(len(gate2_labels), 1)
    assert not big.is_contiguous()
    assert not gate1.is_contiguous()
    assert not gate2.is_contiguous()

    mid_shape = (2,) * len(mid_labels)
    out_shape = (2,) * len(out_labels)
    out_order = tuple(reversed(range(len(out_labels))))
    mid_axes = tuple(range(len(mid_shape)))
    out_axes = tuple(range(len(out_shape)))
    first = PairStepMeta(
        step=0,
        left=0,
        right=1,
        out=2,
        layout=(
            mid_axes,
            mid_axes,
            (1, 4, 2),
            mid_shape,
            mid_axes,
            ((), (4,), (2, 8), (1,)),
        ),
        left_labels=tuple(big_labels),
        right_labels=tuple(gate1_labels),
        output_labels=mid_labels,
        left_shape=tuple(big.shape),
        right_shape=tuple(gate1.shape),
        output_shape=mid_shape,
        left_strides=tuple(big.stride()),
        right_strides=tuple(gate1.stride()),
        output_strides=contiguous_strides(mid_shape),
    )
    second = PairStepMeta(
        step=1,
        left=2,
        right=3,
        out=4,
        layout=(
            out_axes,
            out_axes,
            (1, 4, 2),
            out_shape,
            out_order,
            ((), (4,), (2, 8), (1,)),
        ),
        left_labels=mid_labels,
        right_labels=tuple(gate2_labels),
        output_labels=out_labels,
        left_shape=mid_shape,
        right_shape=tuple(gate2.shape),
        output_shape=out_shape,
        left_strides=contiguous_strides(mid_shape),
        right_strides=tuple(gate2.stride()),
        output_strides=tuple(contiguous_strides(out_shape)[axis] for axis in out_order),
    )
    plan = build_fused_pair_plan(first, second)
    assert (plan.c1, plan.c2, plan.n1, plan.n2) == (2, c2, 4, 4)
    assert plan.patches == 1 << len(outer)

    letters = {
        label: chr(ord("a") + index)
        for index, label in enumerate(
            sorted({*big_labels, *gate1_labels, *gate2_labels})
        )
    }

    def subscript(labels) -> str:
        return "".join(letters[label] for label in labels)

    reference_mid = torch.einsum(
        f"{subscript(big_labels)},{subscript(gate1_labels)}->{subscript(mid_labels)}",
        big,
        gate1,
    )
    expected = torch.einsum(
        f"{subscript(mid_labels)},{subscript(gate2_labels)}->{subscript(out_labels)}",
        reference_mid,
        gate2,
    )
    tolerance = 2e-5 if dtype == torch.complex64 else 2e-12
    for _group, variant in variants:
        out = canonical_output_view(second.layout, dtype, "cuda")
        launch_fused_disjoint_pair(
            big,
            gate1,
            gate2,
            out,
            plan,
            block=32,
            num_warps=1,
            variant=variant,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(out, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_wavefront_fused_pair_replay_matches_torch_and_graph(dtype) -> None:
    pytest.importorskip("triton")
    from dataclasses import replace

    from flagquantum.simulation.tensor_network.triton import execution as tn
    from flagquantum.simulation.tensor_network.triton.plan_builder import (
        gate_pair_launch_configuration,
    )

    network = _random_matching_network(16, 4, dtype)
    operands = tuple(node.tensor for node in network.nodes)
    schedule = tn.prepare(network)
    assert schedule.strategy.endswith("_fusion_ordered")
    plan = schedule.wavefront
    assert plan is not None
    assert plan.fused_pairs >= 1
    fused = [
        op for stage in plan.stages for op in stage if isinstance(op, tn._WaveFusedPair)
    ]
    fused_networks = [
        op
        for stage in plan.stages
        for op in stage
        if isinstance(op, tn._WaveFusedNetwork)
    ]
    assert len(fused) + 2 * len(fused_networks) == plan.fused_pairs
    assert len(fused_networks) == plan.fused_networks
    for op in fused:
        launch = gate_pair_launch_configuration(op.plan, dtype)
        assert (op.packed_n2, op.group, op.tile, op.warps) == (
            launch.packed_n2,
            launch.group,
            launch.tile,
            launch.warps,
        )
        assert op.group > 0
    peak_slack = max(512, plan.original_peak_elements // 2048)
    assert plan.peak_elements <= plan.original_peak_elements + peak_slack

    reference = _torch_contraction_reference(
        tuple(node.tensor.to(torch.complex128) for node in network.nodes),
        [node.labels for node in network.nodes],
        network.output_labels,
        schedule.path,
    ).to(dtype)
    eager = schedule.contract(operands)
    torch.cuda.synchronize()
    tolerance = 5e-5 if dtype == torch.complex64 else 5e-12
    torch.testing.assert_close(eager, reference, atol=tolerance, rtol=tolerance)

    single = replace(schedule, wavefront=None).contract(operands)
    torch.testing.assert_close(eager, single, atol=tolerance, rtol=tolerance)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = schedule.contract(operands)
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_wavefront_batch_reuses_shared_rows_without_stacking(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.tensor_network.local import (
        build_local_tensor_network,
    )
    from flagquantum.simulation.tensor_network.triton import execution as tn

    width, depth = 20, 8
    state = torch.zeros((1, 2**width), dtype=dtype, device="cuda:0")
    state[:, 0] = 1
    circuit = fq.Circuit(width, device="cuda:0", dtype=dtype, inputs=state)
    for layer in range(depth):
        for qubit in range(width):
            circuit.ry(qubit, 0.13 * (qubit + 1) + 0.07 * layer).rz(
                qubit, -0.11 * (qubit + 1) + 0.05 * layer
            )
        for row in range(4):
            for col in range(layer % 2, 4, 2):
                circuit.cx(row * 5 + col, row * 5 + col + 1)
        for col in range(5):
            for row in range((layer + 1) % 2, 3, 2):
                circuit.cx(row * 5 + col, (row + 1) * 5 + col)
    network = build_local_tensor_network(circuit, device="cuda:0", dtype=dtype)
    operands = tuple(node.tensor for node in network.nodes)
    schedule = tn.prepare(network)
    assert schedule.wavefront is not None

    # Populate persistent index tables and compile kernels before capture.
    warm = schedule.contract(operands)
    torch.cuda.synchronize()

    original = tn._direct_batch_source
    monkeypatch.setattr(tn, "_direct_batch_source", lambda *_args, **_kwargs: None)
    baseline_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(baseline_graph):
        baseline = schedule.contract(operands)
    monkeypatch.setattr(tn, "_direct_batch_source", original)

    hits = {"producer": 0, "address_table": 0}

    def counted(*args, **kwargs):
        source = original(*args, **kwargs)
        if source is not None and source.address_table:
            hits["address_table"] += 1
        elif source is not None and source.batch_stride != 0:
            hits["producer"] += 1
        return source

    monkeypatch.setattr(tn, "_direct_batch_source", counted)
    candidate_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(candidate_graph):
        candidate = schedule.contract(operands)
    monkeypatch.setattr(tn, "_direct_batch_source", original)
    assert hits["address_table"] > 0
    assert hits["producer"] > 0

    for graph in (baseline_graph, candidate_graph):
        graph.replay()
    torch.cuda.synchronize()
    tolerance = 3e-5 if dtype == torch.complex64 else 2e-12
    torch.testing.assert_close(candidate, baseline, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(warm, baseline, atol=tolerance, rtol=tolerance)
    assert torch.equal(candidate, baseline)

    # A first-ever capture cannot allocate tables and must use the old path.
    schedule.wavefront._indices_cache.clear()
    schedule.wavefront._address_cache.clear()
    fallback_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(fallback_graph):
        fallback = schedule.contract(operands)
    for _ in range(2):
        fallback_graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(fallback, baseline, atol=tolerance, rtol=tolerance)
        assert torch.equal(fallback, baseline)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_wavefront_gating_skips_autograd_conj_neg_and_slicing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("triton")
    from flagquantum.simulation.tensor_network.triton import execution as tn

    network = _random_matching_network(16, 4, torch.complex64)
    operands = tuple(node.tensor for node in network.nodes)
    schedule = tn.prepare(network)
    assert schedule.wavefront is not None
    reference = _torch_contraction_reference(
        tuple(node.tensor.to(torch.complex128) for node in network.nodes),
        [node.labels for node in network.nodes],
        network.output_labels,
        schedule.path,
    ).to(torch.complex64)
    negated = (operands[0].neg(), *operands[1:])
    negated_reference = _torch_contraction_reference(
        tuple(t.to(torch.complex128) for t in negated),
        [node.labels for node in network.nodes],
        network.output_labels,
        schedule.path,
    ).to(torch.complex64)
    assert not negated[0].is_neg()
    torch.testing.assert_close(
        schedule.contract(negated),
        negated_reference,
        atol=5e-5,
        rtol=5e-5,
    )

    def forbidden(*_args, **_kwargs):
        raise AssertionError("wavefront replay entered an ineligible call")

    monkeypatch.setattr(tn.Schedule, "_wavefront_replay", forbidden)

    gradient_operands = list(operands)
    gradient_operands[0] = operands[0].detach().clone().requires_grad_()
    actual = schedule.contract(tuple(gradient_operands))
    assert actual.requires_grad
    actual.real.sum().backward()
    assert gradient_operands[0].grad is not None
    torch.testing.assert_close(actual.detach(), reference, atol=5e-5, rtol=5e-5)

    conjugated = (operands[0].conj(), *operands[1:])
    conjugated_reference = _torch_contraction_reference(
        tuple(t.to(torch.complex128) for t in conjugated),
        [node.labels for node in network.nodes],
        network.output_labels,
        schedule.path,
    ).to(torch.complex64)
    torch.testing.assert_close(
        schedule.contract(conjugated),
        conjugated_reference,
        atol=5e-5,
        rtol=5e-5,
    )
    neg_view = (torch.ops.aten._neg_view(operands[0]), *operands[1:])
    assert neg_view[0].is_neg()
    neg_view_reference = _torch_contraction_reference(
        tuple(t.to(torch.complex128) for t in neg_view),
        [node.labels for node in network.nodes],
        network.output_labels,
        schedule.path,
    ).to(torch.complex64)
    torch.testing.assert_close(
        schedule.contract(neg_view),
        neg_view_reference,
        atol=5e-5,
        rtol=5e-5,
    )

    from flagquantum.simulation.tensor_network.local import build_local_tensor_network

    circuit = fq.Circuit(3).h(0).cx(0, 1).ry(2, 0.7).cx(1, 2).rz(1, 0.3)
    small = build_local_tensor_network(circuit, device="cuda:0", dtype=torch.complex64)
    small_operands = tuple(node.tensor for node in small.nodes)
    explicit_path = ((3, 5), (3, 4)) + ((0, 1),) * (len(small_operands) - 3)
    sliced = tn.prepare(
        small,
        path=explicit_path,
        memory_limit=8 * torch.complex64.itemsize,
    )
    assert sliced.cuts
    assert sliced.wavefront is None
    sliced_reference = _torch_contraction_reference(
        tuple(t.to(torch.complex128) for t in small_operands),
        [node.labels for node in small.nodes],
        small.output_labels,
        explicit_path,
    ).to(torch.complex64)
    torch.testing.assert_close(
        sliced.contract(small_operands), sliced_reference, atol=5e-5, rtol=5e-5
    )
