"""Exact product execution and automated split selection."""

from types import SimpleNamespace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
    _choose,
    fuse_steps,
    select,
)

pytestmark = pytest.mark.unit


def test_off_center_cut():
    circuit = fq.Circuit(27)
    for w in range(27):
        circuit.ry(w, w / 8)
    for _ in range(5):
        for w in range(26):
            if w != 11:
                circuit.cx(w, w + 1)
    circuit.cx(21, 3)
    plan = select(circuit.to_ir())
    assert (plan.split, plan.paths) == (12, 2)
    assert plan.steps[-2][0] == 1
    assert plan.steps[-1][0] == 0


def test_limits():
    circuit = fq.Circuit(28)
    circuit.ry(0, 0.3)
    assert select(circuit.to_ir()).paths == 1
    for i in range(4):
        circuit.cx(i, 27 - i)
    assert select(circuit.to_ir()).paths == 16
    circuit.cx(4, 23)
    assert select(circuit.to_ir()) is None
    other = fq.Circuit(26)
    other.rx(1, 0.2)
    assert select(other.to_ir()) is None
    for angle in (torch.tensor(0.1), float("nan")):
        gate = SimpleNamespace(
            name="ry", params={"theta": angle}, metadata={}, matrix=None, wires=(0,)
        )
        ir = SimpleNamespace(
            n_wires=26, instructions=(gate,), measurements=(), observables=()
        )
        assert select(ir) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("crossings", [0, 1, 2, 4])
@pytest.mark.parametrize("graph,full", [(False, False), (True, False), (True, True)])
@pytest.mark.gpu
@pytest.mark.triton
def test_product_gpu(crossings, graph, full):
    from flagquantum.runtime.executors.statevector.sharding.execution.product_graph import (
        execute_product,
    )

    circuit = fq.Circuit(20)
    for w in range(20):
        circuit.ry(w, (w + 1) / 9)
    for w in range(2, 7):
        circuit.cx(w, w + 1)
    circuit.cx(2, 5)
    circuit.cx(18, 12)
    for i in range(crossings):
        a, b = i, 19 - i
        circuit.cx(a, b) if i % 2 else circuit.cx(b, a)
        circuit.ry(a, -0.31)
        circuit.ry(b, 0.41)
    ir = circuit.to_ir()
    plan = _choose(20, tuple(g.wires for g in ir.instructions))
    assert plan.paths == 2**crossings
    matrices = []
    for g in ir.instructions:
        if g.name == "ry":
            t = torch.tensor(g.params["theta"] / 2)
            c, s = t.cos(), t.sin()
            matrices.append(torch.tensor([[c, -s], [s, c]], device="cuda"))
        else:
            matrices.append(None)
    sweep = SimpleNamespace(
        ir=ir,
        matrices=matrices,
        product_plan=plan,
        world_size=16,
        layers=SimpleNamespace(
            chain_coefficients=None,
            factor_graph=None,
            factor_capture_attempted=False,
            cut_destination=None,
            cut_replays=0,
        ),
        full_cut=full,
        cut_runs=fuse_steps(plan.steps),
        cut_graph=graph,
        shard_state=SimpleNamespace(),
    )
    shards = []
    for rank in range(16):
        sweep.rank = rank
        if full:
            # A captured writer is rank-specific, just like the executor key.
            sweep.layers.factor_graph = None
            sweep.layers.factor_capture_attempted = False
            sweep.layers.factor_warmed = False
        sweep.shard_state.amplitudes = torch.empty(
            (1, 65536), device="cuda", dtype=torch.complex64
        )
        execute_product(sweep)
        if full:
            first = sweep.shard_state.amplitudes
            saved = first.clone()
            for _ in range(3):
                sweep.shard_state.amplitudes = torch.empty_like(first)
                execute_product(sweep)
                assert sweep.shard_state.amplitudes.data_ptr() != first.data_ptr()
                torch.testing.assert_close(sweep.shard_state.amplitudes, saved)
            torch.testing.assert_close(first, saved, atol=0, rtol=0)
        shards.append(sweep.shard_state.amplitudes)
    assert (sweep.layers.factor_graph is not None) == graph
    restored = torch.cat(shards).T.contiguous().flatten().cpu()
    reference = circuit.state(refresh=True).flatten().to(torch.complex64)
    torch.testing.assert_close(restored, reference, rtol=1e-4, atol=1e-6)


def test_fusion_barriers():
    steps = (
        (0, 8, 0, "ry", 0),
        (0, 4, 0, "ry", 1),
        (1, 2, 0, "ry", 2),
        (1, 1, 0, "project", 0),
        (0, 8, 0, "branch", 0),
        (0, 4, 8, "cx", 0),
        (0, 2, 4, "cx", 0),
        (0, 1, 8, "cx", 0),
    )
    assert [width for _, width in fuse_steps(steps)] == [2, 1, 1, 1, 2, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("world", [8, 16])
@pytest.mark.parametrize("paths", [1, 2, 4, 8, 16])
@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [(torch.complex64, 1e-5, 4e-6), (torch.complex128, 2e-12, 2e-14)],
)
@pytest.mark.gpu
@pytest.mark.triton
def test_shard_writer(world, paths, dtype, rtol, atol):
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut import (
        write_product,
    )

    m, n = 64, 2048
    rank = world - 1
    factor_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    storage = torch.randn(paths * (m + n), device="cuda", dtype=factor_dtype)
    left = storage[: paths * m].reshape(paths, m)
    right = storage[paths * m :].reshape(paths, n)[:, rank::world]
    expected = (left.double().T @ right.double()).to(factor_dtype)
    for vector in (True, False):
        out = torch.full((1, m * n // world), complex(1, 2), device="cuda", dtype=dtype)
        write_product(storage, out, rank, m, n, world, paths, vector)
        torch.testing.assert_close(
            out.real.view_as(expected), expected, atol=atol, rtol=rtol
        )
        assert torch.count_nonzero(out.imag) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("m", [64, 192, 72])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.gpu
@pytest.mark.triton
def test_fp64_compact_short_writer_gpu(m, streaming):
    """Compact complex128 writes honor the indirect slot and tiled fast path."""
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut import (
        write_product,
    )

    n, world, paths = 1024, 8, 4
    rank = world - 1
    storage = torch.randn(paths * (m + n), device="cuda", dtype=torch.float64)
    left = storage[: paths * m].reshape(paths, m)
    right = storage[paths * m :].reshape(paths, n)[:, rank::world]
    expected = left.T @ right
    state = torch.empty(m * (n // world), device="cuda", dtype=torch.complex128)
    slot = torch.tensor([state.data_ptr()], dtype=torch.int64, device="cuda")
    write_product(
        storage,
        None,
        rank,
        m,
        n,
        world,
        paths,
        True,
        slot=slot,
        compact=True,
        streaming=streaming,
    )
    actual = state.reshape(m, n // world)
    torch.testing.assert_close(actual.real, expected, rtol=2e-12, atol=2e-14)
    assert torch.count_nonzero(actual.imag) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("crossings", [0, 1, 4])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.gpu
@pytest.mark.triton
def test_fp64_product_gpu(crossings, full):
    from flagquantum.runtime.executors.statevector.sharding.execution.product_graph import (
        execute_product,
    )

    circuit = fq.Circuit(20, dtype=torch.complex128)
    for w in range(20):
        circuit.ry(w, (w + 1) / 9)
    for w in range(2, 7):
        circuit.cx(w, w + 1)
    circuit.cx(2, 5)
    circuit.cx(18, 12)
    for i in range(crossings):
        a, b = i, 19 - i
        circuit.cx(a, b) if i % 2 else circuit.cx(b, a)
        circuit.ry(a, -0.31)
        circuit.ry(b, 0.41)
    ir = circuit.to_ir()
    plan = _choose(20, tuple(g.wires for g in ir.instructions))
    assert plan.paths == 2**crossings
    matrices = []
    for g in ir.instructions:
        if g.name == "ry":
            t = torch.tensor(g.params["theta"] / 2, dtype=torch.float64)
            c, s = t.cos(), t.sin()
            matrices.append(
                torch.tensor([[c, -s], [s, c]], device="cuda", dtype=torch.float64)
            )
        else:
            matrices.append(None)
    sweep = SimpleNamespace(
        ir=ir,
        matrices=matrices,
        product_plan=plan,
        world_size=16,
        layers=SimpleNamespace(
            chain_coefficients=None,
            factor_graph=None,
            factor_capture_attempted=False,
            cut_destination=None,
            cut_replays=0,
        ),
        full_cut=full,
        cut_runs=fuse_steps(plan.steps),
        cut_graph=False,
        cut_vector_write=True,
        pair_layers=False,
        shard_state=SimpleNamespace(),
    )
    shards = []
    for rank in range(16):
        sweep.rank = rank
        sweep.shard_state.amplitudes = torch.empty(
            (1, 65536), device="cuda", dtype=torch.complex128
        )
        execute_product(sweep)
        shards.append(sweep.shard_state.amplitudes)
    restored = torch.cat(shards).T.contiguous().flatten().cpu()
    reference = circuit.state(refresh=True).flatten().cpu()
    torch.testing.assert_close(restored, reference, rtol=2e-12, atol=2e-14)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.gpu
@pytest.mark.triton
def test_fp64_full_graph_rebinds_output_pointer():
    """Captured native-FP64 writers must honor each fresh complex128 target."""
    from flagquantum.runtime.executors.statevector.sharding.execution.product_graph import (
        execute_product,
    )

    circuit = fq.Circuit(20, dtype=torch.complex128)
    for w in range(20):
        circuit.ry(w, (w + 1) / 9)
    for w in range(2, 7):
        circuit.cx(w, w + 1)
    circuit.cx(2, 5)
    circuit.cx(18, 12)
    circuit.cx(19, 1)
    circuit.ry(1, -0.31)
    circuit.ry(19, 0.41)
    ir = circuit.to_ir()
    plan = _choose(20, tuple(g.wires for g in ir.instructions))
    assert plan.paths == 2
    matrices = []
    for gate in ir.instructions:
        if gate.name == "ry":
            angle = torch.tensor(gate.params["theta"] / 2, dtype=torch.float64)
            co, si = angle.cos(), angle.sin()
            matrices.append(
                torch.tensor([[co, -si], [si, co]], device="cuda", dtype=torch.float64)
            )
        else:
            matrices.append(None)

    def make_sweep(graph):
        return SimpleNamespace(
            ir=ir,
            matrices=matrices,
            product_plan=plan,
            world_size=16,
            layers=SimpleNamespace(
                chain_coefficients=None,
                factor_graph=None,
                factor_capture_attempted=False,
                factor_warmed=False,
                cut_destination=None,
                cut_replays=0,
            ),
            full_cut=True,
            cut_runs=fuse_steps(plan.steps),
            cut_graph=graph,
            cut_vector_write=True,
            pair_layers=False,
            rank=0,
            shard_state=SimpleNamespace(),
        )

    reference_sweep = make_sweep(False)
    reference_sweep.shard_state.amplitudes = torch.empty(
        (1, 65536), device="cuda", dtype=torch.complex128
    )
    execute_product(reference_sweep)
    reference = reference_sweep.shard_state.amplitudes.clone()

    sweep = make_sweep(True)
    sweep.shard_state.amplitudes = torch.empty(
        (1, 65536), device="cuda", dtype=torch.complex128
    )
    execute_product(sweep)
    assert sweep.layers.factor_graph is None
    execute_product(sweep)
    assert sweep.layers.factor_graph is not None
    torch.testing.assert_close(sweep.shard_state.amplitudes, reference, rtol=0, atol=0)
    for _ in range(3):
        sweep.shard_state.amplitudes = torch.empty(
            (1, 65536), device="cuda", dtype=torch.complex128
        )
        execute_product(sweep)
        torch.testing.assert_close(
            sweep.shard_state.amplitudes, reference, rtol=0, atol=0
        )


def test_product_snapshot_invalidation():
    from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
        ProductSnapshot,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.cache import (
        static_program_key,
    )

    c = fq.Circuit(28)
    c.ry(0, 0.0)
    c.cx(0, 27)
    ir = c.to_ir()
    before = static_program_key(ir)
    snapshot = ProductSnapshot.create(ir, select(ir), before)
    assert snapshot.matches(ir)
    assert snapshot.validated_structure(c) is ir
    assert snapshot.validated_structure(ir) is ir
    rotation, cx = ir.instructions
    angle = rotation.params["theta"]
    for value in (-0.0, 1.0, torch.tensor(0.0)):
        rotation.params["theta"] = value
        assert not snapshot.matches(ir)
    rotation.params["theta"] = angle
    assert snapshot.matches(ir)
    cx.params["theta"] = 1.0
    assert not snapshot.matches(ir)
    cx.params.clear()
    cx.metadata["condition"] = 2
    assert not snapshot.matches(ir)
    cx.metadata.clear()
    ir.metadata["new"] = {"batch": 1}
    assert not snapshot.matches(ir)
    del ir.metadata["new"]
    assert snapshot.matches(ir)
    c.cx(5, 8)
    assert not snapshot.matches(c.to_ir())
    assert snapshot.validated_structure(c) is None


@pytest.mark.parametrize("n", [24, 25, 28, 29])
def test_initial_product_fusion(n):
    from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
        product_prefix,
    )

    circuit = fq.Circuit(n)
    for w in range(n):
        circuit.ry(w, 0.2 * w)
    for w in range(n - 1):
        circuit.cx(w, w + 1)
    plan = select(circuit.to_ir())
    runs = fuse_steps(plan.steps)
    fused = product_prefix(runs, plan.split, n - plan.split)
    assert fused[0][0][3] == fused[1][0][3] == "init"
    assert fused[0][0][2] == (1 << (plan.split - 1)) - 1
    assert product_prefix(runs[1:], plan.split, n - plan.split) == runs[1:]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("n", [24, 25, 28, 29])
@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [(torch.complex64, 1e-5, 1e-6), (torch.complex128, 2e-12, 2e-14)],
)
@pytest.mark.gpu
@pytest.mark.triton
def test_product_initialization_cuda(n, dtype, rtol, atol):
    from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
        product_prefix,
    )
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut import (
        _factors,
    )

    circuit = fq.Circuit(n, dtype=dtype)
    for w in range(n):
        circuit.ry(w, -0.3 * w)
    for i in range(n - 1):
        circuit.cx(i, i + 1)
    plan = select(circuit.to_ir())
    runs = fuse_steps(plan.steps)
    optimized = product_prefix(runs, plan.split, n - plan.split)
    factor_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    angles = torch.arange(n, device="cuda", dtype=factor_dtype) * -0.15
    c, s = angles.cos(), angles.sin()
    mat = torch.stack((c, -s, s, c), dim=1)
    args = (mat, plan.paths, 1 << plan.split, 1 << (n - plan.split))
    torch.testing.assert_close(
        _factors(optimized, *args), _factors(runs, *args), rtol=rtol, atol=atol
    )


def test_bound_snapshot_all_mutable_inputs():
    from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
        ProductSnapshot,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.cache import (
        static_program_key,
    )

    c = fq.Circuit(28)
    for w in range(28):
        c.ry(w, 0.125)
        c.cx(w, (w + 1) % 28)
    ir = c.to_ir()
    ir.metadata["nested"] = {"value": [1]}
    key = static_program_key(ir)
    snap = ProductSnapshot.create(ir, None, key)
    assert snap.matches(ir)
    for gate in ir.instructions:
        for mapping in (gate.params, gate.metadata):
            mapping["extra"] = 0
            assert not snap.matches(ir)
            del mapping["extra"]
            assert snap.matches(ir)
        if gate.params:
            value = gate.params.pop("theta")
            assert not snap.matches(ir)
            gate.params["theta"] = float(str(value))
            assert not snap.matches(ir)
            gate.params["theta"] = value
            assert snap.matches(ir)
    ir.metadata["nested"]["value"][0] = False
    assert not snap.matches(ir)
    ir.metadata["nested"]["value"][0] = float("nan")
    assert not snap.matches(ir)
    ir.metadata["nested"]["value"][0] = 1
    assert snap.matches(ir)


def test_plain_metadata_identity_and_fallback():
    from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
        ProductSnapshot,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.cache import (
        static_program_key,
    )

    c = fq.Circuit(8)
    c.ry(0, 0.25)
    ir = c.to_ir()
    child = {"x": 0, "angle": 0.0}
    ir.metadata["child"] = child
    key = static_program_key(ir)
    snap = ProductSnapshot.create(ir, None, key)
    assert snap.metadata_items and snap.matches(ir)
    child["x"] = False
    assert not snap.matches(ir)
    child["x"] = 0
    child["angle"] = -0.0
    assert not snap.matches(ir)
    child["angle"] = 0.0
    assert snap.matches(ir)
    ir.metadata["child"] = {"angle": 0.0, "x": 0}
    assert snap.matches(ir)
    ir.metadata["child"]["x"] = 1
    assert not snap.matches(ir)
    stale = ProductSnapshot.create(ir, None, key)
    assert not stale.metadata_items and not stale.matches(ir)
    ir.metadata["child"]["x"] = []
    seq = ProductSnapshot.create(ir, None, static_program_key(ir))
    assert not seq.metadata_items and seq.matches(ir)
    ir.metadata["child"]["x"].append(1)
    assert not seq.matches(ir)
