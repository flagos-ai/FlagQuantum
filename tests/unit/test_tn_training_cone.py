"""Backward support must preserve the Pauli product and every angle derivative."""

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.tensor_network.training import _default_sliced_labels
from flagquantum.runtime.executors.tensor_network.training_cone import training_cone
from flagquantum.runtime.executors.tensor_network.training_cuts import (
    automatic_training_cuts,
)
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)

pytestmark = pytest.mark.unit


def _rotation(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float64, requires_grad=True)


def test_remap_and_rebind_shared_rotations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    shared, other, unused = map(_rotation, (0.2, -0.7, 1.1))

    def live(c: fq.Circuit, a: int, b: int, target: int) -> None:
        c.ry(a, theta=shared)
        c.rx(b, theta=other)
        c.ry(target, theta=shared)
        c.cx(a, b)
        c.cx(b, target)
        c.rz(b, theta=other)

    source = fq.Circuit(32, device="cpu", dtype=torch.complex128)
    live(source, 3, 9, 26)
    # These gates are outside support even though wire 3 was needed earlier.
    source.rx(3, theta=shared)
    for i in range(10, 24):
        source.ry(i, theta=unused)
    cone = training_cone(source, ((9,), (26,), ()), 8)
    assert cone is not None and cone.axes == ((1,), (2,), ())
    assert len(cone.program.instructions) == 6
    for _ in range(2):
        ref = fq.Circuit(3, device="cpu", dtype=torch.complex128)
        live(ref, 0, 1, 2)
        ref.rx(0, theta=shared)
        expected = ref.expectation_ps(x=[1], y=[2]).real.sum()
        plan = build_tensor_network_expectation(cone.bind(), x=[1], y=[2])
        result = plan.contract().real.sum()
        actual = torch.autograd.grad(result, (shared, other, unused), allow_unused=True)
        assert actual[2] is None
        torch.testing.assert_close(result, expected, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(
            actual[:2],
            torch.autograd.grad(expected, (shared, other)),
            rtol=1e-11,
            atol=1e-11,
        )
        with torch.no_grad():
            shared.add_(0.31)
    with torch.no_grad():
        unused.fill_(float("inf"))
    with pytest.raises(ValueError, match="nonfinite rotation"):
        cone.bind()


def test_grid_default_keeps_the_sliced_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    c = fq.Circuit(100, device="cpu", dtype=torch.complex128)
    for layer in range(8):
        for i in range(100):
            c.ry(i, theta=_rotation(0.01 * i))
        for line in range(10):
            for j in range(layer // 2 % 2, 9, 2):
                if layer % 2:
                    c.cx(10 * j + line, 10 * j + line + 10)
                else:
                    c.cx(10 * line + j, 10 * line + j + 1)
    axes = ((), (), (0,))
    cone = training_cone(c, axes, 8)
    assert cone is not None and cone.program.n_wires == 16
    plan = build_tensor_network_expectation(cone.bind(), z=[0])
    assert len(plan.nodes) == 195
    labels = _default_sliced_labels(plan, slice_count=2, world_size=8)
    original = automatic_training_cuts(plan, labels)
    materialized = automatic_training_cuts(plan, labels, materialize=True)
    assert not original.contraction_path
    assert materialized.sliced_labels == original.sliced_labels
    assert len(materialized.contraction_path) == 194
    assert automatic_training_cuts(plan, labels, materialize=True) is materialized
    assert not automatic_training_cuts(plan, labels).contraction_path
    global_cone = training_cone(c, ((), (), tuple(range(100))), 8)
    assert global_cone is not None and global_cone.cell_sweep
    assert training_cone(c, ((), (), (100,)), 8) is None
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    assert training_cone(c, axes, 8) is None
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    c.h(99)
    assert training_cone(c, axes, 8) is None


def test_global_z_pulls_overlapping_controls_backwards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    full = fq.Circuit(32, device="cpu", dtype=torch.complex128)
    reference = fq.Circuit(4, device="cpu", dtype=torch.complex128)
    params = [_rotation(0.05 + 0.02 * i) for i in range(8)]
    for circuit, groups in ((full, 8), (reference, 1)):
        for i in range(4 * groups):
            circuit.ry(i, theta=params[i % 4])
        for i in range(0, 4 * groups, 4):
            circuit.cx(i + 1, i)
        for i in range(4 * groups):
            circuit.rx(i, theta=params[4 + i % 4])
        for i in range(0, 4 * groups, 4):
            circuit.cx(i, i + 1)
            circuit.cx(i + 1, i + 2)
    axes = ((), (), tuple(range(32)))
    cone = training_cone(full, axes, 4)
    assert cone is not None and cone.program.n_wires == 32
    assert cone.axes == ((), (), tuple(i for i in range(32) if i % 4 != 1))
    expected = reference.expectation_ps(z=list(range(4))).real.sum() ** 8
    got = (
        build_tensor_network_expectation(cone.bind(), z=cone.axes[2])
        .contract()
        .real.sum()
    )
    assert abs(expected.item()) > 0.01
    torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-11)
    grads = torch.autograd.grad(got, params, allow_unused=True)
    assert grads[5] is None
    torch.testing.assert_close(
        torch.stack(
            [
                torch.zeros_like(x) if g is None else g
                for x, g in zip(params, grads, strict=True)
            ]
        ),
        torch.stack(torch.autograd.grad(expected, params)),
        rtol=1e-10,
        atol=1e-11,
    )
    assert training_cone(full, ((0,), (), tuple(range(1, 32))), 4) is None


def test_dense_pair_fusion_preserves_shared_complex_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    full = fq.Circuit(32, device="cpu", dtype=torch.complex128)
    angles = [_rotation(0.02 + 0.004 * i) for i in range(24)]

    def build(c: fq.Circuit, groups: int) -> None:
        for layer, pairs in enumerate(
            (
                [(0, 1), (2, 3)],
                [(0, 2), (1, 3)],
                [(0, 1), (2, 3)],
                [(1, 2)],
                [(0, 2), (1, 3)],
                [(0, 1), (2, 3)],
            )
        ):
            for wire in range(4 * groups):
                gate = (c.ry, c.rx, c.rz)[(wire % 4 + layer) % 3]
                gate(wire, theta=angles[4 * layer + wire % 4])
            for block in range(groups):
                for i, j in pairs:
                    c.cx(4 * block + i, 4 * block + j)

    build(full, 8)
    cone = training_cone(full, ((), (), tuple(range(32))), 4)
    assert cone is not None and cone.fuse_pairs
    for _ in range(2):
        small = fq.Circuit(4, device="cpu", dtype=torch.complex128)
        build(small, 1)
        ref = small.expectation_ps(z=list(range(4))).real.sum() ** 8
        ket = cone.bind()
        assert len(ket.nodes) < 32 + len(cone.program.instructions)
        got = (
            build_tensor_network_expectation(ket, z=cone.axes[2]).contract().real.sum()
        )
        grads = torch.autograd.grad(got, angles, allow_unused=True)
        observed = torch.stack(
            [
                torch.zeros_like(x) if g is None else g
                for x, g in zip(angles, grads, strict=True)
            ]
        )
        assert abs(ref.item()) > 0.01 and observed.norm().item() > 0.01
        torch.testing.assert_close(got, ref, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(
            observed,
            torch.stack(torch.autograd.grad(ref, angles)),
            rtol=1e-10,
            atol=1e-11,
        )
        with torch.no_grad():
            angles[0].add_(0.11)


@pytest.mark.parametrize("family", ["mixed", "ry", "rx", "rz"])
def test_traced_cx_targets_preserve_complex_pullback(
    monkeypatch: pytest.MonkeyPatch,
    family: str,
) -> None:
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    # Repeat a small rectangle to exercise the distributed cone threshold
    # while keeping an independent dense statevector reference inexpensive.
    angles = [_rotation(0.1 + 0.002 * i) for i in range(48)]

    def build(blocks: int) -> fq.Circuit:
        circuit = fq.Circuit(8 * blocks, device="cpu", dtype=torch.complex128)
        for layer, pairs in enumerate(
            (
                ((0, 1), (2, 3), (4, 5), (6, 7)),
                ((0, 2), (1, 3), (4, 6), (5, 7)),
                ((0, 1), (2, 3), (4, 5), (6, 7)),
                ((2, 4), (3, 5)),
                ((0, 1), (2, 3), (4, 5), (6, 7)),
                ((0, 2), (1, 3), (4, 6), (5, 7)),
            )
        ):
            for wire in range(8 * blocks):
                gate = (circuit.ry, circuit.rx, circuit.rz)[(wire % 8 + layer) % 3]
                if family != "mixed":
                    gate = getattr(circuit, family)
                gate(wire, theta=angles[8 * layer + wire % 8])
            for block in range(blocks):
                for a, b in pairs:
                    circuit.cx(8 * block + a, 8 * block + b)
        return circuit

    cone = training_cone(build(4), ((), (), tuple(range(32))), 4)
    assert cone is not None and cone.fuse_pairs
    from flagquantum.runtime.executors.tensor_network.training_cone import (
        _last_rotations,
    )

    token = _last_rotations.set(None)
    try:
        _, ket_size = cone.bind_expectation()
        layout = _last_rotations.get()
        assert layout is not None
        assert len(layout.rotations) == (3 if family == "mixed" else 1)
        # Exercise gaps and both endpoints independently of the observable.
        start = ket_size - layout.paired
        indices = (start, start + 1, ket_size - 1)
        ket = layout.bind(cone.program, cone.device, set(), [])
        targets = {ket.nodes[i].labels[1] for i in indices}
        runs: list[tuple[range, torch.Tensor, torch.Tensor]] = []
        batch = layout.bind(cone.program, cone.device, targets, runs)
        assert [tuple(run) for run, _, _ in runs] == [indices[:2], indices[2:]]
        for run, left, right in runs:
            for i, a, b in zip(run, left, right, strict=True):
                expected_gate = torch.kron(a, b)[[0, 1, 3, 2]]
                torch.testing.assert_close(
                    batch.nodes[i].tensor.reshape(4, 4), expected_gate
                )
        for _ in range(2):
            plan, count = cone.bind_expectation()
            assert _last_rotations.get() is layout
            assert len(plan.nodes) == 2 * count + 33 + 8
            # Rebuild the dense reference after each in-place angle update.
            expected = build(1).expectation_ps(z=list(range(8))).real.sum() ** 4
            actual = plan.contract().real.sum()
            assert abs(expected.item()) > 1e-5
            torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-10)
            grads = torch.autograd.grad(
                actual, angles, allow_unused=True, materialize_grads=True
            )
            torch.testing.assert_close(
                grads,
                torch.autograd.grad(expected, angles),
                atol=1e-11,
                rtol=1e-10,
            )
            with torch.no_grad():
                angles[28].add_(0.19)
    finally:
        _last_rotations.reset(token)


@pytest.mark.parametrize("depth", [6, 7, 8, 9, 10, 12, 14, 16])
def test_bounded_chain_requires_complete_alternating_matchings(
    depth: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from flagquantum.core.ir.circuit import ensure_circuit_ir
    from flagquantum.runtime.executors.tensor_network import training_cone as cones

    width = 32
    c = fq.Circuit(width, device="cpu", dtype=torch.complex128)
    for layer in range(depth):
        for i in range(width):
            (c.ry, c.rx, c.rz)[(layer + i) % 3](i, theta=_rotation(0.04))
        for i in range(layer % 2, width - 1, 2):
            c.cx(i, i + 1)
    ir = ensure_circuit_ir(c)
    assert cones._bounded_chain(ir) == (depth <= 10)
    assert cones._bounded_chain(ir, vectors=True)
    assert not cones._bounded_chain(
        replace(ir, instructions=ir.instructions[:-1]), vectors=True
    )
    instructions = list(ir.instructions)
    instructions[width] = replace(instructions[width], wires=(0, 2))
    assert not cones._bounded_chain(
        replace(ir, instructions=tuple(instructions)), vectors=True
    )
    c.cx(0, width - 1)
    assert not cones._bounded_chain(ensure_circuit_ir(c), vectors=True)
    monkeypatch.setattr(cones, "_SWEEP_NODE_LIMIT", len(ir.instructions) - 1)
    assert not cones._bounded_chain(ir, vectors=True)


def test_prepared_chain_rebinds_crossing_controls_and_gradients() -> None:
    from flagquantum.core.ir.circuit import ensure_circuit_ir
    from flagquantum.runtime.executors.tensor_network.training_cone import TrainingCone

    # Eight sites keep the dense reference small. The last odd matching
    # pulls global Z back to even sites plus the unpaired right endpoint.
    z = (0, 2, 4, 6, 7)
    angles = [_rotation(0.002 * i) for i in range(80)]

    def build(fold: bool) -> fq.Circuit:
        c = fq.Circuit(8, device="cpu", dtype=torch.complex128)
        for layer in range(10):
            for wire in range(8):
                if fold and layer == 9 and wire not in z:
                    continue
                gate = (c.ry, c.rx, c.rz)[(wire + layer) % 3]
                gate(wire, theta=angles[8 * layer + wire])
            if not fold or layer != 9:
                for i in range(layer % 2, 7, 2):
                    c.cx(i, i + 1)
        return c

    cone = TrainingCone(
        ensure_circuit_ir(build(True)),
        ((), (), z),
        torch.device("cpu"),
        (),
        fuse_pairs=True,
        chain=True,
    )
    for _ in range(2):
        plan, count = cone.bind_expectation()
        assert sum(n.name.endswith(":prepared") for n in plan.nodes[:count]) == 4
        assert sum(n.name.endswith(":crossing") for n in plan.nodes[:count]) == 12
        labels = _default_sliced_labels(plan, slice_count=2, world_size=4)
        ordinary = automatic_training_cuts(plan, labels, materialize=True)
        cuts = automatic_training_cuts(plan, labels, materialize=True, chain=True)
        assert (
            cuts is not ordinary and len(cuts.contraction_path) == len(plan.nodes) - 1
        )
        assert cuts.n_slices == 4
        assert cuts.peak_size < ordinary.peak_size
        assert (
            automatic_training_cuts(plan, labels, materialize=True, chain=True) is cuts
        )
        actual = plan.contract_slicing_plan(cuts).real.sum()
        torch.testing.assert_close(actual, plan.contract().real.sum())
        expected = build(False).expectation_ps(z=list(range(8))).real.sum()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(
                actual, angles, allow_unused=True, materialize_grads=True
            ),
            torch.autograd.grad(expected, angles),
            atol=1e-11,
            rtol=1e-10,
        )
        with torch.no_grad():
            angles[0].add_(0.23)
            angles[9].sub_(0.31)


def _square_grid(
    side: int, depth: int, active: int, *, gaps: bool = False, corner_only: bool = False
) -> tuple[fq.Circuit, list[torch.Tensor]]:
    circuit = fq.Circuit(side**2, device="cpu", dtype=torch.complex128)
    params: list[torch.Tensor] = []
    for layer in range(depth):
        for i in range(side**2):
            row, col = divmod(i, side)
            live = min(row, col) >= side - active
            angle = _rotation(0.03 + len(params) * 0.002 if live else 0.0)
            if live:
                params.append(angle)
            (circuit.ry, circuit.rx, circuit.rz)[(row + col + layer) % 3](
                i, theta=angle
            )
        for line in range(side):
            for j in range(layer // 2 % 2, side - 1, 2):
                if (
                    corner_only
                    and 0 < layer < depth - 1
                    and min(line, j) < side - active
                ):
                    continue
                if gaps and 0 < layer < depth - 1 and line == 1 and j in (0, 1):
                    continue
                if gaps and layer in (2, 3) and line == side - 2:
                    continue
                if layer % 2:
                    circuit.cx(j * side + line, (j + 1) * side + line)
                else:
                    circuit.cx(line * side + j, line * side + j + 1)
    return circuit, params


@pytest.mark.parametrize("side,depth", [(6, 10), (8, 8), (10, 7)])
def test_cell_sweep_bounds_and_tape(
    side: int, depth: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.core.ir.circuit import ensure_circuit_ir
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _PACKED_TAPE_LIMIT,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import _bounded_grid

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    c, _ = _square_grid(side, depth, side)
    axes = ((), (), tuple(range(side**2)))
    for world in (4, 8):
        cone = training_cone(c, axes, world)
        assert cone is not None and cone.cell_sweep and cone.fuse_pairs
        plan, _ = cone.bind_expectation()
        labels = _default_sliced_labels(plan, slice_count=2, world_size=world)
        cuts = automatic_training_cuts(plan, labels)
        assert cuts.n_slices in (world, 8)
        assert len(cuts.contraction_path) == len(plan.nodes) - 1
        assert cuts.peak_size <= 1 << 23
        assert (
            sum(step.intermediate_size for step in cuts.contraction_path) * 16
            < _PACKED_TAPE_LIMIT
        )
    c.cx(0, side + 1)
    assert not _bounded_grid(ensure_circuit_ir(c))
    while depth < (10 if side <= 8 else 8):
        # The deeper grids require streamed one-row capture.
        depth += 1
        extended, _ = _square_grid(side, depth, side)
        assert _bounded_grid(ensure_circuit_ir(extended))
    deeper, _ = _square_grid(side, depth + 1, side)
    assert not _bounded_grid(ensure_circuit_ir(deeper))


@pytest.mark.parametrize("side,gaps", [(6, False), (6, True), (12, True)])
def test_cell_sweep_matches_active_corner(
    monkeypatch: pytest.MonkeyPatch, side: int, gaps: bool
) -> None:
    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        execute_sliced_tn_explicit_reverse,
    )

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    # All incoming controls outside the bottom-right corner are zero.
    # The nine live qubits span horizontal and vertical cell boundaries.
    c, params = _square_grid(side, 7, 3, gaps=gaps, corner_only=side == 12)
    cone = training_cone(c, ((), (), tuple(range(side**2))), 4)
    assert cone is not None and cone.cell_sweep
    for _ in range(2):
        small = fq.Circuit(9, device="cpu", dtype=torch.complex128)
        for layer in range(7):
            for i in range(9):
                row, col = divmod(i, 3)
                (small.ry, small.rx, small.rz)[(row + col + layer) % 3](
                    i, theta=params[layer * 9 + i]
                )
            for line in range(3):
                if gaps and layer in (2, 3) and line == 1:
                    continue
                j = 1 - layer // 2 % 2
                if layer % 2:
                    small.cx(j * 3 + line, (j + 1) * 3 + line)
                else:
                    small.cx(line * 3 + j, line * 3 + j + 1)
        ref = small.expectation_ps(z=list(range(9))).real.sum()
        grad = torch.autograd.grad(ref, params)
        plan, _ = cone.bind_expectation()
        labels = _default_sliced_labels(plan, slice_count=2, world_size=4)
        cuts = automatic_training_cuts(plan, labels)
        out = execute_sliced_tn_explicit_reverse(plan, cuts, params)
        torch.testing.assert_close(out.value.real.sum(), ref, rtol=1e-10, atol=1e-12)
        for g, expected in zip(out.parameter_gradients, grad, strict=True):
            torch.testing.assert_close(
                torch.zeros_like(expected) if g is None else g,
                expected,
                rtol=1e-10,
                atol=1e-12,
            )
        with torch.no_grad():
            params[4].add_(0.2)


def test_idle_first_target_stays_in_prepared_matching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    c, _ = _square_grid(6, 8, 6, gaps=True)
    cone = training_cone(c, ((), (), tuple(range(36))), 4)
    assert cone is not None and cone.cell_sweep
    plan, k = cone.bind_expectation()
    assert sum(node.name.endswith(":prepared") for node in plan.nodes[:k]) == 18
    rebound, _ = cone.bind_expectation()
    for a, b in zip(plan.nodes, rebound.nodes, strict=True):
        assert a.labels == b.labels
        torch.testing.assert_close(a.tensor, b.tensor)


def test_deep_grid_recovers_streamed_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _STREAMED_COMPLEX_LIMIT,
    )

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    c, _ = _square_grid(8, 9, 8)
    cone = training_cone(c, ((), (), tuple(range(64))), 4)
    assert cone is not None and cone.cell_sweep
    plan, _ = cone.bind_expectation()
    labels = _default_sliced_labels(plan, slice_count=2, world_size=4)
    cuts = automatic_training_cuts(plan, labels)
    assert 4 <= cuts.n_slices <= 16
    assert len(cuts.contraction_path) == len(plan.nodes) - 1
    assert cuts.peak_size <= 1 << 24
    inputs = sum(x.tensor.numel() for x in plan.nodes)
    writes = sum(x.intermediate_size for x in cuts.contraction_path)
    assert (writes + inputs) * 16 <= _STREAMED_COMPLEX_LIMIT
    assert cuts.total_estimated_cost < 250_000_000_000


@pytest.mark.parametrize("side,depth", [(10, 8), (12, 7)])
def test_grid_uses_bounded_streaming_after_four_cuts_fail(
    side: int, depth: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _STREAMED_COMPLEX_LIMIT,
    )

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    circuit, _ = _square_grid(side, depth, side)
    axes = ((), (), tuple(range(side**2)))
    for world in (4, 8):
        cone = training_cone(circuit, axes, world)
        assert cone is not None and cone.cell_sweep
        plan, _ = cone.bind_expectation()
        labels = _default_sliced_labels(plan, slice_count=2, world_size=world)
        cuts = automatic_training_cuts(plan, labels)
        assert cuts.n_slices == 32
        assert len(cuts.contraction_path) == len(plan.nodes) - 1
        assert cuts.peak_size <= 1 << 24
        inputs = sum(x.tensor.numel() for x in plan.nodes)
        assert inputs * (cuts.n_slices // world) <= 262144
        writes = sum(x.intermediate_size for x in cuts.contraction_path)
        assert (inputs + writes) * 16 <= _STREAMED_COMPLEX_LIMIT
    if side == 12:
        from flagquantum.core.ir.circuit import ensure_circuit_ir
        from flagquantum.runtime.executors.tensor_network.training_cone import (
            _bounded_grid,
        )

        for layers, gaps in ((6, True), (8, False), (8, True)):
            other, _ = _square_grid(side, layers, side, gaps=gaps)
            assert not _bounded_grid(ensure_circuit_ir(other))


def test_dense_grid_recovers_large_single_row(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _LARGE_ROW_LIMIT,
        _STREAMED_COMPLEX_LIMIT,
    )

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    circuit, _ = _square_grid(8, 10, 8)
    for world in (4, 8):
        cone = training_cone(circuit, ((), (), tuple(range(64))), world)
        assert cone is not None and cone.cell_sweep
        plan, _ = cone.bind_expectation()
        labels = _default_sliced_labels(plan, slice_count=2, world_size=world)
        cuts = automatic_training_cuts(plan, labels)
        assert cuts.n_slices == 32 and cuts.peak_size <= 1 << 25
        assert len(cuts.contraction_path) == len(plan.nodes) - 1
        inputs = sum(node.tensor.numel() for node in plan.nodes)
        writes = sum(step.intermediate_size for step in cuts.contraction_path)
        assert _STREAMED_COMPLEX_LIMIT < (writes + inputs) * 16 <= _LARGE_ROW_LIMIT
        assert cuts.total_estimated_cost < 3500000000000

        # Consecutive groups of four local rows vary only in the two
        # bits immediately preceding the round-robin rank suffix.
        end = len(cuts.sliced_labels) - len(labels)
        varying = set(cuts.sliced_labels[end - 2 : end])
        fixed = {node.name for node in plan.nodes if varying.isdisjoint(node.labels)}
        saved = 0
        for step in cuts.contraction_path:
            if step.left in fixed and step.right in fixed:
                fixed.add(f"({step.left},{step.right})")
                saved += step.estimated_cost
        assert 5 * saved >= cuts.per_slice_cost


@pytest.mark.parametrize("world", [4, 8])
def test_streamed_grid_groups_rank_local_rows(
    world: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from itertools import product

    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _ReplayLayout,
        _reuse_streamed_tree,
        _shared_slice_inputs,
    )
    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        _sliced_tn_dag,
    )

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    circuit, _ = _square_grid(8, 9, 8)
    cone = training_cone(circuit, ((), (), tuple(range(64))), world)
    assert cone is not None
    plan, _ = cone.bind_expectation()
    labels = _default_sliced_labels(plan, slice_count=2, world_size=world)
    cuts = automatic_training_cuts(plan, labels)
    dag = _sliced_tn_dag(plan, cuts, None)
    layout = _ReplayLayout.from_dag(dag)
    assignments = [
        tuple(zip(cuts.sliced_labels, values, strict=True))
        for values in product(range(2), repeat=len(cuts.sliced_labels))
    ]
    assert len(assignments) == 16
    for rank in range(world):
        local = assignments[rank::world]
        shared = _shared_slice_inputs(plan.nodes, layout, local)
        assert _reuse_streamed_tree(dag, shared, len(local))


def test_irregular_seven_layer_grid_keeps_complete_boundary_matchings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from flagquantum.core.ir.circuit import ensure_circuit_ir
    from flagquantum.runtime.executors.tensor_network.slice_replay import (
        _STREAMED_COMPLEX_LIMIT,
    )
    from flagquantum.runtime.executors.tensor_network.training_cone import _bounded_grid

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    circuit, _ = _square_grid(12, 7, 12, gaps=True)
    ir = ensure_circuit_ir(circuit)
    assert _bounded_grid(ir)
    ops = ir.instructions
    assert ops[144].name == ops[-1].name == "cx"
    for index in (144, len(ops) - 1):
        assert not _bounded_grid(
            replace(ir, instructions=ops[:index] + ops[index + 1 :])
        )
    for world in (2, 4, 8, 16):
        cone = training_cone(circuit, ((), (), tuple(range(144))), world)
        assert cone is not None and cone.cell_sweep
        plan, _ = cone.bind_expectation()
        labels = _default_sliced_labels(plan, slice_count=2, world_size=world)
        cuts = automatic_training_cuts(plan, labels)
        assert cuts.n_slices == max(4, world)
        assert len(cuts.contraction_path) == len(plan.nodes) - 1
        assert cuts.peak_size <= 1 << 23
        inputs = sum(node.tensor.numel() for node in plan.nodes)
        writes = sum(step.intermediate_size for step in cuts.contraction_path)
        assert (inputs + writes) * cuts.element_size_bytes <= _STREAMED_COMPLEX_LIMIT


@pytest.mark.parametrize("side,world", [(9, 4), (15, 4), (15, 2), (15, 16)])
def test_odd_rows_preserve_unmatched_corner_gradients(
    side: int, world: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
        execute_sliced_tn_explicit_reverse,
    )

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    # Incoming boundary controls are fixed zeros. The bottom-right corner
    # has the same gate families and matching phases as a standalone 3x3.
    circuit, params = _square_grid(side, 6, 3)
    cone = training_cone(circuit, ((), (), tuple(range(side**2))), world)
    assert cone is not None and cone.fuse_pairs and not cone.cell_sweep
    for delta in (0.0, 0.25):
        small, angles = _square_grid(3, 6, 3)
        with torch.no_grad():
            params[8].add_(delta)
            angles[8].add_(delta)
        expected = small.expectation_ps(z=list(range(9))).real.sum()
        gradients = torch.autograd.grad(expected, angles)
        plan, _ = cone.bind_expectation()
        assert not any(node.name.endswith(":prepared") for node in plan.nodes)
        assert any(node.name.endswith(":crossing") for node in plan.nodes) == (
            side == 15
        )
        labels = _default_sliced_labels(plan, slice_count=2, world_size=world)
        cuts = automatic_training_cuts(plan, labels, materialize=True)
        assert cuts.peak_size <= 1 << 20
        result = execute_sliced_tn_explicit_reverse(plan, cuts, params)
        torch.testing.assert_close(
            result.value.real.sum(), expected, rtol=1e-10, atol=1e-12
        )
        for got, ref in zip(result.parameter_gradients, gradients, strict=True):
            torch.testing.assert_close(
                torch.zeros_like(ref) if got is None else got,
                ref,
                rtol=1e-10,
                atol=1e-12,
            )


def test_odd_grid_requires_complete_six_layer_matchings() -> None:
    from flagquantum.core.ir.circuit import ensure_circuit_ir
    from flagquantum.runtime.executors.tensor_network.training_cone import _bounded_grid

    for side, depth, gaps in (
        (7, 6, True),
        (9, 7, False),
        (11, 5, False),
        (8, 6, False),
    ):
        circuit, _ = _square_grid(side, depth, side, gaps=gaps)
        assert not _bounded_grid(ensure_circuit_ir(circuit), odd_rows=True)
