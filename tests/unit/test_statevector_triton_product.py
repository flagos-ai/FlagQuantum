"""Check zero-state product prefixes for the Triton CUDA route."""

from __future__ import annotations

from ctypes import c_void_p
from pathlib import Path
from typing import Literal

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.statevector.triton_product import (
    _product_partition,
    absorb_product_prefix_regions,
    materialize_product_prefix,
    materialize_product_subsystem,
    prepare_product_prefix,
    prepare_product_subsystem,
    product_prefix_word,
    wide_basis_partition,
)

pytestmark = pytest.mark.unit


def test_connected_wide_prefix_stops_before_merging_large_components() -> None:
    groups = ((0, 4, 8, 12, 16), (1, 5, 9, 13, 17), (2, 6, 10, 14, 18))
    regions = tuple(
        pair for group in groups for pair in zip(group[:-1], group[1:], strict=True)
    )
    bridge = (groups[0][-1], groups[1][0])
    partition = wide_basis_partition((*regions, bridge, (24, 25)), 30)
    assert partition is not None
    assert partition.length == len(regions)
    for group in groups:
        assert group in partition.groups
    assert sum(len(partition.groups[i]) for i in partition.left) <= 16
    assert (
        sum(
            len(group)
            for i, group in enumerate(partition.groups)
            if i not in partition.left
        )
        <= 16
    )
    assert wide_basis_partition(tuple((i, i + 1) for i in range(20)), 30) is None


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("connected", [False, True])
def test_wide_basis_prefix_preserves_pair_order_and_zero_spectators(connected) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.program import launch_matrix
    from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
        indexed_product_aot_function,
    )
    from flagquantum.simulation.statevector.triton_product import (
        materialize_wide_basis_prefix,
    )

    device = torch.device("cuda:0")
    function = indexed_product_aot_function(device, wide=True)
    if function is None:
        pytest.skip("requires a compatible wide indexed product artifact")
    n_qubits = 17
    pairs = ((16, 1), (2, 9), (11, 0), (7, 5), (6, 3), (10, 8), (12, 13), (4, 15))
    partition = None
    if connected:
        pairs += ((0, 16), (5, 6), (7, 1), (16, 11))
        partition = wide_basis_partition(pairs, n_qubits)
        assert partition is not None
        assert partition.length == len(pairs)
    rng = torch.Generator().manual_seed(875)
    matrices = tuple(
        (torch.randn((len(pairs), 4, 4), generator=rng, dtype=torch.complex64) / 2).to(
            device
        )
    )
    expected = torch.zeros((1, 1 << n_qubits), dtype=torch.complex64, device=device)
    expected[0, 0] = 1
    for matrix, pair in zip(matrices, pairs, strict=True):
        expected = launch_matrix(expected, matrix, pair)
    actual = materialize_wide_basis_prefix(
        function,
        tuple(matrix.cpu() for matrix in matrices),
        pairs,
        n_qubits,
        device,
        partition=partition,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_absorb_only_complete_leading_dense_regions() -> None:
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    circuit = fq.Circuit(11, dtype=torch.complex64)
    for wire in range(11):
        circuit.h(wire)
    prefix = product_prefix_word(circuit.to_ir().instructions)
    circuit.cx(7, 1).ry(5, 0.19).rzz(9, 0, 0.37).cx(0, 6)
    circuit.cx(2, 8).ry(3, 0.53)
    circuit.rxx(1, 6, 0.28).rz(9, 0.64)
    expected = circuit.state().reshape(1, -1)
    circuit.cx(3, 0)
    tail = circuit.to_ir().instructions[len(prefix) :]
    regions = (
        (0, 2, (1, 5, 7)),
        (2, 4, (0, 6, 9)),
        (4, 6, (2, 3, 8)),
        (6, 8, (1, 6, 9)),
        (8, 9, (0, 3)),
    )
    device = torch.device("cpu")
    consumed, subsystem = absorb_product_prefix_regions(
        prefix, tail, regions, 11, device
    )
    assert consumed == 8 and subsystem is not None
    torch.testing.assert_close(
        materialize_product_prefix(subsystem, 11, "cpu"), expected
    )

    assert absorb_product_prefix_regions(prefix, tail, regions[1:], 11, device) == (
        0,
        None,
    )
    nonuniform = (*prefix, (10, "ry", (("theta", 0.23),)))
    assert absorb_product_prefix_regions(nonuniform, tail, regions, 11, device) == (
        0,
        None,
    )


@pytest.mark.gpu
@pytest.mark.triton
def test_indexed_product_prefix_preserves_interleaved_wire_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
        indexed_product_aot_function,
    )

    device = torch.device("cuda:0")
    if indexed_product_aot_function(device) is None:
        pytest.skip("requires a compatible indexed product artifact")

    circuit = fq.Circuit(20, dtype=torch.complex64)
    for wire in range(20):
        circuit.h(wire)
    prefix = product_prefix_word(circuit.to_ir().instructions)
    regions = []
    for wire in range(5):
        a, b, c = wire, wire + 5, wire + 10
        circuit.ry(a, 0.12 + wire / 10).rxx(b, c, -0.21).cx(a, c)
        regions.append((3 * wire, 3 * wire + 3, (a, b, c)))
    circuit.rxx(1, 0, 0.34).rzz(0, 2, 0.41).cx(3, 0).cx(0, 15)
    regions.extend((15 + i, 16 + i, (0, wire)) for i, wire in enumerate((1, 2, 3, 15)))
    expected = circuit.state().reshape(1, -1)
    circuit.rxx(4, 0, 0.28).cz(4, 17)
    regions.append((19, 21, (0, 4, 17)))
    tail = circuit.to_ir().instructions[len(prefix) :]
    consumed, product = absorb_product_prefix_regions(
        prefix, tail, tuple(regions), 20, device
    )
    assert consumed == len(tail) - 2 and product is not None

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        result = materialize_product_prefix(product, 20, str(device))
    stream.synchronize()
    torch.testing.assert_close(result.cpu(), expected)
    result.zero_()
    torch.testing.assert_close(
        materialize_product_prefix(product, 20, str(device)).cpu(), expected
    )

    from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot
    from flagquantum.simulation.statevector.triton_dense import (
        PRECOMPOSED_GATE,
        prepare_dense_instructions,
    )
    from flagquantum.simulation.statevector.triton_program import evolve_matrix_program

    if (
        runtime_tile_aot.runtime_tile_aot_function(device, 3, kind="inplace")
        is not None
    ):
        dense, _ = prepare_dense_instructions(
            tail[consumed:], ((0, 2, (0, 4, 17)),), device
        )
        matrix = dense[0].matrix
        assert matrix is not None
        launched_sizes: list[int] = []
        launch = runtime_tile_aot.launch_inplace_tile_aot

        def track(
            function: c_void_p,
            state: torch.Tensor,
            matrix: torch.Tensor,
            bits: tuple[int, ...],
            grid: int,
            *,
            kind: Literal["inplace", "inplace-strided"],
        ) -> None:
            launched_sizes.append(state.numel())
            launch(function, state, matrix, bits, grid, kind=kind)

        monkeypatch.setattr(runtime_tile_aot, "launch_inplace_tile_aot", track)
        with torch.cuda.stream(stream):
            finished = evolve_matrix_program(
                (matrix,),
                qubits=((0, 4, 17),),
                n_qubits=20,
                device=str(device),
                gate_names=(PRECOMPOSED_GATE,),
                initial_product=product,
                inplace_dense_regions=True,
            )
        stream.synchronize()
        assert launched_sizes == [1 << 17]
        torch.testing.assert_close(finished.cpu(), circuit.state().reshape(1, -1))
        if runtime_tile_aot.product_expansion_aot_function(device) is not None:
            with monkeypatch.context() as fallback_only:
                fallback_only.setattr(
                    runtime_tile_aot, "product_expansion_aot_function", lambda _: None
                )
                expanded = evolve_matrix_program(
                    (matrix,),
                    qubits=((0, 4, 17),),
                    n_qubits=20,
                    device=str(device),
                    gate_names=(PRECOMPOSED_GATE,),
                    initial_product=product,
                    inplace_dense_regions=True,
                )
            assert torch.equal(finished, expanded)

    monkeypatch.setenv("FQ_TRITON_AOT_DIRECTORY", str(tmp_path))
    fallback, _ = absorb_product_prefix_regions(
        prefix, tail, tuple(regions), 20, device
    )
    assert fallback == 12


def test_uniform_prefix_uses_scalar_fill() -> None:
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    circuit = fq.Circuit(8, dtype=torch.complex64)
    for wire in range(8):
        circuit.h(wire)
    circuit.rx(5, 0.37)
    instructions = circuit.to_ir().instructions
    count, prefix = prepare_product_prefix(instructions, 8, torch.device("cpu"))

    assert count == 9
    assert isinstance(prefix, complex)
    actual = materialize_product_prefix(prefix, 8, "cpu")
    torch.testing.assert_close(actual.reshape(-1), circuit.state().reshape(-1))


def test_nonuniform_prefix_preserves_order_and_untouched_wires() -> None:
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    circuit = fq.Circuit(9, dtype=torch.complex64)
    for wire in reversed(range(9)):
        if wire != 4:
            circuit.ry(wire, 0.14 + 0.08 * wire)
    circuit.rz(1, -0.7)
    circuit.rx(1, 0.9)
    expected = circuit.state().reshape(-1)
    unary = circuit.to_ir().instructions
    word = (*unary, Instruction("cx", (1, 4)), Instruction("x", (3,)))
    device = torch.device("cpu")

    count, prefix = prepare_product_prefix(word, 9, device)
    _, cached = prepare_product_prefix(word, 9, device)
    assert count == len(unary)
    assert isinstance(prefix, tuple)
    assert cached is prefix
    torch.testing.assert_close(
        materialize_product_prefix(prefix, 9, "cpu").reshape(-1), expected
    )


def test_product_prefix_leaves_tensor_bindings_on_existing_path() -> None:
    word = tuple(Instruction("h", (wire,)) for wire in range(8))
    bound = Instruction(
        "ry", (7,), params={"theta": torch.tensor(0.3, requires_grad=True)}
    )
    assert prepare_product_prefix(
        (*word, Instruction("cx", (0, 7)), bound), 8, torch.device("cpu")
    ) == (0, None)


@pytest.mark.parametrize(
    ("active", "nonuniform"),
    [((6, 7, 8), False), ((6, 7, 8), True), ((0, 4, 8), False), ((3, 8), False)],
)
def test_product_subsystem_matches_full_state(active, nonuniform) -> None:
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    circuit = fq.Circuit(9, dtype=torch.complex64)
    for wire in range(9):
        if nonuniform or wire in active:
            circuit.ry(wire, 0.12 + 0.07 * wire).rz(wire, 0.13 - 0.02 * wire)
        else:
            circuit.h(wire)
    for i in range(8):
        circuit.cx(active[-1], active[0]).ry(active[1], 0.2 + i * 0.03)
        circuit.rzz(active[0], active[-1], -0.37).rz(active[-1], 0.12)

    instructions = circuit.to_ir().instructions
    prefix = product_prefix_word(instructions)
    subsystem = prepare_product_subsystem(
        prefix, instructions[len(prefix) :], 9, torch.device("cpu")
    )
    assert subsystem is not None
    expected = circuit.state().reshape(1, -1)
    actual = materialize_product_subsystem(subsystem, 9, "cpu")
    torch.testing.assert_close(actual, expected)
    actual.zero_()
    torch.testing.assert_close(
        materialize_product_subsystem(subsystem, 9, "cpu"), expected
    )


def test_product_subsystem_keeps_unsupported_layouts_on_existing_path() -> None:
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    circuit = fq.Circuit(9, dtype=torch.complex64)
    for wire in range(9):
        circuit.ry(wire, 0.15 + 0.1 * wire)
    prefix = product_prefix_word(circuit.to_ir().instructions)
    tail = (Instruction("cx", (4, 1)), Instruction("cx", (1, 8))) * 8
    device = torch.device("cpu")
    assert prepare_product_subsystem(prefix, tail, 9, device) is None
    assert (
        prepare_product_subsystem(prefix, (*tail, Instruction("cx", (7, 8))), 9, device)
        is None
    )


def test_product_components_preserve_interleaved_wire_and_gate_order() -> None:
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    circuit = fq.Circuit(11, dtype=torch.complex64)
    for wire in range(11):
        circuit.ry(wire, 0.12 + 0.06 * wire).rz(wire, 0.14 - 0.025 * wire)
    for step in range(6):
        circuit.cx(3, 0).ry(0, 0.23 + 0.01 * step)
        circuit.rzz(4, 1, -0.63).rx(4, 0.32)
        circuit.cx(8, 5).rz(8, 0.41)
        circuit.ry(10, -0.18).rxx(9, 6, 0.29)
    instructions = circuit.to_ir().instructions
    prefix = product_prefix_word(instructions)
    tail = instructions[len(prefix) :]
    device = torch.device("cpu")
    recipe = prepare_product_subsystem(prefix, tail, 11, device)
    assert isinstance(recipe, tuple)
    assert prepare_product_subsystem(prefix, tail, 11, device) is recipe
    expected = circuit.state().reshape(1, -1)
    actual = materialize_product_subsystem(recipe, 11, "cpu")
    torch.testing.assert_close(actual, expected)
    actual.zero_()
    torch.testing.assert_close(
        materialize_product_subsystem(recipe, 11, "cpu"), expected
    )


def test_product_partition_moves_cut_without_splitting_a_component() -> None:
    partition = _product_partition(24, ((2, 3), (8, 9), (11, 12), (14, 15)))
    assert partition is not None
    assert partition.cut == 11
    assert partition.owners[11] == partition.owners[12]
    assert _product_partition(24, ((8, 18), (0, 1), (21, 22))) is None
    assert _product_partition(24, tuple((i, i + 1) for i in range(23))) is None
