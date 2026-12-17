"""Check precomposed CUDA statevector regions and their cached operands."""

from __future__ import annotations

import hashlib
import json
import os

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.statevector.triton_dense import (
    dense_regions,
    prepare_dense_instructions,
)
from flagquantum.simulation.statevector.triton_program import (
    _dependency_dense_execution,
)


@pytest.mark.unit
def test_precomposed_word_preserves_order_and_uses_bound_values() -> None:
    device = torch.device("cpu")
    c = fq.Circuit(3, dtype=torch.complex64)
    c.cx(2, 0)
    c.ry(0, 0.32)
    c.rxx(0, 1, 0.47)
    c.rx(2, -0.21)
    original = c.to_ir().instructions
    region = ((0, len(original), (0, 1, 2)),)

    lowered, positions = prepare_dense_instructions(original, region, device)
    again, _ = prepare_dense_instructions(original, region, device)
    changed = (*original[:-1], Instruction("rx", (2,), params={"theta": 0.44}))
    changed_lowered, _ = prepare_dense_instructions(changed, region, device)

    assert positions == {0}
    assert lowered[0].wires == (0, 1, 2)
    assert lowered[0].matrix is again[0].matrix
    assert not torch.allclose(lowered[0].matrix, changed_lowered[0].matrix)
    torch.testing.assert_close(lowered[0].matrix[:, 0], c.state().reshape(-1))


@pytest.mark.unit
def test_dense_regions_keep_permutation_and_tensor_parameter_programs() -> None:
    cx = Instruction("cx", (1, 0))
    assert not dense_regions((cx,) * 24)
    ry = Instruction("ry", (2,), params={"theta": 0.3})
    assert dense_regions((cx, ry) * 12) == ((0, 24, (0, 1, 2)),)
    angle = torch.tensor(0.4, requires_grad=True)
    bound = Instruction("ry", (1,), params={"theta": angle})
    assert not dense_regions(((cx, ry) * 12) + (bound,))


@pytest.mark.unit
def test_dependency_precomposition_preserves_each_wire_order() -> None:
    circuit = fq.Circuit(5, dtype=torch.complex64)
    for step in range(4):
        circuit.cx(0, 1).rx(3, 0.15 + 0.04 * step)
        circuit.ry(0, -0.26).cx(3, 4)
        circuit.rzz(1, 2, 0.31).ry(4, 0.41)
    circuit.cx(2, 3).rx(3, 0.51).ry(4, 0.42)
    instructions = circuit.to_ir().instructions
    qubits = tuple(item.wires for item in instructions)
    names = tuple(item.name for item in instructions)
    candidate = _dependency_dense_execution(qubits, names)
    assert candidate is not None
    assert candidate.order
    for wire in range(5):
        assert [i for i in candidate.order if wire in qubits[i]] == [
            i for i, operands in enumerate(qubits) if wire in operands
        ]
    assert any(4 <= end - start < 16 for start, end, _ in candidate.regions)
    ordered = tuple(instructions[index] for index in candidate.order)
    lowered, positions = prepare_dense_instructions(
        ordered, candidate.regions, torch.device("cpu")
    )
    assert len(positions) >= 2
    actual = fq.run(fq.CircuitIR(n_wires=5, instructions=lowered)).statevector()
    torch.testing.assert_close(actual.reshape(-1), circuit.state().reshape(-1))


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("wires", [(0, 4), (0, 3, 8), (6, 7, 8)])
def test_dense_region_kernel_matches_arbitrary_matrix_application(
    wires: tuple[int, ...],
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.amplitude_tile import (
        launch_dense_region,
    )
    from flagquantum.simulation.kernels.triton.statevector.program import launch_matrix

    generator = torch.Generator(device="cuda").manual_seed(37623)
    state = torch.randn(
        1, 512, dtype=torch.complex64, device="cuda", generator=generator
    )
    size = 1 << len(wires)
    matrix = torch.randn(
        size, size, dtype=state.dtype, device=state.device, generator=generator
    )
    expected = launch_matrix(state, matrix, wires)
    actual = launch_dense_region(state, matrix, wires)
    torch.testing.assert_close(actual, expected, atol=4e-6, rtol=4e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("wires", [(7, 8), (6, 7, 8)])
def test_contiguous_dense_matmul_matches_arbitrary_matrix_application(
    wires: tuple[int, ...],
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.program import launch_matrix
    from flagquantum.simulation.statevector.triton_program import _launch_dense_matmul

    generator = torch.Generator(device="cuda").manual_seed(6411)
    state = torch.randn(
        1, 512, dtype=torch.complex64, device="cuda", generator=generator
    )
    dim = 1 << len(wires)
    matrix = torch.randn(
        dim, dim, dtype=state.dtype, device=state.device, generator=generator
    )
    expected = launch_matrix(state, matrix, wires)
    torch.testing.assert_close(_launch_dense_matmul(state, matrix), expected)


@pytest.mark.gpu
@pytest.mark.triton
def test_precomposed_and_gate_word_share_runtime_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector import amplitude_tile

    kernel = amplitude_tile._apply_runtime_amplitude_tile
    hashes = []

    class RecordBinary:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def record(*args, **kwargs):
                compiled = launch(*args, **kwargs)
                hashes.append(compiled.hash)
                return compiled

            return record

    monkeypatch.setattr(amplitude_tile, "_apply_runtime_amplitude_tile", RecordBinary())
    state = torch.zeros((1, 512), dtype=torch.complex64, device="cuda")
    two = torch.eye(4, dtype=state.dtype, device=state.device)
    three = torch.eye(8, dtype=state.dtype, device=state.device)
    amplitude_tile.launch_amplitude_tile(
        state, (two, two), ((0, 4), (4, 8)), ("", ""), runtime_gates=True
    )
    amplitude_tile.launch_dense_region(state, three, (0, 4, 8))
    assert len(hashes) == 2 and hashes[0] == hashes[1]


@pytest.mark.unit
def test_runtime_tile_artifact_requires_matching_source_and_integrity(tmp_path) -> None:
    from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
        ARTIFACT_NAME,
        _identity,
        _read_binary,
    )

    binary = b"cubin fixture"
    manifest = {**_identity("source"), "sha256": hashlib.sha256(binary).hexdigest()}
    (tmp_path / f"{ARTIFACT_NAME}.json").write_text(json.dumps(manifest))
    (tmp_path / f"{ARTIFACT_NAME}.cubin").write_bytes(binary)
    assert _read_binary(tmp_path, "source") == binary
    assert _read_binary(tmp_path, "different source") is None
    _read_binary.cache_clear()
    (tmp_path / f"{ARTIFACT_NAME}.cubin").write_bytes(b"corrupted fixture")
    assert _read_binary(tmp_path, "source") is None


@pytest.mark.gpu
@pytest.mark.triton
def test_offline_runtime_tile_uses_current_stream_without_compiling(
    monkeypatch,
) -> None:
    if not os.environ.get("FQ_TRITON_AOT_DIRECTORY") or not torch.cuda.is_available():
        pytest.skip("requires a built SM80 tile artifact")
    triton = pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.amplitude_tile import (
        launch_dense_region,
    )
    from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
        runtime_tile_aot_function,
    )

    launches = []
    monkeypatch.setattr(
        triton.knobs.compilation, "listener", lambda **report: launches.append(report)
    )
    stream = torch.cuda.Stream()
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.stream(stream):
        state = torch.randn(1, 1024, dtype=torch.complex64, device=device)
        assert runtime_tile_aot_function(device, 3) is not None
        for wires in ((1, 4, 8), (7, 8, 9)):
            matrix = torch.randn(8, 8, dtype=state.dtype, device=device)
            rest = tuple(wire for wire in range(10) if wire not in wires)
            perm = (*rest, *wires)
            grouped = state.reshape((2,) * 10).permute(perm).reshape(-1, 8)
            inverse = tuple(perm.index(wire) for wire in range(10))
            expected = (grouped @ matrix.T).reshape((2,) * 10).permute(inverse)
            result = launch_dense_region(state, matrix, wires)
            torch.testing.assert_close(
                result, expected.reshape_as(state), rtol=4e-6, atol=4e-6
            )
    assert launches == []
