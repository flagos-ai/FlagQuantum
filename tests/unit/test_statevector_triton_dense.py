"""Check precomposed CUDA statevector regions and their cached operands."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.statevector.triton.dense import (
    dense_regions,
    prepare_dense_instructions,
)
from flagquantum.simulation.statevector.triton.tiles import (
    _dependency_dense_execution,
    _matrix_program_steps,
    _pair_local_dense_execution,
)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("wires", [((0, 3), (1, 4), (2, 5)), ((8, 1), (3, 7), (6, 2))])
def test_six_wire_factors_match_separate_updates(
    wires: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.factors.triple import (
        launch_factor_triple,
    )
    from flagquantum.simulation.kernels.triton.statevector.program import launch_matrix

    generator = torch.Generator().manual_seed(46)
    state = torch.randn((1, 512), dtype=torch.complex64, generator=generator).cuda()
    first, second, third = torch.randn(
        (3, 4, 4), dtype=torch.complex64, generator=generator
    ).cuda()
    matrices = (first, second, third)
    expected = state
    for matrix, pair in zip(matrices, wires, strict=True):
        expected = launch_matrix(expected, matrix, pair)
    torch.testing.assert_close(launch_factor_triple(state, matrices, wires), expected)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize(
    "wires",
    [((7, 0), (1, 3), (4, 5), (8, 9)), ((0, 11), (2, 5), (4, 10), (6, 1))],
)
def test_eight_wire_factors_match_separate_updates(wires) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.factors.quad import (
        launch_factor_quad,
    )
    from flagquantum.simulation.kernels.triton.statevector.program import launch_matrix

    generator = torch.Generator().manual_seed(371)
    state = torch.randn((1, 1 << 12), dtype=torch.complex64, generator=generator).cuda()
    matrices = tuple(
        torch.randn((4, 4, 4), dtype=torch.complex64, generator=generator).cuda()
    )
    expected = state
    for matrix, pair in zip(matrices, wires, strict=True):
        expected = launch_matrix(expected, matrix, pair)
    torch.testing.assert_close(launch_factor_quad(state, matrices, wires), expected)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize(
    ("kind", "wires"),
    [
        ("factor-pair", ((0, 4), (3, 7))),
        ("factor-triple", ((0, 4), (3, 7), (6, 10))),
        ("factor-quad", ((7, 0), (1, 3), (4, 5), (11, 9))),
        ("factor-star", ((0, 7), (7, 3), (1, 7), (4, 5), (11, 4), (4, 9))),
        ("factor-mixed", ((7, 0), (3, 7), (7, 1), (5, 4), (5, 11), (9, 11))),
        (
            "factor-ring",
            ((7, 0), (3, 0), (1, 3), (1, 7), (4, 5), (11, 5), (11, 9), (4, 9)),
        ),
        ("factor-chain", ((7, 0), (0, 3), (3, 1), (4, 5), (5, 11), (11, 9))),
        ("factor-chain", ((0, 7), (3, 0), (1, 3), (4, 5), (11, 5), (11, 9))),
        ("factor-bridge", ((7, 0), (1, 3), (4, 5), (11, 9), (7, 3), (5, 11))),
        ("factor-bridge", ((7, 0), (1, 3), (4, 5), (11, 9), (0, 1), (4, 9))),
        ("grouped-matrix", ((7, 0),)),
        ("wide-matrix1", ((11,),)),
        ("wide-matrix2", ((0, 11),)),
    ],
)
def test_wide_matrix_aot_matches_cuda_runtime(kind, wires) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.program import launch_matrix
    from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
        launch_wide_matrix_aot,
        wide_matrix_aot_functions,
    )

    device = torch.device("cuda:0")
    functions = wide_matrix_aot_functions(device, (kind,))
    if functions is None:
        pytest.skip("requires a compatible wide-matrices artifact")
    state = torch.randn((1, 1 << 12), dtype=torch.complex64, device=device)
    matrices = tuple(
        torch.randn((1 << len(pair),) * 2, dtype=torch.complex64, device=device)
        for pair in wires
    )
    bits = tuple(11 - wire for pair in wires for wire in pair)

    def compare(ops):
        expected = state
        for matrix, pair in zip(ops, wires, strict=True):
            expected = launch_matrix(expected, matrix, pair)
        actual = launch_wide_matrix_aot(functions[kind], kind, state, ops, bits)
        return actual, expected

    actual, expected = compare(matrices)
    if kind in (
        "factor-bridge",
        "factor-chain",
        "factor-star",
        "factor-mixed",
        "factor-ring",
    ):
        # Several unconstrained random matrices amplify the state norm.
        # Check relative error before testing unitary inputs elementwise.
        norm = torch.linalg.vector_norm
        assert norm(actual - expected) < 1e-6 * norm(expected)
        actual, expected = compare(
            tuple(torch.linalg.qr(m).Q.contiguous() for m in matrices)
        )
    torch.testing.assert_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize(
    "wires", [((0, 2), (1, 3)), ((4, 1), (3, 0)), ((0, 8), (3, 6))]
)
def test_disjoint_cuda_factors_match_two_matrix_updates(
    wires: tuple[tuple[int, ...], tuple[int, ...]],
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.factors.pair import (
        launch_factor_pair,
    )
    from flagquantum.simulation.kernels.triton.statevector.program import launch_matrix

    generator = torch.Generator().manual_seed(82)
    state = torch.randn((1, 512), dtype=torch.complex64, generator=generator).cuda()
    first, second = torch.randn(
        (2, 4, 4), dtype=torch.complex64, generator=generator
    ).cuda()
    expected = launch_matrix(launch_matrix(state, first, wires[0]), second, wires[1])
    actual = launch_factor_pair(state, (first, second), wires)
    torch.testing.assert_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("wires", [(0, 2), (2, 0), (0, 8)])
def test_cuda_two_wire_matrix_preserves_operand_order(wires: tuple[int, int]) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.program import launch_matrix

    generator = torch.Generator().manual_seed(42)
    state = torch.randn((1, 512), dtype=torch.complex64, generator=generator)
    matrix = torch.randn((4, 4), dtype=torch.complex64, generator=generator)
    # Compute the arbitrary matrix action with explicit axis ordering.
    order = (*wires, *(wire for wire in range(9) if wire not in wires))
    inverse = tuple(order.index(wire) for wire in range(9))
    columns = state.view((2,) * 9).permute(order).reshape(4, -1)
    expected = (matrix @ columns).view((2,) * 9).permute(inverse).reshape(1, -1)
    actual = launch_matrix(state.cuda(), matrix.cuda(), wires).cpu()
    torch.testing.assert_close(actual, expected)


@pytest.mark.unit
def test_pair_fusion_only_moves_unary_gates_across_disjoint_wires() -> None:
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    circuit = fq.Circuit(4, dtype=torch.complex64)
    circuit.ry(0, 0.5).rx(1, 0.4).rz(2, -0.3).ry(3, 0.2)
    circuit.cx(3, 1).rxx(2, 0, 0.4).rz(3, 0.15).h(1).cz(1, 3)
    instructions = circuit.to_ir().instructions
    qubits = tuple(item.wires for item in instructions)
    planned = _pair_local_dense_execution(qubits)
    assert planned is not None and len(planned.regions) == 3
    for wire in range(4):
        assert [i for i in planned.order if wire in qubits[i]] == [
            i for i, operands in enumerate(qubits) if wire in operands
        ]
    ordered = tuple(instructions[i] for i in planned.order)
    lowered, _ = prepare_dense_instructions(
        ordered, planned.regions, torch.device("cpu")
    )
    actual = fq.run(fq.CircuitIR(n_wires=4, instructions=lowered)).statevector()
    torch.testing.assert_close(actual.reshape(-1), circuit.state().reshape(-1))


@pytest.mark.unit
def test_controlled_phase_regions_respect_hadamard_boundaries() -> None:
    qubits = ((0,), (0, 1), (2, 0), (1,), (1, 2), (1, 3))
    names = ("h", "cphase", "cphase", "h", "cphase", "cphase")
    steps = tuple(
        _matrix_program_steps(qubits, names, n_qubits=24, cuda=True, gradients=False)
    )
    assert steps == (
        ("single_qubit_region", 0, 1),
        ("diagonal_region", 1, 3),
        ("single_qubit_region", 3, 4),
        ("diagonal_region", 4, 6),
    )


@pytest.mark.unit
def test_precomposed_word_preserves_order_and_uses_bound_values() -> None:
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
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
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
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


@pytest.mark.unit
@pytest.mark.parametrize("blocked", [False, True])
def test_dependency_precomposition_absorbs_a_skipped_gate(blocked: bool) -> None:
    pytest.importorskip("numpy", reason="CUDA host-side matrix preparation")
    circuit = fq.Circuit(7, dtype=torch.complex64)
    circuit.rxx(1, 0, 0.3)
    for _ in range(4):
        circuit.rx(3, 0.4).cx(3, 4).ry(4, 0.7)
    if blocked:
        circuit.cx(0, 6)
    for _ in range(5):
        circuit.rx(2, 0.5)
    circuit.cx(2, 1).rzz(1, 0, 0.2)
    instructions = circuit.to_ir().instructions
    qubits = tuple(item.wires for item in instructions)
    names = tuple(item.name for item in instructions)

    candidate = _dependency_dense_execution(qubits, names)
    assert candidate is not None
    order = candidate.order or tuple(range(len(instructions)))
    absorbed = any(0 in order[start:stop] for start, stop, _ in candidate.regions)
    assert absorbed is not blocked
    for wire in range(7):
        assert [index for index in order if wire in qubits[index]] == [
            index for index, operands in enumerate(qubits) if wire in operands
        ]
    ordered = tuple(instructions[index] for index in order)
    lowered, _ = prepare_dense_instructions(
        ordered, candidate.regions, torch.device("cpu")
    )
    actual = fq.run(fq.CircuitIR(n_wires=7, instructions=lowered)).statevector()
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
    from flagquantum.simulation.kernels.triton.statevector.program import launch_matrix
    from flagquantum.simulation.kernels.triton.statevector.tiles.amplitude import (
        launch_dense_region,
    )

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
    from flagquantum.simulation.statevector.triton.program import _launch_dense_matmul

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
    tmp_path: Path,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.tiles import (
        amplitude as amplitude_tile,
    )

    monkeypatch.setenv("FQ_TRITON_AOT_DIRECTORY", str(tmp_path))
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
@pytest.mark.parametrize(
    ("kind", "source_file"),
    [
        ("runtime", False),
        ("matrix1", False),
        ("matrix2", False),
        ("matrix1", True),
        ("matrix2", True),
    ],
)
def test_runtime_tile_artifact_requires_matching_source_and_integrity(
    tmp_path, kind, source_file
) -> None:
    from flagquantum.simulation.kernels.triton.statevector.aot.catalog import _ARTIFACTS
    from flagquantum.simulation.kernels.triton.statevector.aot.validation import (
        _identity,
        _read_binary,
    )

    name = _ARTIFACTS[kind][0]
    binary = b"cubin fixture"
    manifest = {
        **_identity("source", kind=kind, source_file=source_file),
        "sha256": hashlib.sha256(binary).hexdigest(),
    }
    (tmp_path / f"{name}.json").write_text(json.dumps(manifest))
    (tmp_path / f"{name}.cubin").write_bytes(binary)
    assert (
        _read_binary(tmp_path, "source", kind=kind, source_file=source_file) == binary
    )
    assert (
        _read_binary(tmp_path, "different source", kind=kind, source_file=source_file)
        is None
    )
    _read_binary.cache_clear()
    (tmp_path / f"{name}.cubin").write_bytes(b"corrupted fixture")
    assert _read_binary(tmp_path, "source", kind=kind, source_file=source_file) is None


@pytest.mark.gpu
@pytest.mark.triton
def test_offline_small_matrices_start_without_importing_triton() -> None:
    directory = os.environ.get("FQ_TRITON_AOT_DIRECTORY")
    if not directory or not torch.cuda.is_available():
        pytest.skip("requires built SM80 matrix artifacts")
    for width in (1, 2):
        manifest = Path(directory) / f"matrix_sm80_w{width}.json"
        if not manifest.exists() or "source_sha256" not in json.loads(
            manifest.read_text()
        ):
            pytest.skip("requires both source-verified SM80 matrix artifacts")

    source = dedent("""\
        import sys

        import torch

        import flagquantum as fq

        options = fq.ExecutionOptions(backend="triton", device="cuda:0")
        plan = fq.plan(fq.Circuit(2).h(0).cx(0, 1), options=options)
        state = fq.run(plan).statevector()
        expected = torch.tensor([[2**-0.5, 0, 0, 2**-0.5]], dtype=torch.complex64)
        torch.testing.assert_close(state.cpu(), expected)
        assert "triton" not in sys.modules
        """)
    result = subprocess.run(
        [sys.executable, "-c", source], capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.gpu
@pytest.mark.triton
def test_offline_small_matrices_skip_jit_on_the_current_stream(monkeypatch) -> None:
    directory = os.environ.get("FQ_TRITON_AOT_DIRECTORY")
    if not directory or not torch.cuda.is_available():
        pytest.skip("requires built SM80 matrix artifacts")
    if not all(
        (Path(directory) / f"matrix_sm80_w{width}.json").exists() for width in (1, 2)
    ):
        pytest.skip("requires both SM80 matrix manifests")

    import triton

    import flagquantum as fq
    from flagquantum.runtime.executors.statevector import triton_local
    from flagquantum.simulation.kernels.triton.statevector import program
    from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
        small_matrix_aot_functions,
    )

    def forbid_jit(*args, **kwargs):
        pytest.fail("an offline matrix schedule initialized the Triton launcher")

    monkeypatch.setattr(triton_local, "require_nvidia_triton_target", forbid_jit)
    monkeypatch.setattr(program._apply_matrix, "run", forbid_jit)
    circuit = fq.Circuit(6).ry(4, 0.37).cx(4, 0).rx(1, -0.57).rzz(5, 1, 0.29)
    expected = fq.run(
        circuit, options=fq.ExecutionOptions(backend="pytorch", device="cpu")
    ).statevector()
    device = torch.device("cuda", torch.cuda.current_device())
    options = fq.ExecutionOptions(backend="triton", device=str(device))
    plan = fq.plan(circuit, options=options)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        actual = fq.run(plan).statevector()
        torch.testing.assert_close(actual, expected.to(device))
        functions = small_matrix_aot_functions(device, (1, 2))
        assert functions is not None
        with monkeypatch.context() as debug:
            debug.setattr(triton.knobs.runtime, "debug", True)
            assert small_matrix_aot_functions(device, (1, 2)) is None
        assert small_matrix_aot_functions(device, (1, 2)) == functions


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("wires", [(0, 3, 6), (1, 5, 9), (7, 8, 9)])
def test_inplace_precomposed_tile_preserves_matrix_and_matches_out_of_place(wires):
    directory = os.environ.get("FQ_TRITON_AOT_DIRECTORY")
    if not directory or not torch.cuda.is_available():
        pytest.skip("requires SM80 inplace artifacts")
    if not (Path(directory) / "inplace_tile_sm80_w3.json").exists():
        pytest.skip("requires the inplace bundle")

    from flagquantum.simulation.kernels.triton.statevector.tiles.amplitude import (
        try_launch_dense_tile_aot,
    )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        state = torch.randn(1, 1024, dtype=torch.complex64, device="cuda")
        matrix = torch.linalg.qr(
            torch.randn(8, 8, dtype=state.dtype, device=state.device)
        )[0].contiguous()
        original_matrix = matrix.clone()
        expected = state.clone()
        for _ in range(3):
            expected = try_launch_dense_tile_aot(expected, matrix, wires)
            assert expected is not None
            result = try_launch_dense_tile_aot(state, matrix, wires, allow_inplace=True)
            assert result is state
            torch.testing.assert_close(state, expected, rtol=4e-6, atol=4e-6)
        torch.testing.assert_close(matrix, original_matrix, rtol=0, atol=0)

        alias = state.view(-1)[:64].view(8, 8)
        original_state = state.clone()
        output = try_launch_dense_tile_aot(state, alias, wires, allow_inplace=True)
        assert output is not None and output is not state
        torch.testing.assert_close(state, original_state, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("dense", [False, True], ids=["runtime", "dense"])
def test_offline_runtime_tile_uses_current_stream_without_compiling(
    monkeypatch,
    dense,
) -> None:
    directory = os.environ.get("FQ_TRITON_AOT_DIRECTORY")
    if not directory or not torch.cuda.is_available():
        pytest.skip("requires a built SM80 tile artifact")
    triton = pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot
    from flagquantum.simulation.kernels.triton.statevector.aot.catalog import (
        ARTIFACT_NAME,
        DENSE_ARTIFACT_NAME,
        STRIDED_ARTIFACT_NAME,
    )
    from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
        runtime_tile_aot_function,
    )
    from flagquantum.simulation.kernels.triton.statevector.tiles import (
        amplitude as amplitude_tile,
    )
    from flagquantum.simulation.statevector.triton import program as triton_program
    from flagquantum.simulation.statevector.triton import tiles as triton_tiles

    name = DENSE_ARTIFACT_NAME if dense else ARTIFACT_NAME
    if not (Path(directory) / f"{name}.json").exists():
        pytest.skip(f"requires {name}")
    if not dense:
        # Exercise the shared runtime binary even if both artifacts are installed.
        monkeypatch.setattr(
            amplitude_tile,
            "runtime_tile_aot_function",
            lambda device, width, *, kind="runtime": (
                runtime_tile_aot_function(device, width) if kind == "runtime" else None
            ),
        )
    dense_launches = []
    original = runtime_tile_aot.launch_dense_tile_aot

    def launch(*args, **kwargs):
        dense_launches.append(kwargs["strided"])
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime_tile_aot, "launch_dense_tile_aot", launch)
    launches = []
    monkeypatch.setattr(triton_tiles, "_launched_runtime_tiles", set())
    monkeypatch.setattr(
        triton.knobs.compilation, "listener", lambda **report: launches.append(report)
    )
    stream = torch.cuda.Stream()
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.stream(stream):
        state = torch.randn(1, 1024, dtype=torch.complex64, device=device)
        assert (
            runtime_tile_aot_function(device, 3, kind="dense" if dense else "runtime")
            is not None
        )
        for wires in ((0, 3, 6), (1, 4, 8), (7, 8, 9)):
            matrix = torch.randn(8, 8, dtype=state.dtype, device=device)
            rest = tuple(wire for wire in range(10) if wire not in wires)
            perm = (*rest, *wires)
            grouped = state.reshape((2,) * 10).permute(perm).reshape(-1, 8)
            inverse = tuple(perm.index(wire) for wire in range(10))
            expected = (grouped @ matrix.T).reshape((2,) * 10).permute(inverse)
            result = triton_program._launch_dense_region(state, matrix, wires)
            torch.testing.assert_close(
                result, expected.reshape_as(state), rtol=4e-6, atol=4e-6
            )
    assert launches == []
    assert ((device, 3) in triton_tiles._launched_runtime_tiles) is (not dense)
    if dense and (Path(directory) / f"{STRIDED_ARTIFACT_NAME}.json").exists():
        assert dense_launches == [True, False, False]


@pytest.mark.parametrize(
    ("n_qubits", "gates", "eligible"),
    [
        (13, 2, True),
        (21, 11, True),
        (22, 2, True),
        (22, 3, False),
        (30, 2, True),
        (31, 2, False),
        (21, 12, False),
    ],
)
def test_short_matrix_aot_requires_unfused_schedule(
    monkeypatch, n_qubits, gates, eligible
) -> None:
    from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot
    from flagquantum.simulation.statevector.triton.schedule import (
        prepare_small_matrix_aot,
    )

    calls = []

    def resolve(device, widths):
        calls.append(widths)
        return {}

    monkeypatch.setattr(runtime_tile_aot, "small_matrix_aot_functions", resolve)
    schedule = prepare_small_matrix_aot(
        ((0,),) * (gates - 1) + ((0, n_qubits - 1),),
        ("h",) * (gates - 1) + ("cx",),
        n_qubits,
        torch.device("cuda:0"),
    )
    assert (schedule is not None) == eligible
    assert calls == ([(1, 2)] if eligible else [])


@pytest.mark.parametrize(
    ("model", "major", "expected"),
    [
        ("NVIDIA A100-SXM4-40GB", 8, 80),
        ("NVIDIA H800", 9, 90),
        ("NVIDIA H100 80GB HBM3", 9, 90),
        ("NVIDIA H800", 8, None),
        ("unknown", 9, None),
    ],
)
def test_cuda_aot_matches_model_and_architecture(monkeypatch, model, major, expected):
    from types import SimpleNamespace

    from flagquantum.simulation.kernels.triton.statevector import (
        runtime_tile_aot as aot,
    )

    props = SimpleNamespace(name=model, major=major, minor=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    assert aot._device_arch(torch.device("cuda:1")) == expected
    assert aot._device_arch(torch.device("cpu")) is None


def test_cuda_aot_rejects_cross_architecture_manifest(tmp_path):
    from flagquantum.simulation.kernels.triton.statevector.aot import validation as aot

    binary = b"test"
    manifest = {
        **aot._identity("source", kind="matrix1", arch=80),
        "sha256": hashlib.sha256(binary).hexdigest(),
    }
    for arch in (80, 90):
        name = aot._artifact_name("matrix1", arch)
        (tmp_path / f"{name}.json").write_text(json.dumps(manifest))
        (tmp_path / f"{name}.cubin").write_bytes(binary)
    assert aot._read_binary(tmp_path, "source", kind="matrix1", arch=80) == binary
    assert aot._read_binary(tmp_path, "source", kind="matrix1", arch=90) is None


@pytest.mark.gpu
@pytest.mark.triton
def test_programmable_tile_matches_ordered_matrices() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.factors.tile import (
        _apply_tile,
        _program,
    )
    from flagquantum.simulation.kernels.triton.statevector.runtime_tile_aot import (
        pack_quad_bits,
    )

    # A star, a ring and a cross-group gate. The final gate repeats an edge.
    pairs = ((4, 5), (4, 6), (4, 7), (0, 1), (1, 2), (2, 3), (3, 0), (7, 1), (4, 5))
    bits = (10, 4, 7, 1, 6, 0, 11, 9)
    x = torch.randn(4096, device="cuda", dtype=torch.complex64)
    y = torch.empty_like(x)
    matrices = torch.linalg.qr(
        torch.randn(len(pairs), 4, 4, device="cuda", dtype=torch.complex64)
    ).Q.contiguous()
    expected = x.reshape((2,) * 12)
    for pair, matrix in zip(pairs, matrices, strict=True):
        axes = tuple(11 - bits[i] for i in pair)
        columns = expected.movedim(axes, (0, 1)).reshape(4, -1)
        expected = (matrix @ columns).reshape((2,) * 12).movedim((0, 1), axes)
    _apply_tile[(2,)](
        x.view(torch.uint64),
        tuple(m.view(torch.float32) for m in matrices),
        y.view(torch.uint64),
        *pack_quad_bits(bits),
        _program(pairs),
        8,
        num_warps=4,
    )
    torch.testing.assert_close(y, expected.flatten())
