"""Verify that the installed mixed wheel compiles and simulates without SDKs."""

from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from unittest.mock import patch


def main() -> None:
    for name in ("qiskit", "cirq", "cirq_core"):
        if find_spec(name) is not None:
            raise RuntimeError(f"Expected a clean environment without {name}")

    import torch

    import flagquantum as fq
    from flagquantum.compiler import optimize
    from flagquantum.compiler import optimize
    from flagquantum.compiler.optimization import one_qubit_optimization
    from flagquantum.simulation.kernels.native_cpu.adjoint import (
        native_cpu_adjoint_available,
    )

    rust = import_module("flagquantum.compiler._rust")
    sparse_blossom = import_module("flagquantum.qec.decoders._sparse_blossom")
    assert native_cpu_adjoint_available()
    assert one_qubit_optimization._rust_run_product is rust.multiply_one_qubit_run

    source = fq.Circuit(2, dtype=torch.complex128)
    source.rx(0, theta=0.31)
    source.ry(0, theta=-0.24)
    source.rz(0, theta=0.43)
    source.rx(0, theta=0.17)
    source.ry(0, theta=0.29)
    source.cx(0, 1)

    with patch.object(
        one_qubit_optimization,
        "_rust_run_product",
        wraps=rust.multiply_one_qubit_run,
    ) as multiply:
        optimized = fq.Circuit.from_ir(optimize(source, optimization_level=2))
        assert multiply.call_count > 0
        assert len(multiply.call_args_list[0].args[0]) > 1

    expected = source.state()
    torch.testing.assert_close(optimized.state(), expected, rtol=1e-12, atol=1e-12)
    compiled = source.compile(optimization_level=2)
    torch.testing.assert_close(optimized.state(), expected, rtol=1e-12, atol=1e-12)
    compiled = source.compile(optimization_level=2)
    actual = compiled.state()
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    before = len(source.to_ir().instructions)
    after = len(compiled.to_ir().instructions)
    assert after < before
    print(f"Rust extension: {rust.__file__}")
    print(f"C++ Sparse Blossom extension: {sparse_blossom.__file__}")
    print(f"Native CPU extension available. Rust batches: {multiply.call_count}")
    max_error = (actual - expected).abs().max().item()
    print(f"Ops: {before} -> {after}; max amplitude error: {max_error:.3g}")


if __name__ == "__main__":
    main()
