"""Planning boundaries for the optional FlagTree statevector backend."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError
from flagquantum.runtime.executors.statevector import flagtree

pytestmark = pytest.mark.unit


def test_flagtree_rejects_unsupported_requests_during_planning(monkeypatch):
    options = fq.ExecutionOptions(backend="flagtree", device="cuda:0")
    circuit = fq.Circuit(2).h(0).cx(0, 1)
    for program, settings, reason in (
        (circuit, replace(options, precision="complex128"), "complex64"),
        (circuit, replace(options, require_gradients=True), "forward"),
        (circuit, replace(options, device="cpu"), "single CUDA"),
        (circuit, replace(options, shots=8), "final state"),
        (circuit, replace(options, mode="mps"), "statevector"),
        (fq.Circuit(1).any(0, matrix=torch.eye(2)), options, "'any'"),
        (fq.Circuit(2).rx(0, [0.1, 0.2]), options, "batch row"),
    ):
        with pytest.raises(CapabilityError, match=reason):
            fq.plan(program, options=settings)

    monkeypatch.setattr(
        flagtree,
        "triton_compiler_provenance",
        lambda: ("triton", "3.6", "direct", "resolved"),
    )
    with pytest.raises(CapabilityError, match="FlagTree to provide triton"):
        fq.plan(circuit, options=options)
    with pytest.raises(CapabilityError, match="final state"):
        fq.run(circuit, options=options, outputs=fq.probabilities())
    # Explicit FlagTree selection leaves ordinary PyTorch execution independent.
    assert fq.run(circuit).state.dtype == torch.complex64
