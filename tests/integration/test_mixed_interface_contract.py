"""Protect the register extension and the experimental namespace boundary."""

from inspect import Parameter, signature

import pytest
import torch

import flagquantum as fq
from flagquantum.core.operators.channels import KrausChannel
from flagquantum.experimental import simulation

pytestmark = pytest.mark.integration


def test_qudit_controls_stay_experimental() -> None:
    for name in ("QuditCircuit", "QuditOptions"):
        assert name in simulation.__all__
        assert getattr(simulation, name).__name__ == name
        assert name not in fq.__all__
        assert not hasattr(fq, name)
    for name in ("Register", "Sx", "Sy", "Sz"):
        assert name in fq.__all__


def test_channel_dimension_extension_preserves_qubit_calls() -> None:
    assert tuple(signature(KrausChannel).parameters) == (
        "name",
        "kraus",
        "parameters",
        "dimensions",
    )
    assert KrausChannel("id", (torch.eye(2),)).dimensions is None
    assert KrausChannel("id", (torch.eye(6),), dimensions=(2, 3)).dimensions == (2, 3)
    with pytest.raises(ValueError, match="dimensions"):
        KrausChannel("id", (torch.eye(6),), dimensions=(2, 2))


def test_factory_and_gate_arguments() -> None:
    for name, arguments in {
        "projector": ("target", "level"),
        "number": ("target",),
        "hermitian": ("target", "matrix"),
        "gell_mann": ("target", "index"),
        "weyl": ("target", "a", "b", "part"),
    }.items():
        assert tuple(signature(getattr(fq.Observable, name)).parameters) == arguments
    part = signature(fq.Observable.weyl).parameters["part"]
    assert part.kind == Parameter.KEYWORD_ONLY and part.default == "real"
    assert tuple(signature(fq.Circuit.gate).parameters) == (
        "self",
        "name",
        "qubits",
        "params",
        "matrix",
        "kwargs",
    )
    atoms = fq.Register(2, dim=3)
    c = fq.Circuit(atoms)
    assert c.fourier(atoms[0]).sum_gate(atoms[0], atoms[1]) is c
    expected = torch.eye(3, dtype=torch.float64).reshape(1, 9) / 3
    torch.testing.assert_close(c.probabilities(), expected)
