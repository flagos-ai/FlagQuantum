"""Check binding and rejection paths independently of accelerator availability."""

from dataclasses import replace
from typing import Literal
from unittest.mock import patch

import pytest

import flagquantum as fq
from examples.synthesis.tutorials.basics.mcx.main import build_program
from examples.synthesis.tutorials.composition.python_program.main import main
from flagquantum import synth
from flagquantum.errors import PlanningError

pytestmark = pytest.mark.integration
RESOLVE = "flagquantum.runtime.backend_registry.resolve_device"


@pytest.mark.parametrize("device", ["cuda", "flagos"])
def test_plan_only_binding_and_real_cpu_roundtrip(
    device: Literal["cuda", "flagos"],
) -> None:
    original = synth.synthesize(main, memory_limit_bytes=2**24)
    result = fq.run(original)
    assert original.to_device("cpu") is original
    with patch(RESOLVE, side_effect=lambda name, **kwargs: name):
        bound = original.to_device(device)
        assert bound.execution.device == f"{device}:0"
        assert bound.execution.precision == "complex128"
        assert bound.execution.identity != original.execution.identity
        assert bound.circuit is original.circuit
        assert bound.selection is original.selection
        assert bound.report["resources"] == original.report["resources"]
        assert bound.report["memory_limit_bytes"] == 2**24
        assert (
            bound.report["scope"] == f"actual_{device}_preparation_arithmetic_cleanup"
        )
        assert bound.to_device(device) is bound
        with pytest.raises(ValueError, match="execution.identity"):
            bound.probabilities(result)
        with pytest.raises(ValueError, match="execution.result"):
            bound.probabilities(replace(result, plan=bound.execution))
        restored = bound.to_device("cpu")
    assert restored.execution.identity == original.execution.identity
    assert dict(restored.probabilities(fq.run(restored))) == dict(
        original.probabilities(result)
    )


@pytest.mark.parametrize("device", ["cuda", "flagos"])
def test_unavailable_and_silent_fallback_refused(
    device: Literal["cuda", "flagos"],
) -> None:
    program = synth.synthesize(main)
    with (
        patch(RESOLVE, side_effect=RuntimeError("offline")),
        pytest.raises(PlanningError, match="backend_unavailable"),
    ):
        program.to_device(device)
    with (
        patch(RESOLVE, return_value="cpu"),
        pytest.raises(PlanningError, match="differs from the request"),
    ):
        program.to_device(device)
    assert program.execution.device == "cpu"


def test_reject_unchecked_inputs_before_device_resolution() -> None:
    program = synth.synthesize(main)
    wide = build_program()
    with patch(RESOLVE, side_effect=AssertionError):
        with pytest.raises(ValueError, match="logical registers"):
            replace(program, registers={}).to_device("cuda")
        with pytest.raises(ValueError, match="statevector"):
            wide.to_device("flagos")
        with pytest.raises(ValueError, match="expected cpu"):
            program.to_device("auto")  # type: ignore[arg-type]


def test_explicit_precision_and_roundtrip() -> None:
    import torch

    original = synth.synthesize(main)
    small = original.to_device("cpu", precision="complex64")
    assert small.circuit is original.circuit
    assert original.execution.precision == "complex128"
    assert small.execution.state_bytes * 2 == original.execution.state_bytes
    assert small.to_device("cpu") is small
    assert (
        small.to_device("cpu", precision="complex128").execution.identity
        == original.execution.identity
    )
    actual = fq.run(small)
    reference = fq.run(original)
    assert actual.statevector().dtype == torch.complex64
    torch.testing.assert_close(
        actual.statevector().to(torch.complex128),
        reference.statevector(),
        atol=1e-6,
        rtol=0,
    )
    assert dict(small.probabilities(actual)) == pytest.approx(
        dict(original.probabilities(reference)), abs=1e-6
    )
    with pytest.raises(ValueError, match="execution.identity"):
        small.probabilities(reference)
    with patch(RESOLVE, side_effect=lambda name, **kwargs: name):
        for device in ("cuda", "flagos"):
            bound = small.to_device(device)
            assert bound.execution.precision == "complex64"
            assert bound.execution.device == f"{device}:0"
