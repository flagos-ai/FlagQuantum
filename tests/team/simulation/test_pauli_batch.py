"""Exact batch readout across bit-packing and CUDA tile boundaries."""

from __future__ import annotations

import itertools
import random

import pytest

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.pauli_propagation.batch import PauliBatch
from flagquantum.simulation.stabilizer import PauliReadout, pauli_readout

pytest.importorskip("numpy")

pytestmark = pytest.mark.unit


def _reference(ir: fq.CircuitIR, label: str) -> PauliReadout:
    axes = {
        axis.lower(): tuple(i for i, letter in enumerate(label) if letter == axis)
        for axis in "XYZ"
    }
    return pauli_readout(ir, **axes)


@pytest.mark.unit
def test_repeated_bell_batch_keeps_order_and_sign() -> None:
    plan = PauliBatch(fq.Circuit(2).h(0).cx(0, 1).to_ir())
    labels = ["XX", "YY", "ZZ", "IX", "XX"]
    assert [r.expectation for r in plan.readout(labels)] == [1, -1, 1, 0, 1]
    assert plan.readout([]) == ()
    assert plan.readout(["YY"]) == (PauliReadout("ZZ", 2, -1),)


@pytest.mark.unit
@pytest.mark.parametrize("rows", ["XX", ["Z"], ["AX"], ["zz"], ["X "], ["XY", None]])
def test_invalid_batch_is_rejected(rows: object) -> None:
    with pytest.raises(ValidationError):
        PauliBatch(fq.Circuit(2).to_ir()).readout(rows)


@pytest.mark.unit
def test_validation_before_preparation() -> None:
    with pytest.raises(CapabilityError):
        PauliBatch(fq.Circuit(1).t(0).to_ir())
    with pytest.raises(ValidationError):
        PauliBatch(fq.Circuit(1).to_ir(), device="unknown")


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=pytest.mark.gpu),
    ],
)
def test_all_local_images_and_fused_circuits(device: str) -> None:
    if device == "cuda":
        pytest.importorskip("cupy")
    labels = ["".join(pair) for pair in itertools.product("IXYZ", repeat=2)]
    for name in (
        "i",
        "x",
        "y",
        "z",
        "h",
        "s",
        "sdg",
        "sx",
        "sxdg",
        "cx",
        "cy",
        "cz",
        "swap",
        "iswap",
        "iswapdg",
        "dcx",
        "ecr",
    ):
        wires = (
            (1,)
            if name in ("i", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg")
            else (1, 0)
        )
        ir = getattr(fq.Circuit(2), name)(*wires).to_ir()
        assert PauliBatch(ir, device=device).readout(labels) == tuple(
            _reference(ir, label) for label in labels
        )


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=pytest.mark.gpu),
    ],
)
@pytest.mark.parametrize(
    "width,count", [(1, 1), (5, 7), (32, 65), (768, 64), (769, 129)]
)
def test_random_axes_and_boundary_sizes(device: str, width: int, count: int) -> None:
    if device == "cuda":
        pytest.importorskip("cupy")
    rng = random.Random(width)
    circuit = fq.Circuit(width)
    if width > 1:
        for _ in range(24):
            a, b = rng.sample(range(width), 2)
            circuit.h(a).cx(b, a).iswap(a, b).sdg(b)
    ir = circuit.to_ir()
    rows = ["".join(rng.choices("IXYZ", k=width)) for _ in range(count)]
    plan = PauliBatch(ir, device=device)
    expected = tuple(_reference(ir, label) for label in rows)
    assert plan.readout(rows) == expected
    assert plan.readout(rows[::-1]) == expected[::-1]


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.unit),
        pytest.param("cuda", marks=pytest.mark.gpu),
    ],
)
def test_codes_preserve_input_and_return_signed_values(device: str) -> None:
    xp = pytest.importorskip("cupy" if device == "cuda" else "numpy")
    plan = PauliBatch(fq.Circuit(2).h(0).cx(0, 1).to_ir(), device=device)
    rows = xp.array([[1, 1], [3, 3], [1, 0]], dtype=xp.uint8)
    original = rows.copy()
    output, phases, values = plan.readout_codes(rows)
    assert bool(xp.array_equal(rows, original))
    assert output.tolist() == [[2, 0], [2, 2], [2, 1]]
    assert phases.tolist() == [0, 2, 0]
    assert values.tolist() == [1, -1, 0]
    assert plan.readout_codes(rows[:0])[0].shape == (0, 2)
    for bad in (rows[:, :1], rows.astype(xp.int32), rows + 4):
        with pytest.raises(ValidationError):
            plan.readout_codes(bad)
