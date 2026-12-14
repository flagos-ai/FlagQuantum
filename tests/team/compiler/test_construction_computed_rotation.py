"""Verifier checks for the private computed rotation effect."""

import pytest

from flagquantum.compiler.construction.codegen.registers import (
    schedule_register_program,
)
from flagquantum.compiler.frontends.structured.verifier import HybridVerificationError
from tests.register_program_cases import Registers

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "change",
    [
        {"scores": (0, 0)},  # A single score cannot select two angles.
        {"scores": (0, True)},
        {"scores": (-1, 1)},
        {"angles": (0.0, float("nan"))},
        {"angles": (0.0,)},
        {"indices": (0, 0)},
        {"indices": (0, 2)},
        {"axis": "I"},
        {"inverse": 1},
    ],
)
def test_malformed_score_rotation_is_refused(change: dict[str, object]) -> None:
    r = Registers()
    pair = r.declare("pair", 2)
    r.emit("qreg.allocate", pair)
    attrs: dict[str, object] = dict(
        axis="Y", indices=(0, 1), scores=(0, 1), angles=(0.0, 0.5)
    )
    r.emit("qreg.computed_rotation", pair, pair, **(attrs | change))
    with pytest.raises(HybridVerificationError):
        schedule_register_program(r.finish())


def test_constant_table_still_reads_every_input() -> None:
    r = Registers()
    source = r.declare("source", 1)
    target = r.declare("target", 1)
    r.emit("qreg.allocate", target)
    r.emit(
        "qreg.computed_rotation",
        source,
        target,
        axis="X",
        indices=(0, 0),
        scores=(0, 0),
        angles=(0.5, 0.5),
    )
    with pytest.raises(HybridVerificationError, match="uninitialized"):
        schedule_register_program(r.finish())
