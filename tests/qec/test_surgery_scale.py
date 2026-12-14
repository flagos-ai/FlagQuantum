"""Check parallel dispatch, distillation flow and large static inputs."""

from __future__ import annotations

import json
import random

import pytest
import torch

import flagquantum as fq
from examples.qec.surgery_scale import _adder, _ising
from flagquantum.errors import CapabilityError
from flagquantum.experimental.qec import estimate_surgery_resources as estimate
from flagquantum.simulation.unitary import get_unitary

pytestmark = pytest.mark.unit


def test_thousand_wires_without_dense_execution() -> None:
    c = fq.Circuit(1000)
    for q in range(0, 1000, 2):
        c.cz(q, q + 1)
    r = estimate(c, distance=3)
    assert r["logical_qubits"] == 1000
    assert r["gate_counts"] == dict(h=1000, cx=500)
    assert r["cycles"] == r["dependency_cycles"] == 21
    assert r["peak_parallel"] == 500
    assert r["factory_levels"] == [] and r["raw_states"] == 0
    assert "operations" not in r
    json.dumps(r, allow_nan=False)


def test_parallelism_and_budget() -> None:
    c = fq.Circuit(4).h(0).h(1).cx(0, 2).cx(1, 3)
    r = estimate(c, distance=3, max_parallel=2, physical_qubit_budget=144, cycle_ns=500)
    assert r["cycles"] == 18 and r["time_ns"] == 9000
    assert r["physical_qubits"] == 144 and r["status"] == "estimated"
    limited = estimate(c, distance=3, max_parallel=1, physical_qubit_budget=107)
    assert limited["cycles"] == 36 and limited["status"] == "over_budget"
    assert limited["physical_qubits"] == 108


def test_pipeline_staging_and_starvation() -> None:
    c = fq.Circuit(3).t(0).t(1).h(2)
    r = estimate(
        c, distance=3, factory_counts=(4, 1), factory_distances=(3, 5), trace=True
    )
    first, last = r["factory_levels"]
    assert first["period"] == 18 and last["period"] == 72
    assert last["first_output"] == 102 and last["batches"] == 2
    assert first["batches"] == 8 and first["surplus_states"] == 2
    assert r["raw_states"] == 480 and r["qubits"]["staging"] == 270
    assert [op["start"] for op in r["operations"]] == [0, 102, 174]
    assert r["cycles"] == 208 and r["supply_blocked_cycles"] == 174
    assert r["physical_qubits"] == sum(r["qubits"].values())


def test_three_levels_and_slow_terminal_stage() -> None:
    r = estimate(
        fq.Circuit(2).t(0).t(1),
        factory_counts=(225, 15, 1),
        factory_distances=(3, 5, 7),
    )
    assert [s["first_output"] for s in r["factory_levels"]] == [18, 48, 90]
    assert r["factory_levels"][-1]["period"] == 42
    assert r["raw_states"] == 2 * 15**3
    assert r["cycles"] == 132 + 154


def test_discard_and_lowering_owners() -> None:
    r = estimate(
        fq.Circuit(2).cx(0, 1).tdg(1),
        factory_counts=(2,),
        factory_distances=(3,),
        trace=True,
    )
    assert r["output_batches"] == 4 and r["factory_levels"][0]["surplus_states"] == 7
    assert [op["source_index"] for op in r["operations"]] == [0, 1, 1, 1]
    assert r["operations"][1]["start"] == 75
    assert r["supply_blocked_cycles"] == 0


@pytest.mark.parametrize("seed", range(5))
def test_compare_independent_tick_dispatch(seed: int) -> None:
    rng = random.Random(seed)
    c = fq.Circuit(6)
    for _ in range(40):
        a, b = rng.sample(range(6), 2)
        kind = rng.randrange(3)
        if kind == 0:
            c.h(a)
        elif kind == 1:
            c.cx(a, b)
        else:
            c.t(a)
    r = estimate(
        c,
        distance=3,
        max_parallel=3,
        factory_counts=(2,),
        factory_distances=(3,),
        trace=True,
    )
    remaining = dict(enumerate(c.to_ir()))
    ends = [0] * 6
    active = []
    expected = []
    stock = 0
    for tick in range(2000):
        if not remaining:
            break
        if tick and tick % 18 == 0:
            stock = 2
        active = [end for end in active if end > tick]
        occupied = set()
        for index, gate in list(remaining.items()):
            if len(active) == 3:
                break
            waiting = occupied.intersection(gate.wires) or any(
                ends[q] > tick for q in gate.wires
            )
            occupied.update(gate.wires)
            if waiting or (gate.name == "t" and stock == 0):
                continue
            stock -= int(gate.name == "t")
            end = tick + r["durations"][gate.name]
            active.append(end)
            for q in gate.wires:
                ends[q] = end
            expected.append((index, tick, end))
            del remaining[index]
    assert not remaining and r["cycles"] == max(ends)
    assert expected == [(op["index"], op["start"], op["end"]) for op in r["operations"]]


def test_algorithm_truth_table_and_ising_counts() -> None:
    unitary = get_unitary(_adder(2), dtype=torch.complex128, device="cpu")

    def index(x: int, y: int) -> int:
        bits = "0" + f"{x:02b}"[::-1] + f"{y:03b}"[::-1]
        return int(bits, 2)

    for a in range(4):
        for b in range(4):
            assert unitary[index(a, a + b), index(a, b)].item() == pytest.approx(1)
    assert estimate(_ising(100))["magic_states"] == 796


@pytest.mark.parametrize(
    "options",
    [
        dict(distance=4),
        dict(factory_counts=()),
        dict(factory_counts=(1,)),
        dict(factory_counts=(1, 0)),
        dict(factory_distances=(1, 3)),
        dict(feedback_cycles=-1),
        dict(cycle_ns=float("nan")),
        dict(max_parallel=True),
        dict(physical_qubit_budget=-2),
    ],
)
def test_invalid_options(options: dict) -> None:
    with pytest.raises(ValueError):
        estimate(fq.Circuit(1).h(0), **options)


def test_requires_decomposition() -> None:
    with pytest.raises(CapabilityError):
        estimate(fq.Circuit(3).ccx(0, 1, 2))
