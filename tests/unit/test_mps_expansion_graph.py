"""Check ordered endpoint programs against ordinary exact gate execution."""

from dataclasses import replace

import pytest
import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.mps.controlled import expand_controlled_site
from flagquantum.simulation.mps.expansion_graph import ExpansionGraph, _groups, _run
from flagquantum.simulation.mps.rank_local import apply_one_mps_tensor


def _case(device: str) -> tuple[list[Instruction], torch.Tensor]:
    rng = torch.Generator().manual_seed(42)
    gates = []
    for layer in range(5):
        for q in range(7):
            matrix = torch.randn(2, 2, generator=rng, dtype=torch.complex64).to(device)
            gates.append(Instruction("prebuilt", (q,), matrix=matrix))
        for i in range(layer % 2, 6, 2):
            pair = (i, i + 1) if layer % 2 else (i + 1, i)
            gates.append(Instruction("cz" if layer == 2 else "cx", pair))
    gates.append(Instruction("cx", (7, 6)))
    seed = torch.tensor([1, 0], device=device, dtype=torch.complex64).reshape(
        1, 1, 2, 1
    )
    return gates, seed


def _ordinary(gates, local):
    for gate in gates:
        for q in gate.wires:
            if q not in local:
                continue
            if len(gate.wires) == 1:
                local[q] = apply_one_mps_tensor(local[q], gate.matrix)
            else:
                local[q] = expand_controlled_site(
                    local[q],
                    control=q == gate.wires[0],
                    left=q == min(gate.wires),
                    gate=gate.name,
                )
    return local


@pytest.mark.parametrize("owned", [tuple(range(9)), (0, 1, 2), (3, 4, 5, 6, 7, 8)])
@torch.no_grad()
def test_program_order(owned):
    gates, seed = _case("cpu")
    gates = [g for g in gates if not set(owned).isdisjoint(g.wires)]
    expected = _ordinary(gates, dict.fromkeys(owned, seed))
    groups = _groups(gates, owned)
    assert groups is not None
    packed = torch.stack([gates[i].matrix for group in groups for i in group.matrices])
    for group, result in zip(groups, _run(groups, seed, packed), strict=True):
        torch.testing.assert_close(
            result, torch.cat([expected[q] for q in group.wires])
        )
    assert not ExpansionGraph().apply(gates, dict.fromkeys(owned, seed))


def test_unsupported_program():
    assert _groups([Instruction("rzz", (0, 1), params={"theta": 0.1})], (0, 1)) is None
    assert _groups([Instruction("cx", (0, 1))] * 513, (0,)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_live_matrices_and_independent_outputs():
    gates, seed = _case("cuda")
    graph = ExpansionGraph()
    initial = dict.fromkeys(range(9), seed)
    first = initial.copy()
    assert graph.apply(gates, first)
    expected = _ordinary(gates, initial.copy())
    gates[0].matrix.zero_()
    second = initial.copy()
    assert graph.apply(gates, second)
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(second, _ordinary(gates, initial.copy()))
    assert not torch.equal(first[0], second[0])
    gates[-1] = replace(gates[-1], name="cz")
    assert not graph.apply(gates, initial.copy())
    gates[-1] = replace(gates[-1], name="cx")
    gates[0] = replace(gates[0], matrix=gates[0].matrix.cpu())
    assert not graph.apply(gates, initial.copy())
    assert graph.replays == 2


def test_replay_evidence() -> None:
    from benchmarks.mps_strong_scaling import _check_schedule

    owner = dict(schedule_builds=1, schedule_hits=3, expansion_replays=4)
    row = dict(
        expansion_graph=True,
        expansion_buckets=True,
        controlled_expansions=5,
        rank_ownership=[owner],
        samples_ms=[1, 1, 1],
    )
    _check_schedule(row, True)
    for change in (
        dict(expansion_graph=False),
        dict(expansion_buckets=False),
        dict(controlled_expansions=0),
    ):
        with pytest.raises(ValueError, match="expansion graph"):
            _check_schedule(row | change, True)
    for bad in (True, -1, 3, 5):
        owner["expansion_replays"] = bad
        with pytest.raises(ValueError, match="expansion graph"):
            _check_schedule(row, True)
