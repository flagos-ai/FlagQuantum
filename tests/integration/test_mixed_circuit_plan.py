"""Verify mixed CircuitIR, numerical snapshots, preflight and replay."""

import json
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, PlanningError
from flagquantum.runtime.execution_plan_contract import canonical_hash

pytestmark = pytest.mark.integration


def test_roundtrip_every_gate_and_register_order() -> None:
    spin, atoms = fq.Register(2, name="spin"), fq.Register(2, dim=3, name="atoms")
    c = fq.Circuit(spin, atoms).h(spin[0]).cx(spin[0], spin[1])
    c.shift(atoms[0]).clock(atoms[1]).fourier(atoms[1]).sum_gate(atoms[1], atoms[0])
    c.rxy(2, levels=(0, 2), theta=torch.tensor(0.7), phi=0.28)
    c.unitary(3, 0, matrix=1j * torch.eye(6, dtype=torch.complex128).roll(1, 0))
    ir = c.to_ir()
    assert isinstance(ir, fq.CircuitIR)
    assert ir.dimensions == (2, 2, 3, 3) and ir.version == "2.0"
    assert ir.shape == (1, 36)
    assert ir.instructions[-1].targets == (3, 0)
    restored = fq.CircuitIR.from_json(ir.to_json())
    assert restored.content_hash == ir.content_hash
    clone = fq.Circuit.from_ir(restored)
    assert [r.name for r in clone.registers] == ["spin", "atoms"]
    assert clone.index(clone.registers[1][1]) == 3
    assert clone.to_ir().to_dict() == ir.to_dict()
    for program in (
        restored,
        clone,
        fq.plan(restored),
        fq.ExecutionPlan.from_json(fq.plan(c).to_json()),
    ):
        torch.testing.assert_close(fq.run(program).statevector(), c.state())


def test_v1_compatibility() -> None:
    plain = fq.Circuit(2).h(0).cx(0, 1)
    assert plain.to_ir().version == "1.0"
    assert "registers" not in plain.to_ir().metadata
    reg = fq.Register(2, name="data")
    c = fq.Circuit(reg).h(reg[0]).cx(reg[0], reg[1])
    clone = fq.Circuit.from_ir(fq.CircuitIR.from_json(c.to_ir().to_json()))
    assert clone.registers[0].name == "data"
    assert clone.to_ir().version == "2.0"
    assert fq.plan(clone).schema_version == "2.0"
    assert fq.plan(plain).schema_version == "1.0"
    torch.testing.assert_close(fq.run(fq.plan(clone)).statevector(), plain.state())


@pytest.mark.parametrize(
    "dtype,bytes_per_value", [(torch.complex64, 8), (torch.complex128, 16)]
)
def test_preflight(dtype: torch.dtype, bytes_per_value: int) -> None:
    c = fq.Circuit(dimensions=(2, 3, 4), dtype=dtype).h(0).shift(1).fourier(2)
    p = c.plan(outputs=fq.probabilities(1))
    summary = p.summary()
    assert p.state_bytes == 24 * bytes_per_value
    assert summary["dimensions"] == (2, 3, 4) and summary["depth"] == 1
    assert summary["output_bytes"] == 3 * bytes_per_value // 2
    assert summary["n_instructions"] == 3
    assert p.to_contract().estimated.memory_bytes == p.state_bytes
    limit = summary["estimated_bytes"]
    opts = fq.ExecutionOptions(memory_limit_bytes=limit - 1)
    with patch("torch.zeros", side_effect=AssertionError("state allocated too early")):
        for action in (fq.plan, fq.run):
            with pytest.raises(CapabilityError, match="memory limit"):
                action(c, options=opts, outputs=fq.probabilities(1))
    p = c.plan(
        options=replace(opts, memory_limit_bytes=limit), outputs=fq.probabilities(1)
    )
    assert fq.run(p).runtime["estimated_bytes"] == limit


def test_seeded_replay_and_snapshot() -> None:
    theta = torch.tensor(0.82, dtype=torch.float64, requires_grad=True)
    c = fq.Circuit(dimensions=(3, 3)).rxy(0, levels=(0, 2), theta=theta).sum_gate(0, 1)
    outputs = [fq.probabilities(0), fq.samples([1, 0])]
    opts = fq.ExecutionOptions(seed=128, shots=128)
    p = fq.plan(c, options=opts, outputs=outputs)
    direct = fq.run(c, options=opts, outputs=outputs)
    direct.probabilities[0, 2].backward()
    torch.testing.assert_close(theta.grad, theta.sin() / 2)
    with torch.no_grad():
        theta.add_(1)
    c.shift(1)
    with patch(
        "flagquantum.runtime._qudit_plan.plan_qudit",
        side_effect=AssertionError("replanned"),
    ):
        replay = fq.ExecutionPlan.from_dict(json.loads(p.to_json()))
        result = fq.run(replay)
    assert replay.identity == p.identity == result.plan.identity
    assert not result.statevector().requires_grad
    torch.testing.assert_close(result.probabilities, direct.probabilities)
    assert torch.equal(result.require_samples(), direct.require_samples())
    assert fq.plan(c).identity != p.identity
    with pytest.raises(TypeError):
        fq.run(p, options=opts)
    with pytest.raises(CapabilityError):
        c.plan(options=fq.ExecutionOptions(require_gradients=True))
    with pytest.raises(ValueError, match="seed"):
        fq.plan(c, outputs=fq.samples(), options=fq.ExecutionOptions(shots=5))


@pytest.mark.parametrize(
    "field", ["size", "target", "version", "opcode", "dtype", "levels", "unknown"]
)
def test_strict_ir(field: str) -> None:
    c = fq.Circuit(fq.Register(2, 3, "atoms")).rxy(0, levels=(0, 1), theta=0.3)
    raw = c.to_ir().to_dict()
    gate = raw["instructions"][0]
    if field == "size":
        raw["registers"][0]["size"] = 1
    elif field == "target":
        gate["targets"] = [True]
    elif field == "version":
        raw["version"] = "3.0"
    elif field == "opcode":
        gate["name"] = "h"
    elif field == "dtype":
        raw["dtype"] = "float32"
    elif field == "levels":
        gate["params"]["levels"] = [2, 2]
    else:
        gate["extra"] = True
    with pytest.raises(fq.IRSerializationError):
        fq.CircuitIR.from_dict(raw)


@pytest.mark.parametrize(
    "field", ["state_bytes", "dimension", "angle", "fingerprint", "backend", "identity"]
)
def test_plan_validation(field: str) -> None:
    plan = fq.Circuit(dimensions=(2, 3)).rxy(1, levels=(0, 1), theta=0.3).plan()
    raw = plan.to_dict()
    if field == "state_bytes":
        raw["decision"]["state_bytes"] = 1
    elif field == "dimension":
        raw["program"]["dimensions"][1] = 5
    elif field == "angle":
        raw["program"]["instructions"][0]["params"]["theta"] = 0.8
    elif field == "fingerprint":
        raw["fingerprints"]["program"] = "x"
    elif field == "backend":
        raw["decision"]["backend"] = "remote"
    if field == "identity":
        raw["identity"] = "bad"
    else:
        raw["identity"] = canonical_hash(
            {k: v for k, v in raw.items() if k != "identity"}
        )
    with pytest.raises(PlanningError):
        fq.ExecutionPlan.from_dict(raw)
    with pytest.raises(PlanningError):
        fq.run(replace(plan, state_bytes=10))


def test_grouped_qubits_reject_invalid_layout_and_downgrade() -> None:
    circuit = fq.Circuit(fq.Register(2, name="data")).h(0).cx(0, 1)
    payload = circuit.to_ir().to_dict()
    assert payload["dimensions"] == [2, 2]
    for changes in (
        {"registers": []},
        {"version": "1.0"},
        {"registers": [{"name": "data", "size": 1, "dim": 2}]},
    ):
        with pytest.raises(fq.IRSerializationError):
            fq.CircuitIR.from_dict({**payload, **changes})
