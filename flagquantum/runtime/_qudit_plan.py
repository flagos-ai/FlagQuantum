"""Sealed numerical CPU plans for mixed-dimensional circuit IR."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from flagquantum.core.ir.mixed import MixedCircuitIR, read_mixed
from flagquantum.core.measurement import OutputRequest
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.qudit import QuditCircuit

from ._qudit import preflight, run_qudit
from .execution_plan import ExecutionPlan
from .execution_plan_contract import (
    EXECUTION_PLAN_SCHEMA,
    ExecutionPlanContractError,
    _compiler_identity,
    _environment_requirements,
    _runtime_config_manifest,
    canonical_hash,
    canonical_json,
)
from .options import ExecutionOptions
from .results import ExecutionResult


def _snapshot(
    ir: MixedCircuitIR,
    opts: ExecutionOptions,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
) -> dict[str, Any]:
    requests, shots, resources = preflight(ir, opts, outputs, None)
    if opts.require_gradients:
        raise CapabilityError(
            "Mixed plans freeze numeric parameters. Use direct fq.run for live gradients"
        )
    if shots and opts.seed is None:
        raise ValidationError("Sampled mixed plans require an explicit seed")
    depth = [0] * len(ir.dimensions)
    for gate in ir.instructions:
        layer = 1 + max(depth[i] for i in gate.targets)
        for i in gate.targets:
            depth[i] = layer
    resolved = replace(
        opts,
        method="statevector",
        device="cpu",
        backend="pytorch",
        batch_size=1,
        precision=ir.dtype,
        target="state",
        require_gradients=False,
        allow_approximate=False,
        allow_backend_fallback=False,
    )
    decision = {
        **resources,
        "method": "statevector",
        "device": "cpu",
        "backend": "pytorch",
        "target": "state",
        "batch_size": 1,
        "precision": ir.dtype,
        "world_size": 1,
        "recommended_mode": "statevector",
        "require_gradients": False,
        "allow_approximate": False,
        "allow_backend_fallback": False,
        "depth": max(depth),
        "memory_limit_bytes": opts.memory_limit_bytes,
    }
    environment = _environment_requirements(
        decision, rng_torch_version=str(torch.__version__) if shots else None
    )
    compiler = {
        **_compiler_identity(),
        "pipeline": "flagquantum.mixed.local",
        "ir_version": ir.version,
    }
    source = ir.to_dict()
    payload = {
        "schema": EXECUTION_PLAN_SCHEMA,
        "version": "2.0",
        "program": source,
        "requested_options": opts.to_dict(),
        "resolved_options": resolved.to_dict(),
        "environment_requirements": environment,
        "decision": decision,
        "extensions": [],
        "outputs": [
            {"kind": r.kind, "qubits": list(r.qubits), "name": r.name} for r in requests
        ],
        "fingerprints": {
            "program": canonical_hash(source),
            "options": canonical_hash(resolved.to_dict()),
            "environment": canonical_hash(environment),
            "compiler": canonical_hash(compiler),
        },
    }
    payload["identity"] = canonical_hash(payload)
    return payload


def _outputs(payload: Mapping[str, Any]) -> tuple[OutputRequest, ...]:
    return tuple(
        OutputRequest(row["kind"], tuple(row["qubits"]), name=row["name"])
        for row in payload["outputs"]
    )


def validate_qudit_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Recheck all derived fields, even when the outer identity was recomputed."""
    try:
        ir = read_mixed(payload["program"])
        opts = ExecutionOptions.from_dict(payload["requested_options"])
        expected = _snapshot(ir, opts, _outputs(payload))
        if canonical_json(expected) != canonical_json(dict(payload)):
            raise ValidationError(
                "Mixed plan differs from the captured circuit, outputs, options or environment"
            )
        if any(g.name == "unitary" for g in ir.instructions):
            QuditCircuit.from_ir(ir)
        return expected
    except (
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        AttributeError,
        OverflowError,
    ) as exc:
        raise ExecutionPlanContractError("identity_mismatch", str(exc)) from exc


def restore_qudit_plan(payload: Mapping[str, Any]) -> ExecutionPlan:
    decision = payload["decision"]
    return ExecutionPlan(
        analysis=None,
        layers=(),
        state_bytes=decision["state_bytes"],
        recommended_mode="statevector",
        world_size=1,
        shardable_wires=(),
        runtime_config=_runtime_config_manifest(decision),
        _contract_payload_json=canonical_json(payload),
    )


def plan_qudit(
    ir: MixedCircuitIR,
    options: ExecutionOptions | None,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
) -> ExecutionPlan:
    """Capture current numeric tensors without retaining their autograd graph."""
    return ExecutionPlan.from_dict(
        _snapshot(ir.validate(), options or ExecutionOptions(), outputs)
    )


def execute_qudit_plan(
    plan: ExecutionPlan, payload: Mapping[str, Any]
) -> ExecutionResult:
    if restore_qudit_plan(payload) != plan:
        raise ExecutionPlanContractError(
            "identity_mismatch", "Mixed plan fields differ from its sealed decision"
        )
    circuit = QuditCircuit.from_ir(read_mixed(payload["program"]))
    result = run_qudit(
        circuit,
        options=ExecutionOptions.from_dict(payload["resolved_options"]),
        outputs=_outputs(payload),
        shots=None,
    )
    return replace(result, plan=plan)
