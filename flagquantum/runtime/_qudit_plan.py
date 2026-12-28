"""Sealed numerical PyTorch plans for mixed-dimensional circuit IR."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from flagquantum.core.ir.circuit import _decode_value, _encode_value
from flagquantum.core.ir.mixed import MixedCircuitIR, read_mixed
from flagquantum.core.measurement import OutputRequest
from flagquantum.core.operators.local import Factor, LocalObservable, Term, as_local
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.qudit import QuditCircuit

from ._qudit import method_for, preflight, run_qudit
from ._qudit_selection import select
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
from .qudit_options import read_options
from .results import ExecutionResult


def _snapshot(
    ir: MixedCircuitIR,
    opts: ExecutionOptions,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    *,
    legacy_exact: bool = False,
) -> dict[str, Any]:
    requested = opts
    details: dict[str, Any] = {}
    if not legacy_exact:
        opts, details = select(ir, opts, outputs, None)
    adaptive = details.get("selection") == "adaptive_mps"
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
    method = method_for(ir, opts)
    target = (opts.target or "auto") if method in ("mps", "tensor_network") else "state"
    resolved = replace(
        opts,
        method=method,
        device=ir.device,
        backend="pytorch",
        batch_size=ir.batch_size,
        precision=ir.dtype,
        target=target,
        require_gradients=False,
        allow_approximate=adaptive,
        allow_backend_fallback=False,
    )
    decision = {
        **resources,
        "method": method,
        "device": ir.device,
        "backend": "pytorch",
        "target": target,
        "batch_size": ir.batch_size,
        "precision": ir.dtype,
        "world_size": 1,
        "recommended_mode": method,
        "require_gradients": False,
        "allow_approximate": adaptive,
        **details,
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
        "requested_options": requested.to_dict(),
        "resolved_options": resolved.to_dict(),
        "environment_requirements": environment,
        "decision": decision,
        "extensions": [],
        "outputs": [_output_dict(r) for r in requests],
        "fingerprints": {
            "program": canonical_hash(source),
            "options": canonical_hash(resolved.to_dict()),
            "environment": canonical_hash(environment),
            "compiler": canonical_hash(compiler),
        },
    }
    payload["identity"] = canonical_hash(payload)
    return payload


def _output_dict(request: OutputRequest) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kind": request.kind,
        "name": request.name,
        "qubits": list(request.qubits),
    }
    if request.log_base is not None:
        row["log_base"] = request.log_base
    obs = request.observable
    if isinstance(obs, torch.Tensor):
        row["observable"] = {"dense": _encode_value(obs)}
    elif obs is not None:
        row["observable"] = {
            "terms": [
                {
                    "weight": _encode_value(t.weight),
                    "factors": [
                        {
                            "target": f.target,
                            "kind": f.kind,
                            "args": _encode_value(f.args),
                        }
                        for f in t.factors
                    ],
                }
                for t in as_local(obs).terms
            ]
        }
    return row


def _outputs(payload: Mapping[str, Any]) -> tuple[OutputRequest, ...]:
    requests = []
    for row in payload["outputs"]:
        data = row.get("observable")
        obs = None
        if data is not None:
            if "dense" in data:
                obs = _decode_value(data["dense"])
            else:
                obs = LocalObservable(
                    tuple(
                        Term(
                            _decode_value(t["weight"]),
                            tuple(
                                Factor(
                                    f["target"],
                                    f["kind"],
                                    tuple(_decode_value(f["args"])),
                                )
                                for f in t["factors"]
                            ),
                        )
                        for t in data["terms"]
                    )
                )
        requests.append(
            OutputRequest(
                row["kind"],
                tuple(row["qubits"]),
                observable=obs,
                name=row["name"],
                log_base=row.get("log_base"),
            )
        )
    return tuple(requests)


def validate_qudit_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Recheck all derived fields, even when the outer identity was recomputed."""
    try:
        ir = read_mixed(payload["program"])
        opts = read_options(payload["requested_options"])
        # Earlier v2 plans resolved auto to dense and always kept full bonds.
        legacy = (
            type(opts) is ExecutionOptions and "selection" not in payload["decision"]
        )
        expected = _snapshot(ir, opts, _outputs(payload), legacy_exact=legacy)
        if canonical_json(expected) != canonical_json(dict(payload)):
            raise ValidationError(
                "Mixed plan differs from the captured circuit, outputs, options or environment"
            )
        if any(g.name in ("unitary", "controlled_unitary") for g in ir.instructions):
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
        recommended_mode=decision["method"],
        state_mode=decision["method"],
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
    ir = read_mixed(payload["program"])
    if ir.device != "cpu":
        from ..compute.local import resolve_platform_device

        resolve_platform_device(ir.device)
    circuit = QuditCircuit.from_ir(ir)
    result = run_qudit(
        circuit,
        options=read_options(payload["resolved_options"]),
        outputs=_outputs(payload),
        shots=None,
    )
    extras = {
        k: payload["decision"][k]
        for k in ("selection", "exact_estimates")
        if k in payload["decision"]
    }
    return replace(result, plan=plan, runtime={**result.runtime, **extras})
