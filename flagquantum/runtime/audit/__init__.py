"""Distributed evidence contracts and release gates."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .vocabulary import (
    CLAIM_EVIDENCE_TYPES,
    CLAIMABILITY_STATUSES,
    MPS_BACKWARD_READINESS_STATUSES,
    SCALABLE_DISTRIBUTION_SEMANTICS,
    STATEVECTOR_TRAINING_CLAIMABILITY_STATUSES,
)

if TYPE_CHECKING:
    from .engine import (
        evaluate_distributed_evidence_contract,
        evaluate_distributed_transport_evidence,
        evaluate_statevector_training_claimability,
    )
    from .errors import DistributedScalabilityError
    from .mps_readiness import (
        _attach_mps_runtime_summary as attach_mps_runtime_summary,
    )
    from .mps_readiness import evaluate_mps_backward_readiness
    from .release_policy import audit_distributed_scalability
    from .schema import (
        DistributedEvidenceContract,
        DistributedScalabilityAudit,
        DistributedTransportEvidence,
        MPSBackwardReadinessGate,
        StatevectorTrainingClaimabilityGate,
    )
    from .statistics import attach_distributed_evidence_contract

_LAZY_EXPORTS = {
    "evaluate_distributed_evidence_contract": (
        ".engine",
        "evaluate_distributed_evidence_contract",
    ),
    "evaluate_distributed_transport_evidence": (
        ".engine",
        "evaluate_distributed_transport_evidence",
    ),
    "evaluate_statevector_training_claimability": (
        ".engine",
        "evaluate_statevector_training_claimability",
    ),
    "DistributedScalabilityError": (".errors", "DistributedScalabilityError"),
    "attach_mps_runtime_summary": (".mps_readiness", "_attach_mps_runtime_summary"),
    "evaluate_mps_backward_readiness": (
        ".mps_readiness",
        "evaluate_mps_backward_readiness",
    ),
    "audit_distributed_scalability": (
        ".release_policy",
        "audit_distributed_scalability",
    ),
    "DistributedEvidenceContract": (".schema", "DistributedEvidenceContract"),
    "DistributedScalabilityAudit": (".schema", "DistributedScalabilityAudit"),
    "DistributedTransportEvidence": (".schema", "DistributedTransportEvidence"),
    "MPSBackwardReadinessGate": (".schema", "MPSBackwardReadinessGate"),
    "StatevectorTrainingClaimabilityGate": (
        ".schema",
        "StatevectorTrainingClaimabilityGate",
    ),
    "attach_distributed_evidence_contract": (
        ".statistics",
        "attach_distributed_evidence_contract",
    ),
}


def __getattr__(name: str) -> Any:
    export = _LAZY_EXPORTS.get(name)
    if export is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = export
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_EXPORTS.keys())


__all__ = (
    "DistributedEvidenceContract",
    "DistributedScalabilityAudit",
    "DistributedScalabilityError",
    "DistributedTransportEvidence",
    "MPSBackwardReadinessGate",
    "StatevectorTrainingClaimabilityGate",
    "attach_distributed_evidence_contract",
    "attach_mps_runtime_summary",
    "audit_distributed_scalability",
    "CLAIMABILITY_STATUSES",
    "CLAIM_EVIDENCE_TYPES",
    "MPS_BACKWARD_READINESS_STATUSES",
    "SCALABLE_DISTRIBUTION_SEMANTICS",
    "STATEVECTOR_TRAINING_CLAIMABILITY_STATUSES",
    "evaluate_distributed_evidence_contract",
    "evaluate_distributed_transport_evidence",
    "evaluate_mps_backward_readiness",
    "evaluate_statevector_training_claimability",
)
