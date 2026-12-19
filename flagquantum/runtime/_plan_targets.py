"""Target requirements for CPU preflight and explicit capability matching."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING

from ..core.target_capabilities import (
    CapabilityRequirement,
    CapabilityScope,
    ComparisonOperator,
    EvidenceLevel,
    FactExposure,
    RequirementSet,
    RequirementSource,
    RequirementStrength,
    TargetIdentity,
)
from .execution_plan import ExecutionPlan

if TYPE_CHECKING:
    from .target_capability_matching import (
        RouteIntent,
        TargetCapabilityCandidate,
        TargetCapabilityDecision,
    )

_LOCAL_CPU_REQUIREMENTS = RequirementSet(
    requirements=(
        CapabilityRequirement(
            name="device.kind",
            operator=ComparisonOperator.EQUALS,
            value="cpu",
            strength=RequirementStrength.MANDATORY,
            source=RequirementSource.RUNTIME_PROTOCOL,
            minimum_evidence_level=EvidenceLevel.OBSERVABLE,
            accepted_exposures=(FactExposure.OBSERVED,),
        ),
        CapabilityRequirement(
            name="device.count",
            operator=ComparisonOperator.AT_LEAST,
            value=1,
            strength=RequirementStrength.MANDATORY,
            source=RequirementSource.RUNTIME_PROTOCOL,
            minimum_evidence_level=EvidenceLevel.OBSERVABLE,
            accepted_exposures=(FactExposure.OBSERVED,),
        ),
    )
)


def _effective_precision_requirements(
    precision: str,
    requirements: RequirementSet | None = None,
) -> RequirementSet:
    precision_requirement = CapabilityRequirement(
        name="precision.effective_dtype",
        operator=ComparisonOperator.EQUALS,
        value=precision,
        strength=RequirementStrength.MANDATORY,
        source=RequirementSource.COMPILER,
        minimum_evidence_level=EvidenceLevel.OBSERVABLE,
        accepted_exposures=(FactExposure.OBSERVED,),
    )
    if requirements is None:
        return RequirementSet(requirements=(precision_requirement,))
    if not isinstance(requirements, RequirementSet):
        raise TypeError("requirements must be a Core RequirementSet")
    return RequirementSet(
        requirements=(*requirements.requirements, precision_requirement),
        fallback_authorizations=requirements.fallback_authorizations,
        extensions=requirements.extensions,
    )


def execution_plan_precision_requirements(
    plan: ExecutionPlan,
    requirements: RequirementSet | None = None,
) -> RequirementSet:
    """Require candidates to prove the effective precision chosen by ``plan``."""

    return _effective_precision_requirements(plan.precision, requirements)


def match_execution_plan_target_candidates(
    plan: ExecutionPlan,
    candidates: Iterable[TargetCapabilityCandidate],
    *,
    requirements: RequirementSet | None = None,
    evaluated_at: datetime | None = None,
    expected_target_identity: TargetIdentity | None = None,
    required_scope: CapabilityScope | None = None,
    claim_minimum_evidence_level: EvidenceLevel = EvidenceLevel.BASIC,
    route_intent: RouteIntent | None = None,
) -> TargetCapabilityDecision:
    """Match candidates after adding the plan's mandatory effective precision."""

    from .target_capability_matching import match_target_capability_candidates

    if route_intent is not None and route_intent.effective_precision != plan.precision:
        raise ValueError(
            "route_intent.effective_precision must match ExecutionPlan.precision"
        )
    return match_target_capability_candidates(
        execution_plan_precision_requirements(plan, requirements),
        candidates,
        evaluated_at=evaluated_at,
        expected_target_identity=expected_target_identity,
        required_scope=required_scope,
        claim_minimum_evidence_level=claim_minimum_evidence_level,
        route_intent=route_intent,
    )
