"""Published imports for backend-neutral target capabilities."""

from __future__ import annotations

from collections.abc import Mapping as Mapping
from datetime import datetime
from typing import Any as Any

from flagquantum.core.targets.model import (
    AUTHORITATIVE_STATIC_DECLARATION_ALLOWED as AUTHORITATIVE_STATIC_DECLARATION_ALLOWED,
)
from flagquantum.core.targets.model import (
    CAPABILITY_NAMES as CAPABILITY_NAMES,
)
from flagquantum.core.targets.model import (
    OBSERVED_REQUIRED as OBSERVED_REQUIRED,
)
from flagquantum.core.targets.model import (
    TARGET_CAPABILITIES_SCHEMA_VERSION as TARGET_CAPABILITIES_SCHEMA_VERSION,
)
from flagquantum.core.targets.model import (
    CapabilityBlocker as CapabilityBlocker,
)
from flagquantum.core.targets.model import (
    CapabilityContractError as CapabilityContractError,
)
from flagquantum.core.targets.model import (
    CapabilityFact as CapabilityFact,
)
from flagquantum.core.targets.model import (
    CapabilityIdentityError as CapabilityIdentityError,
)
from flagquantum.core.targets.model import (
    CapabilityMatchResult as CapabilityMatchResult,
)
from flagquantum.core.targets.model import (
    CapabilityRequirement as CapabilityRequirement,
)
from flagquantum.core.targets.model import (
    CapabilityScope as CapabilityScope,
)
from flagquantum.core.targets.model import (
    CapabilityVersionError as CapabilityVersionError,
)
from flagquantum.core.targets.model import (
    ComparisonOperator as ComparisonOperator,
)
from flagquantum.core.targets.model import (
    EvidenceLevel as EvidenceLevel,
)
from flagquantum.core.targets.model import (
    EvidenceReference as EvidenceReference,
)
from flagquantum.core.targets.model import (
    FactExposure as FactExposure,
)
from flagquantum.core.targets.model import (
    FactSource as FactSource,
)
from flagquantum.core.targets.model import (
    FallbackAuthorizations as FallbackAuthorizations,
)
from flagquantum.core.targets.model import (
    MatchBlockerCode as MatchBlockerCode,
)
from flagquantum.core.targets.model import (
    RequirementSet as RequirementSet,
)
from flagquantum.core.targets.model import (
    RequirementSource as RequirementSource,
)
from flagquantum.core.targets.model import (
    RequirementStrength as RequirementStrength,
)
from flagquantum.core.targets.model import (
    SupportStatus as SupportStatus,
)
from flagquantum.core.targets.model import (
    TargetCapabilitySnapshot as TargetCapabilitySnapshot,
)
from flagquantum.core.targets.model import (
    TargetIdentity as TargetIdentity,
)
from flagquantum.core.targets.model import (
    UnknownCapabilityFieldError as UnknownCapabilityFieldError,
)
from flagquantum.core.targets.model import (
    _FrozenJSONObject as _FrozenJSONObject,
)


def match_target_capabilities(
    requirements: RequirementSet,
    snapshot: TargetCapabilitySnapshot,
    *,
    evaluated_at: datetime | None = None,
    expected_target_identity: TargetIdentity | None = None,
    required_scope: CapabilityScope | None = None,
    claim_minimum_evidence_level: EvidenceLevel = EvidenceLevel.BASIC,
) -> CapabilityMatchResult:
    """Compare a requirement set and snapshot through the pure matcher."""

    from .targets.matching import match_target_capabilities as match

    return match(
        requirements,
        snapshot,
        evaluated_at=evaluated_at,
        expected_target_identity=expected_target_identity,
        required_scope=required_scope,
        claim_minimum_evidence_level=claim_minimum_evidence_level,
    )


__all__ = [
    "AUTHORITATIVE_STATIC_DECLARATION_ALLOWED",
    "CAPABILITY_NAMES",
    "OBSERVED_REQUIRED",
    "TARGET_CAPABILITIES_SCHEMA_VERSION",
    "CapabilityBlocker",
    "CapabilityContractError",
    "CapabilityFact",
    "CapabilityIdentityError",
    "CapabilityMatchResult",
    "CapabilityRequirement",
    "CapabilityScope",
    "CapabilityVersionError",
    "ComparisonOperator",
    "EvidenceLevel",
    "EvidenceReference",
    "FactExposure",
    "FactSource",
    "FallbackAuthorizations",
    "MatchBlockerCode",
    "RequirementSet",
    "RequirementSource",
    "RequirementStrength",
    "SupportStatus",
    "TargetCapabilitySnapshot",
    "TargetIdentity",
    "UnknownCapabilityFieldError",
    "match_target_capabilities",
]
