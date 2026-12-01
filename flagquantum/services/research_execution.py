"""Historical import facade for the relocated implementation."""

from collections.abc import Mapping as Mapping
from typing import Any as Any
from typing import Literal as Literal

from flagquantum.algorithms.optimization._research_capabilities import (
    ResearchValidationIssue as ResearchValidationIssue,
)
from flagquantum.algorithms.optimization._research_capabilities import (
    ResearchValidationReport as ResearchValidationReport,
)
from flagquantum.algorithms.optimization._research_execution import (
    ResearchCapabilityAttempt as ResearchCapabilityAttempt,
)
from flagquantum.algorithms.optimization._research_execution import (
    ResearchCapabilityError as ResearchCapabilityError,
)
from flagquantum.algorithms.optimization._research_execution import (
    ResearchCapabilityEvidenceBundle as ResearchCapabilityEvidenceBundle,
)
from flagquantum.algorithms.optimization._research_execution import (
    ResearchCapabilityRef as ResearchCapabilityRef,
)
from flagquantum.algorithms.optimization._research_execution import (
    execute_research_capability as execute_research_capability,
)
from flagquantum.algorithms.optimization._research_execution import (
    validate_research_evidence as validate_research_evidence,
)
