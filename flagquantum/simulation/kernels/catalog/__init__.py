"""Semantic catalog for FlagQuantum-owned computational kernels.

Importing this package is metadata-only: it does not import Triton, initialize
CUDA, or load implementation modules.
"""

from .evidence import EVIDENCE
from .implementations import IMPLEMENTATIONS
from .matching import (
    KernelCandidate,
    KernelMatchResult,
    KernelMismatch,
    KernelRejection,
    KernelRequest,
    match_kernel_implementations,
)
from .schema import (
    KERNEL_DEVICES,
    KernelDevice,
    KernelEvidence,
    KernelImplementation,
    KernelPrecision,
    KernelProvider,
    KernelSemantic,
)
from .semantics import SEMANTICS
from .validation import validate_catalog

__all__ = [
    "IMPLEMENTATIONS",
    "KERNEL_DEVICES",
    "SEMANTICS",
    "EVIDENCE",
    "KernelDevice",
    "KernelEvidence",
    "KernelImplementation",
    "KernelCandidate",
    "KernelMatchResult",
    "KernelMismatch",
    "KernelPrecision",
    "KernelProvider",
    "KernelRejection",
    "KernelRequest",
    "KernelSemantic",
    "match_kernel_implementations",
    "validate_catalog",
]
