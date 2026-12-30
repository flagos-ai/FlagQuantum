# Repository test environment
import os
from collections.abc import Iterator

import pytest

# Must be set before any imports
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

if os.environ.get("PYTEST_DEBUG_CONFIG"):
    print("=" * 60)
    print("Pytest configuration loaded")
    print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
    print(f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS')}")
    print("=" * 60)

# Optional upstream comparisons retain their existing explicit invocation.
collect_ignore = ["reference/qualtran"]


@pytest.fixture(autouse=True)
def _restore_torch_determinism() -> Iterator[None]:
    """Keep global torch determinism state from leaking between tests."""
    import torch

    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    yield
    if (
        torch.are_deterministic_algorithms_enabled() != deterministic
        or torch.is_deterministic_algorithms_warn_only_enabled() != warn_only
    ):
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
