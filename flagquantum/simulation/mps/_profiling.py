"""Low-overhead profiler scopes for latency-sensitive MPS operations."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch

_profiler_enabled = getattr(torch.autograd, "_profiler_enabled", None)


def record_function(name: str) -> AbstractContextManager[Any]:
    """Create a profiler scope only when an autograd or Kineto profiler is active."""
    if callable(_profiler_enabled) and not _profiler_enabled():
        return nullcontext()
    return torch.profiler.record_function(name)
