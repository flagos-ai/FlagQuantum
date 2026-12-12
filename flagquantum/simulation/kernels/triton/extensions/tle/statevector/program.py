"""FlagTree load primitive for the shared Triton statevector kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.experimental.tle.language as tle
import triton.language as tl

if TYPE_CHECKING:
    from ...._jit import jit
else:
    from triton import jit


@jit
def load_state(pointer: tl.tensor, valid: tl.tensor) -> tl.tensor:
    return tle.load(pointer, mask=valid, other=0.0, is_async=True)
