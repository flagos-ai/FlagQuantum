"""Pack gate cotangents for replay without unnecessary copies."""

from collections.abc import Sequence
from itertools import groupby

import torch


def _pack_cotangents(
    tensors: Sequence[torch.Tensor], prefix: torch.Size
) -> torch.Tensor:
    """Flatten consecutive gate gradients in replay order.

    A permuted gate may need a separate copy just to reshape it. Concatenate
    equal shapes first so one strided copy handles a whole run. Keep the
    operands at most four-dimensional for the CUDA batched cat kernel.
    """
    pieces: list[torch.Tensor] = []
    for shape, group in groupby(tensors, key=lambda t: t.shape):
        block = list(group)
        rank = len(shape) - len(prefix)
        if (
            len(block) < 3
            or not 2 <= rank <= 4
            or all(t.is_contiguous() for t in block)
        ):
            pieces.extend(t.reshape(*prefix, -1) for t in block)
        elif prefix and rank == 4:
            # A slice axis would make a two-qubit gate rank five. Unbind
            # the views and concatenate all gates of each slice in turn.
            rows = zip(*(t.unbind() for t in block), strict=True)
            flat = torch.cat([v for row in rows for v in row])
            pieces.append(flat.reshape(*prefix, -1))
        else:
            pieces.append(torch.cat(block, dim=len(prefix)).reshape(*prefix, -1))
    return torch.cat(pieces, dim=-1)
