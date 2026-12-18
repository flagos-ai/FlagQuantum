"""Batch lookup of packed fault effects for stratified surgery replay."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery._arrays import _Bits

_Ids = NDArray[np.int64]
_Batch = _Bits | torch.Tensor
_Lookup = Callable[[_Ids], _Batch]


def _device_lookup(table: torch.Tensor, ids: _Ids) -> torch.Tensor:
    # Gather one column at a time to bound temporary storage for high orders.
    indices = torch.from_numpy(np.ascontiguousarray(ids.T)).to(table.device)
    packed = torch.index_select(table, 0, indices[0])
    for column in indices[1:]:
        packed.bitwise_xor_(torch.index_select(table, 0, column))
    return packed


@contextmanager
def _effect_lookup(
    effects: _Bits | None,
    backend: str,
    info: dict[str, Any],
    decoder_device: str = "cpu",
) -> Iterator[_Lookup | None]:
    if effects is None:
        if backend == "flaggems":
            raise CapabilityError("FlagGems requires a packed effect table")
        yield None
        return

    if backend == "numpy":

        def host(ids: _Ids) -> _Bits:
            packed = effects[ids[:, 0]]
            for column in ids.T[1:]:
                packed ^= effects[column]
            return packed

        yield host
        return

    from flagquantum.compute.local.flaggems import operator_backend

    with ExitStack() as stack:
        try:
            session = stack.enter_context(
                operator_backend("flaggems", include=["index_select"], strict=True)
            )
            if (
                not session.enabled
                or "index_select" not in session.active_registered_keys
            ):
                raise CapabilityError("FlagGems did not register index_select")
            device = torch.device(session.availability.device or "cpu")
            if device.type in ("cpu", "meta"):
                raise CapabilityError("FlagGems requires an accelerator device")
            table = torch.from_numpy(effects).to(device)
        except (RuntimeError, ImportError, SystemExit) as exc:
            raise CapabilityError(f"FlagGems effect setup failed: {exc}") from exc

        info.update(
            effect_backend="flaggems",
            effect_device=str(table.device),
            effect_vendor=session.availability.vendor,
            effect_records=0,
        )

        def lookup(ids: _Ids) -> _Batch:
            result = _device_lookup(table, ids)
            info["effect_records"] += len(ids)
            if table.device.type == decoder_device:
                return result
            return result.cpu().numpy()

        yield lookup
