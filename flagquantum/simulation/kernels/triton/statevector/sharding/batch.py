"""Bind immutable shard operands once. Never retain a live amplitude buffer."""

from __future__ import annotations

import ctypes as ct
from contextvars import ContextVar
from typing import TYPE_CHECKING

from ..aot import catalog, launch

if TYPE_CHECKING:
    import torch

recording: ContextVar[Batch | None] = ContextVar("shard_batch", default=None)


class Batch:
    """A synchronous, thread-local sequence of verified driver launches.

    The driver copies kernel arguments during submission. Two shared pointer
    cells are rebound on each replay. Constant tensors and argument storage
    live with the stream-local plan that owns the sequence.
    """

    def __init__(self, *, zero_start: bool = False) -> None:
        self.zero_start = zero_start
        self.source = ct.c_uint64()
        self.destination = ct.c_uint64()
        self.commands: list[
            tuple[ct.c_void_p, int, int, int, ct.Array[ct.c_void_p]]
        ] = []
        self.constants: list[torch.Tensor] = []
        self.arguments: list[ct.c_uint64 | ct.c_int32] = []
        self.out_of_place = False
        self.valid = True
        self.half_prefix = 0
        self.half_suffix = 0

    def launch_grid(self, kind: catalog.ArtifactKind, grid: int) -> int:
        """Only program zero owns the initial nonzero amplitude.

        Other programs map all-zero groups to zero for finite local products.
        Their storage already contains zeros. Consume the opportunity before
        AOT admission so a JIT fallback also invalidates it.
        """
        first, self.zero_start = self.zero_start, False
        if first and (
            kind in ("factor-bridge", "shard-word")
            or kind.startswith(("shard-tile", "shard-rotate", "shard-bridge"))
        ):
            return 1
        return grid

    def append(
        self,
        fn: ct.c_void_p,
        kind: catalog.ArtifactKind,
        tensors: tuple[torch.Tensor, ...],
        scalars: tuple[int, ...],
        grid: int,
    ) -> None:
        # Exchanges and mixed fallback steps must always execute normally.
        out = kind == "shard-network" or kind.startswith("shard-gather")
        if kind == "shard-transpose" or self.out_of_place or (out and self.commands):
            self.valid = False
            return
        self.out_of_place = out
        slots: list[ct.c_uint64 | ct.c_int32] = []
        src = tensors[0].data_ptr()
        dst = tensors[-3].data_ptr() if out else None
        for tensor in tensors:
            ptr = tensor.data_ptr()
            if ptr == src:
                slots.append(self.source)
            elif ptr == dst:
                slots.append(self.destination)
            else:
                if tensor.numel() > 4096 or tensor.requires_grad:
                    self.valid = False
                    return
                self.constants.append(tensor)
                slots.append(ct.c_uint64(ptr))
        slots.extend(ct.c_int32(v) for v in scalars)
        slots.extend((ct.c_uint64(), ct.c_uint64()))
        self.arguments.extend(slots)
        params = (ct.c_void_p * len(slots))(*(ct.addressof(x) for x in slots))
        # A tile grid enumerates the untouched axes in binary order.
        # If the high axis is absent, each half is an independent grid
        # with the same arguments except for the base pointer.
        independent = False
        if grid % 2 == 0 and (
            kind.startswith(("shard-tile", "shard-bridge")) or kind == "factor-bridge"
        ):
            width = catalog._ARTIFACTS[kind][3]
            high = (scalars[2 + (width - 1) // 4] >> (5 * ((width - 1) % 4))) & 31
            independent = high < tensors[0].numel().bit_length() - 2
        if independent and self.half_prefix == len(self.commands):
            self.half_prefix += 1
        self.half_suffix = self.half_suffix + 1 if independent else 0
        threads = catalog._ARTIFACTS[kind][2]
        self.commands.append((fn, grid, threads, catalog._FACTOR_SHARED[kind], params))

    def submit_half(
        self,
        half: torch.Tensor,
        stream: int,
        destination: torch.Tensor | None = None,
    ) -> None:
        """Launch only the independent leading tiles on one shard half."""
        self.source.value = half.data_ptr()
        try:
            if self.out_of_place:
                if destination is None:
                    raise ValueError("missing shard half destination")
                self.destination.value = destination.data_ptr()
            for fn, grid, threads, shared, params in self.commands[: self.half_prefix]:
                launch._submit(fn, grid // 2, threads, shared, stream, params)
        finally:
            self.source.value = self.destination.value = 0

    def submit(
        self,
        source: torch.Tensor,
        destination: torch.Tensor | None,
        stream: int,
        *,
        skip_prefix: bool = False,
        defer: int = 0,
    ) -> None:
        self.source.value = source.data_ptr()
        try:
            if self.out_of_place:
                if destination is None:
                    raise ValueError("missing shard replay destination")
                self.destination.value = destination.data_ptr()
            start = self.half_prefix if skip_prefix else 0
            stop = len(self.commands) - defer
            if defer and (
                defer < 0
                or self.out_of_place
                or defer > self.half_suffix
                or stop < start
            ):
                raise ValueError("invalid deferred shard suffix")
            commands = self.commands[start:stop] if start or defer else self.commands
            for fn, grid, threads, shared, params in commands:
                launch._submit(fn, grid, threads, shared, stream, params)
            if defer:
                # The lower half shares the original base pointer.
                for fn, grid, threads, shared, params in self.commands[stop:]:
                    launch._submit(fn, grid // 2, threads, shared, stream, params)
        finally:
            self.source.value = self.destination.value = 0

    def finish_suffix(self, upper: torch.Tensor, stream: int, count: int) -> None:
        """Finish the upper half before packing it for the next transfer."""
        if not 0 < count <= self.half_suffix or self.out_of_place:
            raise ValueError("invalid shard suffix")
        self.source.value = upper.data_ptr()
        try:
            for fn, grid, threads, shared, params in self.commands[-count:]:
                launch._submit(fn, grid // 2, threads, shared, stream, params)
        finally:
            self.source.value = 0
