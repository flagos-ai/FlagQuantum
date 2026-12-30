"""Transfer charge blocks from their sole owner to the ranks that read them."""

from __future__ import annotations

from collections.abc import Mapping, Set
from typing import TYPE_CHECKING, TypeVar

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from .u1_sharded import Mesh

Key = TypeVar("Key")
Shape = tuple[int, int]


def balance(shapes: Mapping[Key, Shape], size: int) -> dict[Key, int]:
    """Place large matrices first. Layout order breaks ties on all ranks."""
    loads = [0] * size
    owners = {}
    for key in sorted(shapes, key=lambda k: -shapes[k][0] * shapes[k][1]):
        owner = loads.index(min(loads))
        owners[key] = owner
        a, b = shapes[key]
        loads[owner] += a * b
    return owners


def route(
    mesh: Mesh,
    local: Mapping[Key, torch.Tensor],
    shapes: Mapping[Key, Shape],
    owners: Mapping[Key, int],
    readers: Mapping[Key, Set[int]],
    stage: str,
) -> dict[Key, torch.Tensor]:
    """Pack peer messages in layout order, reusing local blocks without copies."""
    units = 2 if mesh.like.is_complex() else 1
    send: list[list[torch.Tensor]] = [[] for _ in range(mesh.size)]
    receive: list[list[Key]] = [[] for _ in range(mesh.size)]
    result = {}
    active = False
    inputs = [0] * mesh.size
    outputs = [0] * mesh.size
    for key, (a, b) in shapes.items():
        src = owners[key]
        for dst in readers.get(key, ()):
            if src == dst:
                if dst == mesh.rank:
                    result[key] = local[key].to(mesh.like.device, copy=stage == "warm")
                continue
            active = True
            if src == mesh.rank:
                send[dst].append(local[key])
                inputs[dst] += units * a * b
            if dst == mesh.rank:
                receive[src].append(key)
                outputs[src] += units * a * b
    if active:
        # QR columns can be strided views. Pack them directly instead of
        # materializing a contiguous copy of every message before concatenation.
        pieces = [piece for peer in send for piece in peer]
        if (
            len(pieces) == 1
            and pieces[0].device == mesh.like.device
            and pieces[0].is_contiguous()
            and not pieces[0].is_conj()
            and not pieces[0].is_neg()
        ):
            # Jacobi normally moves exactly one contiguous stripe per rank.
            outgoing = pieces[0].view(-1)
        else:
            outgoing = mesh.like.new_empty(sum(inputs) // units)
            offset = 0
            for piece in pieces:
                end = offset + piece.numel()
                outgoing[offset:end].view_as(piece).copy_(piece)
                offset = end
        incoming = mesh.like.new_empty(sum(outputs) // units)
        dist.all_to_all_single(
            torch.view_as_real(incoming).flatten() if units == 2 else incoming,
            torch.view_as_real(outgoing).flatten() if units == 2 else outgoing,
            outputs,
            inputs,
            group=mesh.group,
        )
        mesh.calls += 1
        mesh.transfers[stage + "_sent_bytes"] += (
            outgoing.numel() * outgoing.element_size()
        )
        mesh.transfers[stage + "_received_bytes"] += (
            incoming.numel() * incoming.element_size()
        )
        start = 0
        for keys in receive:
            for key in keys:
                a, b = shapes[key]
                block = incoming[start : start + a * b].view(a, b)
                result[key] = block.clone() if stage == "warm" else block
                start += a * b
    return {k: result[k] for k in shapes if k in result}
