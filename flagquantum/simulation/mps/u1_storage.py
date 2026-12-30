"""Charge-sharded site factors and cached MPO boundaries during a sweep."""

from __future__ import annotations

from typing import TypeVar

import torch

from .u1 import Site, U1State
from .u1_mpo import Core, Environment, Environments, advance
from .u1_sharded import Mesh

_Key = TypeVar("_Key")
_Shape = tuple[int, int]


def _collect(
    mesh: Mesh, local: dict[_Key, torch.Tensor], shapes: dict[_Key, _Shape]
) -> dict[_Key, torch.Tensor]:
    """Stage one tensor from unique owners, including ranks with no blocks."""
    if not shapes:
        return {}
    buffer = mesh.like.new_zeros(sum(a * b for a, b in shapes.values()))
    result = {}
    offset = 0
    for key, (rows, cols) in shapes.items():
        end = offset + rows * cols
        view = buffer[offset:end].view(rows, cols)
        if key in local:
            view.copy_(local[key])
        result[key] = view
        offset = end
    mesh.sum(buffer)
    return result


def _partition(
    mesh: Mesh, blocks: dict[_Key, torch.Tensor]
) -> dict[_Key, torch.Tensor]:
    """Balance the largest blocks first. Clone to release packed input storage."""
    loads = [0] * mesh.size
    local = {}
    for key in sorted(blocks, key=lambda k: -blocks[k].numel()):
        owner = loads.index(min(loads))
        loads[owner] += blocks[key].numel()
        if owner == mesh.rank:
            local[key] = blocks[key].clone(memory_format=torch.contiguous_format)
    return local


class SweepStorage(Environments):
    """Keep disjoint persistent blocks and reconstruct only active boundaries."""

    def __init__(self, state: U1State, cores: list[Core], mesh: Mesh):
        super().__init__(state, cores)
        self.mesh = mesh
        self.sites: list[dict[tuple[int, int], _Shape]] = []
        for i, site in enumerate(state.blocks):
            self.sites.append(
                {key: (x.size(0), x.size(1)) for key, x in sorted(site.items())}
            )
            state.blocks[i] = _partition(mesh, site)
        self.prefix: list[dict[tuple[str, int], _Shape]] = []
        self.suffix: list[dict[tuple[str, int], _Shape]] = []
        # Keep the two scalar identity boundaries on every rank.
        self._record()

    def site(self, i: int) -> Site:
        return _collect(self.mesh, self.state.blocks[i], self.sites[i])

    def _boundary(self, reverse: bool, depth: int) -> Environment:
        stack, layouts = (
            (self.right, self.suffix) if reverse else (self.left, self.prefix)
        )
        # Reuse each freshly computed boundary while extending a stack.
        # Cached layers are gathered only when traversing them again.
        start = min(depth, len(stack) - 1)
        current = (
            stack[0]
            if start == 0
            else _collect(self.mesh, stack[start], layouts[start - 1])
        )
        for level in range(start, depth):
            i = self.state.n_qubits - level - 1 if reverse else level
            current = advance(current, self.site(i), self.cores[i], reverse=reverse)
            layouts.append({key: (x.size(0), x.size(1)) for key, x in current.items()})
            stack.append(_partition(self.mesh, current))
        return current

    def outside(self, i: int) -> tuple[Environment, Environment]:
        left = self._boundary(False, i)
        right = self._boundary(True, self.state.n_qubits - i - 2)
        self._record()
        return left, right

    def invalidate(self, i: int) -> None:
        super().invalidate(i)
        del self.prefix[i:]
        del self.suffix[self.state.n_qubits - i - 2 :]
        # Both factors were produced by the same middle-charge owner.
        # Only split sites have every compatible physical transition.
        for j in (i, i + 1):
            left, right = self.state.bonds[j : j + 2]
            self.sites[j] = {
                (q, p): (left[q], right[q + p])
                for q in sorted(left)
                for p in (0, 1)
                if q + p in right
            }
        self._record()

    def _record(self) -> None:
        memory = self.mesh.storage
        width = self.mesh.like.element_size()
        for name, global_count, local_count in (
            (
                "mps",
                sum(a * b for site in self.sites for a, b in site.values()),
                self.state.stored_elements,
            ),
            (
                "environment",
                sum(
                    a * b
                    for layer in self.prefix + self.suffix
                    for a, b in layer.values()
                ),
                sum(
                    x.numel()
                    for layer in self.left[1:] + self.right[1:]
                    for x in layer.values()
                ),
            ),
        ):
            key = f"peak_global_{name}_bytes"
            if key not in memory or global_count * width > memory[key]:
                memory[key] = global_count * width
                memory[f"local_{name}_bytes_at_global_peak"] = local_count * width
            local_key = f"peak_local_{name}_bytes"
            memory[local_key] = max(memory.get(local_key, 0), local_count * width)

    def finish(self) -> None:
        super().finish()
        for i in range(self.state.n_qubits):
            self.state.blocks[i] = self.site(i)
