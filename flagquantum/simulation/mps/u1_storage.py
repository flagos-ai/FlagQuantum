"""Charge-owned site factors and cached MPO boundaries during a sweep."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator

import torch

from .u1 import Pair, Site, U1State, Window
from .u1_batch import Path
from .u1_mpo import (
    Bit,
    Channel,
    Core,
    Environment,
    Environments,
    advance,
    steps,
    transitions,
)
from .u1_routes import Shape, balance, route
from .u1_sharded import Mesh

Layout = dict[Channel, Shape]
Routes = dict[tuple[int, int], set[Pair]]


Step = tuple[Channel, Channel, Bit, Bit, complex]
_BATCH_BYTES = 4 << 30
_CACHE_BYTES = 8 << 30
_PRODUCT_BYTES = 128 << 20


def _batches(
    plan: list[Step], previous: Layout, site: dict[Bit, Shape], width: int
) -> Iterator[list[Step]]:
    """Bound global input traffic per collective pair, except for one atomic step."""
    start = used = 0
    for index, (src, _, bra, ket, _) in enumerate(plan):
        size = width * sum(a * b for a, b in (previous[src], site[bra], site[ket]))
        if index > start and used + size > _BATCH_BYTES:
            yield plan[start:index]
            start, used = index, 0
        used += size
    if start < len(plan):
        yield plan[start:]


def _accumulate(
    out: torch.Tensor,
    bra: torch.Tensor,
    source: torch.Tensor,
    ket: torch.Tensor,
    weight: complex,
    reverse: bool,
) -> None:
    """Tile the intermediate and accumulate directly into the owned boundary."""
    left, right = (bra.conj(), ket.T) if reverse else (bra.mH, ket)
    rows = max(1, _PRODUCT_BYTES // (source.size(1) * source.element_size()))
    for start in range(0, out.size(0), rows):
        part = slice(start, start + rows)
        out[part].addmm_(left[part] @ source, right, alpha=weight)


class SweepStorage(Environments):
    """Route only the inputs that contribute to each rank's outputs."""

    def __init__(
        self, state: U1State, cores: list[Core], mesh: Mesh, *, warm: bool = False
    ):
        super().__init__(state, cores)
        self.mesh = mesh
        self.sites: list[dict[Bit, Shape]] = []
        self.owners: list[dict[Bit, int]] = []
        if warm:
            mesh.agree((state.bonds, [sorted(site) for site in state.blocks]))
        for i, site in enumerate(state.blocks):
            shapes = {k: (x.size(0), x.size(1)) for k, x in sorted(site.items())}
            owners = balance(shapes, mesh.size)
            self.sites.append(shapes)
            self.owners.append(owners)
            if warm:
                state.blocks[i] = route(
                    mesh,
                    site,
                    shapes,
                    dict.fromkeys(shapes, 0),
                    {k: {v} for k, v in owners.items()},
                    "warm",
                )
            else:
                state.blocks[i] = {
                    k: site[k] for k, v in owners.items() if v == mesh.rank
                }
        self.prefix: list[Layout] = []
        self.suffix: list[Layout] = []
        self._record()

    def _read(self, i: int, readers: dict[Bit, set[int]], stage: str) -> Site:
        return route(
            self.mesh,
            self.state.blocks[i],
            self.sites[i],
            self.owners[i],
            readers,
            stage,
        )

    def site(self, i: int) -> Site:
        return self._read(
            i, {k: set(range(self.mesh.size)) for k in self.sites[i]}, "restore"
        )

    def join(self, i: int, local: Window, owner: dict[Pair, int]) -> torch.Tensor:
        lhs: dict[Bit, set[int]] = defaultdict(set)
        rhs: dict[Bit, set[int]] = defaultdict(set)
        for (q, p, r), rank in owner.items():
            lhs[q, p].add(rank)
            rhs[q + p, r].add(rank)
        first = self._read(i, lhs, "join")
        second = self._read(i + 1, rhs, "join")
        return (
            local.join(first, second) if first else self.mesh.like.new_zeros(local.size)
        )

    def offload_pair(self, i: int) -> None:
        """The joined factors are cold until the split replaces them."""
        if self.mesh.like.is_cuda:
            size = 0
            for site in self.state.blocks[i : i + 2]:
                for key in site:
                    site[key] = site[key].cpu()
                    size += site[key].numel() * site[key].element_size()
            memory = self.mesh.storage
            memory["peak_local_host_pair_bytes"] = max(
                size, memory.get("peak_local_host_pair_bytes", 0)
            )

    def _extend(self, reverse: bool, depth: int) -> tuple[Environment, Layout]:
        stack, layouts = (
            (self.right, self.suffix) if reverse else (self.left, self.prefix)
        )
        identity = dict.fromkeys(stack[0], (1, 1))
        while len(stack) <= depth:
            i = self.state.n_qubits - len(stack) if reverse else len(stack) - 1
            previous = layouts[-1] if layouts else identity
            plan = list(steps(previous, self.sites[i], self.cores[i], reverse))
            axis = 0 if reverse else 1
            shapes = {
                dst: (self.sites[i][bra][axis], self.sites[i][ket][axis])
                for _, dst, bra, ket, _ in plan
            }
            owners = balance(shapes, self.mesh.size)
            width = self.mesh.like.element_size()
            result: Environment = {}
            batches = list(_batches(plan, previous, self.sites[i], width))
            for batch in batches:
                channels: dict[Channel, set[int]] = defaultdict(set)
                bits: dict[Bit, set[int]] = defaultdict(set)
                for src, dst, bra, ket, _ in batch:
                    rank = owners[dst]
                    channels[src].add(rank)
                    bits[bra].add(rank)
                    bits[ket].add(rank)
                source = self._inputs(
                    stack[-1], previous, channels, not layouts, "advance_env"
                )
                site = self._read(i, bits, "advance_site")
                if len(batches) == 1:
                    targets = {k for k, v in owners.items() if v == self.mesh.rank}
                    result = advance(
                        source, site, self.cores[i], reverse=reverse, targets=targets
                    )
                else:
                    for src, dst, bra, ket, weight in batch:
                        if owners[dst] != self.mesh.rank:
                            continue
                        if dst not in result:
                            result[dst] = source[src].new_zeros(shapes[dst])
                        _accumulate(
                            result[dst],
                            site[bra],
                            source[src],
                            site[ket],
                            weight,
                            reverse,
                        )
                del source, site
            if (
                self.mesh.like.is_cuda
                and width * sum(a * b for a, b in shapes.values()) > _CACHE_BYTES
            ):
                for key in result:
                    result[key] = result[key].cpu()
            stack.append(result)
            layouts.append(shapes)
        return stack[depth], layouts[depth - 1] if depth else identity

    def _inputs(
        self,
        local: Environment,
        layout: Layout,
        readers: dict[Channel, set[int]],
        identity: bool,
        stage: str,
    ) -> Environment:
        if identity:
            return local
        return route(
            self.mesh, local, layout, balance(layout, self.mesh.size), readers, stage
        )

    def _layers(self, i: int) -> tuple[Environment, Layout, Environment, Layout]:
        left, a = self._extend(False, i)
        right, b = self._extend(True, self.state.n_qubits - i - 2)
        self._record()
        return left, a, right, b

    def outside(self, i: int) -> tuple[Environment, Environment]:
        """Materialize both sides for measurements and diagnostics."""
        left, a, right, b = self._layers(i)
        ranks = set(range(self.mesh.size))
        return self._inputs(
            left, a, dict.fromkeys(a, ranks), i == 0, "measure"
        ), self._inputs(
            right, b, dict.fromkeys(b, ranks), i == self.state.n_qubits - 2, "measure"
        )

    def links(self, i: int, window: Window) -> dict[Pair, set[Pair]]:
        """Return the global source-to-output graph before choosing readers."""
        _, a, _, b = self._layers(i)
        links: dict[Pair, set[Pair]] = defaultdict(set)
        for src, dst, _, _, _ in transitions(window, self, i, a, b):
            links[src].add(dst)
        return links

    def bind(
        self, i: int, window: Window, owner: dict[Pair, int]
    ) -> tuple[Environment, Environment, list[Path], Routes]:
        left, a, right, b = self._layers(i)
        lhs: dict[Channel, set[int]] = defaultdict(set)
        rhs: dict[Channel, set[int]] = defaultdict(set)
        routes: Routes = defaultdict(set)
        targets = []
        for src, dst, lkey, rkey, weight in transitions(window, self, i, a, b):
            sender = owner[src]
            rank = owner[dst]
            if sender != rank:
                routes[sender, rank].add(src)
            lhs[lkey].add(rank)
            rhs[rkey].add(rank)
            if rank == self.mesh.rank:
                targets.append((src, dst, lkey, rkey, weight))
        left = self._inputs(left, a, lhs, i == 0, "action")
        right = self._inputs(right, b, rhs, i == self.state.n_qubits - 2, "action")
        paths = [(src, dst, left[lk], right[rk], w) for src, dst, lk, rk, w in targets]
        return left, right, paths, routes

    def invalidate(self, i: int) -> None:
        super().invalidate(i)
        del self.prefix[i:]
        del self.suffix[self.state.n_qubits - i - 2 :]

    def assign(self, i: int, owner: dict[int, int]) -> None:
        """Record both factors on their SVD owner without redistributing."""
        for j in (i, i + 1):
            left, right = self.state.bonds[j : j + 2]
            self.sites[j] = {
                (q, p): (left[q], right[q + p])
                for q in sorted(left)
                for p in (0, 1)
                if q + p in right
            }
            self.owners[j] = {
                (q, p): owner[q + p if j == i else q] for q, p in self.sites[j]
            }
        self._record()

    def _record(self) -> None:
        memory = self.mesh.storage
        width = self.mesh.like.element_size()
        host = sum(
            x.numel() * x.element_size()
            for layer in self.left[1:] + self.right[1:]
            for x in layer.values()
            if self.mesh.like.is_cuda and not x.is_cuda
        )
        memory["peak_local_host_environment_bytes"] = max(
            memory.get("peak_local_host_environment_bytes", 0), host
        )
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

    def restore(self) -> None:
        for i in range(self.state.n_qubits):
            self.state.blocks[i] = self.site(i)
