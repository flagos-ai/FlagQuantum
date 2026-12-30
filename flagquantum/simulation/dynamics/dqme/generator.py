"""Matrix-free action of the total-tier projected DQME-SQ generator."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib.util import find_spec
from itertools import combinations_with_replacement
from typing import TYPE_CHECKING, TypeAlias

import torch

from flagquantum.simulation.numerics.matrix_free.hamiltonian import PauliSum

if TYPE_CHECKING:
    from .graded import Transfer
    from .parity import ParityHalo
    from .shard import Partition

Operator: TypeAlias = torch.Tensor | PauliSum


@dataclass(frozen=True)
class Edges:
    """Adjacent-tier links driven by a single system operator."""

    operator: Operator
    parent: torch.Tensor
    child: torch.Tensor
    up: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor


@dataclass(frozen=True)
class Domain:
    """Local output rows followed by read-only halo inputs."""

    owned: int
    total: int
    edges: list[torch.Tensor]


@dataclass(frozen=True)
class LocalEdges:
    """Pre-sliced views of the two directions ending on owned rows."""

    parent: torch.Tensor
    from_child: torch.Tensor
    up: torch.Tensor
    child: torch.Tensor
    from_parent: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor


class SearchWorkspace:
    """One search, one topology. Never retain weighted edges or autograd graphs."""

    def __init__(self, *, device_cache: bool) -> None:
        self.device_cache = device_cache
        self.physical: (
            tuple[Operator, tuple[torch.Tensor, ...], torch.Tensor] | None
        ) = None
        self.key: tuple[tuple[int, ...], int, int, int] | None = None
        self.domain: Domain | None = None
        self.partition: Partition | None = None
        self.dense: list[torch.Tensor] | None = None
        self.csr: list[tuple[torch.Tensor, ...]] = []

    def select(
        self, counts: tuple[int, ...], tier: int, rank: int = 0, world: int = 1
    ) -> None:
        key = counts, tier, rank, world
        if self.key != key:
            self.clear_topology()
            self.key = key

    def clear_topology(self) -> None:
        self.key = None
        self.domain = None
        self.partition = None
        self.dense = None
        self.csr.clear()


def hierarchy_links(
    mode_counts: tuple[int, ...], max_tier: int, *, after: int = 0
) -> Iterator[tuple[int, int, int, int, int]]:
    """Enumerate links in tier-major checkpoint order."""
    owners = [i for i, n in enumerate(mode_counts) for _ in range(n)]
    previous: dict[tuple[int, ...], int] = {(): 0}
    child = 0
    if after:
        # Reconstruct only the frontier needed to number the next tier.
        modes = len(owners)
        first = math.comb(modes + after - 1, after - 1)
        previous = {
            node: i
            for i, node in enumerate(
                combinations_with_replacement(range(modes), after), first
            )
        }
        child = first + len(previous) - 1
    for tier in range(after + 1, max_tier + 1):
        current = {}
        for node in combinations_with_replacement(range(len(owners)), tier):
            child += 1
            if tier < max_tier:
                current[node] = child
            for mode, count in Counter(node).items():
                i = node.index(mode)
                parent = previous[node[:i] + node[i + 1 :]]
                yield owners[mode], parent, child, mode, count
        previous = current


def _dense_links(
    counts: tuple[int, ...],
    tier: int,
    device: torch.device,
    workspace: SearchWorkspace | None,
) -> Iterator[torch.Tensor]:
    prefix = None
    after = 0
    if workspace is not None:
        key = workspace.key
        if key and key[0] == counts and key[1] <= tier and workspace.dense is not None:
            if key[1] == tier:
                return iter(workspace.dense)
            prefix, after = workspace.dense, key[1]
        workspace.select(counts, tier)
    groups: list[list[tuple[int, int, int, int]]] = [[] for _ in counts]
    for owner, i, j, k, occupation in hierarchy_links(counts, tier, after=after):
        groups[owner].append((i, j, k, occupation))
    if workspace is None:
        return (
            torch.tensor(group, device=device, dtype=torch.long) for group in groups
        )
    links = [
        torch.tensor(group, device="cpu", dtype=torch.long).reshape(-1, 4)
        for group in groups
    ]
    if prefix is not None:
        links = [torch.cat(pair) for pair in zip(prefix, links, strict=True)]
    workspace.dense = links
    return iter(links)


def can_fuse(initial: torch.Tensor, domain: Domain, differentiable: bool) -> bool:
    """Keep one flattened batch of physical matrices within one Triton tile."""
    return any(len(group) for group in domain.edges) and supports_csr(
        initial, domain.owned, differentiable
    )


def supports_csr(initial: torch.Tensor, owned: int, differentiable: bool) -> bool:
    return (
        owned >= 1024
        and 0 < initial.numel() <= 1024
        and initial.is_cuda
        and torch.version.cuda is not None
        and not (differentiable and torch.are_deterministic_algorithms_enabled())
        and find_spec("triton") is not None
    )


class Generator:
    """Store only edges between adjacent tiers. Node zero is the vacuum.

    Each node is a sorted tuple of occupied mode IDs with repetitions. In the
    factorial-normalized basis the two directions share a sqrt(n_k) factor.
    A diagonal rescaling replaces zeta by a positive scale s. Parent sources
    then use eta/s and eta_bar*/s, avoiding division by a vanishing zeta.
    """

    def __init__(
        self,
        h: Operator,
        couplings: tuple[Operator, ...],
        mode_counts: tuple[int, ...],
        coefficients: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        max_tier: int,
        collapse: tuple[torch.Tensor, ...] = (),
        domain: Domain | None = None,
        workspace: SearchWorkspace | None = None,
        fermionic: tuple[bool, ...] = (),
    ) -> None:
        self.h = h
        self.collapse = collapse
        self.liouvillian = None
        if collapse:
            from ..lindblad.generator import Liouvillian

            self.liouvillian = Liouvillian(
                h, collapse, hilbert_dimension=collapse[0].size(-1)
            )
        eta, right, gamma = coefficients
        magnitude = (eta.abs() + right.abs()) / 2
        scale = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude)).sqrt()
        self.graded: list[Transfer] = []
        self.groups: list[Edges] = []
        self.eager_shard = False
        self.projection: tuple[torch.Tensor, torch.Tensor] | None = None
        self.physical_matrix: torch.Tensor | None = None
        self.fused: list[tuple[torch.Tensor, ...]] | None = None

        self.local: list[LocalEdges] = []
        self.domain = domain
        if fermionic:
            from .graded import transfers

            self.decay, self.graded = transfers(
                couplings,
                mode_counts,
                fermionic,
                max_tier,
                eta,
                right,
                gamma,
                scale,
                domain,
            )
            return
        if domain is None:
            count_nodes = math.comb(len(gamma) + max_tier, max_tier)
            edges = _dense_links(mode_counts, max_tier, gamma.device, workspace)
        else:
            count_nodes, edges = domain.total, iter(domain.edges)

        self.decay = gamma.new_zeros(count_nodes)
        for operator, group in zip(couplings, edges, strict=True):
            if not len(group):
                continue
            links = group.to(gamma.device)
            parent, child, mode, count = links.unbind(1)
            self.decay = self.decay.index_add(0, child, gamma[mode] * count)
            root = count.to(gamma.real.dtype).sqrt()
            self.groups.append(
                Edges(
                    operator,
                    parent.contiguous(),
                    child.contiguous(),
                    (-1j * root * scale[mode])[:, None, None],
                    (-1j * root * (eta[mode] / scale[mode]))[:, None, None],
                    (1j * root * (right[mode] / scale[mode]))[:, None, None],
                )
            )

            if domain is not None:
                # Group by remote child, interior, remote parent on the host.
                # Both directions then share contiguous index storage.
                end = int((group[:, 0] < domain.owned).sum())
                start = int((group[:, 1] >= domain.owned).sum())
                e = self.groups[-1]
                self.local.append(
                    LocalEdges(
                        e.parent[:end],
                        e.child[:end],
                        e.up[:end],
                        e.child[start:],
                        e.parent[start:],
                        e.left[start:],
                        e.right[start:],
                    )
                )

    def prepare_local(
        self,
        initial: torch.Tensor,
        *,
        allow_fusion: bool = True,
        workspace: SearchWorkspace | None = None,
    ) -> None:
        """Tabulate only the small physical map, never the hierarchy generator."""
        d = initial.size(-1)
        if d <= 4 and initial.device.type == "cuda":
            cached = workspace.physical if workspace else None
            if cached and cached[0] is self.h and cached[1] is self.collapse:
                self.physical_matrix = cached[2]
            else:
                basis = torch.eye(d * d, device=initial.device, dtype=initial.dtype)
                self.physical_matrix = (
                    self._free(basis.reshape(-1, d, d))
                    .reshape(d * d, d * d)
                    .contiguous()
                )
                if (
                    workspace
                    and workspace.device_cache
                    and not any(
                        isinstance(x, torch.Tensor) and x.requires_grad
                        for x in (self.h, *self.collapse)
                    )
                ):
                    workspace.physical = self.h, self.collapse, self.physical_matrix

        if (
            allow_fusion
            and self.domain is not None
            and can_fuse(
                initial, self.domain, torch.is_grad_enabled() and initial.requires_grad
            )
        ):
            if self.graded:
                self.graded = [x.fuse(self.domain.owned, initial) for x in self.graded]
                return
            self.fused = []
            # Only probes need to hand a permutation to a subsequent replay.
            # Consume it here so backward never keeps this extra index array.
            csr: list[tuple[torch.Tensor, ...]] = []
            save = None
            if workspace and workspace.device_cache and workspace.domain is self.domain:
                csr, workspace.csr = workspace.csr, []
                if not torch.is_grad_enabled():
                    save = workspace.csr
            ends = None
            for index, edge in enumerate(self.local):
                if index < len(csr):
                    offsets, sources, order, destinations = csr[index]
                else:
                    if ends is None:
                        ends = torch.arange(
                            self.domain.owned + 1, device=initial.device
                        )
                    rows = torch.cat((edge.parent, edge.child))
                    order = rows.argsort(stable=True)
                    destinations = rows[order]
                    offsets = torch.searchsorted(destinations, ends)
                    sources = torch.cat((edge.from_child, edge.from_parent))[order]
                if save is not None:
                    save.append((offsets, sources, order, destinations))
                weights = torch.stack(
                    (
                        torch.cat((edge.up, edge.left)),
                        torch.cat((-edge.up, edge.right)),
                    ),
                    1,
                )
                self.fused.append(
                    (offsets, sources, weights[order].reshape(-1, 2), destinations)
                )

    def prepare_overlap(self, initial: torch.Tensor) -> None:
        """Project owned rows while a single interaction's halo is in flight."""
        if self.fused is None or len(self.groups) != 1 or self.physical_matrix is None:
            return
        d = initial.size(-1)
        basis = torch.eye(d * d, device=initial.device, dtype=initial.dtype).reshape(
            -1, d, d
        )
        operator = self.groups[0].operator
        boundary = torch.cat(
            ((operator @ basis).flatten(1), (basis @ operator).flatten(1)), dim=1
        )
        self.projection = torch.cat((self.physical_matrix, boundary), dim=1), boundary

    def _project_shard(
        self, owned: torch.Tensor, finish: Callable[[], torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Keep batch order identical to concatenating the input blocks first."""
        assert self.projection is not None
        interior, boundary = self.projection
        width = owned.size(-1) ** 2
        x = owned.reshape(-1, width)
        free, left, right = torch.split(x @ interior, width, 1)
        out = torch.addcmul(
            free.reshape(len(owned), -1, width),
            self.decay[: len(owned), None, None],
            x.reshape(len(owned), -1, width),
            value=-1,
        )
        # Only these two products depend on the incoming rows.
        halo = finish().reshape(-1, width)
        hl, hr = torch.split(halo @ boundary, width, 1)
        return out.contiguous(), torch.cat((left, hl)), torch.cat((right, hr))

    def _free(self, flat: torch.Tensor) -> torch.Tensor:
        if self.liouvillian is not None:
            free = self.liouvillian.derivative(flat)
        else:
            free = -1j * (
                self.h.commutator(flat)
                if isinstance(self.h, PauliSum)
                else self.h @ flat - flat @ self.h
            )
        return free

    def _physical_action(self, flat: torch.Tensor) -> torch.Tensor:
        if self.physical_matrix is None:
            return self._free(flat)
        if self.graded and self.graded[0].csr is not None:
            from ...kernels.triton.numerics.dqme import project

            return project(flat.flatten(1), self.physical_matrix)
        return flat.flatten(1) @ self.physical_matrix

    def local_derivative(
        self,
        owned: torch.Tensor,
        finish: Callable[[], torch.Tensor] | None = None,
        *,
        parity: ParityHalo | None = None,
    ) -> torch.Tensor:
        """Compute local terms while boundary rows are in flight."""
        if finish is not None and self.projection is not None:
            from ...kernels.triton.numerics.dqme import accumulate

            assert self.fused is not None
            out, left, right = self._project_shard(owned, finish)
            return accumulate(out, left, right, *self.fused[0]).reshape_as(owned)
        d = owned.size(-1)
        local = owned.reshape(len(owned), -1, d * d)
        free = self._physical_action(owned.reshape(-1, d, d)).reshape_as(local)
        out = torch.addcmul(free, self.decay[: len(owned), None, None], local, value=-1)
        if self.graded and finish is not None and self.graded[0].projection is not None:
            # Start the first coupling before the halo wait. Retain just one
            # extra pair of local products regardless of the reservoir count.
            interior = self.graded[0].project(owned.reshape(-1, d * d))
            halo = finish()
            products = None
            if parity is not None:
                from ...kernels.triton.numerics.dqme import unpack_project

                halo, products = unpack_project(
                    halo, parity.receive, self.graded[0].projection
                )
            out = self.graded[0].add(
                out,
                halo.reshape(-1, d, d),
                rows=len(self.decay),
                interior=interior,
                products=products,
            )
            inputs = torch.cat((owned, halo))
            remaining = self.graded[1:]
        else:
            inputs = owned if finish is None else torch.cat((owned, finish()))
            remaining = self.graded
        flat = inputs.reshape(-1, d, d)
        if self.graded:
            for transfer in remaining:
                out = transfer.add(out, flat, rows=len(self.decay))
            return out.reshape_as(owned)
        blocks = flat.reshape(len(self.decay), -1, d * d)
        for i, (group, edge) in enumerate(zip(self.groups, self.local, strict=True)):
            left = (group.operator @ flat).reshape_as(blocks)
            right = (flat @ group.operator).reshape_as(blocks)
            if self.fused is not None:
                from ...kernels.triton.numerics.dqme import accumulate

                out = out.contiguous()
                out = accumulate(
                    out, left, right, *self.fused[i], eager_shard=self.eager_shard
                )
                continue
            out.index_add_(
                0,
                edge.parent,
                edge.up * (left - right).index_select(0, edge.from_child),
            )
            source = torch.addcmul(
                edge.left * left.index_select(0, edge.from_parent),
                edge.right,
                right.index_select(0, edge.from_parent),
            )
            out.index_add_(0, edge.child, source)
        return out.reshape_as(owned)

    def __call__(self, state: torch.Tensor) -> torch.Tensor:
        """Fold physical batches into PauliSum's single leading axis."""
        d = state.size(-1)
        flat = state.reshape(-1, d, d)
        blocks = state.reshape(len(self.decay), -1, d * d)
        if self.domain is not None:
            n = self.domain.owned
            if n == self.domain.total:
                return self.local_derivative(state)
            return self.local_derivative(state[:n], lambda: state[n:])
        free = self._physical_action(flat)
        out = free.reshape_as(blocks) - self.decay[:, None, None] * blocks
        for transfer in self.graded:
            out = transfer.add(out, flat)
        for group in self.groups:
            left = (group.operator @ flat).reshape_as(blocks)
            right = (flat @ group.operator).reshape_as(blocks)
            out = out.index_add(
                0, group.parent, group.up * (left - right).index_select(0, group.child)
            )
            source = group.left * left.index_select(
                0, group.parent
            ) + group.right * right.index_select(0, group.parent)
            out = out.index_add(0, group.child, source)
        return out.reshape_as(state)
