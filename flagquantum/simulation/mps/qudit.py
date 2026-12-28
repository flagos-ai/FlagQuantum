"""Exact open-boundary MPS with independent physical dimensions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from flagquantum.core.ir.mixed import MixedCircuitIR
from flagquantum.errors import CapabilityError

from ..qudit import QuditCircuit
from .factorization import _split_pair_matrix_exact_autograd
from .qudit_adaptive import Truncation, canonicalize


@dataclass
class ProductChain:
    sites: list[torch.Tensor]
    order: list[int]
    peak_elements: int = 0
    max_bond: int = 1
    swaps: int = 0
    adaptive: Truncation | None = None

    def _split(self, start: int, block: torch.Tensor, sizes: tuple[int, ...]) -> None:
        """Split left to right without differentiating a rank decision."""
        b, left, right = block.size(0), block.size(1), block.size(-1)
        self.peak_elements = max(self.peak_elements, block.numel())
        for j, d in enumerate(sizes[:-1]):
            rest = math.prod(sizes[j + 1 :])
            rows, cols = left * d, right * rest
            if self.adaptive is not None:
                a, block = self.adaptive.split(block.reshape(b, rows, cols))
                left = a.size(2)
                self.max_bond = max(self.max_bond, left)
                self.sites[start + j] = a.reshape(b, -1, d, left)
                continue
            rank = min(rows, cols)
            self.max_bond = max(self.max_bond, rank)
            site, block, _ = _split_pair_matrix_exact_autograd(
                block.reshape(b, rows, cols),
                left_dim=left,
                right_dim=right,
                full_rank=rank,
                left_physical=d,
                right_physical=rest,
            )
            self.sites[start + j] = site
            left = rank
        self.sites[start + len(sizes) - 1] = block.reshape(b, left, sizes[-1], right)

    def _join(self, start: int, length: int) -> torch.Tensor:
        if length > 1 and self.adaptive is not None and not self.sites[start].is_meta:
            canonicalize(self.sites, start, start + length)
        block = self.sites[start]
        for other in self.sites[start + 1 : start + length]:
            b, left, phys, _ = block.shape
            count = b * left * phys * other.size(2) * other.size(3)
            if count * block.element_size() >= 2**63:
                raise CapabilityError("MPS intermediate exceeds addressable storage")
            block = (block.flatten(1, 2) @ other.flatten(2)).reshape(
                b, left, phys * other.size(2), other.size(3)
            )
            self.peak_elements = max(self.peak_elements, count)
        return block

    def gather(self, targets: tuple[int, ...]) -> int:
        """Route sites into target order and retain the new logical mapping."""
        start = min(self.order.index(t) for t in targets)
        for offset, t in enumerate(targets):
            j = self.order.index(t)
            while j > start + offset:
                d, e = self.sites[j - 1].size(2), self.sites[j].size(2)
                pair = self._join(j - 1, 2)
                b, left, _, right = pair.shape
                self._split(
                    j - 1, pair.reshape(b, left, d, e, right).transpose(2, 3), (e, d)
                )
                self.order[j - 1], self.order[j] = self.order[j], self.order[j - 1]
                self.swaps += 1
                j -= 1
        return start


def build_chain(
    ir: MixedCircuitIR, circuit: QuditCircuit | None, adaptive: Truncation | None = None
) -> ProductChain:
    """Use meta tensors for admission and the same layout for execution."""
    if ir.requires_density:
        raise CapabilityError(
            "MPS requires pure inputs and gates. Use tensor_network for channels"
        )
    b = ir.batch_size
    dtype = getattr(torch, ir.dtype)
    device = torch.device("meta") if circuit is None else circuit.device
    sites = []
    for d in ir.dimensions:
        site = torch.zeros((b, 1, d, 1), device=device, dtype=dtype)
        site[:, :, 0, :] = 1
        sites.append(site)
    chain = ProductChain(sites, list(range(len(sites))), adaptive=adaptive)
    if ir.initial_state is not None:
        x = ir.initial_state.to(device=device, dtype=dtype).expand(b, -1)
        chain._split(0, x.reshape(b, 1, -1, 1), ir.dimensions)
    for gate in ir.instructions:
        if gate.name == "swap":
            i, j = map(chain.order.index, gate.targets)
            chain.order[i], chain.order[j] = chain.order[j], chain.order[i]
            continue
        start = chain.gather(gate.targets)
        sizes = tuple(ir.dimensions[t] for t in gate.targets)
        block = chain._join(start, len(sizes))
        chain.peak_elements = max(chain.peak_elements, block.numel())
        if circuit is not None:
            _, left, width, right = block.shape
            rows = block.transpose(1, 2).reshape(b, width, -1)
            block = (
                circuit._apply(gate, rows)
                .reshape(b, width, left, right)
                .transpose(1, 2)
            )
        chain._split(start, block, sizes)
    return chain


@torch.no_grad()
def sample_chain(
    chain: ProductChain, shots: int, generator: torch.Generator | None
) -> torch.Tensor:
    """Sample in chain order using exact right environments and normalized prefixes."""
    sites = chain.sites
    b = sites[0].size(0)
    suffix = [sites[0].new_ones(b, 1, 1)]
    for site in reversed(sites[1:]):
        weighted = site.flatten(1, 2) @ suffix[-1]
        suffix.append(weighted.reshape(b, site.size(1), -1) @ site.flatten(2).mH)
    prefix = sites[0].new_ones(b, shots, 1)
    digits = torch.empty((b, shots, len(sites)), dtype=torch.long, device=prefix.device)
    for j, site in enumerate(sites):
        _, _, d, right = site.shape
        branches = (prefix @ site.flatten(2)).reshape(b, shots * d, right)
        probs = (
            ((branches @ suffix.pop()) * branches.conj())
            .sum(-1)
            .real.clamp_min(0)
            .reshape(b * shots, d)
        )
        choice = torch.multinomial(probs, 1, generator=generator)
        digits[:, :, chain.order[j]] = choice.reshape(b, shots)
        mass = probs.gather(1, choice).reshape(b, shots, 1)
        picked = branches.reshape(b * shots, d, right).gather(
            1, choice[:, :, None].expand(-1, -1, right)
        )
        prefix = picked.reshape(b, shots, right) / mass.sqrt()
    return digits
