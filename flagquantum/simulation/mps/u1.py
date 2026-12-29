"""Fixed-particle MPS storage and two-site charge decompositions."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .models import MPSConfig
from .state import MPSState

# Each key is (incoming charge, physical bit). The outgoing charge is their sum.
Site = dict[tuple[int, int], torch.Tensor]
Bond = dict[int, int]
Pair = tuple[int, int, int]


@dataclass
class U1State:
    """An open right-canonical MPS with one batch member and explicit charge legs."""

    blocks: list[Site]
    bonds: list[Bond]
    n_particles: int
    config: MPSConfig

    @property
    def n_qubits(self) -> int:
        return len(self.blocks)

    @property
    def device(self) -> torch.device:
        return next(iter(self.blocks[0].values())).device

    @property
    def dtype(self) -> torch.dtype:
        return next(iter(self.blocks[0].values())).dtype

    @property
    def max_bond(self) -> int:
        return max(sum(b.values()) for b in self.bonds)

    @property
    def stored_elements(self) -> int:
        return sum(x.numel() for site in self.blocks for x in site.values())

    @property
    def dense_elements(self) -> int:
        sizes = [sum(b.values()) for b in self.bonds]
        return sum(2 * a * b for a, b in zip(sizes[:-1], sizes[1:], strict=True))

    def to_mps(self) -> MPSState:
        """Explicitly expand virtual bonds for existing MPS observables."""
        slices = []
        for bond in self.bonds:
            offsets = {}
            start = 0
            for q, d in sorted(bond.items()):
                offsets[q] = slice(start, start + d)
                start += d
            slices.append(offsets)
        tensors = []
        for i, site in enumerate(self.blocks):
            tensor = torch.zeros(
                1,
                sum(self.bonds[i].values()),
                2,
                sum(self.bonds[i + 1].values()),
                device=self.device,
                dtype=self.dtype,
            )
            for (q, p), x in site.items():
                tensor[0, slices[i][q], p, slices[i + 1][q + p]] = x
            tensors.append(tensor)
        state = MPSState(tensors, config=self.config)
        state.orthogonality_center = 0
        return state

    def copy_for_sweep(
        self, n: int, particles: int, like: torch.Tensor, config: MPSConfig
    ) -> U1State:
        """Accept only a compatible right-canonical state, never infer charge labels."""
        if (
            self.n_qubits != n
            or self.n_particles != particles
            or len(self.bonds) != n + 1
            or self.bonds[0] != {0: 1}
            or self.bonds[-1] != {particles: 1}
            or config.max_bond is None
            or self.max_bond > config.max_bond
        ):
            raise ValueError("Incompatible U(1) boundaries, length or bond cap.")
        errors = []
        for i, site in enumerate(self.blocks):
            for (q, p), x in site.items():
                if (
                    p not in (0, 1)
                    or x.shape != (self.bonds[i].get(q), self.bonds[i + 1].get(q + p))
                    or x.dtype != like.dtype
                    or x.device != like.device
                    or x.requires_grad
                ):
                    raise ValueError("Incompatible U(1) site block.")
            for q, d in self.bonds[i].items():
                pieces = [site[q, p] for p in (0, 1) if (q, p) in site]
                if (
                    not pieces
                    or d < 1
                    or q < 0
                    or q > min(i, particles)
                    or q + n - i < particles
                ):
                    raise ValueError("Invalid U(1) virtual charge.")
                rows = torch.cat(pieces, dim=1).to(torch.complex128)
                errors.append(
                    (rows @ rows.mH - torch.eye(d, device=like.device)).abs().max()
                )
        if not float(torch.stack(errors).max()) <= (
            1e-4 if like.dtype == torch.complex64 else 1e-9
        ):
            raise ValueError("Expected a normalized right-canonical U(1) state.")
        return U1State(
            [{k: x.clone() for k, x in site.items()} for site in self.blocks],
            [b.copy() for b in self.bonds],
            particles,
            config,
        )


def random_state(
    n: int,
    particles: int,
    like: torch.Tensor,
    config: MPSConfig,
    generator: torch.Generator,
) -> U1State:
    """Start with one path per feasible charge, within the global cap."""
    cap = config.max_bond
    assert cap is not None
    bonds: list[Bond] = []
    for i in range(n + 1):
        high = min(i, particles)
        low = max(0, particles + i - n)
        # Both ends of the retained interval advance by zero or one per site.
        start = max(low, min(high - cap + 1, (i * particles) // n - (cap - 1) // 2))
        bonds.append(dict.fromkeys(range(start, min(high + 1, start + cap)), 1))
    sites: list[Site] = []
    for i in range(n):
        site: Site = {}
        for q in bonds[i]:
            bits = [p for p in (0, 1) if q + p in bonds[i + 1]]
            weights = like.new_empty(len(bits)).normal_(generator=generator)
            weights = weights / weights.norm()
            for p, w in zip(bits, weights, strict=True):
                site[q, p] = w.reshape(1, 1)
        sites.append(site)
    return U1State(sites, bonds, particles, config)


class Window:
    """Pack only charge-compatible two-site blocks into a Krylov vector."""

    def __init__(self, left: Bond, right: Bond) -> None:
        self.left, self.right = left, right
        self.parts: dict[Pair, slice] = {}
        self.size = 0
        for q, a in sorted(left.items()):
            for p in (0, 1):
                for r in (0, 1):
                    b = right.get(q + p + r, 0)
                    if b:
                        self.parts[q, p, r] = slice(self.size, self.size + a * b)
                        self.size += a * b
        if not self.size:
            raise ValueError("No accessible charge blocks in the window.")

    def view(self, x: torch.Tensor, key: Pair) -> torch.Tensor:
        return x[self.parts[key]].view(self.left[key[0]], -1)

    def join(self, first: Site, second: Site) -> torch.Tensor:
        x = next(iter(first.values())).new_zeros(self.size)
        for key in self.parts:
            q, p, r = key
            if (q, p) in first and (q + p, r) in second:
                self.view(x, key).copy_(first[q, p] @ second[q + p, r])
        return x

    def split(
        self, x: torch.Tensor, cap: int, cutoff: float, move_left: bool
    ) -> tuple[Site, Site, Bond, float]:
        """SVD by middle charge with a single global singular value budget."""
        charges = sorted({q + p for q, p, _ in self.parts})
        factors = []
        for m in charges:
            rows = [p for p in (0, 1) if m - p in self.left]
            cols = [r for r in (0, 1) if m + r in self.right]
            matrix = torch.cat(
                [
                    torch.cat([self.view(x, (m - p, p, r)) for r in cols], dim=1)
                    for p in rows
                ]
            )
            u, s, vh = torch.linalg.svd(
                matrix, full_matrices=False, driver="gesvd" if x.is_cuda else None
            )
            factors.append((rows, cols, u, s, vh))
        spectrum = torch.cat([f[3] for f in factors])
        order = torch.argsort(spectrum, descending=True, stable=True)[:cap]
        keep = (
            torch.ones_like(order, dtype=torch.bool)
            if cutoff == 0
            else spectrum[order] > cutoff
        )
        keep[0] = True
        mask = torch.zeros_like(spectrum, dtype=torch.bool)
        mask[order] = keep
        ranks = torch.stack(
            [
                part.sum()
                for part in torch.split(mask, [f[3].numel() for f in factors])
            ]
        ).tolist()
        weights = spectrum.double().square()
        norm, loss = torch.stack(
            (weights.masked_fill(~mask, 0).sum(), weights.masked_fill(mask, 0).sum())
        ).tolist()
        if not 0 < norm < float("inf"):
            raise ValueError("Invalid retained U(1) norm.")
        first: Site = {}
        second: Site = {}
        bond: Bond = {}
        for m, k, (rows, cols, u, s, vh) in zip(charges, ranks, factors, strict=True):
            if not k:
                continue
            bond[m] = k
            u = u[:, :k]
            vh = vh[:k]
            values = s[:k] / norm**0.5
            if move_left:
                u = u * values
            else:
                vh = values[:, None] * vh
            # Copy slices so discarded singular vectors do not pin SVD buffers.
            for p, t in zip(
                rows, u.split([self.left[m - p] for p in rows]), strict=True
            ):
                first[m - p, p] = t.clone(memory_format=torch.contiguous_format)
            for r, t in zip(
                cols, vh.split([self.right[m + r] for r in cols], dim=1), strict=True
            ):
                second[m, r] = t.clone(memory_format=torch.contiguous_format)
        return first, second, bond, loss
