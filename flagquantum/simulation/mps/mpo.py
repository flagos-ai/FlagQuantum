"""Open-chain Pauli MPOs and batched MPS contractions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

from ..matrices import gate_entry

LocalTerm = tuple[float, tuple[tuple[int, str], ...]]


def local_mpo(
    terms: Iterable[LocalTerm], n: int, like: torch.Tensor
) -> tuple[tuple[torch.Tensor, ...], float]:
    """Compile validated local terms. Identity offsets follow Hamiltonian.expectation."""
    single: list[dict[str, float]] = [{} for _ in range(n)]
    bonds: list[dict[str, dict[str, float]]] = [{} for _ in range(n)]
    offset = 0.0
    for coefficient, ops in terms:
        if not ops:
            offset += coefficient
            continue
        site, name = ops[0]
        if any(q < 0 or q >= n for q, _ in ops):
            raise ValueError("MPO site outside the chain.")
        if len(ops) == 1:
            target = single[site]
        else:
            if len(ops) != 2 or ops[1][0] != site + 1:
                raise ValueError("Expected an adjacent pair of Pauli operators.")
            target = bonds[site].setdefault(name, {})
            name = ops[1][1]
        target[name] = target.get(name, 0.0) + coefficient

    pauli = {}
    for label in ("i", "x", "y", "z"):
        matrix = gate_entry(label)
        assert isinstance(matrix, torch.Tensor)
        pauli[label] = matrix.to(like)

    # Paths start in channel 0 and finish in the last channel. Each distinct
    # first Pauli on a bond needs one intermediate channel, at most three.
    cores = []
    for site, outgoing in enumerate(bonds):
        incoming = bonds[site - 1] if site else {}
        rows = 2 + len(incoming) if site else 1
        cols = 2 + len(outgoing) if site + 1 < n else 1
        core = like.new_zeros((rows, cols, 2, 2))
        if site:
            core[-1, -1] = pauli["i"]
        if site + 1 < n:
            core[0, 0] = pauli["i"]
        for label, weight in single[site].items():
            core[0, -1] += weight * pauli[label]
        for col, label in enumerate(outgoing, 1):
            core[0, col] = pauli[label]
        for row, operators in enumerate(incoming.values(), 1):
            for label, weight in operators.items():
                core[row, -1] += weight * pauli[label]
        cores.append(core)
    return tuple(cores), offset


# Tile only large complex128 environments. At bond 4096 a single unblocked
# three-channel two-level intermediate would occupy 1.5 GiB.
_ENV_TILE = 512


def _advance_tiled(
    env: torch.Tensor, site: torch.Tensor, core: torch.Tensor, tile: int
) -> torch.Tensor:
    """Stream the outgoing ket leg of a single environment in working precision."""
    _, a, _, d = site.shape
    left, right = core.shape[:2]
    output = site.new_empty((d, right, d))
    lhs = env.reshape(a * left, a)
    bra = site.reshape(2 * a, d).mH
    for start in range(0, d, tile):
        width = min(tile, d - start)
        ket = lhs @ site[..., start : start + width].reshape(a, 2 * width)
        applied = torch.einsum("alqd,lrpq->aprd", ket.view(a, left, 2, width), core)
        del ket
        block = bra @ applied.reshape(2 * a, right * width)
        output[..., start : start + width] = block.view(d, right, width)
        del applied, block
    return output.unsqueeze(0)


def _advance(env: torch.Tensor, site: torch.Tensor, core: torch.Tensor) -> torch.Tensor:
    if (
        site.is_cuda
        and not torch.is_grad_enabled()
        and site.shape[0] == env.shape[0] == 1
        and site.dtype == torch.complex128
        and site.shape[2] == 2
        and site.shape[1] * site.shape[3] >= 2048**2
        and site.shape[3] > _ENV_TILE
    ):
        return _advance_tiled(env, site, core, _ENV_TILE)
    # Contract one virtual leg at a time to keep intermediates quadratic in bond size.
    ket = torch.einsum("balc,bcqd->balqd", env, site)
    applied = torch.einsum("balqd,lrpq->barpd", ket, core)
    return torch.einsum("barpd,baps->bsrd", applied, site.conj())


def _boundary(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.new_ones((tensor.shape[0], 1, 1, 1))


def mpo_expectation(
    sites: Sequence[torch.Tensor], cores: Sequence[torch.Tensor]
) -> torch.Tensor:
    """Stream the energy without retaining a sweep's worth of environments."""
    env = _boundary(sites[0])
    for tensor, core in zip(sites, cores, strict=True):
        env = _advance(env, tensor, core)
    return env[:, 0, 0, 0].real


def local_energy_and_norm(
    sites: Sequence[torch.Tensor], cores: Sequence[torch.Tensor]
) -> tuple[float, float]:
    """Measure the Rayleigh quotient and squared norm for a local_mpo chain.

    Channel zero carries only the identity until the last site. Closing it
    separately gives the norm without another sweep or a copy of the MPS.
    The scalar offset is external to the MPO.
    """
    if not sites or len(sites) != len(cores):
        raise ValueError("Expected one MPO core per MPS site.")
    env = _boundary(cores[0])
    for i in range(len(sites) - 1):
        env = _advance(env, sites[i].to(dtype=cores[i].dtype), cores[i])
    last = sites[-1].to(dtype=cores[-1].dtype)
    identity = torch.eye(2, dtype=last.dtype, device=last.device).view(1, 1, 2, 2)
    norm = _advance(env[:, :, :1, :], last, identity)
    env = _advance(env, last, cores[-1])
    numerator, norm_squared = torch.stack((env.real, norm.real)).flatten().tolist()
    if not 0 < norm_squared < float("inf"):
        raise RuntimeError("Invalid DMRG state norm.")
    return numerator / norm_squared, norm_squared


class MPOEnvironment:
    """Lazy prefix/suffix contractions. Invalidate each edited interval before reuse."""

    def __init__(
        self, sites: Sequence[torch.Tensor], cores: Sequence[torch.Tensor]
    ) -> None:
        if not sites or len(sites) != len(cores):
            raise ValueError("Expected one MPO core per MPS site.")
        self.sites = sites
        self.cores = cores
        self._left = [_boundary(self._site(0))]
        self._right = [_boundary(self._site(-1))]

    def _site(self, i: int) -> torch.Tensor:
        # Cast on demand so edits during a sweep remain visible to the cache.
        site = self.sites[i]
        if site.dtype == torch.complex64 and self.cores[i].dtype == torch.complex128:
            return site.to(torch.complex128)
        return site

    def invalidate(self, start: int, stop: int) -> None:
        """Discard exactly the environments intersecting [start, stop)."""
        if not 0 <= start < stop <= len(self.sites):
            raise ValueError("Invalid edited interval.")
        del self._left[start + 1 :]
        del self._right[len(self.sites) - stop + 1 :]

    def outside(self, start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contractions excluding [start, stop), including an empty window."""
        if not 0 <= start <= stop <= len(self.sites):
            raise ValueError("Window outside the chain.")
        while len(self._left) <= start:
            i = len(self._left) - 1
            self._left.append(
                _advance(
                    self._left[-1],
                    self._site(i),
                    self.cores[i],
                )
            )
        while len(self._right) <= len(self.sites) - stop:
            i = len(self.sites) - len(self._right)
            self._right.append(
                _advance(
                    self._right[-1],
                    self._site(i).transpose(1, 3),
                    self.cores[i].transpose(0, 1),
                )
            )
        return self._left[start], self._right[len(self.sites) - stop]

    def local_energy_and_norm(self) -> tuple[float, float]:
        """Close the cached suffix of a local_mpo after a right-to-left pass."""
        if len(self.sites) < 2:
            return local_energy_and_norm(self.sites, self.cores)
        _, suffix = self.outside(0, 1)
        site = self._site(0).transpose(1, 3)
        first = self.cores[0].transpose(0, 1)
        # The finished channel propagates the identity to the right boundary.
        norm = _advance(suffix[:, :, -1:, :], site, first[:1])
        energy = _advance(suffix, site, first)
        numerator, squared = torch.stack((energy.real, norm.real)).flatten().tolist()
        if not 0 < squared < float("inf"):
            raise RuntimeError("Invalid DMRG state norm.")
        return numerator / squared, squared
