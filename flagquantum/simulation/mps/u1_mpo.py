"""Charge-resolved MPO transitions, environments and residual measurements."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection, Iterator
from typing import NamedTuple

import torch

from .mpo import LocalTerm
from .u1 import Pair, Site, U1State, Window
from .u1_batch import Batch, FactoredAction, Path

# Charge of a bra prefix minus charge of the corresponding ket prefix.
_FLOW = {"start": 0, "done": 0, "z": 0, "raise": 1, "lower": -1}
Environment = dict[tuple[str, int], torch.Tensor]


class Edge(NamedTuple):
    left: str
    right: str
    bra: int
    ket: int
    weight: complex


Core = tuple[Edge, ...]


def compile_mpo(terms: list[LocalTerm], n: int) -> tuple[list[Core], float]:
    """Combine identical strings before checking conservation on each bond."""
    grouped: dict[tuple[tuple[int, str], ...], list[float]] = defaultdict(list)
    for value, ops in terms:
        if len(ops) > 2 or (len(ops) == 2 and ops[1][0] != ops[0][0] + 1):
            raise ValueError("Expected an adjacent pair of Pauli operators.")
        if any(i < 0 or i >= n for i, _ in ops):
            raise ValueError("MPO site outside the chain.")
        grouped[ops].append(value)
    coefficients: list[dict[str, float]] = [{} for _ in range(n)]
    offset = math.fsum(grouped.pop((), []))
    for ops, values in grouped.items():
        value = math.fsum(values)
        if value:
            coefficients[ops[0][0]]["".join(name for _, name in ops)] = value
    cores = []
    for i, c in enumerate(coefficients):
        if (
            set(c) - {"z", "zz", "xx", "yy", "xy", "yx"}
            or c.get("xx", 0) != c.get("yy", 0)
            or c.get("xy", 0) != -c.get("yx", 0)
        ):
            raise ValueError(
                f"Hamiltonian does not conserve U(1) particle number at site {i}."
            )
        edges = []
        for bit, sign in enumerate((1, -1)):
            edges.extend(
                [Edge("start", "start", bit, bit, 1), Edge("done", "done", bit, bit, 1)]
            )
            if "z" in c:
                edges.append(Edge("start", "done", bit, bit, sign * c["z"]))
            if "zz" in c:
                edges.append(Edge("start", "z", bit, bit, sign * c["zz"]))
            if i and "zz" in coefficients[i - 1]:
                edges.append(Edge("z", "done", bit, bit, sign))
        # <10| XY - YX |01> = -2i in the computational basis.
        hopping = 2 * complex(c.get("xx", 0), -c.get("xy", 0))
        if hopping:
            edges.extend(
                [
                    Edge("start", "raise", 1, 0, hopping),
                    Edge("start", "lower", 0, 1, hopping.conjugate()),
                ]
            )
        if i and ("xx" in coefficients[i - 1] or "xy" in coefficients[i - 1]):
            edges.extend(
                [Edge("raise", "done", 0, 1, 1), Edge("lower", "done", 1, 0, 1)]
            )
        cores.append(tuple(edges))
    return cores, offset


Channel = tuple[str, int]
Bit = tuple[int, int]


def steps(
    env: Collection[Channel], site: Collection[Bit], core: Core, reverse: bool
) -> Iterator[tuple[Channel, Channel, Bit, Bit, complex]]:
    """Describe the exact inputs of each output boundary matrix."""
    for q, p in site:
        for edge in core:
            if edge.ket != p:
                continue
            bra = (q + _FLOW[edge.left], edge.bra)
            if bra not in site:
                continue
            left, right = (edge.left, q), (edge.right, q + p)
            source, target = (right, left) if reverse else (left, right)
            if source in env:
                yield source, target, bra, (q, p), edge.weight


def advance(
    env: Environment,
    site: Site,
    core: Core,
    *,
    reverse: bool,
    targets: Collection[Channel] | None = None,
) -> Environment:
    """Store one matrix per MPO channel and ket charge."""
    result: Environment = {}
    blocks = {
        key: x.to(torch.complex128) if x.dtype == torch.complex64 else x
        for key, x in site.items()
    }
    for source, target, bra_key, ket_key, weight in steps(env, blocks, core, reverse):
        if targets is not None and target not in targets:
            continue
        bra, ket = blocks[bra_key], blocks[ket_key]
        x = bra.conj() @ env[source] @ ket.T if reverse else bra.mH @ env[source] @ ket
        if target in result:
            result[target].add_(x, alpha=weight)
        else:
            result[target] = x * weight
    return result


class Environments:
    """Two stacks of disjoint contractions during a bidirectional sweep."""

    def __init__(self, state: U1State, cores: list[Core]) -> None:
        self.state = state
        self.cores = cores
        boundary = torch.ones(
            (1, 1),
            dtype=torch.float64 if state.dtype == torch.float64 else torch.complex128,
            device=state.device,
        )
        self.left: list[Environment] = [{("start", 0): boundary}]
        self.right: list[Environment] = [{("done", state.n_particles): boundary}]

    def site(self, i: int) -> Site:
        return self.state.blocks[i]

    def release(self) -> None:
        """Release the sweep stacks before the final residual contraction."""
        self.left.clear()
        self.right.clear()

    def outside(self, i: int) -> tuple[Environment, Environment]:
        while len(self.left) <= i:
            k = len(self.left) - 1
            self.left.append(
                advance(
                    self.left[-1], self.state.blocks[k], self.cores[k], reverse=False
                )
            )
        while len(self.right) < self.state.n_qubits - i - 1:
            k = self.state.n_qubits - len(self.right)
            self.right.append(
                advance(
                    self.right[-1], self.state.blocks[k], self.cores[k], reverse=True
                )
            )
        return self.left[i], self.right[self.state.n_qubits - i - 2]

    def invalidate(self, i: int) -> None:
        del self.left[i + 1 :]
        del self.right[self.state.n_qubits - i - 1 :]

    def local_energy_and_norm(self) -> tuple[float, float]:
        _, env = self.outside(0)
        for i in (1, 0):
            env = advance(env, self.site(i), self.cores[i], reverse=True)
        norm = env["done", 0]
        numerator = env.get(("start", 0), torch.zeros_like(norm))
        value, squared = torch.stack((numerator.real, norm.real)).flatten().tolist()
        if not 0 < squared < math.inf:
            raise RuntimeError("Invalid U(1) state norm.")
        return value / squared, squared


class Action:
    """Bind allowed two-site paths without constructing a local Hamiltonian."""

    def __init__(self, window: Window, env: Environments, i: int) -> None:
        self.window = window
        left, right = env.outside(i)
        self.paths = paths(window, env, i, left, right)
        self.batch = (
            Batch.bind(window, self.paths)
            if env.state.device.type == "cuda" and env.state.dtype == torch.complex128
            else None
        )
        self.factored = None
        if (
            self.batch is None
            and env.state.dtype == torch.complex128
            and window.size >= 4096
        ):
            self.factored = FactoredAction(
                window,
                self.paths,
                [x for (ch, _), x in left.items() if ch == "start"],
                [x for (ch, _), x in right.items() if ch == "done"],
            )
        self.rounded: dict[int, torch.Tensor] = {}
        if env.state.dtype == torch.complex64:
            self.rounded = {
                id(t): t.to(torch.complex64) for t in (*left.values(), *right.values())
            }

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.batch is not None:
            return self.batch(x)
        if self.factored is not None:
            return self.factored(x)
        y = torch.zeros_like(x)
        for key, out, lhs, rhs, weight in self.paths:
            if x.dtype == torch.complex64:
                lhs, rhs = self.rounded[id(lhs)], self.rounded[id(rhs)]
            block = self.window.view(x, key)
            self.window.view(y, out).addmm_(lhs @ block, rhs.T, alpha=weight)
        return y

    def diagonal(self, like: torch.Tensor) -> torch.Tensor:
        diagonal = like.new_zeros(self.window.size, dtype=torch.complex128)
        for key, out, lhs, rhs, weight in self.paths:
            if key == out:
                self.window.view(diagonal, key).add_(
                    torch.outer(lhs.diagonal(), rhs.diagonal()), alpha=weight
                )
        return diagonal.real.contiguous()


def variance(state: U1State, cores: list[Core], energy: float) -> float:
    """Apply (H-E) to the state and QR-compress each output charge independently."""
    carry: Environment = {
        ("start", 0): torch.ones(1, 1, dtype=torch.complex128, device=state.device)
    }
    for i, (site, core) in enumerate(zip(state.blocks, cores, strict=True)):
        if i == 0:
            core = core + tuple(Edge("start", "done", p, p, -energy) for p in (0, 1))
        # Rows combine previous output charge with an emitted bit. Columns
        # combine the MPO channel with the outgoing ket bond.
        groups: dict[int, dict[tuple[int, str, int], torch.Tensor]] = defaultdict(dict)
        for (q, p), block in site.items():
            ket = block.to(torch.complex128)
            for edge in core:
                if edge.ket != p or (edge.left, q) not in carry:
                    continue
                if i + 1 == state.n_qubits and edge.right != "done":
                    continue
                value = carry[edge.left, q] @ ket
                group = groups[q + p + _FLOW[edge.right]]
                key = (edge.bra, edge.right, q + p)
                if key in group:
                    group[key].add_(value, alpha=edge.weight)
                else:
                    group[key] = value * edge.weight
        carry = {}
        for group in groups.values():
            rows = {p: x.shape[0] for (p, _, _), x in group.items()}
            cols = {(ch, q): x.shape[1] for (_, ch, q), x in group.items()}
            matrix = next(iter(group.values())).new_zeros(
                sum(rows.values()), sum(cols.values())
            )
            r = 0
            for bit, h in rows.items():
                c = 0
                for (ch, q), w in cols.items():
                    if (bit, ch, q) in group:
                        matrix[r : r + h, c : c + w] = group[bit, ch, q]
                    c += w
                r += h
            # A wide block already has the minimum row dimension. Keeping
            # the identity gauge here preserves the residual norm exactly.
            upper = (
                matrix
                if matrix.shape[0] <= matrix.shape[1]
                else torch.linalg.qr(matrix, mode="r").R
            )
            carry.update(
                zip(cols, upper.split(list(cols.values()), dim=1), strict=True)
            )
    result = carry.get(("done", state.n_particles))
    return 0.0 if result is None else float(result.abs().square().sum())


def paths(
    window: Window, env: Environments, i: int, left: Environment, right: Environment
) -> list[Path]:
    """Enumerate transitions before selecting an execution layout."""
    return [
        (key, out, left[lk], right[rk], weight)
        for key, out, lk, rk, weight in transitions(window, env, i, left, right)
    ]


def transitions(
    window: Window,
    env: Environments,
    i: int,
    left: Collection[Channel],
    right: Collection[Channel],
) -> Iterator[tuple[Pair, Pair, Channel, Channel, complex]]:
    """Map each MPO transition to its two boundary keys before transfer."""
    for key in window.parts:
        q, p, r = key
        for a in env.cores[i]:
            if a.ket != p or (a.left, q) not in left:
                continue
            for b in env.cores[i + 1]:
                if b.left != a.right or b.ket != r or (b.right, q + p + r) not in right:
                    continue
                out = (q + _FLOW[a.left], a.bra, b.bra)
                yield key, out, (a.left, q), (b.right, q + p + r), a.weight * b.weight
