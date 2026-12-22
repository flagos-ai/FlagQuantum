"""CUDA graph for product-state sites with independently expandable endpoints."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from flagquantum.core.ir.circuit import Instruction

from .controlled import expand_controlled_site
from .rank_local import _apply_shard_gate, _packed_site_matrices


class _Op(NamedTuple):
    name: str
    control: bool
    left: bool


class _Group(NamedTuple):
    wires: tuple[int, ...]
    program: tuple[_Op, ...]
    matrices: tuple[int, ...]


def _groups(
    gates: Sequence[Instruction], wires: tuple[int, ...]
) -> list[_Group] | None:
    """Partition by ordered site program, preserving both virtual bit orders."""
    paths: dict[int, list[_Op]] = {q: [] for q in wires}
    singles: dict[int, list[int]] = {q: [] for q in wires}
    for index, g in enumerate(gates):
        if len(g.wires) == 1:
            q = g.wires[0]
            paths[q].append(_Op("one", False, False))
            singles[q].append(index)
        else:
            if g.name not in ("cx", "cz"):
                return None
            a, b = g.wires
            for q in g.wires:
                if q in paths:
                    paths[q].append(_Op(g.name, q == a, q == min(a, b)))
    groups: dict[tuple[_Op, ...], list[int]] = {}
    for q, path in paths.items():
        groups.setdefault(tuple(path), []).append(q)
    if len(groups) > 12 or sum(map(len, groups)) > 512:
        return None
    return [
        _Group(tuple(qs), program, tuple(i for q in qs for i in singles[q]))
        for program, qs in groups.items()
    ]


def _run(
    groups: list[_Group],
    seed: torch.Tensor,
    matrices: torch.Tensor,
    *,
    initial: Sequence[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    outputs = []
    pos = 0
    for qs, program, indices in groups:
        batch = len(qs)
        sites = (
            seed.expand(batch, 1, 2, 1).contiguous()
            if initial is None
            else torch.cat([initial[q] for q in qs])
        )
        gates = matrices[pos : pos + len(indices)].reshape(batch, -1, 2, 2)
        pos += len(indices)
        column = 0
        for op in program:
            if op.name == "one":
                sites = _apply_shard_gate(sites, gates[:, column])
                column += 1
            else:
                sites = expand_controlled_site(
                    sites, control=op.control, left=op.left, gate=op.name
                )
        outputs.append(sites)
    return outputs


def local_expansion(
    gates: Sequence[Instruction], initial: list[torch.Tensor]
) -> tuple[list[torch.Tensor], int] | None:
    """Group independent sites after the caller proves a product input and cap.

    Gates on a shared wire retain their order. Read every matrix and initial
    factor on each invocation, including nonuniform product states.
    """
    pairs = 0
    for gate in gates:
        if any(q < 0 or q >= len(initial) for q in gate.wires):
            return None
        if len(gate.wires) == 2:
            if gate.name not in ("cx", "cz") or abs(gate.wires[0] - gate.wires[1]) != 1:
                return None
            pairs += 1
        elif (
            gate.name != "prebuilt"
            or gate.metadata
            or gate.params
            or getattr(gate, "parameter_slots", ())
        ):
            return None
    groups = _groups(gates, tuple(range(len(initial))))
    if not groups or not any(g.matrices for g in groups):
        return None
    singles = [gates[i] for group in groups for i in group.matrices]
    matrices = _packed_site_matrices(singles, initial[0])
    if matrices is None:
        return None
    outputs = _run(groups, initial[0], matrices, initial=initial)
    result = initial.copy()
    for group, output in zip(groups, outputs, strict=True):
        for q, site in zip(group.wires, output.split(1), strict=True):
            result[q] = site
    return result, pairs


class ExpansionGraph:
    """One schedule-scoped capture. The caller validates the full topology."""

    def __init__(self) -> None:
        self.graph: torch.cuda.CUDAGraph | None = None
        self.replays = 0
        self.groups: list[_Group] = []
        self.names: tuple[str, ...] = ()
        self.seed: torch.Tensor
        self.matrices: torch.Tensor
        self.outputs: list[torch.Tensor] = []

    def apply(
        self, gates: Sequence[Instruction], local: dict[int, torch.Tensor]
    ) -> bool:
        if (
            not local
            or len(local) > 1024
            or len(gates) > 16384
            or torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()
        ):
            return False
        seed = next(iter(local.values()))
        if not seed.is_cuda or seed.dtype != torch.complex64:
            return False
        with torch.cuda.device(seed.device):
            if (
                torch.cuda.current_stream() != torch.cuda.default_stream()
                or torch.cuda.is_current_stream_capturing()
            ):
                return False
            names = tuple(g.name for g in gates)
            if self.graph is None:
                groups = _groups(gates, tuple(local))
                if not groups or not any(g.matrices for g in groups):
                    return False
                self.groups = groups
                self.names = names
            elif self.names != names or self.seed.device != seed.device:
                return False
            singles = [gates[i] for group in self.groups for i in group.matrices]
            packed = _packed_site_matrices(singles, seed)
            if packed is None:
                return False
            if self.graph is None:
                self._capture(seed, packed)
            else:
                self.seed.copy_(seed)
                self.matrices.copy_(packed)
            assert self.graph is not None
            self.graph.replay()
            self.replays += 1
            for group, out in zip(self.groups, self.outputs, strict=True):
                local.update(zip(group.wires, out.clone().split(1), strict=True))
        return True

    def _capture(self, seed: torch.Tensor, packed: torch.Tensor) -> None:
        self.seed = seed.clone()
        self.matrices = packed
        caller = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            self.seed.record_stream(stream)
            self.matrices.record_stream(stream)
            _run(self.groups, self.seed, self.matrices)
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                self.outputs = _run(self.groups, self.seed, self.matrices)
            finally:
                graph.capture_end()
        caller.wait_stream(stream)
        self.graph = graph
