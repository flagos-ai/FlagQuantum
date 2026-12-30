"""Restart rank slicing on open binary bonds of a completed stage."""

from dataclasses import dataclass, replace

import torch

from flagquantum.simulation.tensor_network.contraction import (
    _pair_steps_from_dynamic_path,
)
from flagquantum.simulation.tensor_network.models import (
    PairContractionStep,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.path_search import _DryRunTensor, _SearchNode

from .training_sweep import _LiveOperands

_Operands = tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]
_Path = tuple[PairContractionStep, ...]


@dataclass(frozen=True)
class _Projection:
    """Keep one end of a crossing bond intact until the preceding sum."""

    renamed: tuple[tuple[int, tuple[int, ...]], ...]
    selectors: tuple[tuple[int, ...], ...]

    def bind(
        self, nodes: tuple[TensorNetworkNode, ...], rank: int
    ) -> tuple[
        tuple[TensorNetworkNode, ...], tuple[TensorNetworkNode, ...], torch.Tensor
    ]:
        bound = list(nodes)
        for i, keys in self.renamed:
            bound[i] = replace(bound[i], labels=keys)
        width = len(self.selectors[0])
        rows = nodes[0].tensor.new_zeros((len(self.selectors), 1 << width))
        rows[:, rank] = 1
        projectors = tuple(
            TensorNetworkNode(rows[i].view((2,) * width), keys, f"selector:{i}")
            for i, keys in enumerate(self.selectors)
        )
        return tuple(bound), projectors, rows.view(1, -1)


def _project_path(
    operands: _Operands,
    outputs: tuple[int, ...],
    full: _Path,
    ends: list[int],
    groups: tuple[tuple[int, ...], ...],
) -> tuple[_Projection, _Path]:
    """Contract a rank basis vector immediately after each intermediate sum.

    Split the crossing edge into a fresh label inside the completed subtree
    and a sliced label on the remaining leaf. Both read the same rank bit.
    The ordinary reverse contraction scatters the seed back onto the open
    axes before the adjoint sum, without a separate communication rule.
    """
    names = {name: i for i, (name, _, _) in enumerate(operands)}
    active = _LiveOperands(len(names) + len(ends) - 1)
    cut = {k for group in groups for k in group}
    labels = [keys for _, keys, _ in operands]
    fresh = max(k for keys in labels for k in keys) + 1
    selectors: list[tuple[int, ...]] = []
    # A leaf in the accumulated subtree has already been consumed. The
    # other endpoint can also be inside a separately prepared subtree,
    # so follow ancestry, not the relative positions of the two leaves.
    owners = {
        name: {k: i for k in keys if k in cut}
        for i, (name, keys, _) in enumerate(operands)
    }
    for i, step in enumerate(full):
        name = f"({step.left},{step.right})"
        names[name] = active.merge(names.pop(step.left), names.pop(step.right))
        owners[name] = owners.pop(step.left) | owners.pop(step.right)
        if i not in ends[:-1]:
            continue
        j = len(selectors)
        # Row-major selector indexing places rank bit zero last.
        group = groups[j + 1][::-1]
        keys = tuple(range(fresh, fresh + len(group)))
        fresh += len(group)
        selectors.append(keys)
        for key, new in zip(group, keys, strict=True):
            pos = owners[name][key]
            labels[pos] = tuple(new if k == key else k for k in labels[pos])
        names[name] = active.merge(names[name], len(operands) + j)
    renamed = tuple(
        (i, keys) for i, keys in enumerate(labels) if keys != operands[i][1]
    )
    leaves = []
    for (name, _, shape), keys in zip(operands, labels, strict=True):
        dims = tuple(d for k, d in zip(keys, shape, strict=True) if k not in cut)
        leaves.append(
            _SearchNode(
                _DryRunTensor(dims, torch.float32),
                tuple(k for k in keys if k not in cut),
                name,
            )
        )
    for j, keys in enumerate(selectors):
        leaves.append(
            _SearchNode(
                _DryRunTensor((2,) * len(keys), torch.float32), keys, f"selector:{j}"
            )
        )
    return _Projection(renamed, tuple(selectors)), _pair_steps_from_dynamic_path(
        leaves, outputs, active.pairs
    )
