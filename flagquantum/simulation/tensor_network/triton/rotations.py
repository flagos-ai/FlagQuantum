"""Group scalar rotations by opcode and update a packed network in one copy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import accumulate
from math import prod
from typing import cast

import torch

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.simulation.gate_matrix import gate_matrix
from flagquantum.simulation.matrices import rx_mat, ry_mat, rz_mat

_ROTATIONS = {"rx": rx_mat, "ry": ry_mat, "rz": rz_mat}


@dataclass(frozen=True)
class RotationBatch:
    """Store only immutable offsets. Angles and their gradients belong to the call."""

    groups: tuple[tuple[int, ...], ...]
    positions: torch.Tensor
    sizes: tuple[int, ...]

    @classmethod
    def compile(
        cls,
        program: CircuitIR,
        dynamic: tuple[int, ...],
        shapes: tuple[tuple[int, ...], ...],
        device: torch.device,
    ) -> RotationBatch | None:
        if len(dynamic) < 4 or len(shapes) != program.n_wires + len(
            program.instructions
        ):
            return None
        groups: dict[str, list[int]] = {}
        sizes = tuple(prod(shape) for shape in shapes)
        offsets = list(accumulate(sizes, initial=0))
        for index in dynamic:
            gate = program.instructions[index]
            if (
                gate.name not in ("rx", "ry", "rz")
                or set(gate.params) != {"theta"}
                or sizes[program.n_wires + index] != 4
            ):
                return None
            groups.setdefault(gate.name, []).append(index)
        positions = [
            offsets[program.n_wires + i] + j
            for group in groups.values()
            for i in group
            for j in range(4)
        ]
        return cls(
            tuple(tuple(g) for g in groups.values()),
            torch.tensor(positions, dtype=torch.long, device=device),
            sizes,
        )

    def update(
        self,
        program: CircuitIR,
        constants: torch.Tensor,
        *,
        angles_by_index: Mapping[int, torch.Tensor | float] | None = None,
    ) -> torch.Tensor:
        """Construct matrices on CPU and transfer their concatenation once."""
        real_dtype = constants.real.dtype
        values = []
        for group in self.groups:
            angles = (
                [program.instructions[i].params["theta"] for i in group]
                if angles_by_index is None
                else [angles_by_index[i] for i in group]
            )
            if angles_by_index is not None:
                # The sealed template and runtime checks guarantee homogeneous
                # CPU scalars or rounded Python floats at plan precision.
                if type(angles[0]) is float:
                    theta = torch.tensor(angles, dtype=real_dtype, device="cpu")
                else:
                    theta = torch.stack(cast(list[torch.Tensor], angles))
                op = _ROTATIONS[program.instructions[group[0]].name]
                values.append(op(theta.reshape(-1, 1)).flatten())
                continue
            if all(type(x) is float for x in angles):
                theta = torch.tensor(angles, dtype=real_dtype, device="cpu")
            else:
                theta = torch.stack(
                    [torch.as_tensor(x, dtype=real_dtype, device="cpu") for x in angles]
                )
            gate = replace(program.instructions[group[0]], params={"theta": theta})
            matrices = gate_matrix(
                gate, bsz=len(group), device="cpu", dtype=constants.dtype
            )
            values.append(matrices.flatten())
        source = torch.cat(values).to(constants.device, non_blocking=True)
        return constants.index_copy(0, self.positions, source)
