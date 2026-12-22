"""Replay both sides of a small cut and reconstruct the canonical state."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from flagquantum.compute.local.pytorch import capture_cuda_graph

from .sharding.execution.auto_cut import select
from .sharding.execution.complex_cut import select_complex

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR


def prepare_factors(
    ir: CircuitIR, device: torch.device, dt: torch.dtype
) -> Callable[[], torch.Tensor] | None:
    plan = select(ir, wide=True) or select_complex(ir)
    if plan is None:
        return None
    n = ir.n_wires
    output_dtype = dt
    real = (plan.tail > 0 or plan.paths <= 16) and all(
        g.name != "rx" for g in ir.instructions
    )
    if real:
        dt = torch.float32 if dt == torch.complex64 else torch.float64
    rotations = []
    for g in ir.instructions:
        if g.name == "cx":
            continue
        a = g.params["theta"] / 2
        c, s = math.cos(a), math.sin(a)
        mat = [[c, -s], [s, c]] if g.name == "ry" else [[c, -1j * s], [-1j * s, c]]
        rotations.append(torch.tensor(mat, dtype=dt, device="cuda"))
    widths = [1 << plan.split, 1 << (n - plan.split)]
    ops: list[tuple[int, str, torch.Tensor, int]] = []
    for side, t, ctrl, mode, i in plan.steps:
        pos = torch.arange(widths[side], device="cuda")
        if mode in ("cx", "parity", "split", "project"):
            mask = ctrl or t
            bits = pos & mask
            for shift in (8, 4, 2, 1):
                bits = bits ^ (bits >> shift)
            bit = bits & 1
            if mode in ("cx", "parity"):
                ops.append((side, "perm", pos ^ (bit * t), 0))
            else:
                ops.append((side, "project", torch.stack((1 - bit, bit)).to(dt), 0))
        elif mode in ("branch", "flip"):
            ops.append((side, "branch", pos ^ t, 0))
        else:
            assert mode in ("ry", "rotation")
            ops.append((side, "rot", rotations[i], t))

    def compute() -> torch.Tensor:
        states = [torch.zeros((1, w), dtype=dt, device="cuda") for w in widths]
        for x in states:
            x[:, 0] = 1
        for side, op, arg, t in ops:
            x = states[side]
            if op == "perm":
                y = x.index_select(1, arg)
            elif op == "project":
                y = (x[:, None, :] * arg).flatten(0, 1)
            elif op == "branch":
                y = torch.stack((x, x.index_select(1, arg)), dim=1).flatten(0, 1)
            else:
                m = arg
                y = (m @ x.reshape(-1, 2, t)).reshape_as(x)
            states[side] = y
        return torch.cat([x.flatten() for x in states])

    for _ in range(3):
        compute()
    inputs = [arg for _, _, arg, _ in ops]
    graph = capture_cuda_graph(device, inputs, compute)
    if graph is None:
        return None

    # The graph captures device addresses. Hold all constants until the last replay.
    def run() -> torch.Tensor:
        if not inputs:
            raise RuntimeError("Missing captured factor constants")
        flat = graph.replay()
        mid = plan.paths * widths[0]
        left = flat[:mid].reshape(plan.paths, widths[0])
        right = flat[mid:].reshape(plan.paths, widths[1])
        if real and not plan.tail:
            from flagquantum.simulation.kernels.triton.statevector.literal import (
                real_outer,
            )

            return real_outer(left, right, output_dtype)
        state = left.T @ right
        if plan.tail:
            # Restore the outer qubits and widen real amplitudes in one copy.
            state = state.reshape(widths[0], -1, 1 << plan.tail).transpose(0, 1)
            state = state.to(output_dtype, memory_format=torch.contiguous_format)
        return state.flatten()

    return run
