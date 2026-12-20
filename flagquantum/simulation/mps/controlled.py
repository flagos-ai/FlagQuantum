"""Exact controlled-gate expansion for a product-state MPS forward pass."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from flagquantum.core.ir.circuit import Instruction


def controlled_fits(instructions: Iterable[Instruction], cap: int) -> bool:
    """Prove the entire adjacent CX/CZ program fits before changing any gauge.

    Starting at width one, each two-site operator adds one binary index to
    its cut. A later truncation would be gauge-sensitive, so reject the whole
    program if even one cut would overflow. Never infer a gate from its label
    when an explicit matrix or other override is present.
    """
    widths: dict[int, int] = {}
    for gate in instructions:
        if len(gate.wires) == 1:
            continue
        if (
            len(gate.wires) != 2
            or abs(gate.wires[0] - gate.wires[1]) != 1
            or gate.name not in ("cx", "cz")
            or gate.matrix is not None
            or gate.params
            or gate.metadata
            or getattr(gate, "parameter_slots", ())
        ):
            return False
        cut = min(gate.wires)
        widths[cut] = 2 * widths.get(cut, 1)
        # Repeated gates can grow this representation even on two sites.
        # Bound redundant storage independently of a generous user cap.
        if widths[cut] > min(cap, 64):
            return False
    return bool(widths)


def expand_controlled_site(
    site: torch.Tensor, *, control: bool, left: bool, gate: str
) -> torch.Tensor:
    """Append the same branch index at both endpoints without data exchange.

    The two branches represent P0 ⊗ I + P1 ⊗ U in control/target order.
    Each owner can compute its factor with only its own site tensor.
    """
    axis = 3 if left else 1
    if control:
        zero, one = site.unbind(2)
        blank = torch.zeros_like(zero)
        bond_axis = 2 if left else 1
        return torch.stack(
            (
                torch.cat((zero, blank), bond_axis),
                torch.cat((blank, one), bond_axis),
            ),
            dim=2,
        )
    if gate == "cx":
        transformed = site.flip(2)
    elif gate == "cz":
        transformed = torch.stack((site[:, :, 0], -site[:, :, 1]), dim=2)
    else:
        raise ValueError("Expected CX or CZ")
    return torch.cat((site, transformed), dim=axis)
