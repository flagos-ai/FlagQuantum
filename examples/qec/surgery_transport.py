"""Serial transfer of the target patch to the surgery pad and back."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from examples.qec.surgery_layout import _Cell, _Grid, _options
from flagquantum.errors import CapabilityError

if TYPE_CHECKING:
    import stim

    from examples.qec.surgery_program import _Register


@dataclass(frozen=True)
class _Hardware:
    window: int = 0
    commit: int = 0
    feedback_cycles: int = 0
    swap_error: float | None = None
    blocked: frozenset[_Cell] = frozenset()

    def __post_init__(self) -> None:
        if (self.window, self.commit) != (0, 0) and not 1 <= self.commit < self.window:
            raise ValueError(
                "require 1 <= commit < window or both zero for offline MWPM"
            )
        if self.feedback_cycles < 0:
            raise ValueError("negative feedback delay")
        if self.swap_error is not None and not 0 <= self.swap_error < 0.5:
            raise ValueError("invalid SWAP noise")
        if self.blocked and self.swap_error is None:
            raise ValueError("blocked cells require routing")

    @lru_cache(maxsize=256)
    def path(self, width: int, control: int, target: int) -> tuple[_Cell, ...]:
        if self.swap_error is None:
            return ()
        grid = _Grid(width, self.blocked)
        if not set(grid.homes) <= grid.cells or any(
            not (0 <= x <= 2 * width and 0 <= y < 3) for x, y in self.blocked
        ):
            raise ValueError("invalid blocked tile")
        op = {
            "opcode": "t" if target == width else "cx",
            "wires": [control] if target == width else [control, target],
        }
        choices = [tuple(path) for _, path, _ in _options(grid, op, set())]
        if not choices:
            raise CapabilityError("no physical transfer path")
        return min(choices, key=len)

    def hops(self, width: int, control: int, target: int) -> int:
        return 2 * max(0, len(self.path(width, control, target)) - 1)


def _relocate(c: stim.Circuit, origin: int, dest: int, n: int) -> stim.Circuit:
    """Move target addresses only. Relative measurement records stay intact."""
    import stim

    result = stim.Circuit()
    for op in c:
        if isinstance(op, stim.CircuitRepeatBlock):
            result += _relocate(op.body_copy(), origin, dest, n) * op.repeat_count
        else:
            targets = [
                t.value - origin + dest
                if t.is_qubit_target and origin <= t.value < origin + n
                else t
                for t in op.targets_copy()
            ]
            result.append(op.name, targets, op.gate_args_copy(), tag=op.tag)
    return result


def _transfer(
    r: _Register, data: int, control: int, target: int, hw: _Hardware
) -> None:
    import stim

    path = hw.path(data, control, target)
    if len(path) < 2:
        r.cx(control, target)
        return
    # Allocate non-home tiles after the encoded reference register.
    scratch = r.bridge.stop + 1 + r.aux
    addresses = [target * r.n] + [
        scratch + (y * (2 * data + 1) + x) * r.n for x, y in path[1:]
    ]

    def move(tiles: list[int]) -> None:
        for start, end in zip(tiles, tiles[1:], strict=False):
            pairs = [q for i in range(r.n) for q in (start + i, end + i)]
            r.c.append("SWAP", pairs, tag="transfer")
            r.c.append("DEPOLARIZE2", pairs, hw.swap_error)
            r.c.append("TICK")

    move(addresses)
    prefix = r.c
    r.c = stim.Circuit()
    r.cx(control, target)
    r.c = prefix + _relocate(r.c, addresses[0], addresses[-1], r.n)
    move(addresses[::-1])


_DEFAULT_HARDWARE = _Hardware()
