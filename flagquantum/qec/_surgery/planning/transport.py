"""Serial transfer of the target patch to the surgery pad and back."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.planning.layout import _Cell, _Grid, _Links, _options

if TYPE_CHECKING:
    import stim

    from flagquantum.qec._surgery.execution.program import _Register


@dataclass(frozen=True)
class _Hardware:
    window: int = 0
    commit: int = 0
    feedback_cycles: int = 0
    swap_error: float | None = None
    blocked: frozenset[_Cell] = frozenset()

    links: _Links = None
    couplings: frozenset[tuple[int, int]] | None = None
    syndrome_bytes: int | None = None

    # Internal controls for fixed-schedule noise ablations.
    full_pymatching: bool = False
    ideal_injection: bool = False
    ideal_feedback: bool = False
    ideal_factory_output: bool = False

    def __post_init__(self) -> None:
        if self.full_pymatching and self.window:
            raise ValueError("full matching requires window=0")
        if (self.window, self.commit) != (0, 0) and not 1 <= self.commit < self.window:
            raise ValueError(
                "require 1 <= commit < window or both zero for offline MWPM"
            )
        if self.syndrome_bytes is not None and (
            type(self.syndrome_bytes) is not int
            or self.syndrome_bytes <= 0
            or not self.window
        ):
            raise ValueError("syndrome_bytes requires positive bytes and streaming")
        if self.links is not None and self.swap_error is None:
            raise ValueError("tile links require routing")
        if self.couplings is not None:
            for u, v in self.couplings:
                if type(u) is not int or type(v) is not int or u < 0 or v < 0 or u == v:
                    raise ValueError("invalid physical coupling")
        if self.feedback_cycles < 0:
            raise ValueError("negative feedback delay")
        if self.swap_error is not None and not 0 <= self.swap_error < 0.5:
            raise ValueError("invalid SWAP noise")
        if self.blocked and self.swap_error is None:
            raise ValueError("blocked cells require routing")

    def validate(self, width: int) -> None:
        if any(
            type(x) is not int
            or type(y) is not int
            or not (0 <= x <= 2 * width and 0 <= y < 3)
            for x, y in self.blocked
        ):
            raise ValueError("invalid blocked tile")
        if not set(_Grid(width).homes).isdisjoint(self.blocked):
            raise ValueError("invalid blocked tile")
        if self.links is not None:
            cells = _Grid(width).cells
            for a, b in self.links:
                if (
                    any(type(x) is not int for x in (*a, *b))
                    or a not in cells
                    or b not in cells
                    or abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1
                ):
                    raise ValueError("tile links must join adjacent grid cells")

    def check_gates(self, c: stim.Circuit) -> None:
        """Check bidirectional CX and SWAP couplers, excluding ideal probes."""
        if self.couplings is None:
            return
        import stim

        for op in c:
            if isinstance(op, stim.CircuitRepeatBlock):
                self.check_gates(op.body_copy())
            elif op.name in ("CX", "SWAP"):
                for a, b in op.target_groups():
                    u, v = a.value, b.value
                    if (u, v) not in self.couplings and (v, u) not in self.couplings:
                        raise CapabilityError(
                            f"missing {op.name} coupling between {u} and {v}"
                        )

    @lru_cache(maxsize=256)
    def path(self, width: int, control: int, target: int) -> tuple[_Cell, ...]:
        if self.swap_error is None:
            return ()
        self.validate(width)
        grid = _Grid(width, self.blocked, self.links)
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
                (
                    t.value - origin + dest
                    if t.is_qubit_target and origin <= t.value < origin + n
                    else t
                )
                for t in op.targets_copy()
            ]
            result.append(op.name, targets, op.gate_args_copy(), tag=op.tag)
    return result


def _transfer(
    r: _Register, data: int, control: int, target: int, hw: _Hardware
) -> None:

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
    # Only the syndrome checks address the moved target during CX.
    # Map it while emitting checks, avoiding a second pass over every gate.
    r.locations[target] = addresses[-1]
    try:
        r.cx(control, target)
    finally:
        r.locations[target] = target * r.n
    move(addresses[::-1])


_DEFAULT_HARDWARE = _Hardware()
