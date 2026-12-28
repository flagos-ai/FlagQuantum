"""Split static circuits and reduce tensor results without owning execution."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import torch

from flagquantum.circuit import Circuit
from flagquantum.compiler import optimize
from flagquantum.core.classical.control import is_classical_control_instruction

Reducer = Callable[[tuple[torch.Tensor, ...]], torch.Tensor]
Transform = Callable[[Circuit], tuple[Sequence[Circuit], Reducer]]


@dataclass(frozen=True)
class TransformBatch:
    """Leaf circuits in submission order and a recipe for reversing the splits.

    Stage counts include the original input. Each tuple records the instruction
    count of every circuit after that stage. IDs are zero-based leaf positions.
    """

    circuits: tuple[Circuit, ...]
    stage_counts: tuple[tuple[int, ...], ...]
    _levels: tuple[tuple[tuple[int, Reducer], ...], ...]

    snapshots: tuple[tuple[Circuit, ...], ...] = ()

    @property
    def parameter_names(self) -> tuple[tuple[str, ...], ...]:
        """Return the symbolic inputs required by each leaf, in leaf order."""
        return tuple(c.parameter_names for c in self.circuits)

    def bind(self, values: Mapping[str, torch.Tensor | float]) -> tuple[Circuit, ...]:
        """Route each named value to its consuming leaves and reject typos."""
        names = self.parameter_names
        expected = set().union(*names)
        if expected != set(values):
            raise ValueError(
                f"expected parameters {sorted(expected)}, got {sorted(values)}"
            )
        return tuple(
            circuit.bind_parameters({key: values[key] for key in keys})
            for circuit, keys in zip(self.circuits, names, strict=True)
        )

    def combine(self, results: Iterable[tuple[int, torch.Tensor]]) -> torch.Tensor:
        """Validate all leaf IDs before invoking any user reducer."""
        received: dict[int, torch.Tensor] = {}
        for index, value in results:
            if type(index) is not int or not 0 <= index < len(self.circuits):
                raise ValueError(f"unknown result index {index!r}")
            if index in received:
                raise ValueError(f"duplicate result index {index}")
            if not isinstance(value, torch.Tensor):
                raise TypeError("each leaf result must be a tensor")
            received[index] = value
        missing = set(range(len(self.circuits))) - received.keys()
        if missing:
            raise ValueError(f"missing result indices {sorted(missing)}")
        current = tuple(received[i] for i in range(len(received)))
        for level in reversed(self._levels):
            parents = []
            start = 0
            for size, reduce in level:
                value = reduce(current[start : start + size])
                if not isinstance(value, torch.Tensor):
                    raise TypeError("a transform reducer must return a tensor")
                parents.append(value)
                start += size
            current = tuple(parents)
        return current[0]


def _static_copy(circuit: Circuit) -> Circuit:
    if type(circuit) is not Circuit or any(
        is_classical_control_instruction(op) for op in circuit.to_ir().instructions
    ):
        raise TypeError("transforms require a static Circuit")
    return circuit.copy()


def transform(
    circuit: Circuit, *stages: Transform, capture: bool = False
) -> TransformBatch:
    """Apply each stage to every current leaf, copying circuit structure per child.

    Each stage returns one or more circuits and a tensor reducer. Tensor inputs
    remain shared to preserve autograd and must be treated as read-only.

    Set capture=True to retain structural copies of the input and each level.
    Copies share parameter tensors. Leave it off to release intermediate circuits.

    Examples:
        >>> batch = transform(Circuit(1).h(0).h(0), optimize_gates)
        >>> batch.stage_counts
        ((2,), (0,))
    """
    current: tuple[Circuit, ...] = (_static_copy(circuit),)
    counts: list[tuple[int, ...]] = [(len(circuit),)]
    snapshots: list[tuple[Circuit, ...]] = [(current[0].copy(),)] if capture else []
    levels = []
    for stage in stages:
        level = []
        children: list[Circuit] = []
        for parent in current:
            outputs, reduce = stage(parent)
            if not outputs or not callable(reduce):
                raise ValueError(
                    "a transform must return nonempty circuits and a reducer"
                )
            children.extend(_static_copy(child) for child in outputs)
            level.append((len(outputs), reduce))
        current = tuple(children)
        counts.append(tuple(map(len, current)))
        levels.append(tuple(level))
        if capture:
            snapshots.append(tuple(c.copy() for c in current))
    return TransformBatch(current, tuple(counts), tuple(levels), tuple(snapshots))


def optimize_gates(circuit: Circuit) -> tuple[tuple[Circuit], Reducer]:
    """Apply the native compiler's optimization passes to one static circuit."""
    if type(circuit) is not Circuit or any(
        is_classical_control_instruction(op) for op in circuit.to_ir().instructions
    ):
        raise TypeError("optimization requires a static Circuit")
    optimized = Circuit.from_ir(optimize(circuit.to_ir()), **circuit.circuit_param)
    return (optimized,), _identity


def _identity(values: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return values[0]
