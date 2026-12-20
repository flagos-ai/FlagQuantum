"""Problem description and validation for native contraction planning."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ContractionProblem:
    """A label-and-dimension-only tensor-network contraction problem.

    This object deliberately carries no tensors, devices, or dtypes. Planning
    is CPU metadata work and must remain usable when actual tensors live on a
    different device or are represented by shape-only metadata.
    """

    inputs: tuple[tuple[Hashable, ...], ...]
    output: tuple[Hashable, ...]
    size_dict: Mapping[Hashable, int]

    def __init__(
        self,
        inputs: Sequence[Sequence[Hashable]],
        output: Sequence[Hashable],
        size_dict: Mapping[Hashable, int],
    ) -> None:
        terms = tuple(tuple(term) for term in inputs)
        output_tuple = tuple(output)

        if not terms:
            raise ValueError("at least one input tensor is required")

        normalized_dims: dict[Hashable, int] = {}
        for label, dim in dict(size_dict).items():
            try:
                normalized = int(dim)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    f"dimension for label {label!r} must be an integer"
                ) from error
            if normalized < 1:
                raise ValueError(
                    f"dimension for label {label!r} must be positive"
                )
            normalized_dims[label] = normalized

        for term_index, term in enumerate(terms):
            for label in term:
                if label not in normalized_dims:
                    raise KeyError(
                        f"input tensor {term_index} references unknown label "
                        f"{label!r}"
                    )
        for label in output_tuple:
            if label not in normalized_dims:
                raise KeyError(
                    f"output references unknown label {label!r}"
                )

        object.__setattr__(self, "inputs", terms)
        object.__setattr__(self, "output", output_tuple)
        object.__setattr__(self, "size_dict", normalized_dims)

    @property
    def n_inputs(self) -> int:
        return len(self.inputs)

    def cotengra_args(
        self,
    ) -> tuple[
        tuple[tuple[Hashable, ...], ...],
        tuple[Hashable, ...],
        dict[Hashable, int],
    ]:
        """Return arguments in the order used by cotengra's public API."""

        return self.inputs, self.output, dict(self.size_dict)
