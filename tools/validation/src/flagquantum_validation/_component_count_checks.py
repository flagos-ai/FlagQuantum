# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 testing.assert_equivalent_bloq_example_counts.

"""Compare independent declared and decomposed component multiplicities."""

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TypeVar

from flagquantum.compiler.resource_analysis.call_graph import (
    compose_cost_generalizer,
)
from flagquantum.core.value_math import SymbolicInt

from .component_examples import ComponentExample
from .example_checks import CheckResult, CheckStatus

Node = TypeVar("Node", bound=Hashable)


def check_component_example_counts(
    example: ComponentExample[Node],
    declared: Callable[[Node], Mapping[Node, SymbolicInt]] | None,
    decomposed: Callable[[Node], Mapping[Node, SymbolicInt]] | None,
    generalizer: (
        Callable[[Node], Node | None] | Sequence[Callable[[Node], Node | None]] | None
    ) = None,
) -> CheckResult:
    """Report provider and factory errors using the source example status."""
    try:
        component = example.make()
        return check_component_counts(
            example.name,
            component,
            None if declared is None else lambda: declared(component),
            None if decomposed is None else lambda: decomposed(component),
            generalizer,
        )
    except Exception as error:
        return CheckResult(CheckStatus.ERROR, f"{example.name}: {error}")


def check_component_counts(
    name: str,
    root: Node,
    declared: Callable[[], Mapping[Node, SymbolicInt]] | None,
    decomposed: Callable[[], Mapping[Node, SymbolicInt]] | None,
    generalizer: (
        Callable[[Node], Node | None] | Sequence[Callable[[Node], Node | None]] | None
    ) = None,
) -> CheckResult:
    """Compare explicit independent sources after ordered call generalization.

    None marks an unavailable source. A declaration equal to the root itself
    supplies no independent evidence, following the source helper. Count
    providers own decomposition and model evaluation, and their errors propagate.
    """
    transform = compose_cost_generalizer(generalizer)

    def counts(
        provider: Callable[[], Mapping[Node, SymbolicInt]] | None,
    ) -> dict[Node, SymbolicInt] | None:
        if provider is None:
            return None
        result: dict[Node, SymbolicInt] = {}
        for child, count in provider().items():
            rewritten = transform(child)
            if rewritten is not None:
                result[rewritten] = result.get(rewritten, 0) + count
        return result

    manual = counts(declared)
    if manual == {root: 1}:
        manual = None
    actual = counts(decomposed)
    if manual is None and actual is None:
        return CheckResult(CheckStatus.MISSING, "No block counts")
    if manual is None:
        return CheckResult(
            CheckStatus.UNVERIFIED, f"{name} only has counts from decomposition."
        )
    if actual is None:
        return CheckResult(
            CheckStatus.UNVERIFIED, f"{name} only has counts from build_call_graph"
        )
    if manual == actual:
        return CheckResult(CheckStatus.PASS)
    message = [f"{name} does not have equivalent component counts."]
    only_manual = set(manual) - set(actual)
    if only_manual:
        message.append(f"Components missing from decomposition: {only_manual}")
    only_actual = set(actual) - set(manual)
    if only_actual:
        message.append(f"Components missing from annotation: {only_actual}")
    message.append(f"Annotation: {sorted(manual.items(), key=str)}")
    message.append(f"Decomp:     {sorted(actual.items(), key=str)}")
    return CheckResult(CheckStatus.FAIL, "\n".join(message))
