"""Evaluate a multi-configuration tree using its shared intermediate schedule."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any


def execute_configs(
    tree: Any, arrays: Any, steps: Any, *, backend: Any = None
) -> Iterator[Any]:
    from .array_ops import einsum

    if len(arrays) != tree.N:
        raise ValueError("Expected one operand per input term")
    cache: dict[Any, Any] = {}

    def operand(key: Any, config: Any) -> Any:
        if key in cache:
            return cache[key]
        node = key[0]
        i = tree.node_to_input(node)
        term = tree.inputs[i]
        x = arrays[i]
        selector = tuple(
            (0 if dim == 1 else config[ix]) if ix in tree.sliced_inds else slice(None)
            for ix, dim in zip(term, x.shape, strict=True)
        )
        x = x[selector]
        if tree.N == 1:
            x = einsum(tree.get_eq_sliced(), x, backend=backend)
        elif i in tree.preprocessing:
            x = einsum(tree.preprocessing[i], x, backend=backend)
        cache[key] = x
        return x

    for target, sources, release, config in steps:
        if sources:
            eq = tree.get_einsum_eq(target[0])
            cache[target] = einsum(
                eq,
                operand(sources[0], config),
                operand(sources[1], config),
                backend=backend,
            )
        else:
            yield operand(target, config)
        for k in release:
            cache.pop(k)
