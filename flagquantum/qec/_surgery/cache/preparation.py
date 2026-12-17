"""Reusable host certificates and conditional sampling distributions."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar, cast

import numpy as np

from flagquantum.qec._surgery.cache.byte_cache import _ByteCache


@dataclass(frozen=True)
class _Prepared:
    value: Any
    size: int


_preparations = _ByteCache[_Prepared](limit=16, budget=128 * 1024**2)
_T = TypeVar("_T")


def _storage(value: object) -> int:
    """Count Python containers and NumPy owners once, including view bases."""
    seen: set[int] = set()

    def visit(item: object) -> int:
        if id(item) in seen:
            return 0
        seen.add(id(item))
        size = sys.getsizeof(item)
        if isinstance(item, np.ndarray):
            # getsizeof includes array data for owning NumPy arrays only.
            if item.base is not None:
                size += visit(item.base)
        elif isinstance(item, dict):
            size += sum(visit(k) + visit(v) for k, v in item.items())
        elif isinstance(item, (tuple, list)):
            size += sum(visit(v) for v in item)
        elif hasattr(item, "__dict__"):
            size += visit(vars(item))
        return size

    return visit(value)


def _prepare(
    key: tuple[Any, ...],
    build: Callable[[], _T],
    *,
    native_bytes: Callable[[_T], int] | None = None,
) -> _T:
    def create() -> _Prepared:
        value = build()
        extra = native_bytes(value) if native_bytes is not None else 0
        return _Prepared(value, _storage((key, value)) + extra)

    return cast(_T, _preparations.get(key, create).value)
