"""Persist lossless Stim round tables for generated VM histories."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from flagquantum.qec._surgery.cache import cache_state as metrics
from flagquantum.qec._surgery.cache import graph_cache as disk
from flagquantum.qec.dem.graph import DecodingGraph
from flagquantum.version import __version__

if TYPE_CHECKING:
    import stim

# Bump when generated gate/lane semantics or round splitting change.
_REVISION = 1
_MAX_FRAGMENTS = 131072


class _Dimensions(NamedTuple):
    num_detectors: int
    num_observables: int


@dataclass(frozen=True)
class _Prepared:
    graph: DecodingGraph | disk._NativeGraph
    graph_key: bytes
    fragments: list[stim.Circuit]
    texts: tuple[str, ...]


@lru_cache(maxsize=1)
def _matching_version() -> str | None:
    try:
        return version("pymatching")
    except PackageNotFoundError:
        return None


@dataclass(frozen=True)
class _Template:
    root: Path
    key: bytes
    tag: bytes

    @classmethod
    def for_job(cls, schedule: tuple[Any, ...], backend: str) -> _Template | None:
        root = os.environ.get("FQ_SURGERY_CACHE_DIR")
        if not root:
            return None
        import stim

        identity = (
            _REVISION,
            disk._SCHEMA,
            __version__,
            stim.__version__,
            _matching_version(),
            backend,
            schedule,
        )
        token = metrics.generation(Path(root), __version__)
        return cls(
            Path(root),
            hashlib.sha256(repr(identity).encode() + token).digest(),
            metrics.tag(__version__, token),
        )

    @property
    def path(self) -> Path:
        return self.root / "surgery-templates" / f"{self.key[0] % disk._SLOTS:02x}.fqt"

    def write(self, graph_key: bytes, texts: tuple[str, ...]) -> None:
        if not 1 <= len(texts) <= _MAX_FRAGMENTS:
            return
        # Tick fragments from repeated extraction rounds often share text.
        unique = dict.fromkeys(texts)
        if sum(map(len, unique)) > disk._MAX_BYTES:
            return
        lookup = {text: i for i, text in enumerate(unique)}
        table = (list(unique), [lookup[text] for text in texts])
        payload = graph_key + json.dumps(table, separators=(",", ":")).encode()
        if len(payload) + 64 + len(self.tag) <= disk._MAX_BYTES:
            disk._publish(self.path, self.key, payload, self.tag)

    def read(self, direct: bool) -> _Prepared | None:
        import stim

        payload = disk._read_record(self.path, self.key)
        if payload is None or len(payload) <= 32:
            return None
        key = payload[:32]
        try:
            strings, indices = json.loads(payload[32:])
            if not isinstance(strings, list) or not isinstance(indices, list):
                return None
            if not 1 <= len(strings) <= len(indices) <= _MAX_FRAGMENTS:
                return None
            if any(type(i) is not int or not 0 <= i < len(strings) for i in indices):
                return None
            if any(not isinstance(t, str) or "REPEAT" in t.upper() for t in strings):
                return None
            circuits = [stim.Circuit(t) for t in strings]
            if any(
                c.num_ticks != 1 or not len(c) or c[-1].name != "TICK"
                for c in circuits[:-1]
            ):
                return None
            if (
                indices[-1] != len(strings) - 1
                or circuits[-1].num_ticks
                or indices[-1] in indices[:-1]
            ):
                return None
            fragments = [circuits[i] for i in indices]
            shape = _Dimensions(
                sum(c.num_detectors for c in fragments),
                max(c.num_observables for c in fragments),
            )
            graph = disk._read(disk._graph_path(self.root, key), key, shape, direct)
            metrics.record("graphs", "hits" if graph is not None else "misses")
            if graph is None:
                return None
            return _Prepared(graph, key, fragments, tuple(strings[i] for i in indices))
        except (ValueError, TypeError, OverflowError, RecursionError):
            return None
