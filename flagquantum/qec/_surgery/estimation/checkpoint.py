"""Durable stage boundaries for one trusted stratified surgery experiment."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from flagquantum.qec._surgery.cache.cache_state import publication_lock
from flagquantum.qec._surgery.estimation.sequential import _interval_method
from flagquantum.version import __version__

if TYPE_CHECKING:
    from flagquantum.qec._surgery._types import _Row


def _encode(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _identity(config: _Row) -> str:
    import scipy
    import stim

    versions = [__version__, np.__version__, scipy.__version__, stim.__version__]
    if config["backend"] == "pymatching":
        import pymatching

        versions.append(pymatching.__version__)
    # Bump for incompatible sampling, allocation or inference changes.
    return hashlib.sha256(_encode(["surgery-stages-v1", versions, config])).hexdigest()


def _decode(data: bytes) -> _Row:
    record = cast(dict[str, Any], json.loads(data))
    state = cast("_Row", record["state"])
    if hashlib.sha256(_encode(state)).hexdigest() != record["sha256"]:
        raise ValueError("checksum mismatch")
    return state


class _Checkpoint:
    """Commit completed stages atomically and reject stale writers."""

    def __init__(self, path: str | Path, config: _Row, extra: int | None):
        self.path = Path(path).absolute()
        self.key = _identity(config)
        self.history: list[_Row] = []
        self.strata: list[_Row] = []
        self.extra = extra or 0
        self.forecast = dict(
            target_width=config["target"],
            confidence=config["confidence"],
            tail_mass=config["tail"],
            interval_method=_interval_method(config["tilted"]),
            initial_pool=config["pool"],
            shots_by_order=config["budgets"],
        )
        self.previous = self._read()
        if self.previous is None:
            if self.extra:
                raise ValueError("extra_shots requires an existing checkpoint")
            return
        try:
            state = _decode(self.previous)
            if state["identity"] != self.key:
                raise ValueError("incompatible configuration")
            self.history = state["stages"]
            self.strata = state["strata"]
            saved = state["extra_shots"]
            if type(saved) is not int or saved < 0 or not self.history:
                raise ValueError("invalid stage metadata")
            self._validate(config, saved)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ValueError(f"invalid checkpoint: {exc}") from exc
        self.extra = saved if extra is None else extra
        if self.extra < saved:
            raise ValueError("extra_shots cannot reduce the checkpoint budget")
        if self.extra > saved:
            last = self.history[-1]
            if (
                last["width"] <= config["target"]
                or sum(last["shots"]) != config["pool"] + saved
            ):
                raise ValueError("extra_shots requires an exhausted checkpoint")
            if not last["shots"] or self.extra - saved < len(last["shots"]):
                raise ValueError(
                    "extra_shots must fund at least one draw per sampled group"
                )

    def _validate(self, config: _Row, saved: int) -> None:
        if len(self.strata) != len(config["exact"]):
            raise ValueError("wrong number of strata")
        groups = []
        cost = 0
        for k, row in enumerate(self.strata):
            if (
                row["order"] != k
                or row["exact"] != config["exact"][k]
                or row["mass"] != config["masses"][k]
            ):
                raise ValueError("incompatible stratum")
            if row["exact"]:
                cost += row["shots"]
            else:
                parts = [g for g in row.get("subgroups", [row]) if not g["exact"]]
                if any(
                    row[key] != sum(g[key] for g in parts)
                    for key in ("shots", "failures")
                ):
                    raise ValueError("inconsistent stratum totals")
                groups.extend(parts)
        if len(groups) != config["sampled"]:
            raise ValueError("incompatible sampled groups")
        counts = [0] * len(groups)
        failures = [0] * len(groups)
        for stage in self.history:
            shots, hits = stage["shots"], stage["failures"]
            for n, h, prev, old in zip(shots, hits, counts, failures, strict=True):
                if (
                    type(n) is not int
                    or type(h) is not int
                    or n <= prev
                    or not 0 <= h - old <= n - prev
                ):
                    raise ValueError("invalid stage increment")
            used = sum(shots)
            if used > config["pool"] + saved or stage["total_shots"] != cost + used:
                raise ValueError("invalid stage budget")
            counts, failures = shots, hits
        if counts != [g["shots"] for g in groups] or failures != [
            g["failures"] for g in groups
        ]:
            raise ValueError("stage counts disagree with strata")

    def _read(self) -> bytes | None:
        if self.path.is_symlink() or (self.path.exists() and not self.path.is_file()):
            raise ValueError("checkpoint requires a regular file")
        try:
            return self.path.read_bytes()
        except FileNotFoundError:
            return None

    def save(self, strata: list[_Row], history: list[_Row]) -> None:
        state = dict(
            identity=self.key,
            forecast=self.forecast,
            extra_shots=self.extra,
            strata=strata,
            stages=history,
        )
        data = _encode(
            dict(state=state, sha256=hashlib.sha256(_encode(state)).hexdigest())
        )
        folder = self.path.parent
        folder.mkdir(parents=True, exist_ok=True)
        stream = NamedTemporaryFile(dir=folder, delete=False)
        temp = Path(stream.name)
        try:
            with stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            with publication_lock(folder.resolve()):
                if self._read() != self.previous:
                    raise RuntimeError("checkpoint changed during sampling")
                temp.replace(self.path)
                self.previous = data
        finally:
            temp.unlink(missing_ok=True)
