"""Opt-in, per-rank storage of sparse decoder calibration measurements."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
from importlib import metadata, util
from pathlib import Path

import torch

from flagquantum.compute.local import get_platform_runtime
from flagquantum.version import __version__

Trial = tuple[int, int, int]
Calibration = tuple[int, list[Trial]]
# Bump when probe semantics or unversioned decoder behavior changes.
_SCHEMA = 1


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _environment(device: torch.device) -> dict[str, object]:
    runtime = get_platform_runtime(device.type)
    hardware = next(
        d for d in runtime.devices() if d.index == device.index or device.index is None
    )
    extension = util.find_spec("flagquantum.qec.decoders._sparse_osd")
    return dict(
        runtime=runtime.identity().to_dict(),
        model=hardware.name,
        memory=hardware.memory_bytes,
        host=(
            platform.machine(),
            platform.processor(),
            platform.node() if device.type == "cpu" else None,
        ),
        threads=torch.get_num_threads(),
        python=platform.python_version(),
        framework=__version__,
        stim=metadata.version("stim"),
        native=(
            hashlib.sha256(Path(extension.origin).read_bytes()).hexdigest()
            if extension and extension.origin
            else None
        ),
    )


def cache_path(directory: str, device: torch.device, workload: object) -> Path:
    key = _digest((_SCHEMA, _environment(device), workload))
    return Path(directory) / f"sparse-{key}.json"


def load(path: Path, candidates: list[int], cuda: bool) -> Calibration | None:
    try:
        with path.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            return None
        doc = json.loads(raw)
        duration, trials = doc["duration_ns"], doc["trials"]
        if doc["checksum"] != _digest((path.stem, duration, trials)):
            return None
        if type(duration) is not int or not 0 < duration < 2**63:
            return None
        if not isinstance(trials, list) or len(trials) != len(candidates):
            return None
        result = []
        for expected, row in zip(candidates, trials, strict=True):
            if not isinstance(row, list) or any(type(v) is not int for v in row):
                return None
            size, ns, peak = row
            if size != expected or not 0 < ns < 2**63:
                return None
            if not (0 <= peak < 2**63 if cuda else peak == -1):
                return None
            result.append((size, ns, peak))
        return duration, result
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None


def save(path: Path, entry: Calibration) -> bool:
    duration, trials = entry
    doc = dict(
        duration_ns=duration,
        trials=trials,
        checksum=_digest((path.stem, duration, trials)),
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        tmp = Path(stream.name)
        try:
            with stream:
                stream.write(json.dumps(doc).encode())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return True
    except OSError:
        return False
