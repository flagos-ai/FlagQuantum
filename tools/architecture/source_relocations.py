"""Keep frozen public source identities stable across physical file moves.

The vocabulary ledger stays immutable. Only definitions explicitly listed in the
migration ledger are attributed to their historical public owner; unknown names
and additional parameters remain visible to the ordinary census.
"""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Mapping
from functools import lru_cache
from importlib.util import resolve_name
from pathlib import Path

_MANIFEST = Path("docs/development/migration/independent-structure-moves.json")


def _module(path: str) -> str:
    parts = Path(path).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@lru_cache(maxsize=8)
def _identities(payload: bytes) -> dict[tuple[str, str], str]:
    rows = json.loads(payload)["moves"]
    identities: dict[tuple[str, str], str] = {}
    historical: dict[tuple[str, str], str] = {}
    for row in rows:
        old, new = row["old"], row["new"]
        if not old.endswith(".py"):
            continue
        for name in row["symbols"]:
            if name.startswith("__"):
                continue
            key, origin = (new, name), (old, name)
            if key in identities and identities[key] != old:
                raise ValueError(f"ambiguous relocated source: {key}")
            if origin in historical and historical[origin] != new:
                raise ValueError(f"duplicate implementation owner: {origin}")
            identities[key] = old
            historical[origin] = new
        if not row.get("partial"):
            identities.setdefault((new, "<module>"), old)
    return identities


def source_identities(repository_root: Path) -> Mapping[tuple[str, str], str]:
    """Load the historical owner index for a fixed repository snapshot."""
    manifest = repository_root / _MANIFEST
    return _identities(manifest.read_bytes()) if manifest.is_file() else {}


def source_identity(package_root: Path, path: str, qualname: str) -> str:
    """Return the historical owner of one explicitly relocated definition."""
    return source_identities(package_root.parent).get(
        (path, qualname.split(".", 1)[0]), path
    )


@lru_cache(maxsize=8)
def _whole_file_destinations(payload: bytes) -> dict[str, frozenset[str]]:
    destinations: dict[str, set[str]] = {}
    for row in json.loads(payload)["moves"]:
        if not row.get("partial"):
            destinations.setdefault(row["old"], set()).add(row["new"])
    return {old: frozenset(targets) for old, targets in destinations.items()}


def source_path(repository_root: Path, historical_path: str) -> Path:
    """Resolve one whole-file relocation without changing its evidence identifier."""
    manifest = repository_root / _MANIFEST
    if manifest.is_file():
        matches = _whole_file_destinations(manifest.read_bytes()).get(
            historical_path, frozenset()
        )
        if len(matches) == 1:
            return repository_root / next(iter(matches))
    return repository_root / historical_path


@lru_cache(maxsize=8)
def _all_destinations(payload: bytes) -> dict[str, tuple[str, ...]]:
    destinations: dict[str, set[str]] = {}
    for row in json.loads(payload)["moves"]:
        destinations.setdefault(row["old"], set()).add(row["new"])
    return {old: tuple(sorted(targets)) for old, targets in destinations.items()}


def source_paths(repository_root: Path, historical_path: str) -> tuple[Path, ...]:
    """Locate every recorded owner of a historical file, including splits."""
    manifest = repository_root / _MANIFEST
    if manifest.is_file():
        targets = _all_destinations(manifest.read_bytes()).get(historical_path)
        if targets:
            return tuple(repository_root / target for target in targets)
    return (repository_root / historical_path,)


def source_location(repository_root: Path, identifier: str) -> Path:
    """Locate the current implementation of a historical ledger identifier."""
    path, _, tail = identifier.partition("::")
    name = tail.split("::", 1)[0].split(".", 1)[0]
    manifest = repository_root / _MANIFEST
    if manifest.is_file():
        for (current, symbol), previous in _identities(manifest.read_bytes()).items():
            if previous == path and symbol == name:
                return repository_root / current
    return source_path(repository_root, path)


def relocation_errors(repository_root: Path) -> tuple[str, ...]:
    """Reject missing owners, ambiguous mappings, and retained implementations."""
    manifest = repository_root / _MANIFEST
    if not manifest.is_file():
        return ()
    payload = manifest.read_bytes()
    try:
        _identities(payload)
    except ValueError as exc:
        return (str(exc),)
    errors: list[str] = []
    for row in json.loads(payload)["moves"]:
        old, new = row["old"], row["new"]
        if any(
            Path(path).is_absolute() or ".." in Path(path).parts for path in (old, new)
        ):
            errors.append(f"relocation path must stay in the repository: {old}")
            continue
        if "artifact_sha256" in row:
            target = repository_root / new
            if not target.is_file():
                errors.append(f"missing relocated artifact: {new}")
            elif (
                hashlib.sha256(target.read_bytes()).hexdigest()
                != row["artifact_sha256"]
            ):
                errors.append(f"relocated artifact bytes changed: {new}")
            if (repository_root / old).exists():
                errors.append(f"retired artifact still exists: {old}")
        if not old.endswith(".py"):
            continue
        current = repository_root / new
        previous = (
            source_path(repository_root, old)
            if row.get("partial")
            and row.get("compatibility") != "none"
            and _module(old) != _module(new)
            else repository_root / old
        )
        if not current.is_file():
            errors.append(f"missing relocated implementation: {new}")
            continue
        current_tree = ast.parse(current.read_text(encoding="utf-8"))
        declared = {
            node.name
            for node in ast.walk(current_tree)
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        if not set(row["symbols"]) <= declared:
            errors.append(f"relocation claims absent definitions: {new}")
        if row.get("compatibility") == "none":
            if previous.exists():
                errors.append(f"removed entry point still exists: {old}")
            continue
        if _module(old) == _module(new):
            if previous.is_file():
                errors.append(
                    f"module-to-package move retained its old implementation: {old}"
                )
            continue
        if not previous.is_file():
            errors.append(f"missing historical import facade: {old}")
            continue
        tree = ast.parse(previous.read_text(encoding="utf-8"))
        actual = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        duplicated = (set(row["symbols"]) - {"__getattr__"}) & actual
        if duplicated:
            errors.append(
                f"historical facade still defines implementations: {old}: {sorted(duplicated)}"
            )
        target = _module(new)
        imports = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == target
            for alias in node.names
        }
        delegates = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"import_module", "_import_module"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == target
            for node in ast.walk(tree)
        )
        required = (
            set(row.get("public_compatibility_symbols", row["symbols"]))
            - {"__getattr__"}
            - set(row.get("retired_reexports", ()))
        )
        if not delegates and not required <= imports:
            errors.append(
                f"historical facade does not forward its declared symbols: {old}"
            )
    return tuple(errors)


def retired_import_errors(repository_root: Path) -> tuple[str, ...]:
    """Reject operational consumers of physically retired internal entry points."""
    manifest = repository_root / _MANIFEST
    if not manifest.is_file():
        return ()
    payload = json.loads(manifest.read_bytes())
    rows = payload["moves"]
    retired = {
        _module(row["old"])
        for row in rows
        if row.get("compatibility") == "none" and row["old"].endswith(".py")
    } - {_module(row["new"]) for row in rows if row["new"].endswith(".py")}
    retired.update(payload.get("retired_namespace_parents", ()))
    retired.update(
        _module(row["old"]) + "." + name
        for row in rows
        for name in (
            *row.get("retired_reexports", ()),
            *row.get("retired_private_members", ()),
        )
    )
    errors: list[str] = []
    for directory in payload.get("retired_directories", ()):
        if (repository_root / directory).exists():
            errors.append(f"retired internal directory still exists: {directory}")
    for domain in ("flagquantum", "tools", "tests", "examples", "benchmarks"):
        for path in (repository_root / domain).rglob("*.py"):
            relative = path.relative_to(repository_root).as_posix()
            package = _module(relative)
            if path.name != "__init__.py":
                package = package.rpartition(".")[0]
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                imports: list[str] = []
                if isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    base = (
                        resolve_name("." * node.level + (node.module or ""), package)
                        if node.level
                        else node.module or ""
                    )
                    imports = [base, *(base + "." + alias.name for alias in node.names)]
                else:
                    continue
                for name in imports:
                    blocked = next(
                        (
                            ".".join(name.split(".")[:end])
                            for end in range(1, len(name.split(".")) + 1)
                            if ".".join(name.split(".")[:end]) in retired
                        ),
                        None,
                    )
                    if blocked:
                        error = f"{relative}:{node.lineno}: imports retired internal path {blocked}"
                        if error not in errors:
                            errors.append(error)
    return tuple(errors)
