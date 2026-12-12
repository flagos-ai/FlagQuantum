#!/usr/bin/env python3
"""Validate the qubit-vocabulary ledger against a live scan of the package.

The ledger in `contracts/qubit-vocabulary-contract.toml` is the only progress
record for the `wire` to `qubit` migration. This gate is what makes it a record
rather than a document:

- the baseline parameter list is frozen, and the live scan must equal the
  baseline minus the retired identifiers, so a slice can only shrink the set;
- a wire-named parameter that no ledger entry covers fails, including one added
  by a change that had nothing to do with vocabulary;
- a retired identifier that is still present fails, so a slice cannot claim
  progress it did not make;
- a deprecated alias must still forward to the qubit name the ledger records.

"Only shrink, never grow" needs the equality, not two inequalities: with a
subset check alone, deleting a baseline line would look like progress, and with
a superset check alone, a new site would look like the baseline already covered
it.

The attribute surface repeats the parameter rules with one addition. A public
attribute name can be retired *and* kept: the rename is real, and a forwarding
property ships until the removal version so an existing caller keeps working.
Those two facts are different, so they live in different tables -- a name is
carried by `[[attribute_retirement.sites]]` when it is gone, and by
`[[attribute_aliases.sites]]` when it is still reachable and deprecated. A name
in neither table has to be gone, which is what stops a slice from retiring a
name it never renamed.

One surface is checked here that no ledger in the contract holds, and it is the one
the migration is most likely to fail on. Every other check reads a *declaration*, so
whether `observable_wire` is still in a signature is a question the contract can
answer. Whether the caller thirty files away still writes `observable_wire=` is not:
a keyword argument at a call site is not a name the package declares, so no ledger
row can cover it, and Python raises nothing until that branch runs. The gate
therefore also resolves every wire- or qubit-named keyword against its callee and
requires the set to be empty. See `qubit_keyword_mismatches` in the census module
for why an undecidable call site is skipped rather than reported.
"""

from __future__ import annotations

import sys as _entry_sys
from pathlib import Path as _EntryPath

if __package__ in (None, ""):
    _entry_sys.path.insert(0, str(_EntryPath(__file__).resolve().parents[2]))


import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.architecture.source_relocations import source_path, source_paths

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from tools.architecture.census_wire_vocabulary import (  # noqa: E402
    DECLARATION_KINDS,
    AttributeCensus,
    Census,
    DefinitionCensus,
    DocumentationCensus,
    all_public_attribute_names,
    attribute_census,
    census,
    definition_census,
    docstring_census,
    docstring_example_tokens,
    documentation_census,
    public_parameter_names,
    qubit_keyword_mismatches,
    supersedes,
)

CONTRACT = ROOT / "contracts" / "qubit-vocabulary-contract.toml"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
PRE_PUSH = ROOT / "tools/ci/pre_push.py"
SELF_PATH = "tools/architecture/check_qubit_vocabulary.py"

# Surface -> (table, key) holding the names that are renamed but still reachable
# through a deprecated forwarder. The definition surface has no entry.
ALIAS_TABLES = {
    "parameter": ("aliases", "declared"),
    "attribute": ("attribute_aliases", "sites"),
}

EXPECTED_HEADER = {
    "schema": "flagquantum_qubit_vocabulary_contract_v1",
    "maturity": "development_evidence",
    "census_tool": "tools/architecture/census_wire_vocabulary.py",
    "gate_tool": SELF_PATH,
    "ir_version": "1.0",
    "ir_version_unchanged": True,
}


@dataclass(frozen=True)
class VocabularySnapshot:
    """One immutable reading of every source surface the contract reconciles.

    Contract mutation tests change only the ledger. Re-reading and reparsing the
    same repository for every mutation made the result no stronger and turned a
    policy module into the longest unit-test scope in CI. Callers opt into reuse
    explicitly, so a caller that changes source files continues to get a fresh
    reading by omitting ``snapshot``.
    """

    parameters: Census
    attributes: AttributeCensus
    definitions: DefinitionCensus
    public_parameters: frozenset[str]
    public_attributes: tuple[str, ...]
    documentation: DocumentationCensus
    docstrings: tuple[tuple[str, str], ...]
    docstring_examples: tuple[tuple[str, str], ...]
    call_site_mismatches: tuple[str, ...]


def scan_vocabulary(package_root: Path | None = None) -> VocabularySnapshot:
    """Read all source-dependent inputs once without changing their semantics."""

    from tools.architecture.source_relocations import relocation_errors

    migration_errors = relocation_errors(ROOT)
    if migration_errors:
        raise ValueError("; ".join(migration_errors))
    return VocabularySnapshot(
        parameters=census(package_root),
        attributes=attribute_census(package_root),
        definitions=definition_census(package_root),
        public_parameters=public_parameter_names(package_root),
        public_attributes=all_public_attribute_names(package_root),
        # These surfaces intentionally remain repository-wide when a focused
        # package fixture is supplied, matching the pre-snapshot gate.
        documentation=documentation_census(),
        docstrings=docstring_census(),
        docstring_examples=docstring_example_tokens(),
        call_site_mismatches=qubit_keyword_mismatches(),
    )


def _load_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _duplicates(values: list[str]) -> list[str]:
    seen: set[str] = set()
    repeated: set[str] = set()
    for value in values:
        if value in seen:
            repeated.add(value)
        seen.add(value)
    return sorted(repeated)


def contract_errors(
    contract: dict[str, Any],
    *,
    package_root: Path | None = None,
    snapshot: VocabularySnapshot | None = None,
) -> tuple[str, ...]:
    if snapshot is not None and package_root is not None:
        raise ValueError("snapshot and package_root are mutually exclusive")
    reading = snapshot if snapshot is not None else scan_vocabulary(package_root)
    errors: list[str] = []

    for name, value in EXPECTED_HEADER.items():
        if (
            source_path(ROOT, str(contract.get(name))) != source_path(ROOT, value)
            if name in {"census_tool", "gate_tool"}
            else contract.get(name) != value
        ):
            errors.append(f"qubit vocabulary contract {name} must be {value!r}")

    naming = contract.get("naming", {})
    if naming.get("root_wire") != "qubit" or naming.get("root_wires") != "qubits":
        errors.append("qubit vocabulary naming roots drifted")
    if naming.get("variadic_prefix_preserved") is not True:
        errors.append("qubit vocabulary variadic names must keep their prefix")
    forbidden = tuple(naming.get("forbidden", ()))
    if not forbidden:
        errors.append("qubit vocabulary contract must name the forbidden alternatives")

    boundary = contract.get("boundary", {})
    if boundary.get("surface") != "public_function_surface":
        errors.append("qubit vocabulary boundary surface drifted")
    if boundary.get("private_excluded") is not True:
        errors.append("qubit vocabulary boundary must exclude private code")
    if not isinstance(boundary.get("definition"), str) or not boundary["definition"]:
        errors.append("qubit vocabulary boundary must state its definition")

    exclusions = contract.get("exclusions", {})
    for name in (
        "serialized_keys",
        "environment_variables",
        "serialized_reason",
        "environment_reason",
    ):
        if not exclusions.get(name):
            errors.append(f"qubit vocabulary exclusion {name} is missing")

    surfaces = contract.get("other_surfaces", {})
    for name in (
        "public_attribute_names",
        "public_definition_names",
        "message_strings",
    ):
        if int(surfaces.get(name, 0)) <= 0:
            errors.append(f"qubit vocabulary other surface {name} must be measured")
    for name in (
        "public_attribute_owner",
        "public_attribute_condition",
        "public_definition_owner",
        "public_definition_condition",
        "message_strings_owner",
        "message_strings_condition",
    ):
        if not isinstance(surfaces.get(name), str) or not surfaces[name]:
            errors.append(f"qubit vocabulary other surface {name} is unowned")

    ledger = [str(entry) for entry in contract.get("ledger", {}).get("canonical", ())]
    retirement = [
        str(entry) for entry in contract.get("retirement", {}).get("sites", ())
    ]
    alias_rows = list(contract.get("aliases", {}).get("declared", ()))
    alias_baseline = {str(row["site"]): str(row["replacement"]) for row in alias_rows}
    if not alias_rows or any(
        "site" not in row or "replacement" not in row for row in alias_rows
    ):
        errors.append("qubit vocabulary alias ledger must record site and replacement")
    removal_version = contract.get("aliases", {}).get("removal_version")
    if not isinstance(removal_version, str) or not removal_version:
        errors.append("qubit vocabulary alias ledger must name a removal version")

    for label, values in (("ledger", ledger), ("retirement", retirement)):
        repeated = _duplicates(values)
        if repeated:
            errors.append(f"qubit vocabulary {label} repeats {repeated[:3]}")
    repeated = _duplicates([*ledger, *alias_baseline])
    if repeated:
        errors.append(f"qubit vocabulary baseline repeats {repeated[:3]}")

    baseline = set(ledger) | set(alias_baseline)
    if len(ledger) != int(boundary.get("measured_canonical", -1)):
        errors.append(
            "qubit vocabulary ledger length must equal boundary.measured_canonical"
        )
    if len(alias_baseline) != int(boundary.get("measured_deprecated_aliases", -1)):
        errors.append(
            "qubit vocabulary alias ledger length must equal "
            "boundary.measured_deprecated_aliases"
        )
    unknown = sorted(set(retirement) - baseline)
    if unknown:
        errors.append(
            f"qubit vocabulary retirement names sites outside the baseline: {unknown[:3]}"
        )

    scanned = reading.parameters
    scanned_attributes = reading.attributes
    declarations = {
        site.identifier: site.declaration
        for site in (*scanned_attributes.ledgered, *scanned_attributes.excluded)
    }
    live_canonical = {site.identifier for site in scanned.canonical}
    live_aliases = {site.identifier: site.replacement for site in scanned.aliases}
    live = live_canonical | set(live_aliases)
    expected = baseline - set(retirement)

    appeared = sorted(live - expected)
    if appeared:
        errors.append(
            "qubit vocabulary found wire-named parameters outside the ledger: "
            f"{appeared[:3]}"
        )
    missing = sorted(expected - live)
    if missing:
        errors.append(
            "qubit vocabulary ledger entries are neither live nor retired: "
            f"{missing[:3]}"
        )
    for identifier, replacement in sorted(live_aliases.items()):
        declared = alias_baseline.get(identifier)
        if declared is None:
            continue
        if declared != replacement or not supersedes(
            identifier.rsplit("::", 1)[1], replacement
        ):
            errors.append(
                f"qubit vocabulary alias {identifier} must forward to {declared!r}"
            )

    if not scanned.internal:
        errors.append(
            "qubit vocabulary private bucket is empty; the boundary is vacuous"
        )
    if len(scanned.internal) != int(boundary.get("measured_private", -1)):
        errors.append(
            "qubit vocabulary private bucket changed size; "
            "re-measure boundary.measured_private"
        )

    declared_parameters = reading.public_parameters
    declared_attributes = {
        identifier.rsplit("::", 1)[1] for identifier in reading.public_attributes
    }
    for alternative in forbidden:
        if alternative in declared_parameters:
            errors.append(
                f"qubit vocabulary forbids the alternative spelling {alternative!r}"
            )
        if alternative in declared_attributes:
            errors.append(
                f"qubit vocabulary forbids the alternative spelling {alternative!r} "
                "as an attribute name"
            )

    errors.extend(_attribute_errors(contract, scanned_attributes))
    errors.extend(_definition_errors(contract, reading.definitions))
    errors.extend(_documentation_errors(contract, reading.documentation))
    errors.extend(_docstring_errors(contract, reading.docstrings))
    errors.extend(_docstring_example_errors(contract, reading.docstring_examples))
    errors.extend(_call_site_errors(contract, reading.call_site_mismatches))

    slices = list(contract.get("slices", ()))
    if not slices:
        errors.append("qubit vocabulary contract must declare its migration slices")
    identifiers: list[str] = []
    owned: dict[str, str] = {}
    attribute_ledger = [
        str(entry)
        for entry in contract.get("attribute_ledger", {}).get("canonical", ())
    ]
    attribute_rows = list(contract.get("attribute_exclusions", {}).get("sites", ()))
    definition_rows = list(contract.get("definition_ledger", {}).get("sites", ()))
    retired_kinds = _retired_attribute_kinds(contract)
    attribute_paths = {
        identifier.split("::", 1)[0] for identifier in attribute_ledger
    } | {str(row.get("site", "")).split("::", 1)[0] for row in attribute_rows}
    attribute_paths |= {
        str(row.get("site", "")).split("::", 1)[0] for row in definition_rows
    }
    attribute_paths.discard("")
    baseline_paths = {
        identifier.split("::", 1)[0] for identifier in baseline
    } | attribute_paths
    for entry in slices:
        slice_id = str(entry.get("id", ""))
        if not slice_id:
            errors.append("qubit vocabulary slice is missing an id")
            continue
        identifiers.append(slice_id)
        files = [str(path) for path in entry.get("files", ())]
        if not files:
            errors.append(f"qubit vocabulary slice {slice_id} owns no files")
        for path in files:
            owner = owned.get(path)
            if owner is not None:
                errors.append(
                    f"qubit vocabulary path {path} is owned by {owner} and {slice_id}"
                )
            owned[path] = slice_id
            if not all(owner.is_file() for owner in source_paths(ROOT, path)):
                errors.append(f"qubit vocabulary slice {slice_id} names missing {path}")
        for name in ("title", "owner_team"):
            if not entry.get(name):
                errors.append(f"qubit vocabulary slice {slice_id} is missing {name}")
        owned_files = set(files)
        expected_count = sum(
            1 for identifier in ledger if identifier.split("::", 1)[0] in owned_files
        )
        if int(entry.get("canonical_count", -1)) != expected_count:
            errors.append(
                f"qubit vocabulary slice {slice_id} canonical_count must be "
                f"{expected_count}"
            )
        expected_names = sum(
            1
            for identifier in attribute_ledger
            if identifier.split("::", 1)[0] in owned_files
        )
        if int(entry.get("attribute_count", -1)) != expected_names:
            errors.append(
                f"qubit vocabulary slice {slice_id} attribute_count must be "
                f"{expected_names}"
            )
        for label in DECLARATION_KINDS:
            expected_declared = sum(
                1
                for identifier in attribute_ledger
                if identifier.split("::", 1)[0] in owned_files
                and (declarations.get(identifier) or retired_kinds.get(identifier))
                == label
            )
            if int(entry.get(f"attribute_{label}_count", -1)) != expected_declared:
                errors.append(
                    f"qubit vocabulary slice {slice_id} attribute_{label}_count must "
                    f"be {expected_declared}"
                )
        expected_persisted = sum(
            1
            for row in attribute_rows
            if str(row.get("site", "")).split("::", 1)[0] in owned_files
        )
        if int(entry.get("persisted_attribute_count", -1)) != expected_persisted:
            errors.append(
                f"qubit vocabulary slice {slice_id} persisted_attribute_count must be "
                f"{expected_persisted}"
            )
        expected_definitions = sum(
            1
            for row in definition_rows
            if str(row.get("site", "")).split("::", 1)[0] in owned_files
        )
        if int(entry.get("definition_count", -1)) != expected_definitions:
            errors.append(
                f"qubit vocabulary slice {slice_id} definition_count must be "
                f"{expected_definitions}"
            )
    repeated = _duplicates(identifiers)
    if repeated:
        errors.append(f"qubit vocabulary slice ids repeat {repeated[:3]}")
    unowned = sorted(baseline_paths - set(owned))
    if unowned:
        errors.append(f"qubit vocabulary baseline paths are unowned: {unowned[:3]}")
    stray = sorted(set(owned) - baseline_paths)
    if stray:
        errors.append(
            f"qubit vocabulary slices own paths with no baseline site: {stray[:3]}"
        )

    for name, raw_path in contract.get("verification", {}).items():
        if not isinstance(raw_path, str) or not source_path(ROOT, raw_path).is_file():
            errors.append(f"qubit vocabulary verification path {name!r} does not exist")
    for name in ("proposal", "authorization", "naming_reference", "predecessor"):
        raw_path = contract.get(name)
        if not isinstance(raw_path, str) or not source_path(ROOT, raw_path).is_file():
            errors.append(f"qubit vocabulary reference {name!r} does not exist")

    for gated in (CI_WORKFLOW, PRE_PUSH):
        if SELF_PATH not in gated.read_text(encoding="utf-8"):
            errors.append(f"qubit vocabulary gate is not wired into {gated.name}")
    return tuple(errors)


def _attribute_errors(
    contract: dict[str, Any],
    scanned: Any,
) -> list[str]:
    """Reconcile the attribute surface, and report the files it implicates.

    The parameter ledger and the attribute ledger answer the same question about
    two different surfaces, so the same shape of check applies: the baseline is
    frozen, a slice may only move identifiers from the baseline to the
    retirement list, and the live scan must equal baseline minus retirement. The
    part with no parameter counterpart is the split. An attribute is either a
    name a slice will rename or a spelling that reaches a payload, the census
    decides which, and a disagreement in either direction has to fail -- that is
    what stops a rename from silently changing a serialized key.
    """

    errors: list[str] = []
    ledger = [
        str(entry)
        for entry in contract.get("attribute_ledger", {}).get("canonical", ())
    ]
    rows = list(contract.get("attribute_exclusions", {}).get("sites", ()))
    retirement_rows = [
        entry
        for entry in contract.get("attribute_retirement", {}).get("sites", ())
        if isinstance(entry, dict)
    ]
    retirement = [str(row.get("site", "")) for row in retirement_rows]
    alias_rows = [
        entry
        for entry in contract.get("attribute_aliases", {}).get("sites", ())
        if isinstance(entry, dict)
    ]
    aliases = [str(row.get("site", "")) for row in alias_rows]
    alias_removal_version = contract.get("attribute_aliases", {}).get("removal_version")
    if not isinstance(alias_removal_version, str) or not alias_removal_version:
        errors.append(
            "qubit vocabulary attribute alias table must name a removal version"
        )
    for row in alias_rows:
        for name in ("site", "replacement"):
            if not isinstance(row.get(name), str) or not row[name]:
                errors.append(
                    f"qubit vocabulary attribute alias is missing {name}: {row}"
                )
        alias_name = str(row.get("site", "")).rsplit("::", 1)[-1]
        if not supersedes(alias_name, str(row.get("replacement", ""))):
            errors.append(
                f"qubit vocabulary attribute alias {row.get('site')} must forward "
                f"to {row.get('replacement')!r}"
            )
    for row in retirement_rows:
        for name in ("site", "replacement", "declaration"):
            if not isinstance(row.get(name), str) or not row[name]:
                errors.append(
                    f"qubit vocabulary attribute retirement is missing {name}: {row}"
                )
        if row.get("declaration") not in DECLARATION_KINDS:
            errors.append(
                "qubit vocabulary attribute retirement must name the declaration "
                f"kind it discharged: {row}"
            )
        name = str(row.get("site", "")).rsplit("::", 1)[-1]
        if not supersedes(name, str(row.get("replacement", ""))):
            errors.append(
                f"qubit vocabulary attribute retirement {row.get('site')} must be "
                f"replaced by {row.get('replacement')!r}"
            )

    if not ledger:
        errors.append("qubit vocabulary contract must ledger the attribute surface")
    if not rows:
        errors.append(
            "qubit vocabulary attribute exclusions must be named sites, not a pattern"
        )
    for row in rows:
        for name in (
            "site",
            "replacement",
            "declaration",
            "witness",
            "evidence",
            "reason",
            "removal_condition",
        ):
            if not isinstance(row.get(name), str) or not row[name]:
                errors.append(
                    f"qubit vocabulary attribute exclusion is missing {name}: {row}"
                )

    baseline = set(ledger) | {str(row.get("site", "")) for row in rows}
    baseline.discard("")
    for label, values in (
        ("attribute ledger", ledger),
        ("attribute retirement", retirement),
        ("attribute alias", aliases),
    ):
        repeated = _duplicates(values)
        if repeated:
            errors.append(f"qubit vocabulary {label} repeats {repeated[:3]}")
    unknown = sorted((set(retirement) | set(aliases)) - baseline)
    if unknown:
        errors.append(
            "qubit vocabulary attribute retirement names sites outside the "
            f"baseline: {unknown[:3]}"
        )
    both = sorted(set(retirement) & set(aliases))
    if both:
        errors.append(
            "qubit vocabulary attribute cannot be retired and kept as an alias: "
            f"{both[:3]}"
        )

    measured_ledger = int(
        contract.get("attribute_ledger", {}).get("measured_canonical", -1)
    )
    measured_persisted = int(
        contract.get("attribute_exclusions", {}).get("measured_persisted", -1)
    )
    if len(ledger) != measured_ledger:
        errors.append(
            "qubit vocabulary attribute ledger length must equal "
            "attribute_ledger.measured_canonical"
        )
    if len(rows) != measured_persisted:
        errors.append(
            "qubit vocabulary exclusion count must equal "
            "attribute_exclusions.measured_persisted"
        )
    surfaces = contract.get("other_surfaces", {})
    measured_total = int(surfaces.get("public_attribute_names", -1))
    if measured_ledger + measured_persisted != measured_total:
        errors.append(
            "qubit vocabulary attribute split must account for every name: "
            f"{measured_ledger} + {measured_persisted} != {measured_total}"
        )
    for name, measured in (
        ("public_attribute_ledgered", measured_ledger),
        ("public_attribute_persisted", measured_persisted),
    ):
        if int(surfaces.get(name, -1)) != measured:
            errors.append(
                f"qubit vocabulary other surface {name} must equal the ledger it "
                "describes"
            )

    live_names = {site.identifier for site in scanned.ledgered}
    live_persisted = {site.identifier: site for site in scanned.excluded}
    by_site = {str(row.get("site", "")): row for row in rows}
    retired = set(retirement)
    kept = set(aliases)

    measured_aliases = int(surfaces.get("public_attribute_aliased", -1))
    if measured_aliases != len(aliases):
        errors.append(
            "qubit vocabulary other surface public_attribute_aliased must equal the "
            "alias table it describes"
        )

    # An aliased name is still declared, so only retirement removes a name from
    # the live surface. Counting an alias as retired would report a slice clear
    # while every old spelling still resolves.
    still_expected = set(ledger) - retired
    appeared = sorted(live_names - still_expected)
    if appeared:
        errors.append(
            "qubit vocabulary found wire-named attributes outside the ledger: "
            f"{appeared[:3]}"
        )
    missing = sorted(still_expected - live_names)
    if missing:
        errors.append(
            "qubit vocabulary attribute ledger entries are neither live nor "
            f"retired: {missing[:3]}"
        )
    # `alias` and not `site`: the loop below binds `site` to an `AttributeSite`, and a
    # shared name made this loop's `str` the only type mypy could see for it, so
    # neither loop was checked. `tools/` is outside the strict check in CI, which is
    # why the error sat here instead of failing a build.
    for alias in sorted(kept):
        if alias not in live_names:
            errors.append(
                f"qubit vocabulary attribute alias {alias} is not a live attribute "
                "name, so the deprecation cannot forward from it"
            )

    for identifier, site in sorted(live_persisted.items()):
        record = by_site.get(identifier)
        if record is None:
            if identifier not in retired:
                errors.append(
                    "qubit vocabulary attribute reaches a payload but is not "
                    f"excluded by name: {identifier} (witness {site.witness})"
                )
            continue
        if (
            record.get("witness") != site.witness
            or record.get("evidence") != site.evidence
            or record.get("declaration") != site.declaration
        ):
            errors.append(
                f"qubit vocabulary exclusion {identifier} no longer matches the "
                f"scan: witness {site.witness!r}, evidence {site.evidence!r}, "
                f"declaration {site.declaration!r}"
            )
        declared = str(record.get("replacement", ""))
        if declared != site.replacement or not supersedes(site.attribute, declared):
            errors.append(
                f"qubit vocabulary attribute {identifier} must be replaced by "
                f"{site.replacement!r}"
            )

    for row in rows:
        identifier = str(row.get("site", ""))
        if identifier in retired:
            if identifier in live_persisted:
                errors.append(
                    f"qubit vocabulary retired attribute {identifier} still "
                    "reaches a payload"
                )
            continue
        if identifier not in live_persisted:
            errors.append(
                f"qubit vocabulary exclusion {identifier} is stale: its class no "
                "longer builds a payload from that name"
            )

    return errors


def _retired_attribute_kinds(contract: dict[str, Any]) -> dict[str, str]:
    """The declaration kind each retired attribute site carried when it was frozen.

    The per-slice counts split the work by declaration kind, and a retired site is
    no longer in the live scan. Reading the kind from the retirement row keeps the
    slice table stable across slices, so `12 + 9 + 7` stays the record of what WQ-2
    owed instead of silently collapsing to zero rows of nothing.
    """

    return {
        str(row.get("site", "")): str(row.get("declaration", ""))
        for row in contract.get("attribute_retirement", {}).get("sites", ())
        if isinstance(row, dict)
    }


def _documentation_errors(
    contract: dict[str, Any], scanned: DocumentationCensus
) -> list[str]:
    """Reconcile the keywords the documentation tells a reader to write.

    A documented keyword argument is an instruction: a reader copies it into a
    script and expects it to run. Nothing else in this gate can see one. The
    Python-side ledgers read signatures, so a guide that shows `n_wires=` after the
    parameter was renamed to `n_qubits` is invisible to all of them, and the
    documentation's own generated pages cannot see it either -- they render from
    the code, so they never quote an example by hand.

    The check is the same shape as the other three surfaces: a live scan, a frozen
    measurement, and a list of exemptions that has to stay exactly as small as the
    reason for it. The exemptions are per *file* and pin the whole multiset of
    spellings that file is allowed to show, so a fourth example cannot appear
    inside an already-exempt plan without someone recording it. Two documents are
    exempt and for opposite reasons: the hybrid plan quotes the source language a
    captured program is written in, and the API reference documents a deprecated
    alias that still works. A spelling is therefore never exempt on its own -- only
    a file is, and only up to a count.

    Only keyword arguments are counted. The bare noun cannot be: the documentation
    has to be able to say "CUDA-Q orders wire zero as the least-significant bit"
    and to describe a `--n-wires` flag, and both of those are correct as written.
    """

    errors: list[str] = []
    section = contract.get("documentation", {})
    for name in ("owner", "condition"):
        if not isinstance(section.get(name), str) or not section[name]:
            errors.append(f"qubit vocabulary documentation {name} is unowned")

    exempt: dict[str, list[str]] = {}
    for row in section.get("exempt", ()):
        relative = str(row.get("file", ""))
        if not relative:
            errors.append("qubit vocabulary documentation exemption is missing a file")
            continue
        if relative in exempt:
            errors.append(f"qubit vocabulary documentation exempts {relative} twice")
        if not source_path(ROOT, relative).is_file():
            errors.append(f"qubit vocabulary documentation exempts missing {relative}")
        if not isinstance(row.get("reason"), str) or not row["reason"]:
            errors.append(
                f"qubit vocabulary documentation exemption {relative} states no reason"
            )
        keywords = sorted(str(keyword) for keyword in row.get("keywords", ()))
        if not keywords:
            errors.append(
                f"qubit vocabulary documentation exemption {relative} allows nothing"
            )
        exempt[relative] = keywords

    reported: dict[str, list[str]] = {}
    for site in scanned.sites:
        relative, _, keyword = site.partition("::")
        reported.setdefault(relative, []).append(keyword)

    for relative, keywords in sorted(reported.items()):
        allowed = exempt.get(relative)
        if allowed is None:
            errors.append(
                "qubit vocabulary documentation tells users to write a wire-named "
                f"keyword: {relative} {sorted(set(keywords))}"
            )
        elif sorted(keywords) != allowed:
            errors.append(
                f"qubit vocabulary documentation in {relative} shows "
                f"{sorted(keywords)}, but only {allowed} is exempt"
            )
    for relative in sorted(set(exempt) - set(reported)):
        errors.append(f"qubit vocabulary documentation exemption {relative} is stale")

    measured = int(section.get("measured_keywords", -1))
    if measured != len(scanned.sites):
        errors.append(
            "qubit vocabulary documentation measured_keywords must equal the live scan"
        )
    return errors


def _docstring_errors(
    contract: dict[str, Any], scanned: tuple[tuple[str, str], ...]
) -> list[str]:
    """Reconcile the wire vocabulary the package's own docstrings and comments publish.

    A docstring is what `help()` prints and what an editor shows on hover; a comment is
    what the next reader of the module is taught. Both reach a user exactly as a
    signature does, and both are invisible to every other check here, because those
    read an AST signature and a docstring is not one. Rewording a parameter and leaving
    the sentence that explains it untouched leaves the package describing a name it no
    longer has, which is the failure this surface exists to catch.

    The unit is a token, and the comparison is per container, not per total: an entry
    names one `relative::Qualname` and the multiset of tokens that container may show,
    so a second occurrence inside an already-exempt docstring has to be recorded rather
    than absorbed. Every wire-named token in a docstring or comment is therefore either
    gone or listed here with a reason.
    """

    errors: list[str] = []
    section = contract.get("docstring", {})
    for name in ("owner", "condition"):
        if not isinstance(section.get(name), str) or not section[name]:
            errors.append(f"qubit vocabulary docstring {name} is unowned")

    exempt: dict[str, list[str]] = {}
    for row in section.get("keep", ()):
        identifiers = [str(entry) for entry in row.get("identifier", ())]
        if not identifiers:
            errors.append(
                "qubit vocabulary docstring exemption is missing an identifier"
            )
            continue
        if not isinstance(row.get("reason"), str) or not row["reason"]:
            errors.append(
                f"qubit vocabulary docstring exemption {identifiers[0]} states no reason"
            )
        for identifier in identifiers:
            container, separator, token = identifier.rpartition("::")
            if not separator or not container or not token:
                errors.append(
                    f"qubit vocabulary docstring exemption {identifier} is not a "
                    "container::token key"
                )
                continue
            exempt.setdefault(container, []).append(token)

    reported: dict[str, list[str]] = {}
    for container, token in scanned:
        reported.setdefault(container, []).append(token)

    for container, tokens in sorted(reported.items()):
        allowed = exempt.get(container)
        if allowed is None:
            errors.append(
                "qubit vocabulary docstring publishes a wire-named token: "
                f"{container} {sorted(set(tokens))}"
            )
        elif sorted(tokens) != sorted(allowed):
            errors.append(
                f"qubit vocabulary docstring in {container} shows {sorted(tokens)}, "
                f"but {sorted(allowed)} is exempt"
            )
    for container in sorted(set(exempt) - set(reported)):
        errors.append(f"qubit vocabulary docstring exemption {container} is stale")

    measured = int(section.get("measured_tokens", -1))
    if measured != len(scanned):
        errors.append(
            "qubit vocabulary docstring measured_tokens must equal the live scan"
        )
    return errors


def _docstring_example_errors(
    contract: dict[str, Any], scanned: tuple[tuple[str, str], ...]
) -> list[str]:
    """Reconcile the wire vocabulary on docstring lines that `doctest` executes.

    The prose ledger above skips `>>>` blocks, because those lines are a program
    rather than a sentence. `tests/api_contract/test_public_docstring_examples.py`
    runs every `>>>` block the public entries carry, so a token on one of those
    lines is a code token: `.wires` in the `Circuit.compose` example is
    `Instruction.wires`, and rewording it is a rename rather than a rephrasing.

    The check is the same shape as the prose one -- per container, as a multiset --
    but its meaning is different and the condition says so: this list is not debt
    the migration owes, because the example would still work if it had always been
    written in the qubit vocabulary. It is pinned so that a rewriting pass cannot
    quietly move a token here and leave a doctest that raises `AttributeError`,
    which is what happened once in this slice and went unnoticed by every other
    check.
    """

    errors: list[str] = []
    section = contract.get("docstring_example", {})
    for name in ("owner", "condition"):
        if not isinstance(section.get(name), str) or not section[name]:
            errors.append(f"qubit vocabulary docstring example {name} is unowned")

    exempt: dict[str, list[str]] = {}
    for row in section.get("keep", ()):
        identifiers = [str(entry) for entry in row.get("identifier", ())]
        if not identifiers:
            errors.append(
                "qubit vocabulary docstring example exemption is missing an identifier"
            )
            continue
        if not isinstance(row.get("reason"), str) or not row["reason"]:
            errors.append(
                "qubit vocabulary docstring example exemption "
                f"{identifiers[0]} states no reason"
            )
        for identifier in identifiers:
            container, separator, token = identifier.rpartition("::")
            if not separator or not container or not token:
                errors.append(
                    f"qubit vocabulary docstring example exemption {identifier} is "
                    "not a container::token key"
                )
                continue
            exempt.setdefault(container, []).append(token)

    reported: dict[str, list[str]] = {}
    for container, token in scanned:
        reported.setdefault(container, []).append(token)

    for container, tokens in sorted(reported.items()):
        allowed = exempt.get(container)
        if allowed is None:
            errors.append(
                "qubit vocabulary docstring example shows a wire-named token: "
                f"{container} {sorted(set(tokens))}"
            )
        elif sorted(tokens) != sorted(allowed):
            errors.append(
                f"qubit vocabulary docstring example in {container} shows "
                f"{sorted(tokens)}, but {sorted(allowed)} is exempt"
            )
    for container in sorted(set(exempt) - set(reported)):
        errors.append(
            f"qubit vocabulary docstring example exemption {container} is stale"
        )

    measured = int(section.get("measured_tokens", -1))
    if measured != len(scanned):
        errors.append(
            "qubit vocabulary docstring example measured_tokens must equal the live scan"
        )
    return errors


def _definition_errors(
    contract: dict[str, Any],
    scanned: DefinitionCensus,
) -> list[str]:
    """Reconcile the module-level definition names against a live scan.

    A renamed parameter inside a function whose own name still says `wire` is not
    a finished migration, and neither of the other two ledgers sees the name. The
    check is the same shape as the other two: frozen baseline, retirement list,
    live scan equals baseline minus retirement, and every retired name must
    actually be gone.
    """

    errors: list[str] = []
    rows = list(contract.get("definition_ledger", {}).get("sites", ()))
    retirement = [
        str(entry)
        for entry in contract.get("definition_retirement", {}).get("sites", ())
    ]
    if not rows:
        errors.append("qubit vocabulary contract must ledger its definition names")
    for row in rows:
        for name in ("site", "replacement", "kind"):
            if not isinstance(row.get(name), str) or not row[name]:
                errors.append(
                    f"qubit vocabulary definition ledger is missing {name}: {row}"
                )
    baseline = {str(row.get("site", "")) for row in rows}
    baseline.discard("")
    measured = int(contract.get("definition_ledger", {}).get("measured_canonical", -1))
    if len(baseline) != measured:
        errors.append(
            "qubit vocabulary definition ledger length must equal "
            "definition_ledger.measured_canonical"
        )
    surfaces = contract.get("other_surfaces", {})
    if int(surfaces.get("public_definition_names", -1)) != measured:
        errors.append(
            "qubit vocabulary other surface public_definition_names must equal the "
            "ledger it describes"
        )
    repeated = _duplicates([str(row.get("site", "")) for row in rows])
    if repeated:
        errors.append(f"qubit vocabulary definition ledger repeats {repeated[:3]}")
    unknown = sorted(set(retirement) - baseline)
    if unknown:
        errors.append(
            "qubit vocabulary definition retirement names sites outside the "
            f"baseline: {unknown[:3]}"
        )

    live = {site.identifier: site for site in scanned.ledgered}
    retired = set(retirement)
    appeared = sorted(set(live) - (baseline - retired))
    if appeared:
        errors.append(
            "qubit vocabulary found wire-named public definitions outside the "
            f"ledger: {appeared[:3]}"
        )
    missing = sorted((baseline - retired) - set(live))
    if missing:
        errors.append(
            "qubit vocabulary definition ledger entries are neither live nor "
            f"retired: {missing[:3]}"
        )
    still_live = sorted(retired & set(live))
    if still_live:
        errors.append(
            "qubit vocabulary retired public definitions still exist: "
            f"{still_live[:3]}"
        )
    for row in rows:
        identifier = str(row.get("site", ""))
        site = live.get(identifier)
        if site is None:
            continue
        declared = str(row.get("replacement", ""))
        if declared != site.replacement or not supersedes(site.name, declared):
            errors.append(
                f"qubit vocabulary definition {identifier} must be replaced by "
                f"{site.replacement!r}"
            )
        if str(row.get("kind", "")) != site.kind:
            errors.append(
                f"qubit vocabulary definition {identifier} kind changed to "
                f"{site.kind!r}"
            )
    return errors


def slice_progress(
    contract: dict[str, Any], surface: str = "parameter"
) -> tuple[tuple[str, int, int], ...]:
    """Retired and remaining baseline sites per slice, for the gate's report."""

    surface_sections = {
        "parameter": ("retirement", "ledger", "canonical"),
        "attribute": ("attribute_retirement", "attribute_ledger", "canonical"),
        "definition": ("definition_retirement", "definition_ledger", "sites"),
    }
    retirement_section, ledger_section, key = surface_sections[surface]
    retired = set()
    for entry in contract.get(retirement_section, {}).get("sites", ()):
        retired.add(
            str(entry.get("site", "")) if isinstance(entry, dict) else str(entry)
        )
    ledger: list[str] = []
    for entry in contract.get(ledger_section, {}).get(key, ()):
        if isinstance(entry, dict):
            ledger.append(str(entry.get("site", "")))
        else:
            ledger.append(str(entry))
    rows: list[tuple[str, int, int]] = []
    for entry in contract.get("slices", ()):
        files = set(str(path) for path in entry.get("files", ()))
        sites = [item for item in ledger if item.split("::", 1)[0] in files]
        done = sum(1 for item in sites if item in retired)
        rows.append((str(entry["id"]), done, len(sites) - done))
    return tuple(rows)


def aliased_sites(contract: dict[str, Any], surface: str) -> set[str]:
    """The names a slice renamed but left reachable through a forwarder.

    They are reported apart from retirement rather than added to it: a name that
    still answers to the old spelling is not finished work, and a reader who saw
    it counted as retired would conclude the surface was clear.
    """

    table, key = ALIAS_TABLES.get(surface, ("", ""))
    if not table:
        return set()
    return {
        str(entry.get("site", ""))
        for entry in contract.get(table, {}).get(key, ())
        if isinstance(entry, dict)
    }


def _call_site_errors(contract: dict[str, Any], findings: tuple[str, ...]) -> list[str]:
    """Refuse a call site that passes a wire- or qubit-named keyword its callee rejects.

    The one surface with no baseline to reconcile against. Every other ledger here
    answers "how much is left"; this one answers "does the defect exist", and the
    answer has to be zero, so the contract's own allowance is checked first. A slice
    that lowered the standard to make its own change pass would otherwise be
    indistinguishable from one that met it.
    """

    errors: list[str] = []
    surfaces = contract.get("other_surfaces", {})
    expected = surfaces.get("call_site_mismatches")
    if expected != 0:
        errors.append(
            "qubit vocabulary other_surfaces.call_site_mismatches is an invariant and "
            f"must be 0, not {expected!r}: a call site passing a retired keyword is "
            "broken code, not a budget to spend"
        )
    surface = surfaces.get("call_site_surface")
    if not isinstance(surface, str) or not surface:
        errors.append("qubit vocabulary contract must name the call-site surface")
    for finding in findings:
        relative, _, rest = finding.partition("::")
        errors.append(
            f"qubit vocabulary call site passes a keyword its callee rejects: {relative} "
            f"({rest.replace('::', ' -> ')})"
        )
    return errors


def _report(contract: dict[str, Any], snapshot: VocabularySnapshot) -> None:
    for surface, label in (
        ("parameter", "baseline sites"),
        ("attribute", "attribute sites"),
        ("definition", "definition names"),
    ):
        rows = slice_progress(contract, surface)
        retired = sum(done for _, done, _ in rows)
        remaining = sum(left for _, _, left in rows)
        # The definition surface has no alias table: a renamed module-level name
        # has no forwarder it could stay reachable through.
        alias_note = ""
        if surface in ALIAS_TABLES:
            alias_note = (
                f", {len(aliased_sites(contract, surface))} kept as deprecated aliases"
            )
        print(
            f"Qubit vocabulary contract passed: {retired} of {retired + remaining} "
            f"{label} retired{alias_note}"
        )
        for slice_id, done, left in rows:
            print(f"  {slice_id:5s} retired {done:3d}  remaining {left:3d}")

    scanned = snapshot.documentation
    exempted = sum(
        1
        for row in contract.get("documentation", {}).get("exempt", ())
        for _ in row.get("keywords", ())
    )
    print(
        "Qubit vocabulary documentation: "
        f"{exempted} of {len(scanned.sites)} documented wire-named keywords "
        f"exempt as recorded ({len(scanned.sites) - exempted} to reword)"
    )

    docstring_section = contract.get("docstring", {})
    kept = sum(
        len(row.get("identifier", ())) for row in docstring_section.get("keep", ())
    )
    print(
        "Qubit vocabulary docstrings and comments: "
        f"{kept} of {len(snapshot.docstrings)} wire-named tokens kept as recorded "
        f"({len(snapshot.docstrings) - kept} to reword)"
    )

    example_section = contract.get("docstring_example", {})
    pinned = sum(
        len(row.get("identifier", ())) for row in example_section.get("keep", ())
    )
    print(
        "Qubit vocabulary docstring examples: "
        f"{pinned} of {len(snapshot.docstring_examples)} executable wire-named tokens "
        "pinned by name rather than owed as debt"
    )

    # The only line that reports an invariant rather than progress. It is printed
    # even at zero, so that a reader can see the surface is scanned rather than
    # assume a silent gate means an absent one.
    print(
        "Qubit vocabulary call sites: "
        f"{len(snapshot.call_site_mismatches)} keywords passed that their callee rejects "
        "(invariant: 0)"
    )


def main() -> int:
    contract = _load_toml(CONTRACT)
    snapshot = scan_vocabulary()
    errors = contract_errors(contract, snapshot=snapshot)
    if errors:
        print("\n".join(errors))
        return 1
    _report(contract, snapshot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
