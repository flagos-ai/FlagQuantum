"""Contracts for product documentation sources of truth."""

import importlib.util
from pathlib import Path

import pytest

import flagquantum as fq
import flagquantum.runtime as fqr
from tools.architecture.source_relocations import source_path
from tools.release.evidence_provenance import (
    ProvenanceUnavailableError,
    revision_resolves,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "docs_source_of_truth", ROOT / "tools/docs/docs_source_of_truth.py"
)
assert SPEC and SPEC.loader
DOCS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DOCS)

#: A full 40-character revision. It is shaped like a commit and names none.
FABRICATED_REVISION = "0" * 40


def _require_repository_history() -> None:
    """Skip where a claim's pinned revision cannot be resolved.

    Performance claims pin the revision each artifact was produced from, and
    resolving a pin needs the commits themselves. A depth-1 clone cannot tell a
    revision it never fetched from one the repository never contained, so it
    cannot judge the pin at all. The `quality` job fetches full history and runs
    both validations there, so skipping here removes no coverage: it moves the
    verdict to the one lane that can reach it.
    """

    try:
        revision_resolves(FABRICATED_REVISION, ROOT)
    except ProvenanceUnavailableError as error:
        pytest.skip(f"the generated claims need full history: {error}")


def test_generated_documentation_and_claims_are_current():
    _require_repository_history()

    assert DOCS.validate() == []


def test_stable_api_includes_module_contract():
    api = DOCS.load(ROOT / "docs/public_api_v1.json")
    assert {"Module", "ExecutionResult", "RuntimePolicy"} <= set(api["stable_exports"])
    assert issubclass(fq.Module, __import__("torch").nn.Module)
    assert not hasattr(fq, "QuantumModule")
    for name in api["stable_exports"]:
        assert hasattr(fq, name)


def test_json_loader_rejects_duplicate_authority_keys(tmp_path):
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"states": {}, "states": {}}', encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate JSON key 'states'"):
        DOCS.load(duplicate)


def test_every_stable_export_has_an_existing_contract_mapping():
    api = DOCS.load(ROOT / "docs/public_api_v1.json")
    assert set(api["verification"]) == set(api["stable_exports"])
    for target in api["verification"].values():
        assert DOCS.test_node_exists(target)


def test_contract_mapping_rejects_file_only_and_missing_nodes():
    assert not DOCS.test_node_exists("tests/test_mps.py")
    assert not DOCS.test_node_exists("tests/test_mps.py::test_does_not_exist")
    assert DOCS.test_node_exists(
        "tests/test_mps.py::test_mps_bell_state_matches_statevector"
    )


def test_large_benchmark_authority_uses_its_dedicated_audit() -> None:
    config = DOCS.load(ROOT / "docs/source_of_truth.json")
    assert config["externally_validated_authorities"]["benchmark_evidence"] == (
        "python benchmarks/audit_results.py --input artifacts/benchmarks"
    )


def test_generated_capability_catalog_supports_goal_based_discovery():
    maturity = DOCS.tomllib.loads(
        (ROOT / "config" / "capability-maturity.toml").read_text(encoding="utf-8")
    )
    rendered = DOCS.render_capabilities(maturity)
    assert "## Find a capability by goal" in rendered
    assert "Sharded statevector training" in rendered
    assert "sharded_across_ranks" in rendered
    assert "../../examples/" in rendered


def test_quick_start_label_names_what_the_target_is():
    assert DOCS.quick_start_label("examples/training/quick_start.py") == "Run example"
    assert (
        DOCS.quick_start_label("examples/distributed_statevector_topologies/run.sh")
        == "Run example"
    )
    assert DOCS.quick_start_label("docs/reference/API.md") == "Read guide"
    assert (
        DOCS.quick_start_label("examples/training/quick_start.py", sentence_case=False)
        == "quick example"
    )
    assert (
        DOCS.quick_start_label("docs/reference/API.md", sentence_case=False)
        == "quick-start guide"
    )


def test_rendered_catalog_never_calls_a_guide_an_example():
    maturity = DOCS.tomllib.loads(
        (ROOT / "config" / "capability-maturity.toml").read_text(encoding="utf-8")
    )
    rendered = DOCS.render_capabilities(maturity)
    for label in ("Run example", "quick example"):
        for line in rendered.splitlines():
            if f"[{label}]" not in line:
                continue
            target = line.split(f"[{label}](", 1)[1].split(")", 1)[0]
            assert target.endswith(
                (".py", ".sh")
            ), f"{label!r} promises an executable file but points at {target}"

    capabilities = maturity["capabilities"]
    guide_capabilities = [
        name
        for name, capability in capabilities.items()
        if not str(capability["quick_start"]).endswith((".py", ".sh"))
    ]
    # Every goal row of a guide-backed capability, plus one detail row each.
    expected_goal_rows = sum(
        len(capabilities[name]["user_goals"]) for name in guide_capabilities
    )
    assert rendered.count("[Read guide](") == expected_goal_rows
    assert rendered.count("[quick-start guide](") == len(guide_capabilities)


def test_detail_rows_link_their_own_capability():
    maturity = DOCS.tomllib.loads(
        (ROOT / "config" / "capability-maturity.toml").read_text(encoding="utf-8")
    )
    rendered = DOCS.render_capabilities(maturity)
    detail_targets = [
        line.split("](../../", 1)[1].split(")", 1)[0]
        for line in rendered.splitlines()
        if line.startswith("- **Start:**")
    ]
    declared = {
        source_path(ROOT, str(capability["quick_start"])).relative_to(ROOT).as_posix()
        for capability in maturity["capabilities"].values()
    }
    assert set(detail_targets) <= declared
    # A detail row that reused the previous loop's link would collapse to one target.
    assert len(set(detail_targets)) > 1


def test_readme_and_known_limitations_are_generated_from_capability_matrix():
    _require_repository_history()

    expected = DOCS.generated()
    for relative in ("README.md", "docs/reference/KNOWN_LIMITATIONS.md"):
        path = ROOT / relative
        assert path in expected
        assert path.read_text(encoding="utf-8") == expected[path]
    assert (
        "docs/generated/CAPABILITIES.md#validated-public-performance-claims"
        in expected[ROOT / "README.md"]
    )
    assert (
        "mps-capacity-131072-chi768-20260806"
        in expected[ROOT / "docs/generated/CAPABILITIES.md"]
    )
    assert (
        "code `9d56a6ecd78b06f11b9ee6e8aadcbe9644f2c708`"
        in expected[ROOT / "docs/reference/KNOWN_LIMITATIONS.md"]
    )


def test_generated_region_replacement_exposes_manual_edits(tmp_path):
    document = tmp_path / "document.md"
    document.write_text(
        "before\n<!-- BEGIN GENERATED TEST -->\nmanual edit\n"
        "<!-- END GENERATED TEST -->\nafter\n",
        encoding="utf-8",
    )
    expected = DOCS.replace_generated_region(document, "TEST", "authoritative")
    assert "manual edit" not in expected
    assert expected != document.read_text(encoding="utf-8")


def test_stable_document_example_executes():
    circuit = fq.Circuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    result = fqr.run_native(circuit)
    assert result is not None


def test_quick_start_link_uses_current_owner_for_historical_manifest_path():
    assert DOCS.root_link("examples/quick_start.py", "Run example") == (
        "[Run example](../../examples/training/quick_start.py)"
    )
