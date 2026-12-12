"""Verify the complete source reference landing page and generated include."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools.development.reference_output import generate_ref_toc

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]
ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT.parent / "ftqc-reference-env"


def test_complete_reference_index_source_and_native_entry() -> None:
    raw = (REFERENCE / "docs/reference/index.rst").read_bytes()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == (
        "595f89229428496a3bda4828c87df23b4e50dd11"
    )
    native = (ROOT / "docs/reference/index.rst").read_text()
    for text in (".. _reference:", "API Reference", ".. include:: autotoc.rst.inc"):
        assert text in raw.decode() and text in native
    assert "``flagquantum``" in native
    assert "Generated API <reference/index>" in (ROOT / "docs/index.rst").read_text()


@pytest.mark.parametrize("profile", ("source", "native"))
def test_generated_reference_include_renders_all_pages(
    profile: str, tmp_path: Path
) -> None:
    site = tmp_path / "docs"
    output = site / "reference"
    pages = output / "flagquantum"
    pages.mkdir(parents=True)
    (site / "conf.py").write_text(
        'extensions = ["myst_parser"]\nmaster_doc = "index"\n'
    )
    (site / "index.rst").write_text(
        "Documentation\n=============\n\n.. toctree::\n\n   reference/index\n"
    )
    origin = REFERENCE if profile == "source" else ROOT
    shutil.copyfile(origin / "docs/reference/index.rst", output / "index.rst")
    (pages / "circuit.md").write_text("# Circuit\n\nA generated circuit page.\n")
    nested = pages / "compiler"
    nested.mkdir()
    (nested / "registers.md").write_text(
        "# Registers\n\nCompose through `circuit.append(op)`.\n"
    )
    generate_ref_toc(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sphinx",
            "-W",
            "-b",
            "html",
            str(site),
            str(tmp_path / "html"),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rendered = (tmp_path / "html/reference/index.html").read_text()
    assert 'href="flagquantum/circuit.html"' in rendered
    assert 'href="flagquantum/compiler/registers.html"' in rendered
    assert (tmp_path / "html/reference/flagquantum/circuit.html").is_file()
    assert (tmp_path / "html/reference/flagquantum/compiler/registers.html").is_file()
