"""Exercise container staging, export and failure cleanup with an actual CLI."""

import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.unit.test_development_tools import REFERENCE
from tools.ci.ftqc_source_inputs import FTQC_SOURCE_INVENTORY
from tools.development.requirement_lock_container import compile_container_locks
from tools.development.requirement_locks import PROFILES

pytestmark = pytest.mark.unit


@pytest.fixture
def driver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    source = tmp_path / "inputs"
    (source / "deps").mkdir(parents=True)
    (source / "envs").mkdir()
    for name in {name for _, names in PROFILES for name in names}:
        (source / "deps" / f"{name}.txt").write_text("fixture==1\n")
    for profile, _ in PROFILES:
        (source / "envs" / f"{profile}.env.txt").write_text("seed==1\n")
    log = tmp_path / "calls.jsonl"
    executable = tmp_path / "docker"
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import json,os,sys\nfrom pathlib import Path\n"
        "a=sys.argv[1:]\n"
        "with Path(os.environ['FQ_CONTAINER_LOG']).open('a') as f: "
        "f.write(json.dumps(a)+'\\n')\n"
        "if os.environ.get('FQ_CONTAINER_FAIL')==a[0]:sys.exit(7)\n"
        "if a[0]=='build' and not os.environ.get('FQ_CONTAINER_SOURCE_MODE'):\n"
        " p=Path(a[-1]);assert (p/'Dockerfile').is_file()\n"
        " assert (p/'tools/development/requirement_locks.py').is_file()\n"
        " assert (p/'envs/pip-tools.env.txt').read_text()==os.environ.get('FQ_CONTAINER_BOOTSTRAP','seed==1\\n')\n"
        "if a[0]=='create':print('abcdef0123456789')\n"
        "if a[0]=='cp':\n"
        " p=Path(a[-1]);p=p/'envs' if p.exists() else p;p.mkdir(exist_ok=True)\n"
        " for name in ('dev','runtime','format','pylint','pytest','mypy','docs','pip-tools'):\n"
        "  if name!=os.environ.get('FQ_CONTAINER_MISSING'):"
        "(p/(name+'.env.txt')).write_text(name+'==2\\n')\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("FQ_CONTAINER_LOG", str(log))
    return source, executable, log


def calls(log: Path) -> list[list[str]]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_complete_container_export_and_unchanged_timestamps(
    driver: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    source, executable, log = driver
    output = tmp_path / "output"
    compile_container_locks(source, output, docker=str(executable))
    commands = calls(log)
    assert [row[0] for row in commands] == ["build", "create", "cp", "rm"]
    assert commands[1] == ["create", "flagquantum-requirement-locks"]
    assert commands[2][1] == "abcdef0123456789:/pip-compile/envs"
    assert commands[3] == ["rm", "-v", "abcdef0123456789"]
    assert not Path(commands[0][-1]).exists()
    for profile, _ in PROFILES:
        assert (output / f"{profile}.env.txt").read_text() == profile + "==2\n"
    stamps = {p.name: p.stat().st_mtime_ns for p in output.iterdir()}
    compile_container_locks(source, output, docker=str(executable))
    assert stamps == {p.name: p.stat().st_mtime_ns for p in output.iterdir()}


@pytest.mark.parametrize(
    "failure,expected",
    [
        ("build", ["build"]),
        ("create", ["build", "create"]),
        ("cp", ["build", "create", "cp", "rm"]),
        ("rm", ["build", "create", "cp", "rm"]),
    ],
)
def test_failures_preserve_destination_and_cleanup(
    driver: tuple[Path, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    expected: list[str],
) -> None:
    source, executable, log = driver
    output = tmp_path / "output"
    output.mkdir()
    previous = output / "dev.env.txt"
    previous.write_text("previous\n")
    monkeypatch.setenv("FQ_CONTAINER_FAIL", failure)
    with pytest.raises(subprocess.CalledProcessError):
        compile_container_locks(source, output, docker=str(executable))
    assert previous.read_text() == "previous\n"
    assert [row[0] for row in calls(log)] == expected
    assert not Path(calls(log)[0][-1]).exists()


def test_missing_export_is_not_partially_published(
    driver: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, executable, log = driver
    output = tmp_path / "output"
    monkeypatch.setenv("FQ_CONTAINER_MISSING", "runtime")
    with pytest.raises(FileNotFoundError):
        compile_container_locks(source, output, docker=str(executable))
    assert not output.exists()
    assert calls(log)[-1] == ["rm", "-v", "abcdef0123456789"]


def test_missing_bootstrap_never_runs_docker(
    driver: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    source, executable, log = driver
    (source / "envs/pip-tools.env.txt").unlink()
    with pytest.raises(FileNotFoundError, match="bootstrap"):
        compile_container_locks(source, tmp_path / "output", docker=str(executable))
    assert not log.exists()


@pytest.mark.ftqc_reference
def test_unchanged_source_wrapper_call_chain(
    driver: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, executable, log = driver
    original = REFERENCE / "dev_tools/requirements/re-pip-compile-in-docker.sh"
    inventory = {row["id"]: row for row in csv.DictReader(FTQC_SOURCE_INVENTORY.open())}
    for code, relative in (
        ("Q-0093", "dev_tools/requirements/Dockerfile"),
        ("Q-0111", "dev_tools/requirements/re-pip-compile-in-docker.sh"),
    ):
        raw = (REFERENCE / relative).read_bytes()
        assert (
            hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            == inventory[code]["git_blob"]
        )
    script = source / original.name
    script.write_bytes(original.read_bytes())
    monkeypatch.setenv("PATH", str(executable.parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FQ_CONTAINER_SOURCE_MODE", "1")
    subprocess.run(["bash", str(script)], check=True, capture_output=True, timeout=30)
    source_calls = calls(log)
    assert [row[0] for row in source_calls] == ["build", "create", "cp", "rm"]
    assert source_calls[1] == ["create", "qualtran-pip-compile"]
    assert source_calls[2][1] == "abcdef0123456789:/pip-compile/envs"
    assert source_calls[3] == ["rm", "-v", "abcdef0123456789"]
    monkeypatch.delenv("FQ_CONTAINER_SOURCE_MODE")
    monkeypatch.setenv("FQ_CONTAINER_BOOTSTRAP", "pip-tools==2\n")
    log.unlink()
    compile_container_locks(source, tmp_path / "native", docker=str(executable))
    assert [row[0] for row in calls(log)] == [row[0] for row in source_calls]
    for profile, _ in PROFILES:
        assert (tmp_path / "native" / f"{profile}.env.txt").read_bytes() == (
            source / "envs" / f"{profile}.env.txt"
        ).read_bytes()
