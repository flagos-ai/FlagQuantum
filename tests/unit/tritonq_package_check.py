"""Build and install a staged TritonQ package without changing either checkout."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from tempfile import TemporaryDirectory

_SOURCE = Path(__file__).resolve().parents[2] / "flagquantum/simulation/kernels/triton"
_PACKAGING = ("pyproject.toml", "LICENSE", "NOTICE", "README.md")

_IMPORT_PROBE = """
import importlib.util
import sys

assert importlib.util.find_spec("flagquantum") is None
sys.path.insert(0, sys.argv[1])
import tritonq

assert "triton" not in sys.modules
assert "torch" not in sys.modules
assert not any(name.startswith("tritonq.extensions.tle") for name in sys.modules)
"""

_CUDA_PROBE = """
import sys

sys.modules["flagquantum"] = None
sys.path.insert(0, sys.argv[1])
import torch
from tritonq.mps.one_site import apply_gate
from tritonq.numerics.complex_bmm import matmul, matmul_layout
from tritonq.statevector.diagonal import apply

assert torch.cuda.is_available()
torch.manual_seed(31)
options = {"device": "cuda", "dtype": torch.complex64}

state = torch.randn(2, 4, **options)
values = torch.tensor([1, -1], **options)
out = torch.empty_like(state)
actual = apply(state, values, qubits=(0,), out=out, compute_dtype=torch.float32)
assert actual is out
torch.testing.assert_close(actual, state * values.repeat_interleave(2))
site = torch.randn(2, 3, 2, 5, requires_grad=True, **options)
gate = torch.randn(2, 2, requires_grad=True, **options)
actual = apply_gate(site, gate, compute_dtype=torch.float32)
expected = torch.einsum("pq,blqr->blpr", gate, site)
torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
gradient = torch.randn_like(actual)
for value, reference in zip(
    torch.autograd.grad(actual, (site, gate), gradient),
    torch.autograd.grad(expected, (site, gate), gradient),
):
    torch.testing.assert_close(value, reference, atol=2e-5, rtol=2e-5)

left = torch.randn(2, 4, 3, requires_grad=True, **options).transpose(-2, -1)
right = torch.randn(2, 4, 5, requires_grad=True, **options)
expected = torch.bmm(left, right)
gradient = torch.randn_like(expected)
for actual in (
    matmul(left, right, compute_dtype=torch.float32, accumulation_dtype=torch.float32),
    matmul_layout(
        left, right, (0, 1, 2), (0, 1, 2), ((2,), (3,), (4,), (5,)),
        compute_dtype=torch.float32, accumulation_dtype=torch.float32,
    ),
):
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    for value, reference in zip(
        torch.autograd.grad(actual, (left, right), gradient),
        torch.autograd.grad(expected, (left, right), gradient, retain_graph=True),
    ):
        torch.testing.assert_close(value, reference, atol=2e-5, rtol=2e-5)
print("Verified the four standalone CUDA operations and their supported gradients")
"""


def _run(cwd: Path, *args: str) -> None:
    subprocess.run(args, cwd=cwd, check=True, timeout=120)


def check_package(source: Path, packaging: Path, *, cuda: bool = False) -> None:
    """Build from downstream packaging and the current in-tree provider source."""
    with TemporaryDirectory(prefix="tritonq-package-") as temporary:
        workspace = Path(temporary)
        project = workspace / "project"
        project.mkdir()
        for name in _PACKAGING:
            shutil.copyfile(packaging / name, project / name)
        staged = project / "src/tritonq"
        shutil.copytree(source, staged, ignore=shutil.ignore_patterns("__pycache__"))
        reference = packaging / "src/tritonq/reference.py"
        if reference.is_file():
            if (staged / reference.name).exists():
                raise ValueError(
                    "standalone reference collides with the mirrored source"
                )
            shutil.copyfile(reference, staged / reference.name)

        artifacts = workspace / "artifacts"
        artifacts.mkdir()
        _run(
            project,
            sys.executable,
            "-c",
            "from setuptools.build_meta import build_sdist; "
            "import sys; build_sdist(sys.argv[1])",
            str(artifacts),
        )
        (sdist,) = artifacts.glob("tritonq-*.tar.gz")
        _run(
            workspace,
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-index",
            "--no-build-isolation",
            "--wheel-dir",
            str(artifacts),
            str(sdist),
        )
        (wheel,) = artifacts.glob("tritonq-*.whl")
        installed = workspace / "installed"
        _run(
            workspace,
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--target",
            str(installed),
            str(wheel),
        )
        for file in staged.rglob("*.py"):
            installed_file = installed / "tritonq" / file.relative_to(staged)
            if installed_file.read_bytes() != file.read_bytes():
                raise RuntimeError(f"wheel changed provider source: {installed_file}")
        environment = workspace / "env"
        venv.EnvBuilder(with_pip=False).create(environment)
        python = (
            environment / "Scripts/python.exe"
            if sys.platform == "win32"
            else environment / "bin/python"
        )
        _run(workspace, str(python), "-I", "-c", _IMPORT_PROBE, str(installed))
        print(
            f"Verified source distribution, {wheel.name}, source parity, and isolated import"
        )
        if cuda:
            _run(workspace, sys.executable, "-I", "-c", _CUDA_PROBE, str(installed))


def main() -> None:
    """Check standalone packaging using a local TritonQ checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "packaging", type=Path, help="TritonQ checkout with packaging files"
    )
    parser.add_argument("--source", type=Path, default=_SOURCE)
    parser.add_argument(
        "--cuda", action="store_true", help="also run the installed CUDA operations"
    )
    args = parser.parse_args()
    check_package(args.source.resolve(), args.packaging.resolve(), cuda=args.cuda)


if __name__ == "__main__":
    main()
