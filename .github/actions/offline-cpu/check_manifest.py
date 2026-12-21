"""Check that a checkout can use the dependencies in a locked CPU image."""

import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 in the locked CPU image.
    import tomli as tomllib


def offline_manifest(path: Path) -> dict[str, object]:
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    # These fields only affect distribution contents and release-wheel testing.
    config["project"].pop("license-files", None)
    config["project"].pop("license", None)
    # Static gates install their own verified tool versions in isolated jobs.
    # CPU images execute pytest and do not run these three development tools.
    extras = config["project"].get("optional-dependencies", {})
    for extra in ("dev", "all"):
        if extra in extras:
            extras[extra] = [
                requirement
                for requirement in extras[extra]
                if not requirement.startswith(("ruff>=", "black>=", "mypy>="))
            ]
    # The historical runner and its thin compatibility entry point do not alter
    # locked image dependencies. Continue checking every unrecognized script.
    scripts = config["project"].get("scripts", {})
    if scripts.get("flagquantum-benchmark") in {
        "flagquantum.benchmarking.__main__:main",
        "flagquantum._benchmark_cli:main",
    }:
        scripts.pop("flagquantum-benchmark")
        if not scripts:
            config["project"].pop("scripts", None)

    tools = config.get("tool", {})
    tools.pop("cibuildwheel", None)
    # Lint configuration does not change the installed dependency environment.
    tools.pop("ruff", None)
    # Test selection and measurement are read from the checkout, not installed
    # into the image. Project/build requirements and unknown tools stay checked.
    tools.pop("pytest", None)
    tools.pop("coverage", None)
    # Editable installation reads resource declarations from the checkout.
    # They do not change the dependency environment cached in the image.
    setuptools = tools.get("setuptools", {})
    setuptools.pop("package-data", None)
    setuptools.pop("exclude-package-data", None)
    # Ignore the build-only source namespaces. Keep everything
    # else in package discovery compared against the locked image.
    native_build_trees = (
        "flagquantum.compiler.rust",
        "flagquantum.simulation.tensor_network.planning.rust",
        "flagquantum.compiler.native_pipeline",
        "flagquantum.qec.decoders.csrc",
        "flagquantum.simulation.kernels.native_cpu.csrc",
        "flagquantum.simulation.stabilizer.csrc",
    )
    native_excludes = {
        name for root in native_build_trees for name in (root, f"{root}.*")
    }
    discovery = setuptools.get("packages", {})
    if isinstance(discovery, dict):
        find = discovery.get("find", {})
        if "exclude" in find:
            find["exclude"] = [
                name for name in find["exclude"] if name not in native_excludes
            ]
    if "setuptools" in tools and not setuptools:
        tools.pop("setuptools")
    if not tools:
        config.pop("tool", None)
    return config


if __name__ == "__main__":
    checkout, image = map(Path, sys.argv[1:])
    if offline_manifest(checkout) != offline_manifest(image):
        sys.exit("The checkout manifest differs from the locked CPU image manifest.")
