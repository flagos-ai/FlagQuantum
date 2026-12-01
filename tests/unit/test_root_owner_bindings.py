"""Root objects preserve historical identities while binding owners directly."""

from importlib import import_module

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "owner,historical,names",
    [
        (
            "core.operators.observable",
            "observables",
            ("I", "Observable", "X", "Y", "Z"),
        ),
        (
            "core.measurement",
            "observables",
            (
                "OutputRequest",
                "counts",
                "density_matrix",
                "expectation",
                "probabilities",
                "samples",
                "vn_entropy",
            ),
        ),
        ("compute.remote.jobs", "remote.jobs", ("submit", "restore_job")),
    ],
)
def test_root_objects_are_identical(
    owner: str, historical: str, names: tuple[str, ...]
) -> None:
    import flagquantum as fq

    current = import_module("flagquantum." + owner)
    previous = import_module("flagquantum." + historical)
    for name in names:
        assert getattr(fq, name) is getattr(current, name) is getattr(previous, name)
