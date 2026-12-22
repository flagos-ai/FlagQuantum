"""Optional utility interoperability and cache ownership."""

from pathlib import Path

import pytest

from flagquantum.simulation.tensor_network.planning import (
    HyperGraph,
)
from flagquantum.simulation.tensor_network.planning.pathfinders import (
    kahypar as path_kahypar,
)
from flagquantum.simulation.tensor_network.planning.utils import DiskDict
from flagquantum.simulation.tensor_network.planning.visualization import plot

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("persist", [False, True])
def test_mapping(tmp_path, persist):
    root = tmp_path / "cache" if persist else None
    data = DiskDict(root)
    expected = {
        "key": 1,
        ("key",): None,
        ("nested", "leaf"): {"set": {3, 4}},
        "../escape": (1, 2),
    }
    data.update(expected)
    assert dict(data.items()) == expected
    assert not (tmp_path / "escape").exists()
    if persist:
        data = DiskDict(root)
        assert len(data) == 4
        assert dict(data.items()) == expected
        assert data["nested", "leaf"] is data["nested", "leaf"]
    del data["key"]
    assert data.get("key", 5) == 5
    with pytest.raises(KeyError):
        del data["key"]
    data.clear()
    assert not data
    data.cleanup(delete_dir=True)
    assert root is None or not root.exists()


def test_separate_files_and_transaction(tmp_path):
    keep = tmp_path / "keep"
    keep.write_text("unrelated")
    cache = DiskDict(tmp_path)
    cache["a"] = 1
    with pytest.raises(AttributeError):
        cache["a"] = lambda: 2
    assert DiskDict(tmp_path)["a"] == 1
    cache.cleanup(delete_dir=True)
    assert keep.read_text() == "unrelated"


@pytest.mark.ftqc_reference
def test_bundled_profile_directory(monkeypatch):
    kahypar = pytest.importorskip("kahypar")
    from flagquantum.simulation.tensor_network.planning.pathfinders.kahypar_profiles import (
        PROFILES,
    )

    for version, prefix in [("1.1.6", "old/"), ("1.3.7", ""), ("source", "")]:
        monkeypatch.setattr(kahypar, "__version__", version)
        root = Path(path_kahypar.get_kahypar_profile_dir())
        assert len(list(root.glob("*.ini"))) == 4
        for f in root.glob("*.ini"):
            assert f.read_text() == PROFILES[prefix + f.name]


@pytest.mark.ftqc_reference
def test_plot_attributes():
    pytest.importorskip("networkx")
    pytest.importorskip("matplotlib")
    hg = HyperGraph(("ab", "bc", "ca"), (), dict.fromkeys("abc", 2))
    graph = hg.to_networkx()
    plot.hypergraph_compute_plot_info_G(H=hg, G=graph)
    assert all("color" in graph.nodes[i] for i in graph)
