import pytest

from flagquantum.simulation.statevector import diagonal_matrix_dispatch as dispatch

pytestmark = pytest.mark.unit


def test_diagonal_layout_cache_is_bounded() -> None:
    cache = dispatch._diagonal_layout
    cache.cache_clear()
    try:
        for n_qubits in range(2, 40):
            for qubit in range(n_qubits):
                dispatch._diagonal_layout(n_qubits, (qubit,))

        info = cache.cache_info()
        assert info.maxsize == 512
        assert info.currsize <= 512
        assert info.currsize == 512
    finally:
        cache.cache_clear()
