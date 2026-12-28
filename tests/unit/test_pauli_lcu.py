"""Conditioned Pauli exponentials preserve complex scale and relative phase."""

import pytest
import torch

from flagquantum.simulation.numerics.pauli_lcu import pauli_exponential
from flagquantum.simulation.numerics.postselection import project_dense
from flagquantum.simulation.pauli import normalized_pauli_basis, pauli_words

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("word", ["III", "XYZ", "IZY"])
@pytest.mark.parametrize("z", [0j, -0.7 + 0.32j, 0.22j])
def test_zero_block_is_scaled_exponential(word, z):
    value = torch.tensor(z, dtype=torch.complex128)
    block = pauli_exponential(word, value)
    inputs = torch.eye(8, dtype=value.dtype)
    pauli = normalized_pauli_basis(3, dtype=value.dtype, device="cpu")[
        pauli_words(3).index(word)
    ] * (8**0.5)
    ref = torch.linalg.matrix_exp(value * pauli).T
    for network in (True, False):
        branch, p = project_dense(inputs, block.circuit, network=network)
        assert (p <= 1 + 1e-12).all()
        torch.testing.assert_close(
            branch * p.sqrt()[:, None] * block.log_scale.exp(), ref, rtol=0, atol=2e-12
        )
