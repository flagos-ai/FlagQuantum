"""Binary auxiliary index followed by row and column registers, MSB first."""

from __future__ import annotations

import torch

from flagquantum.core.operators.product_formula import ordered_pauli_steps
from flagquantum.simulation.numerics.pauli_lcu import ProjectedBlock, pauli_exponential
from flagquantum.simulation.pauli import normalized_pauli_basis, pauli_words

from .evolution import Problem
from .generator import Operator


def _expand(matrix: Operator) -> dict[str, torch.Tensor]:
    """Factor the Pauli transform into one 4-by-4 transform per qubit."""
    if not isinstance(matrix, torch.Tensor):
        # PauliSum masks address amplitude bits from the least significant end.
        sparse: dict[str, torch.Tensor] = {}
        for term in matrix.terms:
            word = "".join(
                "IXZY"[((term.mask >> bit) & 1) + 2 * (bit in term.signs)]
                for bit in reversed(range(matrix.n_qubits))
            )
            c = torch.as_tensor(
                term.coefficient, dtype=matrix.dtype, device=matrix.device
            )
            sparse[word] = sparse.get(word, 0) + c
        return sparse
    width = matrix.shape[0].bit_length() - 1
    basis = torch.stack(
        normalized_pauli_basis(1, dtype=matrix.dtype, device=matrix.device)
    )
    transform = basis.conj().reshape(4, 4) / (2**0.5)
    axes = [axis for i in range(width) for axis in (i, i + width)]
    values = matrix.reshape((2,) * (2 * width)).permute(axes).reshape((4,) * width)
    for _ in range(width):
        values = torch.tensordot(values, transform, dims=([0], [1]))
    flat = values.flatten()
    words = pauli_words(width)
    # Retain a vanishing coefficient when its derivative can be nonzero.
    indices = (
        range(flat.numel()) if flat.requires_grad else flat.nonzero().flatten().tolist()
    )
    return {words[i]: flat[i] for i in indices}


def terms(problem: Problem) -> dict[str, torch.Tensor]:
    """Expand small factors separately without constructing the full generator."""
    generator = problem.generator()
    count = problem.auxiliary_count
    k = (count - 1).bit_length()
    n = problem.initial.size(-1).bit_length() - 1
    pad = 1 << k
    base = problem.initial
    damping = torch.diag(torch.nn.functional.pad(-generator.decay, (0, pad - count)))
    result = {w + "I" * (2 * n): c for w, c in _expand(damping).items()}

    def add(word: str, value: torch.Tensor) -> None:
        result[word] = result.get(word, 0) + value

    h = problem.hamiltonian
    for w, c in _expand(h).items():
        add("I" * k + w + "I" * n, -1j * c)
        add("I" * (k + n) + w, 1j * c * (-1) ** w.count("Y"))
    for group in generator.groups:
        parent, child = group.parent, group.child
        upper = base.new_zeros((pad, pad)).index_put(
            (parent, child), group.up.flatten()
        )
        left = upper.index_put((child, parent), group.left.flatten())
        right = (-upper).index_put((child, parent), group.right.flatten())
        coupling = _expand(group.operator)
        for action, is_right in ((left, False), (right, True)):
            for label, weight in _expand(action).items():
                for w, c in coupling.items():
                    if is_right:
                        add(label + "I" * n + w, weight * c * (-1) ** w.count("Y"))
                    else:
                        add(label + w + "I" * n, weight * c)
    return {
        w: result[w]
        for w in sorted(result)
        if result[w].requires_grad or result[w].item() != 0
    }


def compile_interval(
    words: dict[str, torch.Tensor], dt: float
) -> tuple[ProjectedBlock, ...]:
    """Reuse the compiler's symmetric product ordering and mirror identical blocks."""
    pieces = tuple(words.items())
    cache: dict[int, ProjectedBlock] = {}
    blocks = []
    for index, step in ordered_pauli_steps(len(pieces), dt, 2, 1):
        if index not in cache:
            word, value = pieces[index]
            cache[index] = pauli_exponential(word, value * step)
        blocks.append(cache[index])
    return tuple(blocks)
