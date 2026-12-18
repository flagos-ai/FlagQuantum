"""Real symmetric diagonalization for the two-qubit Weyl decomposition."""

import math
from collections.abc import Sequence

Matrix = list[list[complex]]
RealMatrix = list[list[float]]
_M2_ATOL = 1.0e-13


def _eigenvalues(matrix: Matrix, vectors: RealMatrix) -> list[complex]:
    return [
        sum(
            vectors[row][column] * matrix[row][item] * vectors[item][column]
            for row in range(4)
            for item in range(4)
        )
        for column in range(4)
    ]


def _reconstruct(vectors: RealMatrix, diagonal: Sequence[complex]) -> Matrix:
    return [
        [
            sum(
                vectors[row][column] * diagonal[column] * vectors[item][column]
                for column in range(4)
            )
            for item in range(4)
        ]
        for row in range(4)
    ]


def _jacobi_eigh(matrix: RealMatrix) -> tuple[list[float], RealMatrix]:
    """Eigen-decomposition of a real symmetric 4x4 matrix, ascending.

    Cyclic Jacobi rotations: deterministic, no LAPACK, so the result does not
    depend on which BLAS is installed. Returns the eigenvalues and the
    eigenvectors *by column*, so ``vectors[row][column]`` is one entry.
    """

    size = len(matrix)
    work = [list(row) for row in matrix]
    vectors = [
        [1.0 if row == column else 0.0 for column in range(size)] for row in range(size)
    ]
    for _ in range(60):
        off_diagonal = sum(
            work[row][column] ** 2
            for row in range(size)
            for column in range(row + 1, size)
        )
        # This is a squared norm: 1e-16 would permit entries near 1e-8,
        # well above the subsequent M2 reconstruction tolerance. Leave room
        # for reconstruction roundoff without loosening that acceptance gate.
        if off_diagonal <= (_M2_ATOL * 0.01) ** 2:
            break
        for row in range(size - 1):
            for column in range(row + 1, size):
                entry = work[row][column]
                if abs(entry) < 1e-300:
                    continue
                theta = (work[column][column] - work[row][row]) / (2.0 * entry)
                tangent = math.copysign(1.0, theta) / (
                    abs(theta) + math.sqrt(theta * theta + 1.0)
                )
                cosine = 1.0 / math.sqrt(tangent * tangent + 1.0)
                sine = tangent * cosine
                for item in range(size):
                    if item in (row, column):
                        continue
                    left, right = work[item][row], work[item][column]
                    work[item][row] = cosine * left - sine * right
                    work[item][column] = sine * left + cosine * right
                for item in range(size):
                    if item in (row, column):
                        continue
                    left, right = work[row][item], work[column][item]
                    work[row][item] = cosine * left - sine * right
                    work[column][item] = sine * left + cosine * right
                diagonal_row, diagonal_column = work[row][row], work[column][column]
                work[row][row] = diagonal_row - tangent * entry
                work[column][column] = diagonal_column + tangent * entry
                work[row][column] = work[column][row] = 0.0
                for item in range(size):
                    left, right = vectors[item][row], vectors[item][column]
                    vectors[item][row] = cosine * left - sine * right
                    vectors[item][column] = sine * left + cosine * right
    order = sorted(range(size), key=lambda index: work[index][index])
    values = [work[index][index] for index in order]
    return values, [[vectors[row][index] for index in order] for row in range(size)]
