"""Prepared exact readout of many unsigned Pauli strings on one Clifford IR."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from flagquantum.core.ir import CircuitIR, ensure_circuit_ir
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.stabilizer.engine import (
    PauliReadout,
    _clifford_instructions,
)

from . import _packed

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np

    from flagquantum.simulation.kernels.pauli_batch import CudaPauliBatch


class PauliBatch:
    """Validate and translate once, then reuse the plan for independent batches.

    Pass a CircuitIR and either "cpu" or "cuda" (current CUDA device). The CPU
    path requires NumPy. CUDA additionally requires CuPy and never falls back
    to CPU. The plan snapshots the program at construction.
    """

    def __init__(self, program: CircuitIR, *, device: str = "cpu") -> None:
        ir = ensure_circuit_ir(program)
        self._width = ir.n_wires
        self._steps = _clifford_instructions(ir)
        self._cuda: CudaPauliBatch | None = None
        if device not in ("cpu", "cuda"):
            raise ValidationError("PauliBatch device must be 'cpu' or 'cuda'")
        try:
            import numpy as np
        except ImportError as exc:
            raise CapabilityError("Batch Pauli readout requires NumPy") from exc
        if device == "cuda":
            try:
                import cupy as cp
            except ImportError as exc:
                raise CapabilityError("CUDA batch Pauli readout requires CuPy") from exc
            from flagquantum.simulation.kernels.pauli_batch import CudaPauliBatch

            if self._width >= 2**31 or len(self._steps) >= 2**31:
                raise CapabilityError("CUDA Pauli dimensions must fit signed int32")
            offsets = {name: 16 * i for i, name in enumerate(_packed.TABLES)}
            instructions = np.asarray(
                [(w[0], w[-1], offsets[g]) for g, w in reversed(self._steps)],
                dtype=np.uint32,
            ).reshape(-1, 3)
            self._cuda = CudaPauliBatch(
                instructions,
                b"".join(_packed.TABLES.values()),
                cp.cuda.runtime.getDevice(),
            )

    def readout(self, labels: Sequence[str]) -> tuple[PauliReadout, ...]:
        """Return letters, phase and zero-state expectation in input order.

        Each label uses uppercase I, X, Y and Z, with qubit zero first. Repeated
        labels are allowed and an empty batch returns an empty tuple.
        """

        if isinstance(labels, (str, bytes)):
            raise ValidationError("Expected a sequence of Pauli strings")
        rows = tuple(labels)
        if not rows:
            return ()
        if self._cuda is not None and len(rows) >= 2**31:
            raise CapabilityError("CUDA Pauli batch size must fit signed int32")
        for i, row in enumerate(rows):
            if (
                not isinstance(row, str)
                or len(row) != self._width
                or not re.fullmatch("[IXYZ]+", row)
            ):
                raise ValidationError(
                    f"Pauli row {i} requires {self._width} letters from IXYZ"
                )
        codes = _packed.encode(rows, self._width)
        if self._cuda is None:
            result, signs = _packed.propagate(self._steps, codes)
        else:
            result, signs = self._cuda.apply(codes)
        return tuple(
            PauliReadout(
                letters=letters,
                phase=2 * sign,
                expectation=0 if "X" in letters or "Y" in letters else 1 - 2 * sign,
            )
            for letters, sign in zip(
                _packed.decode(result), signs.tolist(), strict=True
            )
        )

    def readout_codes(
        self, rows: np.ndarray | cp.ndarray
    ) -> (
        tuple[np.ndarray, np.ndarray, np.ndarray]
        | tuple[cp.ndarray, cp.ndarray, cp.ndarray]
    ):
        """Read a uint8 (batch, qubits) array with I=0, X=1, Z=2 and Y=3.

        Return output codes, powers of i and signed expectations on the input
        device. Use NumPy for CPU and CuPy for CUDA. Inputs are never modified.
        CUDA validation synchronizes a scalar maximum before the kernel launch.
        """

        import numpy as np

        if self._cuda is not None:
            try:
                return self._cuda.readout_codes(rows, self._width)
            except ValueError as error:
                raise ValidationError(str(error)) from error
        if (
            not isinstance(rows, np.ndarray)
            or rows.ndim != 2
            or rows.shape[1] != self._width
        ):
            raise ValidationError("Expected a NumPy array shaped (batch, wires)")
        if rows.dtype != np.uint8 or (rows.size and rows.max() > 3):
            raise ValidationError("Expected uint8 codes in 0..3")
        if not len(rows):
            return rows.copy(), np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.int8)
        data, signs = _packed.propagate(self._steps, rows.T)
        phases = signs << 1
        diagonal = (data & 1).max(axis=0) == 0
        values = diagonal.astype(np.int8) * (1 - phases.astype(np.int8))
        return data.T, phases, values
