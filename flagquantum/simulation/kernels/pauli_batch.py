"""Optional CuPy kernel for independent Clifford walks on one CUDA device."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np

# One thread owns an observable throughout the reverse walk. Adjacent threads
# access the same qubit of different observables. Small registers fit in shared
# memory. Wide ones use the same qubit-major layout in global memory.
_SOURCE = r"""
extern "C" __global__ void propagate(
    unsigned char *data, unsigned char *signs, const unsigned int *steps,
    const unsigned char *table, int gates, int width, int count, int shared) {
    extern __shared__ unsigned char tile[];
    const int lane = threadIdx.x;
    const int row = blockIdx.x * blockDim.x + lane;
    if (row >= count) return;
    const long long stride = shared ? blockDim.x : count;
    unsigned char *state = shared ? tile + lane : data + row;
    if (shared)
        for (int q = 0; q < width; ++q)
            state[q * stride] = data[(long long)q * count + row];
    unsigned int sign = 0;
    for (int g = 0; g < gates; ++g) {
        const unsigned int *op = steps + 3LL * g;
        const long long a = op[0] * stride;
        const long long b = op[1] * stride;
        const unsigned int input = state[a] | (state[b] << 2);
        const unsigned int value = table[op[2] + (input & 15)];
        // Single-wire steps alias a and b. Write the first output last.
        state[b] = (value >> 2) & 3;
        state[a] = value & 3;
        sign ^= value >> 4;
    }
    signs[row] = sign;
    if (shared)
        for (int q = 0; q < width; ++q)
            data[(long long)q * count + row] = state[q * stride];
}
"""


class CudaPauliBatch:
    """Keep gate data on the selected device across synchronous readouts."""

    def __init__(self, instructions: np.ndarray, tables: bytes, device: int) -> None:
        import cupy as cp
        import numpy as np

        if (
            instructions.ndim != 2
            or instructions.shape[1] != 3
            or instructions.dtype != np.uint32
            or len(instructions) >= 2**31
            or not instructions.flags.c_contiguous
        ):
            raise ValueError("Invalid CUDA Clifford instruction layout")
        if len(instructions) and int(instructions[:, 2].max()) + 16 > len(tables):
            raise ValueError("Invalid CUDA Clifford table offset")
        self._min_width = int(instructions[:, :2].max()) + 1 if len(instructions) else 1
        self._device = cp.cuda.Device(device)
        with self._device:
            self._steps = cp.asarray(instructions)
            self._tables = cp.asarray(bytearray(tables), dtype=cp.uint8)
            self._kernel = cp.RawKernel(_SOURCE, "propagate")
            self._kernel.compile()
            cp.cuda.get_current_stream().synchronize()

    def _launch(self, data: cp.ndarray) -> cp.ndarray:
        import cupy as cp
        import numpy as np

        width, count = data.shape
        if not self._min_width <= width < 2**31 or count >= 2**31:
            raise ValueError("Invalid CUDA Clifford register dimensions")
        if data.dtype != cp.uint8 or not data.flags.c_contiguous:
            raise ValueError("Expected a contiguous uint8 CUDA register")
        threads = 64
        shared = width * threads <= 48 * 1024
        signs = cp.empty(count, dtype=cp.uint8)
        if count:
            self._kernel(
                ((count + threads - 1) // threads,),
                (threads,),
                (
                    data,
                    signs,
                    self._steps,
                    self._tables,
                    np.int32(len(self._steps)),
                    np.int32(width),
                    np.int32(count),
                    np.int32(shared),
                ),
                shared_mem=width * threads if shared else 0,
            )
        return signs

    def apply(self, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Transpose on device to avoid a strided copy on the host."""

        import cupy as cp

        with self._device:
            data = cp.ascontiguousarray(cp.asarray(codes.T).T)
            signs = self._launch(data)
            return cp.ascontiguousarray(data.T).get().T, signs.get()

    def readout_codes(
        self, rows: cp.ndarray, width: int
    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Return unsigned codes, i powers and signed expectations on device."""

        import cupy as cp

        if not isinstance(rows, cp.ndarray) or rows.device.id != self._device.id:
            raise ValueError("Expected a CuPy array on the prepared CUDA device")
        with self._device:
            if rows.ndim != 2 or rows.shape[1] != width or rows.dtype != cp.uint8:
                raise ValueError("Expected a uint8 array shaped (batch, wires)")
            if len(rows) >= 2**31 or (rows.size and int(rows.max()) > 3):
                raise ValueError("Expected fewer than 2**31 rows and codes in 0..3")
            data = rows.T.copy(order="C")
            phases = self._launch(data) << 1
            if not len(rows):
                return data.T, phases, cp.empty(0, dtype=cp.int8)
            diagonal = (data & 1).max(axis=0) == 0
            values = diagonal.astype(cp.int8) * (1 - phases.astype(cp.int8))
            return data.T, phases, values
