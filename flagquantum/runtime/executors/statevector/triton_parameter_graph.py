"""Explicit inference-only parameter streams for the local Triton executor."""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock

import torch

from flagquantum.compute.local.pytorch import CUDAGraphReplay, capture_cuda_graph
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.simulation.statevector.triton_binding import (
    Slots,
    factor_evolution,
    matrix_binder,
    parameter_slots,
)
from flagquantum.simulation.statevector.triton_cost import cuda_wide_matrix_costs


class CaptureDeclinedError(RuntimeError):
    """The CUDA runtime verified that ordinary execution can resume."""


class ParameterGraph:
    """Serialize writes and graph launches on a private stream, returning owned outputs."""

    def __init__(
        self,
        slots: Slots,
        buffer: torch.Tensor,
        capture: CUDAGraphReplay,
        execute: Callable[[], torch.Tensor],
    ) -> None:
        self.slots = slots
        self._buffer = buffer
        self._capture = capture
        # Captured kernels hold raw addresses of constants owned by the closure.
        self._execute = execute
        self._lock = Lock()

    @torch.no_grad()
    def replay(self, values: torch.Tensor) -> torch.Tensor:
        buf = self._buffer
        if (
            values.device != buf.device
            or values.dtype != buf.dtype
            or values.shape != buf.shape
            or values.requires_grad
            or values.layout != torch.strided
        ):
            raise ValueError(
                "Expected a non-gradient float32 vector matching the captured slots and device"
            )
        with torch.cuda.device(buf.device):
            caller = torch.cuda.current_stream(buf.device)
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Parameter replay cannot run inside another capture")
            stream = self._capture.stream
            with self._lock:
                stream.wait_stream(caller)
                with torch.cuda.stream(stream):
                    buf.copy_(values)
                    values.record_stream(stream)
                return self._capture.replay()


def prepare_parameter_graph(program: CircuitIR, device: str = "cuda") -> ParameterGraph:
    """Capture one compiled H800 scalar circuit for repeated GPU parameter binding."""
    target = torch.device(device)
    if (
        target.type != "cuda"
        or not 25 <= program.n_wires <= 27
        or not 32 <= len(program.instructions) <= 1200
    ):
        raise ValueError(
            "Requires a 25–27 qubit CUDA program with 32–1200 instructions"
        )
    slots = parameter_slots(program)
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(target), torch.no_grad(), torch.inference_mode(False):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Cannot prepare a parameter graph inside another capture"
            )
        profile = cuda_wide_matrix_costs(target, program.n_wires)
        if (
            profile is None
            or not profile.full_factors
            or torch.get_float32_matmul_precision() != "highest"
        ):
            raise ValueError(
                "Requires the H800 factor profile and highest matmul precision"
            )
        from flagquantum.simulation.statevector.triton_bound_layers import (
            layer_evolution,
        )

        buf = torch.tensor(
            [program.instructions[i].params[k] for i, k in slots],
            device=target,
            dtype=torch.float32,
        )
        bind = matrix_binder(program, slots, target)
        evolve = layer_evolution(program, target) or factor_evolution(program, target)

        def execute() -> torch.Tensor:
            return evolve(bind(buf))

        warm = torch.cuda.Stream(device=target)
        warm.wait_stream(torch.cuda.current_stream(target))
        with torch.cuda.stream(warm):
            execute()
        warm.synchronize()
        capture = capture_cuda_graph(target, (buf,), execute, warmed=True)
        if capture is None:
            raise CaptureDeclinedError(
                "CUDA graph capture declined the compiled program"
            )
        return ParameterGraph(slots, buf, capture, execute)
