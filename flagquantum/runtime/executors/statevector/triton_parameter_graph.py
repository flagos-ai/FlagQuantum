"""Explicit inference-only parameter streams for the local Triton executor."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import torch

from flagquantum.compute.local.pytorch import CUDAGraphReplay, capture_cuda_graph
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.simulation.statevector.triton_binding import (
    Slots,
    factor_evolution,
    matrix_binder,
    parameter_slots,
)
from flagquantum.simulation.statevector.triton_cost import (
    CudaLaunchCosts,
    cuda_ampere_factor_costs,
    cuda_wide_matrix_costs,
)


class CaptureDeclinedError(RuntimeError):
    """The CUDA runtime verified that ordinary execution can resume."""


class ParameterGraph:
    """Keep captured operands alive while the compute adapter orders graph launches."""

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

    def replay_scalars(self, values: tuple[float, ...]) -> torch.Tensor:
        """Upload a fresh CPU vector directly into the graph's fixed input."""
        if len(values) != len(self.slots):
            raise ValueError("Expected one value per captured parameter slot")
        # The automatic policy already excluded nested stream capture.
        host = torch.tensor(values, device="cpu", dtype=torch.float32)
        return self._capture.replay(upload=(self._buffer, host))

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
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Parameter replay cannot run inside another capture")
            return self._capture.replay(upload=(buf, values))


def parameter_graph_profile(device: torch.device, width: int) -> CudaLaunchCosts | None:
    """Use only measured factor schedules, preserving the Hopper width guard."""
    if not 22 <= width <= 27:
        return None
    profile = cuda_wide_matrix_costs(device, width) if width >= 25 else None
    if profile is None:
        profile = cuda_ampere_factor_costs(device, width)
    return profile if profile is not None and profile.full_factors else None


@lru_cache(maxsize=16)
def _warmup_stream(device: torch.device) -> torch.Stream:
    # The caching allocator reuses blocks on the originating stream. A new
    # warmup stream per circuit strands full-state buffers between captures.
    # Graph capture and replay still use their own private streams.
    return torch.cuda.Stream(device=device)


def short_matrix_program(program: CircuitIR) -> bool:
    return 1 <= program.n_wires <= 16 and 1 <= len(program.instructions) < 12


def _matrix_evolution(
    program: CircuitIR, target: torch.device
) -> Callable[[list[torch.Tensor]], torch.Tensor]:
    from flagquantum.simulation.statevector.triton_program import (
        evolve_matrix_program,
        prepare_small_matrix_aot,
    )

    wires = tuple(i.wires for i in program.instructions)
    names = tuple(i.name for i in program.instructions)
    apply = prepare_small_matrix_aot(wires, names, program.n_wires, target)
    if apply is None:
        raise ValueError("Short graph requires a complete precompiled matrix schedule")

    def evolve(matrices: list[torch.Tensor]) -> torch.Tensor:
        return evolve_matrix_program(
            tuple(matrices),
            qubits=wires,
            n_qubits=program.n_wires,
            device=str(target),
            gate_names=names,
            capturing=True,
            offline_matrices=apply,
        )

    return evolve


def prepare_parameter_graph(program: CircuitIR, device: str = "cuda") -> ParameterGraph:
    """Capture one compiled CUDA scalar circuit for repeated GPU parameter binding."""
    target = torch.device(device)
    short = short_matrix_program(program)
    if target.type != "cuda" or not (
        short
        or (22 <= program.n_wires <= 27 and 32 <= len(program.instructions) <= 1200)
    ):
        raise ValueError("Requires a short matrix or calibrated factor CUDA program")
    slots = parameter_slots(program)
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(target), torch.no_grad(), torch.inference_mode(False):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Cannot prepare a parameter graph inside another capture"
            )
        if (
            not short and parameter_graph_profile(target, program.n_wires) is None
        ) or torch.get_float32_matmul_precision() != "highest":
            raise ValueError(
                "Requires a calibrated factor profile and highest matmul precision"
            )
        buf = torch.tensor(
            [program.instructions[i].params[k] for i, k in slots],
            device=target,
            dtype=torch.float32,
        )
        bind = matrix_binder(program, slots, target)
        if short:
            evolve = _matrix_evolution(program, target)
        else:
            from flagquantum.simulation.statevector.triton_bound_layers import (
                layer_evolution,
            )

            evolve = layer_evolution(program, target) or factor_evolution(
                program, target
            )

        def execute() -> torch.Tensor:
            return evolve(bind(buf))

        warm = _warmup_stream(target)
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
