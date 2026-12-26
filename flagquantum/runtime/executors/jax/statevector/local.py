"""Local plan execution with JAX evolution and Torch matrix gradients."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, cast

import torch
from torch.autograd.function import once_differentiable

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.errors import CapabilityError
from flagquantum.simulation.gate_matrix import gate_matrix
from flagquantum.simulation.statevector.jax.matrix_program import evolve_matrix_program


def require_jax_device(device: str) -> Any:
    """Resolve JAX's GPU platform without silently selecting another device."""
    try:
        import jax

        family, _, index = device.partition(":")
        if family not in {"auto", "cpu", "cuda"} or (index and (not index.isdecimal())):
            raise ValueError("expected cpu, cuda, or a nonnegative device index")
        devices = (
            jax.devices("gpu") if family == "cuda" else jax.local_devices(backend="cpu")
        )
        ordinal = int(index or 0)
        if ordinal >= len(devices):
            raise ValueError(
                f"device index {ordinal} is outside the {len(devices)} visible devices"
            )
        selected = devices[ordinal]
        if (
            family == "cuda"
            and "cuda" not in str(selected.client.platform_version).lower()
        ):
            raise RuntimeError("requested CUDA but JAX has a different GPU runtime")
        return selected
    except (ImportError, RuntimeError, IndexError, ValueError) as exc:
        raise CapabilityError(f"JAX device {device!r} is unavailable: {exc}") from exc


class _MatrixProgram(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, evaluate: Any, device: Any, *parts: torch.Tensor
    ) -> torch.Tensor:
        import jax
        import jax.numpy as jnp

        values = tuple(
            jax.device_put(jax.dlpack.from_dlpack(p.detach()), device) for p in parts
        )
        ctx.evaluate = evaluate
        value, ctx.pullback = jax.vjp(evaluate, values)
        if value.device != device:
            raise CapabilityError(
                f"JAX statevector returned data on {value.device} instead of {device}"
            )
        ctx.devices = tuple(p.device for p in parts)
        ctx.jax_device = device
        ctx.enable_x64 = value.dtype == jnp.float64
        output_device = parts[0].device if parts else torch.device("cpu")
        output = torch.utils.dlpack.from_dlpack(value)
        ctx.save_for_forward(*parts)
        return output if output.device == output_device else output.to(output_device)

    @staticmethod
    def jvp(ctx: Any, evaluate_t: Any, device_t: Any, *parts_t: Any) -> torch.Tensor:
        import jax
        import jax.numpy as jnp

        with jax.enable_x64(ctx.enable_x64), jax.default_device(ctx.jax_device):
            values = tuple(
                jax.device_put(jax.dlpack.from_dlpack(p.detach()), ctx.jax_device)
                for p in ctx.saved_tensors
            )
            tangents = tuple(
                (
                    jax.device_put(
                        jax.dlpack.from_dlpack(t.detach().contiguous()),
                        ctx.jax_device,
                    )
                    if t is not None
                    else jnp.zeros_like(value)
                )
                for value, t in zip(values, parts_t, strict=True)
            )
            _, value_tangent = jax.jvp(ctx.evaluate, (values,), (tangents,))
        output = torch.utils.dlpack.from_dlpack(value_tangent)
        output_device = ctx.devices[0] if ctx.devices else torch.device("cpu")
        return output if output.device == output_device else output.to(output_device)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, upstream: torch.Tensor) -> tuple[Any, ...]:
        import jax

        with jax.enable_x64(ctx.enable_x64):
            cotangent = jax.device_put(
                jax.dlpack.from_dlpack(upstream.detach().contiguous()), ctx.jax_device
            )
            gradients = ctx.pullback(cotangent)[0]
        return (
            None,
            None,
            *(
                torch.utils.dlpack.from_dlpack(g).to(d)
                for g, d in zip(gradients, ctx.devices, strict=True)
            ),
        )


def execute_local_jax(
    program: CircuitIR, *, device: str, precision: str
) -> torch.Tensor:
    """Run one unbatched matrix program, preserving gradients of gate construction."""
    import jax
    import jax.numpy as jnp

    selected = require_jax_device(device)
    tensor_device = "cpu" if selected.platform == "cpu" else device
    dtype = getattr(torch, precision)
    matrices = tuple(
        gate_matrix(item, bsz=1, device=tensor_device, dtype=dtype).reshape(
            2 ** len(item.wires), -1
        )
        for item in program.instructions
    )
    with jax.enable_x64(precision == "complex128"), jax.default_device(selected):
        evaluate = jax.jit(
            partial(
                evolve_matrix_program,
                qubits=tuple(tuple(item.wires) for item in program.instructions),
                n_qubits=program.n_wires,
                dtype=getattr(jnp, precision),
            )
        )
        parts = cast(Callable[..., torch.Tensor], _MatrixProgram.apply)(
            evaluate, selected, *(torch.view_as_real(m.contiguous()) for m in matrices)
        )
    return torch.view_as_complex(parts.contiguous()).reshape(1, -1).to(tensor_device)
