"""Opt-in lower-triangle storage for static CUDA mixed-state inference."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.simulation.density_matrix.dispatch import _packed_density_launcher

from .replay import _freeze, _validate_static


@dataclass(frozen=True)
class PackedDensity:
    """Row-major lower triangle with a real diagonal. Treat storage as read-only."""

    storage: torch.Tensor
    n_qubits: int

    def diagonal(self) -> torch.Tensor:
        """Return the real probabilities without a dense allocation."""
        index = torch.arange(1 << self.n_qubits, device=self.storage.device)
        return self.storage[index * (index + 3) // 2].real

    def rows(self, start: int, stop: int) -> torch.Tensor:
        """Read a half-open row range with shape (stop-start, 2**n_qubits)."""
        dim = 1 << self.n_qubits
        if not 0 <= start <= stop <= dim:
            raise ValueError("invalid packed density row range")
        r = torch.arange(start, stop, device=self.storage.device)[:, None]
        c = torch.arange(dim, device=self.storage.device)[None, :]
        high = torch.maximum(r, c)
        index = high * (high + 1) // 2 + torch.minimum(r, c)
        values = self.storage[index]
        return torch.where(r < c, values.conj(), values)

    def to_dense(self, *, return_cpu: bool = False) -> torch.Tensor:
        """Expand in bounded row tiles, optionally allocating the full output on CPU."""
        dim = 1 << self.n_qubits
        result = self.storage.new_empty(
            (1, dim, dim), device="cpu" if return_cpu else self.storage.device
        )
        return self._expand_into(result)

    def copy_to_cpu(self, out: torch.Tensor) -> torch.Tensor:
        """Overwrite a reusable contiguous host buffer, returning it ready to read."""
        dim = 1 << self.n_qubits
        if (
            out.device.type != "cpu"
            or out.shape != (1, dim, dim)
            or out.dtype != self.storage.dtype
            or not out.is_contiguous()
            or out.requires_grad
            or out.is_conj()
            or out.is_neg()
            or (
                self.storage.device.type == "cpu"
                and out.untyped_storage().data_ptr()
                == self.storage.untyped_storage().data_ptr()
            )
        ):
            raise ValueError(
                "expected a separate contiguous CPU buffer matching the dense output"
            )
        return self._expand_into(out)

    def _expand_into(self, result: torch.Tensor) -> torch.Tensor:
        dim = 1 << self.n_qubits
        for i in range(0, dim, 64):
            result[0, i : i + 64].copy_(self.rows(i, min(dim, i + 64)))
        return result


_LocalStep = tuple[tuple[int, ...], torch.Tensor, int | None]


def _packed_program(steps: list[_LocalStep], n: int) -> list[_LocalStep]:
    """Compose adjacent local maps without crossing a distributed exchange."""
    from .monomial import compile_tables

    result: list[_LocalStep] = []
    i = 0
    while i < len(steps):
        wires, ops, bit = steps[i]
        end = i + 1
        if len(wires) == 1:
            while end < len(steps) and steps[end][0] == wires:
                nxt = steps[end][1]
                if len(ops) * len(nxt) > 4:
                    break
                ops = (nxt[:, None] @ ops[None, :]).reshape(-1, 2, 2).contiguous()
                end += 1
        elif len(wires) == 2 and len(ops) == 1:
            while (
                end < len(steps) and len(steps[end][0]) == 2 and len(steps[end][1]) == 1
            ):
                end += 1
            if end - i >= 2:
                tables = compile_tables([(w, m[0]) for w, m, _ in steps[i:end]], n)
                if tables and tables[0][0] == "diagonal":
                    table = tables[0][1]
                    ops = torch.complex(table[1], table[2])
                else:
                    result.extend(steps[i:end])
                    i = end
                    continue
        result.append((wires, ops, bit))
        i = end
    return result


def packed_density_from_ir(
    ir: CircuitIR, *, device: torch.device | str = "cuda", fuse: bool = True
) -> PackedDensity:
    """Evolve one static complex64 or complex128 circuit directly in lower-triangle storage."""
    target, _, _ = _validate_static(ir, device, 1, (), allow_double=True)
    if not 1 <= ir.n_wires <= 17 or any(
        len(i.wires) not in (1, 2)
        or len(set(i.wires)) != len(i.wires)
        or min(i.wires) < 0
        or max(i.wires) >= ir.n_wires
        for i in ir
    ):
        raise ValueError(
            "packed density supports 1 to 17 wires and one- or two-wire operations"
        )
    launch = _packed_density_launcher(dtype=ir.dtype)
    if launch is None:
        raise RuntimeError("packed density requires the CUDA Triton kernel")
    with torch.get_device_module(target).device(target):
        steps: list[_LocalStep] = []
        for entry in _freeze(ir, target, 1, {}):
            assert isinstance(entry, tuple)
            _, wires, gates = entry
            width = 1 << len(wires)
            if len(gates) > (4 if width == 2 else 2):
                raise ValueError("packed density Kraus term limit exceeded")
            steps.append(
                (wires, torch.stack([m.reshape(width, width) for m in gates]), None)
            )
        if fuse and ir.dtype == "complex128":
            steps = _packed_program(steps, ir.n_wires)
        dim = 1 << ir.n_wires
        data = torch.zeros(
            dim * (dim + 1) // 2,
            device=target,
            dtype=torch.complex128 if ir.dtype == "complex128" else torch.complex64,
        )
        data[0].fill_(1)
        for wires, ops, _ in steps:
            if ops.ndim == 1:
                launch(data, ops, wires, ir.n_wires, diagonal=True)
            else:
                launch(data, ops, wires, ir.n_wires)
        return PackedDensity(data, ir.n_wires)
