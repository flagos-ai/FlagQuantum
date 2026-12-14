"""Per-execution scratch for owned wide CPU states."""

from dataclasses import dataclass

import torch


@dataclass
class CPUStateWorkspace:
    """Keep buffers local to one execution window and its fixed state shape."""

    spare: torch.Tensor | None = None
    product: torch.Tensor | None = None

    @classmethod
    def for_program(
        cls, state: torch.Tensor, n_qubits: int
    ) -> "CPUStateWorkspace | None":
        if n_qubits >= 20 and state.device.type == "cpu":
            return cls()
        return None

    @staticmethod
    def accepts(*tensors: torch.Tensor) -> bool:
        if torch._C._are_functorch_transforms_active():
            return False
        return all(
            type(tensor) is torch.Tensor
            and not tensor.requires_grad
            and torch.autograd.forward_ad.unpack_dual(tensor).tangent is None  # type: ignore[no-untyped-call]
            for tensor in tensors
        )

    def scratch(self, state: torch.Tensor) -> torch.Tensor:
        if (
            self.spare is None
            or self.spare.shape != state.shape
            or self.spare.dtype != state.dtype
        ):
            self.spare = torch.empty_like(state)
        return self.spare

    def take_output(self, state: torch.Tensor) -> torch.Tensor:
        result = self.scratch(state)
        self.spare = state
        return result

    def apply_dense(
        self, state: torch.Tensor, matrix: torch.Tensor, perm: tuple[int, ...]
    ) -> torch.Tensor:
        """Pack into scratch and scatter the product back into the owned state."""
        batch = state.shape[0]
        layout = state.view((batch,) + (2,) * (len(perm) - 1)).permute(perm)
        packed = self.scratch(state).view(layout.shape)
        packed.copy_(layout)
        if (
            self.product is None
            or self.product.shape != state.shape
            or self.product.dtype != state.dtype
        ):
            self.product = torch.empty_like(state)
        shape = (batch, matrix.shape[-1], -1)
        torch.bmm(matrix, packed.view(shape), out=self.product.view(shape))
        layout.copy_(self.product.view(layout.shape))
        return state
