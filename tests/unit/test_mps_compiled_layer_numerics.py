import pytest
import torch

from flagquantum.core.ir import Instruction
from flagquantum.simulation.mps.compiled_layers import (
    apply_compiled_mps_one_site_bucket,
    apply_compiled_mps_two_site_bucket,
    apply_mps_one_site_bucket,
)
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.rank_local import (
    apply_one_mps_tensor,
    apply_rank_local_mps_instruction,
)

pytestmark = pytest.mark.unit


def _site(bit: int) -> torch.Tensor:
    tensor = torch.zeros((1, 1, 2, 1), dtype=torch.complex128)
    tensor[0, 0, bit, 0] = 1
    return tensor


def test_compiled_one_site_bucket_matches_independent_rank_local_steps() -> None:
    instructions = (
        Instruction("ry", (0,), params={"theta": 0.25}),
        Instruction("ry", (2,), params={"theta": -0.75}),
    )
    tensors = (_site(0), _site(1))

    actual = apply_compiled_mps_one_site_bucket(
        instructions,
        tensors,
        bsz=1,
        device="cpu",
        dtype=torch.complex128,
        compiled=False,
    )

    for instruction, tensor, output in zip(instructions, tensors, actual, strict=True):
        (expected,), split = apply_rank_local_mps_instruction(
            instruction,
            (tensor,),
            MPSConfig(),
            bsz=1,
            device="cpu",
            dtype=torch.complex128,
        )
        torch.testing.assert_close(output, expected)
        assert split is None


def test_mixed_one_site_bucket_matches_independent_rank_local_steps() -> None:
    instructions = (Instruction("x", (0,)), Instruction("h", (2,)))
    tensors = (_site(0), _site(1))

    actual = apply_mps_one_site_bucket(
        instructions,
        tensors,
        bsz=1,
        device="cpu",
        dtype=torch.complex128,
        compile_ry=True,
    )

    for instruction, tensor, output in zip(instructions, tensors, actual, strict=True):
        (expected,), _ = apply_rank_local_mps_instruction(
            instruction,
            (tensor,),
            MPSConfig(),
            bsz=1,
            device="cpu",
            dtype=torch.complex128,
        )
        torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_generic_prebuilt_one_site_bucket_matches_independent_contractions(
    dtype: torch.dtype,
) -> None:
    generator = torch.Generator().manual_seed(20261227)
    tensors = tuple(
        torch.randn((3, 3, 2, 4), dtype=dtype, generator=generator) for _ in range(4)
    )
    matrices = tuple(
        torch.randn((2, 2), dtype=dtype, generator=generator) for _ in range(4)
    )
    instructions = tuple(
        Instruction("prebuilt", (site,), matrix=matrix)
        for site, matrix in enumerate(matrices)
    )

    actual = apply_mps_one_site_bucket(
        instructions,
        tensors,
        bsz=3,
        device="cpu",
        dtype=dtype,
        compile_ry=False,
    )

    tolerance = 1e-5 if dtype == torch.complex64 else 1e-12
    for tensor, matrix, output in zip(tensors, matrices, actual, strict=True):
        torch.testing.assert_close(
            output,
            apply_one_mps_tensor(tensor, matrix),
            atol=tolerance,
            rtol=tolerance,
        )


def test_generic_one_site_bucket_supports_heterogeneous_tensor_shapes() -> None:
    generator = torch.Generator().manual_seed(20261229)
    tensors = (
        torch.randn((2, 1, 2, 3), dtype=torch.complex128, generator=generator),
        torch.randn((2, 4, 2, 2), dtype=torch.complex128, generator=generator),
    )
    matrices = tuple(
        torch.randn((2, 2), dtype=torch.complex128, generator=generator)
        for _ in tensors
    )
    instructions = tuple(
        Instruction("prebuilt", (site,), matrix=matrix)
        for site, matrix in enumerate(matrices)
    )

    actual = apply_mps_one_site_bucket(
        instructions,
        tensors,
        bsz=2,
        device="cpu",
        dtype=torch.complex128,
        compile_ry=False,
    )

    for tensor, matrix, output in zip(tensors, matrices, actual, strict=True):
        torch.testing.assert_close(
            output,
            apply_one_mps_tensor(tensor, matrix),
            atol=1e-12,
            rtol=1e-12,
        )


def test_generic_one_site_bucket_preserves_input_and_matrix_gradients() -> None:
    generator = torch.Generator().manual_seed(20261228)
    inputs = [
        torch.randn((2, 3, 2, 4), dtype=torch.complex128, generator=generator)
        for _ in range(3)
    ]
    raw_matrices = [
        torch.randn((2, 2), dtype=torch.complex128, generator=generator)
        for _ in range(3)
    ]
    actual_inputs = [tensor.clone().requires_grad_() for tensor in inputs]
    expected_inputs = [tensor.detach().clone().requires_grad_() for tensor in inputs]
    actual_matrices = [
        tensor.detach().clone().requires_grad_() for tensor in raw_matrices
    ]
    expected_matrices = [
        tensor.detach().clone().requires_grad_() for tensor in actual_matrices
    ]
    instructions = tuple(
        Instruction("prebuilt", (site,), matrix=matrix)
        for site, matrix in enumerate(actual_matrices)
    )
    cotangents = tuple(
        torch.randn(tensor.shape, dtype=torch.complex128, generator=generator)
        for tensor in inputs
    )

    actual = apply_mps_one_site_bucket(
        instructions,
        tuple(actual_inputs),
        bsz=2,
        device="cpu",
        dtype=torch.complex128,
        compile_ry=False,
    )
    expected = tuple(
        apply_one_mps_tensor(tensor, matrix)
        for tensor, matrix in zip(expected_inputs, expected_matrices, strict=True)
    )
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    actual_loss = sum(
        output.mul(weight).real.sum()
        for output, weight in zip(actual, cotangents, strict=True)
    )
    expected_loss = sum(
        output.mul(weight).real.sum()
        for output, weight in zip(expected, cotangents, strict=True)
    )
    actual_loss.backward()
    expected_loss.backward()

    for actual_input, expected_input in zip(
        actual_inputs, expected_inputs, strict=True
    ):
        assert actual_input.grad is not None
        assert bool(torch.isfinite(actual_input.grad).all())
        torch.testing.assert_close(
            actual_input.grad,
            expected_input.grad,
            atol=1e-12,
            rtol=1e-12,
        )
    for actual_matrix, expected_matrix in zip(
        actual_matrices, expected_matrices, strict=True
    ):
        assert actual_matrix.grad is not None
        assert bool(torch.isfinite(actual_matrix.grad).all())
        torch.testing.assert_close(
            actual_matrix.grad,
            expected_matrix.grad,
            atol=1e-12,
            rtol=1e-12,
        )


def test_compiled_two_site_bucket_matches_independent_rank_local_steps() -> None:
    instructions = (
        Instruction("rxx", (0, 1), params={"theta": 0.2}),
        Instruction("ryy", (2, 3), params={"theta": -0.4}),
    )
    lefts = (_site(0), _site(1))
    rights = (_site(0), _site(1))
    config = MPSConfig()

    actual = apply_compiled_mps_two_site_bucket(
        instructions,
        lefts,
        rights,
        config,
        bsz=1,
        device="cpu",
        dtype=torch.complex128,
        isolate_factorizations=False,
        svd_driver=None,
        compiled=False,
    )

    for instruction, left, right, output in zip(
        instructions, lefts, rights, actual, strict=True
    ):
        expected_tensors, expected_info = apply_rank_local_mps_instruction(
            instruction,
            (left, right),
            config,
            bsz=1,
            device="cpu",
            dtype=torch.complex128,
        )
        actual_state = torch.einsum("blsm,bmtr->blstr", output[0], output[1])
        expected_state = torch.einsum(
            "blsm,bmtr->blstr", expected_tensors[0], expected_tensors[1]
        )
        torch.testing.assert_close(actual_state, expected_state)
        assert output[2]["discarded_weight"] == expected_info["discarded_weight"]
