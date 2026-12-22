"""Shape-only normalization and PyTorch scalar promotion for planning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .models import TensorNetworkNode
from .path_search import _DryRunTensor, _label_dims, _SearchNode


@dataclass(frozen=True)
class _MetadataNode(_SearchNode):
    metadata: Mapping[str, Any] | None = None


# PyTorch 2.14.1 dtype promotion for a mixed rank-0 / rank>=1 multiplication.
# The rank-0 operand is treated like a wrapped scalar, so the table is indexed
# by ``[scalar_dtype][tensor_dtype]`` and is commutative in the two operands
# once their ranks are fixed. ``-1`` records the CPU kernel's missing
# ``BComplex32`` multiplication (bfloat16 mixed with a complex operand). Rank-0
# times rank-0 uses ``torch.promote_types`` directly and needs no table.
_MIXED_DTYPE_NAMES = (
    "bool",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex32",
    "complex64",
    "complex128",
)
_MIXED_PROMOTION_ROWS = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # bool
    (1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # uint8
    (2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # int8
    (3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # int16
    (4, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # int32
    (5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # int64
    (6, 6, 6, 6, 6, 6, 6, 7, 8, 9, 10, 11, 12),  # float16
    (7, 7, 7, 7, 7, 7, 6, 7, 8, 9, 10, 11, 12),  # bfloat16
    (8, 8, 8, 8, 8, 8, 6, 7, 8, 9, 10, 11, 12),  # float32
    (9, 9, 9, 9, 9, 9, 6, 7, 8, 9, 10, 11, 12),  # float64
    (10, 10, 10, 10, 10, 10, 10, -1, 11, 12, 10, 11, 12),  # complex32
    (11, 11, 11, 11, 11, 11, 10, -1, 11, 12, 10, 11, 12),  # complex64
    (12, 12, 12, 12, 12, 12, 10, -1, 11, 12, 10, 11, 12),  # complex128
)
_MIXED_DTYPES: tuple[torch.dtype, ...] = tuple(
    getattr(torch, name) for name in _MIXED_DTYPE_NAMES if hasattr(torch, name)
)
_MIXED_DTYPE_INDEX = {dtype: index for index, dtype in enumerate(_MIXED_DTYPES)}


def _mul_dtype(
    left_dtype: torch.dtype,
    left_rank: int,
    right_dtype: torch.dtype,
    right_rank: int,
) -> torch.dtype:
    """Return the dtype of a metadata multiplication without allocating."""

    if left_rank == 0 and right_rank == 0:
        return torch.promote_types(left_dtype, right_dtype)
    if left_rank > 0 and right_rank == 0:
        scalar_dtype, tensor_dtype = right_dtype, left_dtype
    elif left_rank == 0 and right_rank > 0:
        scalar_dtype, tensor_dtype = left_dtype, right_dtype
    else:
        raise ValueError(
            "metadata canonicalization only multiplies scalar operands "
            "against scalars or non-scalar tensors"
        )
    scalar_index = _MIXED_DTYPE_INDEX.get(scalar_dtype)
    tensor_index = _MIXED_DTYPE_INDEX.get(tensor_dtype)
    if scalar_index is None or tensor_index is None:
        return torch.promote_types(scalar_dtype, tensor_dtype)
    result_index = _MIXED_PROMOTION_ROWS[scalar_index][tensor_index]
    if result_index < 0:
        # Before bcomplex32 was introduced, this pair promoted to complex64.
        if not hasattr(torch, "bcomplex32"):
            return torch.complex64
        raise NotImplementedError("\"mul_cpu\" not implemented for 'BComplex32'")
    return _MIXED_DTYPES[result_index]


def _metadata_tensor(tensor: Any) -> _DryRunTensor:
    """Read only shape, dtype, and device metadata from a tensor-like object."""

    return _DryRunTensor(
        shape=tuple(int(dimension) for dimension in tensor.shape),
        dtype=tensor.dtype,
        device=tensor.device,
        is_cuda=bool(tensor.is_cuda),
    )


def _canonicalize_metadata_nodes(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
) -> tuple[tuple[_MetadataNode, ...], tuple[int, ...], int]:
    """Mirror ``_canonicalize_unit_extent_nodes`` using metadata only.

    The runtime canonicalizer removes size-one axes, multiplies all scalar
    leaves in node order, then absorbs the combined scalar into the first
    non-scalar leaf. This function reproduces the resulting labels, shapes,
    dtypes, and element size without reading storage, allocating tensors, or
    calling PyTorch multiplication.
    """

    dims = _label_dims(nodes)
    normalized: list[_MetadataNode] = []
    scalar: _DryRunTensor | None = None
    for node in nodes:
        tensor = _metadata_tensor(node.tensor)
        labels: list[int] = []
        for axis in range(tensor.ndim - 1, -1, -1):
            if int(tensor.shape[axis]) == 1:
                tensor = tensor.select(axis, 0)
            else:
                labels.insert(0, int(node.labels[axis]))
        if tensor.ndim == 0:
            if scalar is None:
                scalar = tensor
            else:
                scalar = _DryRunTensor(
                    shape=(),
                    dtype=_mul_dtype(scalar.dtype, 0, tensor.dtype, 0),
                    device=tensor.device,
                    is_cuda=tensor.is_cuda,
                )
            continue
        normalized.append(
            _MetadataNode(
                tensor=tensor,
                labels=tuple(labels),
                name=node.name,
                metadata=node.metadata,
            )
        )
    if not normalized:
        if scalar is None:
            raise ValueError("cannot canonicalize an empty tensor network")
        normalized.append(_MetadataNode(tensor=scalar, labels=(), name="scalar"))
    elif scalar is not None:
        first = normalized[0]
        first_tensor = first.tensor
        assert isinstance(first_tensor, _DryRunTensor)
        promoted = _DryRunTensor(
            shape=first_tensor.shape,
            dtype=_mul_dtype(
                first_tensor.dtype,
                first_tensor.ndim,
                scalar.dtype,
                0,
            ),
            device=first_tensor.device,
            is_cuda=first_tensor.is_cuda,
        )
        normalized[0] = _MetadataNode(
            tensor=promoted,
            labels=first.labels,
            name=first.name,
            metadata=first.metadata,
        )
    normalized_output = tuple(
        int(label) for label in output_labels if int(dims[label]) != 1
    )
    element_size = max(
        (int(node.tensor.dtype.itemsize) for node in normalized),
        default=1,
    )
    return tuple(normalized), normalized_output, element_size
