"""Spatial batching of disjoint adjacent MPS gates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from .factorization import _balanced_forward, _split_pair_matrix_bucket
from .models import MPSTruncationRecord
from .one_site_dispatch import _mps_two_site_rollout_enabled
from .qr_dispatch import _allow_pair_qr, _try_gate_qr
from .two_site_dispatch import (
    _apply_cataloged_mps_two_site,
    _mps_two_site_implementation,
)

if TYPE_CHECKING:
    from .state import MPSState


def apply_two_bucket(
    self: MPSState, matrices: Sequence[torch.Tensor], left_qubits: Sequence[int]
) -> None:
    """Apply disjoint adjacent gates in equal-shape spatial buckets."""

    buckets: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = {}
    for position, qubit in enumerate(left_qubits):
        left = self.tensors[int(qubit)]
        right = self.tensors[int(qubit) + 1]
        key = (tuple(left.shape), tuple(right.shape))
        buckets.setdefault(key, []).append(position)
    balanced = _balanced_forward(self.config)
    for positions in buckets.values():
        if len(positions) < 2:
            position = positions[0]
            self.apply_two(matrices[position], int(left_qubits[position]))
            continue
        self.spatial_two_site_bucket_count += 1
        self.spatial_two_site_bucketed_gate_count += len(positions)
        qubits = [int(left_qubits[position]) for position in positions]
        left = torch.stack([self.tensors[qubit] for qubit in qubits])
        right = torch.stack([self.tensors[qubit + 1] for qubit in qubits])
        gates = torch.stack(
            [
                (
                    matrices[position].expand(self.bsz, -1, -1)
                    if matrices[position].ndim == 2
                    else matrices[position]
                )
                for position in positions
            ]
        )
        bond_count, batch, left_dim, _, middle_dim = left.shape
        right_dim = int(right.shape[-1])
        flat_left = left.reshape(bond_count * batch, left_dim, 2, middle_dim)
        flat_right = right.reshape(bond_count * batch, middle_dim, 2, right_dim)
        flat_gates = gates.reshape(bond_count * batch, 4, 4)
        pair = (
            None
            if balanced
            else _try_gate_qr(
                flat_left, flat_gates, flat_right, self.config, len(self.tensors)
            )
        )
        if pair is not None:
            q, r = pair
            for index, qubit in enumerate(qubits):
                start = index * batch
                self.tensors[qubit] = q[start : start + batch]
                self.tensors[qubit + 1] = r[start : start + batch]
            self.orthogonality_center = qubits[-1] + 1
            self._canonical_center_valid = False
            self.triton_two_site_regions += bond_count
            continue
        volume = bond_count * batch * left_dim * middle_dim * right_dim
        if (
            _mps_two_site_rollout_enabled()
            and not (
                flat_left.requires_grad
                or flat_gates.requires_grad
                or flat_right.requires_grad
            )
            and volume >= 2**18
            and (
                implementation := _mps_two_site_implementation(
                    flat_left, flat_gates, flat_right
                )
            )
            is not None
        ):
            matrix = _apply_cataloged_mps_two_site(
                flat_left, flat_gates, flat_right, implementation=implementation
            )
            self.triton_two_site_regions += bond_count
        else:
            theta = torch.einsum("kblsm,kbmtr->kblstr", left, right).reshape(
                bond_count, batch, left_dim, 4, right_dim
            )
            matrix = torch.einsum("kbij,kbljr->kblir", gates, theta).reshape(
                bond_count * batch, left_dim * 2, 2 * right_dim
            )
            self.eager_two_site_regions += bond_count
        split = _split_pair_matrix_bucket(
            matrix.reshape(bond_count, batch, left_dim * 2, 2 * right_dim),
            balanced=balanced,
            left_dim=left_dim,
            right_dim=right_dim,
            allow_triton_qr=_allow_pair_qr(self.config, len(self.tensors)),
            config=self.config,
        )
        for qubit, (left_out, right_out, split_info) in zip(qubits, split, strict=True):
            self.tensors[qubit] = left_out
            self.tensors[qubit + 1] = right_out
            self.orthogonality_center = qubit + 1
            self._canonical_center_valid = False
            discarded_weight = float(split_info["discarded_weight"])
            if split_info["method"] == "svd" and not (
                balanced and split_info["rank"] == split_info["original_rank"]
            ):
                self.svd_gradient_method = str(
                    split_info.get("gradient_method", "exact")
                )
                self.truncation_records.append(
                    MPSTruncationRecord(
                        bond=qubit,
                        kept_rank=int(split_info["rank"]),
                        original_rank=int(split_info["original_rank"]),
                        discarded_weight=discarded_weight,
                        max_bond=self.config.max_bond,
                        cutoff=self.config.cutoff,
                        source="two_site_bucket",
                    )
                )
            if discarded_weight > 0:
                self.truncation_errors.append(discarded_weight)
