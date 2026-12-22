"""Native matrix-product-state execution for FlagQuantum."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import Any

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.kernels.dispatch import _opt_in_environment_flag

from ...core.runtime_config import get_runtime_config
from .._sample_counts import _counts_from_indices
from ..gate_matrix import gate_matrix, parameter_tensor
from ..matrices import gate_entry
from ..statevector.operations import _apply_matrix
from .canonical import move_orthogonality_center as _move_orthogonality_center
from .canonical import sweep_center_left as _sweep_center_left
from .controlled import (
    _with_cap,
    controlled_split_config,
    cycle_split_config,
    product_swap_rank,
)
from .factorization import (
    _discarded_weight,
    _select_rank,
    _split_pair_matrix,
    _split_pair_matrix_bucket,
    _z_sum_dense_weights,
)
from .models import MPSConfig, MPSTruncationRecord
from .one_site_dispatch import _apply_mps_one_site, _mps_two_site_rollout_enabled
from .planning import MPSPlanningMixin
from .qr_dispatch import _allow_pair_qr, _try_gate_qr
from .svd_dispatch import _jacobi_dtype_enabled
from .swap_reports import try_swap_run
from .training_policy import _auto_enabled, _training_mode
from .two_site_dispatch import (
    _apply_cataloged_mps_two_site,
    _mps_two_site_implementation,
)


def _balanced_forward(config: MPSConfig, may_bind: bool = True) -> bool:
    """Keep symmetric singular-value placement across capped forward splits."""
    return (
        not torch.is_grad_enabled()
        and config.max_bond is not None
        and config.cutoff == 0
        and not _opt_in_environment_flag("FQ_MPS_FIXED_RANK_QR")
        and (
            (mode := os.getenv("FQ_MPS_BALANCED_SVD", "auto")) == "1"
            or (mode == "auto" and may_bind)
        )
    )


class MPSState(MPSPlanningMixin):
    """Batched MPS state with tensors shaped [batch, left, physical, right]."""

    def __init__(
        self,
        tensors: Sequence[torch.Tensor],
        *,
        config: MPSConfig | None = None,
    ) -> None:
        if not tensors:
            raise ValueError("MPSState requires at least one tensor.")
        self.tensors = list(tensors)
        self.config = config or MPSConfig()
        self._cap_may_bind = True
        self.local_swap_count = 0
        self.saved_routing_swaps = 0
        self._untouched: set[int] | None = None
        self.product_rank_count = 0
        self._double_start: int | None = None
        self.grouped_swap_count = 0
        self.grouped_adjacent_count = 0
        self.truncation_errors: list[float] = []
        self.truncation_records: list[MPSTruncationRecord] = []
        self.orthogonality_center: int | None = None
        self._canonical_center_valid = False
        self.spatial_one_site_bucket_count = 0
        self.spatial_one_site_bucketed_gate_count = 0
        self.triton_one_site_regions = 0
        self.triton_two_site_regions = 0
        self.eager_two_site_regions = 0
        self.controlled_expansion_count = 0
        self._structural_rank = False
        self.structural_rank_count = 0
        self._cycle_rank = False
        self.cycle_rank_count = 0
        self.svd_gradient_method = "not_used"
        self.fixed_rank_qr_regions = 0
        self.spatial_two_site_bucket_count = 0
        self.spatial_two_site_bucketed_gate_count = 0

    @property
    def n_qubits(self) -> int:
        return len(self.tensors)

    @property
    def bsz(self) -> int:
        return int(self.tensors[0].shape[0])

    @property
    def device(self) -> torch.device:
        return self.tensors[0].device

    @property
    def dtype(self) -> torch.dtype:
        return self.tensors[0].dtype

    @property
    def bond_dims(self) -> tuple[int, ...]:
        return tuple(int(tensor.shape[-1]) for tensor in self.tensors[:-1])

    @property
    def max_bond(self) -> int:
        return max(self.bond_dims, default=1)

    @property
    def parameter_count(self) -> int:
        return int(sum(tensor.numel() for tensor in self.tensors))

    def state_norm(self) -> torch.Tensor:
        return torch.real(self._expectation_product_ops({}))

    @classmethod
    def zero(
        cls,
        n_qubits: int,
        *,
        bsz: int = 1,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
        config: MPSConfig | None = None,
    ) -> "MPSState":
        out_dtype = dtype or getattr(torch, get_runtime_config().complex_dtype)
        if (
            int(n_qubits) >= 10
            and bsz == 1
            and out_dtype == torch.complex64
            and not torch.is_grad_enabled()
            and _auto_enabled(torch.device(device))
            and _opt_in_environment_flag("FQ_MPS_BATCH_ZERO", "1")
        ):
            # Disjoint views keep in-place writes local to each physical site.
            sites = torch.zeros(int(n_qubits), 1, 1, 2, 1, dtype=out_dtype, device=device)
            sites[..., 0, 0] = 1
            tensors = list(sites.unbind())
        else:
            tensors = []
            for _ in range(int(n_qubits)):
                tensor = torch.zeros(bsz, 1, 2, 1, dtype=out_dtype, device=device)
                tensor[:, 0, 0, 0] = 1
                tensors.append(tensor)
        out = cls(tensors, config=config)
        out.orthogonality_center = 0
        out._canonical_center_valid = True
        return out

    @classmethod
    def from_statevector(
        cls,
        state: torch.Tensor,
        n_qubits: int,
        *,
        config: MPSConfig | None = None,
    ) -> "MPSState":
        """Build an MPS from a dense statevector by successive SVD.

        Each step splits the remaining state into a tensor and a carry, taking the
        rank the cutoff and bond limit allow. The per-batch ranks are combined by
        taking the largest, because the tensors have to share a shape; the
        truncation error reported is the worst across the batch, not the sum, so it
        reads as a bound on the whole conversion.
        """
        if state.ndim == 1:
            state = state.reshape(1, -1)
        cfg = config or MPSConfig()
        bsz = state.shape[0]
        rest = state.reshape(bsz, 1, 2 ** int(n_qubits))
        tensors: list[torch.Tensor] = []
        truncation_errors: list[float] = []
        truncation_records: list[MPSTruncationRecord] = []
        left_dim = 1
        for qubit in range(int(n_qubits) - 1):
            rest = rest.reshape(bsz, left_dim * 2, -1)
            per_batch = []
            next_parts = []
            ranks = []
            svds = [torch.linalg.svd(rest[b], full_matrices=False) for b in range(bsz)]
            for u, s, vh in svds:
                rank = _select_rank(s, cfg.max_bond, cfg.cutoff)
                ranks.append(rank)
            rank = max(ranks)
            step_error = 0.0
            for u, s, vh in svds:
                step_error = max(step_error, _discarded_weight(s, rank))
                u = u[:, :rank]
                s = s[:rank]
                vh = vh[:rank, :]
                per_batch.append(u.reshape(left_dim, 2, rank))
                next_parts.append(s[:, None] * vh)
            if step_error > 0:
                truncation_errors.append(step_error)
            truncation_records.append(
                MPSTruncationRecord(
                    bond=qubit,
                    kept_rank=int(rank),
                    original_rank=max(int(s.shape[0]) for _, s, _ in svds),
                    discarded_weight=float(step_error),
                    max_bond=cfg.max_bond,
                    cutoff=cfg.cutoff,
                    source="from_statevector",
                )
            )
            tensors.append(torch.stack(per_batch, dim=0))
            rest = torch.stack(next_parts, dim=0)
            left_dim = rank
        tensors.append(rest.reshape(bsz, left_dim, 2, 1))
        out = cls(tensors, config=cfg)
        out.truncation_errors.extend(truncation_errors)
        out.truncation_records.extend(truncation_records)
        out.orthogonality_center = int(n_qubits) - 1
        out._canonical_center_valid = True
        return out

    def to_statevector(self) -> torch.Tensor:
        state = self.tensors[0][:, 0, :, :]
        for tensor in self.tensors[1:]:
            state = torch.einsum("b...l,blsr->b...sr", state, tensor)
        return state.reshape(self.bsz, -1)

    state = to_statevector

    def amplitudes(
        self,
        bitstrings: Sequence[int | str | Sequence[int]],
    ) -> torch.Tensor:
        """Contract selected amplitudes directly from the MPS."""

        normalized = []
        for bitstring in bitstrings:
            if isinstance(bitstring, int):
                if bitstring < 0 or bitstring >= 2**self.n_qubits:
                    raise ValueError("integer bitstring is outside the state space")
                bits = tuple(int(bit) for bit in f"{bitstring:0{self.n_qubits}b}")
            elif isinstance(bitstring, str):
                if len(bitstring) != self.n_qubits or set(bitstring) - {"0", "1"}:
                    raise ValueError(
                        "bitstring must contain exactly n_qubits binary digits"
                    )
                bits = tuple(int(bit) for bit in bitstring)
            else:
                bits = tuple(int(bit) for bit in bitstring)
                if len(bits) != self.n_qubits or any(bit not in {0, 1} for bit in bits):
                    raise ValueError(
                        "bitstring must contain exactly n_qubits binary values"
                    )
            normalized.append(bits)
        if not normalized:
            raise ValueError("bitstrings must contain at least one target")

        values = []
        for bits in normalized:
            environment = torch.ones(
                self.bsz,
                1,
                dtype=self.dtype,
                device=self.device,
            )
            for bit, tensor in zip(bits, self.tensors, strict=True):
                environment = torch.einsum(
                    "bl,blr->br",
                    environment,
                    tensor[:, :, bit, :],
                )
            values.append(environment[:, 0])
        return torch.stack(values, dim=-1)

    def amplitude(self, bitstring: int | str | Sequence[int]) -> torch.Tensor:
        """Contract one selected amplitude directly from the MPS."""

        return self.amplitudes((bitstring,))[:, 0]

    def probabilities(self) -> torch.Tensor:
        return torch.abs(self.to_statevector()) ** 2

    def copy(self) -> "MPSState":
        out = type(self)(
            [tensor.clone() for tensor in self.tensors],
            config=self.config,
        )
        out.local_swap_count = self.local_swap_count
        out.truncation_errors = list(self.truncation_errors)
        out.truncation_records = list(self.truncation_records)
        out.orthogonality_center = self.orthogonality_center
        out._canonical_center_valid = self._canonical_center_valid
        return out

    def canonicalize(self) -> "MPSState":
        rebuilt = type(self).from_statevector(
            self.to_statevector(),
            self.n_qubits,
            config=self.config,
        )
        self.tensors = rebuilt.tensors
        self.truncation_errors.extend(rebuilt.truncation_errors)
        self.truncation_records.extend(rebuilt.truncation_records)
        self.orthogonality_center = rebuilt.orthogonality_center
        self._canonical_center_valid = True
        return self

    def orthogonalize_left(self) -> "MPSState":
        """Move the MPS into left-canonical form with local QR sweeps."""

        if self.bsz != 1:
            rebuilt = type(self).from_statevector(
                self.to_statevector(),
                self.n_qubits,
                config=self.config,
            )
            self.tensors = rebuilt.tensors
            self.truncation_errors.extend(rebuilt.truncation_errors)
            self.truncation_records.extend(rebuilt.truncation_records)
            self.orthogonality_center = rebuilt.orthogonality_center
            self._canonical_center_valid = True
            return self
        return self._orthogonalize_left_single()

    def _orthogonalize_left_single(
        self, *, local_prefix: bool = False, small_qr: bool = False
    ) -> "MPSState":
        """Use checked prefix factors only for eligible local expansion runs."""
        if local_prefix:
            from .canonical_chain import _replay

        consumed = retry_after = 0
        for qubit in range(self.n_qubits - 1):
            if qubit < consumed:
                continue
            if local_prefix and qubit >= retry_after:
                width = self.tensors[qubit].shape[1]
                # Wider Gram chains lose orthogonality sooner. Retry a
                # shorter prefix before paying for a full serial QR sweep.
                lengths = (20, 10) if width == 64 else (64,) if width == 32 else ()
                for length in lengths:
                    stop = qubit + length
                    if stop >= self.n_qubits:
                        continue
                    sites = self.tensors[qubit:stop]
                    if not all(x.shape == (1, width, 2, width) for x in sites):
                        continue
                    result = _replay(sites, False, polar=True, local_prefix=True)
                    if result is None:
                        # Rejected factors have not touched the inputs.
                        retry_after = stop
                        continue
                    canonical, transfer = result
                    self.tensors[qubit:stop] = canonical
                    nxt = self.tensors[stop]
                    self.tensors[stop] = (
                        transfer[0] @ nxt.reshape(width, -1)
                    ).reshape_as(nxt)
                    consumed = retry_after = stop
                    break
                if qubit < consumed:
                    continue
            tensor = self.tensors[qubit]
            _, left_dim, physical_dim, right_dim = tensor.shape
            matrix = tensor[0].reshape(left_dim * physical_dim, right_dim)
            if small_qr:
                from .factorization import _pair_qr

                q, r = _pair_qr(matrix.unsqueeze(0), allow_triton=True)
                q, r = q[0], r[0]
            else:
                q, r = torch.linalg.qr(matrix, mode="reduced")
            new_right_dim = q.shape[-1]
            self.tensors[qubit] = q.reshape(1, left_dim, physical_dim, new_right_dim)
            next_tensor = self.tensors[qubit + 1]
            # The single-batch sweep contracts only the left bond.
            self.tensors[qubit + 1] = (r @ next_tensor.reshape(right_dim, -1)).reshape(
                1, new_right_dim, *next_tensor.shape[2:]
            )
        self.orthogonality_center = self.n_qubits - 1
        self._canonical_center_valid = True
        return self

    def orthogonalize_right(self) -> "MPSState":
        """Move the MPS into right-canonical form with local QR sweeps."""

        if self.bsz != 1:
            rebuilt = (
                type(self)
                .from_statevector(
                    self.to_statevector(),
                    self.n_qubits,
                    config=self.config,
                )
                .move_orthogonality_center(0)
            )
            self.tensors = rebuilt.tensors
            self.truncation_errors.extend(rebuilt.truncation_errors)
            self.truncation_records.extend(rebuilt.truncation_records)
            self.orthogonality_center = rebuilt.orthogonality_center
            self._canonical_center_valid = True
            return self
        _sweep_center_left(self, 0)
        return self

    def move_orthogonality_center(self, site: int) -> "MPSState":
        """Move the mixed-canonical orthogonality center to ``site``."""

        _move_orthogonality_center(self, site)
        return self

    @torch.no_grad()
    def left_canonical_residual(self) -> float:
        residual = 0.0
        for tensor in self.tensors[:-1]:
            for batch_tensor in tensor:
                matrix = batch_tensor.reshape(-1, batch_tensor.shape[-1])
                gram = torch.conj(matrix).transpose(-1, -2) @ matrix
                eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
                residual = max(
                    residual,
                    float(torch.max(torch.abs(gram - eye)).detach().cpu()),
                )
        return residual

    @torch.no_grad()
    def right_canonical_residual(self) -> float:
        residual = 0.0
        for tensor in self.tensors[1:]:
            for batch_tensor in tensor:
                matrix = batch_tensor.reshape(batch_tensor.shape[0], -1)
                gram = matrix @ torch.conj(matrix).transpose(-1, -2)
                eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
                residual = max(
                    residual,
                    float(torch.max(torch.abs(gram - eye)).detach().cpu()),
                )
        return residual

    @torch.no_grad()
    def mixed_canonical_residual(self, center: int | None = None) -> float:
        if center is None:
            center = self.orthogonality_center
        if center is None:
            return max(self.left_canonical_residual(), self.right_canonical_residual())
        center = int(center)
        residual = 0.0
        for tensor in self.tensors[:center]:
            for batch_tensor in tensor:
                matrix = batch_tensor.reshape(-1, batch_tensor.shape[-1])
                gram = torch.conj(matrix).transpose(-1, -2) @ matrix
                eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
                residual = max(
                    residual, float(torch.max(torch.abs(gram - eye)).detach().cpu())
                )
        for tensor in self.tensors[center + 1 :]:
            for batch_tensor in tensor:
                matrix = batch_tensor.reshape(batch_tensor.shape[0], -1)
                gram = matrix @ torch.conj(matrix).transpose(-1, -2)
                eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
                residual = max(
                    residual, float(torch.max(torch.abs(gram - eye)).detach().cpu())
                )
        return residual

    def _fixed_gate_matrix(self, name: str) -> torch.Tensor:
        matrix = gate_entry(name)
        if not isinstance(matrix, torch.Tensor):
            raise ValueError(f"MPS gate {name!r} requires a fixed matrix.")
        return matrix.to(device=self.device, dtype=self.dtype)

    def expectation_z(self, qubits: Iterable[int] | int | None = None) -> torch.Tensor:
        if qubits is None:
            target_qubits = tuple(range(self.n_qubits))
        elif isinstance(qubits, int):
            target_qubits = (qubits,)
        else:
            target_qubits = tuple(int(qubit) for qubit in qubits)
        if len(target_qubits) > 1:
            return self._expectation_single_site_z(target_qubits)
        z_op = self._fixed_gate_matrix("z")
        values = []
        for qubit in target_qubits:
            values.append(self._expectation_product_ops({qubit: z_op}))
        return torch.stack(values, dim=-1)

    def expectation_z_sum(
        self, qubits: Iterable[int] | int | None = None
    ) -> torch.Tensor:
        if qubits is None:
            targets = tuple(range(self.n_qubits))
        elif isinstance(qubits, int):
            targets = (int(qubits),)
        else:
            targets = tuple(int(qubit) for qubit in qubits)
        real_dtype = torch.float32 if self.dtype == torch.complex64 else torch.float64
        if not targets:
            return torch.zeros(self.bsz, dtype=real_dtype, device=self.device)
        if any(qubit < 0 or qubit >= self.n_qubits for qubit in targets):
            raise ValueError("expectation_z_sum qubit index out of range.")
        if self.n_qubits <= int(self.config.dense_observable_qubits):
            return self._expectation_z_sum_dense(targets)
        target_counts: dict[int, int] = {}
        for qubit in targets:
            target_counts[qubit] = target_counts.get(qubit, 0) + 1

        env = torch.ones(self.bsz, 1, 1, dtype=self.dtype, device=self.device)
        acc = torch.zeros_like(env)
        for qubit, tensor in enumerate(self.tensors):
            next_acc = torch.einsum(
                "bij,bipr,bjps->brs",
                acc,
                torch.conj(tensor),
                tensor,
            )
            count = target_counts.get(qubit, 0)
            if count:
                z_env = torch.einsum(
                    "bij,bir,bjs->brs",
                    env,
                    torch.conj(tensor[:, :, 0, :]),
                    tensor[:, :, 0, :],
                ) - torch.einsum(
                    "bij,bir,bjs->brs",
                    env,
                    torch.conj(tensor[:, :, 1, :]),
                    tensor[:, :, 1, :],
                )
                next_acc = next_acc + count * z_env
            env = torch.einsum(
                "bij,bipr,bjps->brs",
                env,
                torch.conj(tensor),
                tensor,
            )
            acc = next_acc
        return torch.real(acc[:, 0, 0])

    def expectation_z_zz_chain(
        self,
        *,
        z_coefficients: dict[int, Any],
        zz_coefficients: dict[int, Any],
    ) -> torch.Tensor:
        """Evaluate weighted ``Z_i`` and adjacent ``Z_i Z_{i+1}`` in one sweep."""

        if any(qubit < 0 or qubit >= self.n_qubits for qubit in z_coefficients):
            raise ValueError("Z coefficient references a qubit outside the MPS")
        if any(qubit < 0 or qubit >= self.n_qubits - 1 for qubit in zz_coefficients):
            raise ValueError("ZZ coefficient references a bond outside the MPS")

        if (
            self.device.type == "cuda"
            and self.dtype == torch.complex64
            and (
                _opt_in_environment_flag("FQ_MPS_TRAINING_Z_ZZ")
                or (
                    "FQ_MPS_TRAINING_Z_ZZ" not in os.environ
                    and _auto_enabled(self.device)
                )
            )
            and torch.is_grad_enabled()
            and any(site.requires_grad for site in self.tensors)
            and all(type(c) in (float, int) for c in z_coefficients.values())
            and all(type(c) in (float, int) for c in zz_coefficients.values())
            and max(self.bond_dims, default=1) <= 128
        ):
            if os.getenv("FQ_MPS_TRAINING_Z_ZZ") == "fast":
                from .observables import _training_z_zz_chain

                return _training_z_zz_chain(
                    self.tensors, z_coefficients, zz_coefficients
                )
            # Batch the host-to-device copy, preserving the contraction and
            # gradient accumulation order for sensitive Adam trajectories.
            weights = torch.tensor(
                [*z_coefficients.values(), *zz_coefficients.values()],
                dtype=self.dtype,
                device=self.device,
            )
            split = len(z_coefficients)
            z_coefficients = dict(
                zip(z_coefficients, weights[:split].unbind(), strict=True)
            )
            zz_coefficients = dict(
                zip(zz_coefficients, weights[split:].unbind(), strict=True)
            )

        env = torch.ones(self.bsz, 1, 1, dtype=self.dtype, device=self.device)
        pending_z = torch.zeros_like(env)
        total = torch.zeros_like(env)

        def transfer(source: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
            return torch.einsum(
                "bij,bipr,bjps->brs", source, torch.conj(tensor), tensor
            )

        def transfer_z(source: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
            return torch.einsum(
                "bij,bir,bjs->brs",
                source,
                torch.conj(tensor[:, :, 0, :]),
                tensor[:, :, 0, :],
            ) - torch.einsum(
                "bij,bir,bjs->brs",
                source,
                torch.conj(tensor[:, :, 1, :]),
                tensor[:, :, 1, :],
            )

        for qubit, tensor in enumerate(self.tensors):
            next_total = transfer(total, tensor)
            if qubit in z_coefficients:
                coefficient = torch.as_tensor(
                    z_coefficients[qubit], dtype=self.dtype, device=self.device
                )
                next_total = next_total + coefficient * transfer_z(env, tensor)
            if qubit - 1 in zz_coefficients:
                coefficient = torch.as_tensor(
                    zz_coefficients[qubit - 1], dtype=self.dtype, device=self.device
                )
                next_total = next_total + coefficient * transfer_z(pending_z, tensor)
            pending_z = transfer_z(env, tensor)
            env = transfer(env, tensor)
            total = next_total
        return torch.real(total[:, 0, 0])

    def _expectation_z_sum_dense(self, qubits: Sequence[int]) -> torch.Tensor:
        state = self.to_statevector()
        probs = torch.abs(state) ** 2
        weights = _z_sum_dense_weights(
            self.n_qubits,
            tuple(int(qubit) for qubit in qubits),
            device=self.device,
            dtype=probs.real.dtype,
        )
        return probs @ weights

    def _expectation_single_site_z(self, qubits: Sequence[int]) -> torch.Tensor:
        targets = tuple(int(qubit) for qubit in qubits)
        target_set = set(targets)
        if any(qubit < 0 or qubit >= self.n_qubits for qubit in targets):
            raise ValueError("expectation_z qubit index out of range.")

        left_envs: list[torch.Tensor] = [
            torch.ones(self.bsz, 1, 1, dtype=self.dtype, device=self.device)
        ]
        for tensor in self.tensors:
            left_envs.append(
                torch.einsum(
                    "bij,bipr,bjps->brs",
                    left_envs[-1],
                    torch.conj(tensor),
                    tensor,
                )
            )

        right_envs: list[torch.Tensor | None] = [None] * (self.n_qubits + 1)
        right_envs[self.n_qubits] = torch.ones(
            self.bsz, 1, 1, dtype=self.dtype, device=self.device
        )
        for qubit in range(self.n_qubits - 1, -1, -1):
            tensor = self.tensors[qubit]
            right_envs[qubit] = torch.einsum(
                "bipr,bmps,brs->bim",
                torch.conj(tensor),
                tensor,
                right_envs[qubit + 1],
            )

        values: dict[int, torch.Tensor] = {}
        for qubit in sorted(target_set):
            tensor = self.tensors[qubit]
            right_env = right_envs[qubit + 1]
            assert right_env is not None
            values[qubit] = torch.real(
                torch.einsum(
                    "bij,bir,bjs,brs->b",
                    left_envs[qubit],
                    torch.conj(tensor[:, :, 0, :]),
                    tensor[:, :, 0, :],
                    right_env,
                )
                - torch.einsum(
                    "bij,bir,bjs,brs->b",
                    left_envs[qubit],
                    torch.conj(tensor[:, :, 1, :]),
                    tensor[:, :, 1, :],
                    right_env,
                )
            )
        return torch.stack([values[qubit] for qubit in targets], dim=-1)

    def expectation_z_and_nearest_neighbor_zz(
        self, qubits: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate many local Z and adjacent ZZ terms in one environment sweep.

        This avoids a complete MPS contraction for every ZZ term. It is
        particularly important for batched spacetime-observation workloads.
        """

        targets = tuple(int(qubit) for qubit in qubits)
        if any(qubit < 0 or qubit >= self.n_qubits for qubit in targets):
            raise ValueError("observable qubit index out of range")
        left_envs = [torch.ones(self.bsz, 1, 1, dtype=self.dtype, device=self.device)]
        for tensor in self.tensors:
            left_envs.append(
                torch.einsum(
                    "bij,bipr,bjps->brs",
                    left_envs[-1],
                    torch.conj(tensor),
                    tensor,
                )
            )
        right_envs: list[torch.Tensor | None] = [None] * (self.n_qubits + 1)
        right_envs[-1] = torch.ones(
            self.bsz, 1, 1, dtype=self.dtype, device=self.device
        )
        for qubit in range(self.n_qubits - 1, -1, -1):
            tensor = self.tensors[qubit]
            right_env = right_envs[qubit + 1]
            assert right_env is not None
            right_envs[qubit] = torch.einsum(
                "bipr,bmps,brs->bim",
                torch.conj(tensor),
                tensor,
                right_env,
            )
        z_op = self._fixed_gate_matrix("z")
        z_values = []
        zz_values = []
        for qubit in targets:
            tensor = self.tensors[qubit]
            right_env = right_envs[qubit + 1]
            assert right_env is not None
            z_values.append(
                torch.real(
                    torch.einsum(
                        "bij,bipr,pq,bjqs,brs->b",
                        left_envs[qubit],
                        torch.conj(tensor),
                        z_op,
                        tensor,
                        right_env,
                    )
                )
            )
            if qubit + 1 < self.n_qubits:
                next_tensor = self.tensors[qubit + 1]
                after_pair = right_envs[qubit + 2]
                assert after_pair is not None
                inserted = torch.einsum(
                    "bij,bipr,pq,bjqs->brs",
                    left_envs[qubit],
                    torch.conj(tensor),
                    z_op,
                    tensor,
                )
                zz_values.append(
                    torch.real(
                        torch.einsum(
                            "bij,bipr,pq,bjqs,brs->b",
                            inserted,
                            torch.conj(next_tensor),
                            z_op,
                            next_tensor,
                            after_pair,
                        )
                    )
                )
        real_dtype = torch.float32 if self.dtype == torch.complex64 else torch.float64
        z = (
            torch.stack(z_values, dim=-1)
            if z_values
            else torch.empty(self.bsz, 0, dtype=real_dtype, device=self.device)
        )
        zz = (
            torch.stack(zz_values, dim=-1)
            if zz_values
            else torch.empty(self.bsz, 0, dtype=real_dtype, device=self.device)
        )
        return z, zz

    def _expectation_product_ops(self, ops: dict[int, torch.Tensor]) -> torch.Tensor:
        if any(qubit < 0 or qubit >= self.n_qubits for qubit in ops):
            raise ValueError("observable qubit index out of range")
        env = torch.ones(
            self.bsz,
            1,
            1,
            dtype=self.dtype,
            device=self.device,
        )
        identity = self._fixed_gate_matrix("i")
        for qubit, tensor in enumerate(self.tensors):
            op = ops.get(qubit, identity)
            env = torch.einsum(
                "bij,bipr,pq,bjqs->brs",
                env,
                torch.conj(tensor),
                op,
                tensor,
            )
        return torch.real(env[:, 0, 0])

    def expectation_ps(
        self,
        *,
        z: Sequence[int] | None = None,
        x: Sequence[int] | None = None,
        y: Sequence[int] | None = None,
    ) -> torch.Tensor:
        x_set = set(x or ())
        y_set = set(y or ())
        z_set = set(z or ())
        if (x_set & y_set) or (x_set & z_set) or (y_set & z_set):
            raise ValueError("A qubit can appear in only one of x, y, or z.")

        ops: dict[int, torch.Tensor] = {}
        for name, qubits in (("x", x), ("y", y), ("z", z)):
            if not qubits:
                continue
            matrix = gate_entry(name)
            if not isinstance(matrix, torch.Tensor):
                raise ValueError("Pauli observables require fixed gate matrices.")
            operator = matrix.to(device=self.device, dtype=self.dtype)
            for qubit in qubits:
                ops[int(qubit)] = operator
        return self._expectation_product_ops(ops)

    def sample(
        self,
        shots: int = 1,
        *,
        generator: torch.Generator | None = None,
        format: str = "bits",
    ) -> torch.Tensor:
        # Refuse an unsupported request before sampling: the format and the shot
        # budget describe the request, not the samples.
        if format not in {"bits", "index"}:
            raise ValueError("sample format must be 'bits' or 'index'.")
        if type(shots) is not int or shots <= 0:
            raise ValueError("sample shots must be a positive integer")
        if format == "index":
            from .sampling import sample_mps_indices

            return sample_mps_indices(self, shots, generator=generator)
        from .sampling import sample_mps_bits

        return sample_mps_bits(self, shots, generator=generator)

    def _qubit_probabilities(self, qubit: int) -> torch.Tensor:
        from .wire_probability_dispatch import _mps_wire_probabilities

        return _mps_wire_probabilities(self, int(qubit))

    def _normalize(self) -> None:
        norm_squared = self._expectation_product_ops({})
        if bool(torch.any(~torch.isfinite(norm_squared))) or bool(
            torch.any(norm_squared <= 1e-24)
        ):
            raise RuntimeError("MPS state norm is not finite and positive")
        norm = torch.sqrt(norm_squared)
        self.tensors[0] = self.tensors[0] / norm.reshape(-1, 1, 1, 1).to(self.dtype)
        self._canonical_center_valid &= self.orthogonality_center == 0

    def counts(
        self,
        shots: int,
        *,
        generator: torch.Generator | None = None,
        format: str = "bin",
    ) -> list[dict[str | int, int]]:
        # Validate the format before sampling. Checking it per sample row would
        # let an unsupported format return an empty histogram for zero shots
        # instead of refusing the request.
        if format not in ("bin", "int"):
            raise ValueError("counts format must be 'bin' or 'int'.")
        samples = self.sample(shots, generator=generator, format="index")
        return _counts_from_indices(samples, self.n_qubits, format)

    def apply_instruction(
        self,
        instruction: Instruction,
        parameter_bindings: tuple[torch.Tensor, ...] | None = None,
    ) -> "MPSState":
        if instruction.metadata.get("is_channel"):
            if instruction.matrix is None:
                raise ValueError("MPS channel instructions require Kraus operators.")
            self.apply_channel_trajectory(instruction.matrix, instruction.wires)
            return self
        qubits = tuple(instruction.wires)
        slots = getattr(instruction, "parameter_slots", ())
        direct_theta = (
            parameter_bindings[slots[0]]
            if parameter_bindings is not None and slots and slots[0] >= 0
            else None
        )
        if (
            len(qubits) == 1
            and instruction.matrix is None
            and instruction.name in {"rx", "ry", "rz"}
            and (direct_theta is not None or "theta" in instruction.params)
        ):
            self.apply_parametric_one(
                instruction.name,
                (
                    direct_theta
                    if direct_theta is not None
                    else instruction.params["theta"]
                ),
                qubits[0],
            )
            return self
        matrix = gate_matrix(
            instruction,
            bsz=self.bsz,
            device=self.device,
            dtype=self.dtype,
            parameter_bindings=parameter_bindings,
        )
        if len(qubits) == 1:
            self.apply_one(matrix, qubits[0])
        elif len(qubits) == 2 and abs(qubits[0] - qubits[1]) == 1:
            self.apply_two(matrix, min(qubits), reverse=qubits[0] > qubits[1])
        elif len(qubits) == 2:
            self.apply_two_remote(matrix, qubits)
        else:
            dense = _apply_matrix(self.to_statevector(), matrix, qubits, self.n_qubits)
            rebuilt = type(self).from_statevector(
                dense,
                self.n_qubits,
                config=self.config,
            )
            self.tensors = rebuilt.tensors
            self.truncation_errors.extend(rebuilt.truncation_errors)
            self.truncation_records.extend(rebuilt.truncation_records)
            self.orthogonality_center = rebuilt.orthogonality_center
            self._canonical_center_valid = True
        return self

    def _validate_qubit(self, qubit: int) -> None:
        """Refuse a qubit the state does not have.

        A negative index is otherwise a valid Python index that selects a
        different site, so the gate would land on the wrong qubit and the state
        would stay well formed and normalized: no exception to catch and no
        flag to inspect. An index past the last site reached a raw list
        ``IndexError`` instead of the ``ValueError`` this class already raises
        for an out-of-range observable qubit.
        """
        if qubit < 0 or qubit >= self.n_qubits:
            raise ValueError("qubit index out of range")

    def apply_one(self, matrix: torch.Tensor, qubit: int) -> None:
        self._validate_qubit(int(qubit))
        tensor = self.tensors[int(qubit)]
        self.tensors[int(qubit)], routed = _apply_mps_one_site(tensor, matrix)
        self.triton_one_site_regions += int(routed)

    def apply_parametric_one(self, name: str, theta: Any, qubit: int) -> None:
        """Apply one batched ``rx``/``ry``/``rz`` through the shared parameter rule.

        This single-qubit fast path skipped ``gate_matrix``, and read the caller's angle
        with ``reshape(-1)``, which *flattens* a bracketed shape instead of refusing it:

        * ``(3, 3)``, ``(3, 1)`` and ``(1, 3)`` all flattened to three angles;
        * ``(1, 1)`` flattened to one angle and broadcast;
        * any ``(a, b)`` with ``a * b == bsz`` was accepted, so the engine could not tell
          three batched angles apart from one 3x1 column.

        Every other engine reached ``_parameter_rows`` through ``gate_matrix`` and refused
        those shapes, so the same call succeeded or failed by engine. Reading the angle
        through ``parameter_tensor`` puts this path under the rule those engines already
        apply, instead of under a rule of its own.
        """

        parameters = parameter_tensor(
            name,
            {},
            bsz=self.bsz,
            device=self.device,
            complex_dtype=self.dtype,
            direct_values=(theta,),
        )
        if parameters is None:
            raise ValueError(f"Gate {name!r} requires parameters.")
        angle = parameters[:, 0]

        self._validate_qubit(int(qubit))
        tensor = self.tensors[int(qubit)]
        view_shape = (self.bsz, 1, 1)
        if name == "rz":
            phase0 = torch.exp((-0.5j * angle).to(self.dtype)).reshape(view_shape)
            phase1 = torch.exp((0.5j * angle).to(self.dtype)).reshape(view_shape)
            out0 = tensor[:, :, 0, :] * phase0
            out1 = tensor[:, :, 1, :] * phase1
        else:
            half = angle / 2
            cos = torch.cos(half).to(self.dtype).reshape(view_shape)
            sin = torch.sin(half).to(self.dtype).reshape(view_shape)
            zero = tensor[:, :, 0, :]
            one = tensor[:, :, 1, :]
            if name == "rx":
                factor = torch.as_tensor(-1j, dtype=self.dtype, device=self.device)
                out0 = cos * zero + factor * sin * one
                out1 = factor * sin * zero + cos * one
            elif name == "ry":
                out0 = cos * zero - sin * one
                out1 = sin * zero + cos * one
            else:
                raise ValueError(f"Unsupported parametric one-qubit gate {name!r}.")
        self.tensors[int(qubit)] = torch.stack((out0, out1), dim=2)

    def apply_channel_trajectory(
        self,
        kraus_ops: Sequence[torch.Tensor],
        qubits: Sequence[int],
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        qubits = tuple(int(qubit) for qubit in qubits)
        if len(qubits) != 1:
            dense = self.to_statevector()
            ops = [op.to(device=self.device, dtype=self.dtype) for op in kraus_ops]
            branches = tuple(
                _apply_matrix(dense, op, qubits, self.n_qubits) for op in ops
            )
            probabilities = torch.stack(
                [torch.sum(torch.abs(branch) ** 2, dim=-1) for branch in branches],
                dim=-1,
            )
            probabilities = torch.clamp(probabilities, min=0)
            totals = probabilities.sum(dim=-1, keepdim=True)
            if bool(torch.any(totals <= 1e-12)):
                raise RuntimeError("Kraus branch probabilities have zero total weight")
            choices = torch.multinomial(
                probabilities / totals,
                num_samples=1,
                replacement=True,
                generator=generator,
            ).squeeze(-1)
            state = torch.stack(
                [branches[int(choices[b].item())][b] for b in range(self.bsz)],
                dim=0,
            )
            state = state / torch.clamp(
                torch.linalg.vector_norm(state, dim=-1, keepdim=True), min=1e-12
            )
            rebuilt = type(self).from_statevector(
                state,
                self.n_qubits,
                config=self.config,
            )
            self.tensors = rebuilt.tensors
            self.truncation_errors.extend(rebuilt.truncation_errors)
            self.truncation_records.extend(rebuilt.truncation_records)
            self.orthogonality_center = rebuilt.orthogonality_center
            self._canonical_center_valid = True
            return

        qubit = qubits[0]
        ops = [op.to(device=self.device, dtype=self.dtype) for op in kraus_ops]
        branch_probs = []
        for op in ops:
            branch_probs.append(
                torch.clamp(self._local_effect_probability(op, qubit), min=0)
            )
        branch_weights = torch.stack(branch_probs, dim=-1)
        totals = branch_weights.sum(dim=-1, keepdim=True)
        if bool(torch.any(~torch.isfinite(branch_weights))) or bool(
            torch.any(totals <= 1e-12)
        ):
            raise RuntimeError("Kraus branch probabilities are not finite and positive")
        probs = branch_weights / totals
        choices = torch.multinomial(
            probs,
            num_samples=1,
            replacement=True,
            generator=generator,
        ).squeeze(-1)
        for batch in range(self.bsz):
            choice = int(choices[batch].item())
            op = ops[choice]
            tensor = self.tensors[qubit][batch : batch + 1]
            updated = torch.einsum(
                "pq,blqr->blpr",
                op,
                tensor,
            )
            branch_norm = torch.sqrt(branch_weights[batch, choice])
            self.tensors[qubit][batch : batch + 1] = updated / branch_norm.to(
                self.dtype
            )

    def _local_effect_probability(self, op: torch.Tensor, qubit: int) -> torch.Tensor:
        self.move_orthogonality_center(int(qubit))
        effect = torch.conj(op).transpose(-1, -2) @ op
        tensor = self.tensors[int(qubit)]
        return torch.real(
            torch.einsum(
                "blpr,pq,blqr->b",
                torch.conj(tensor),
                effect,
                tensor,
            )
        )

    def apply_two(
        self, matrix: torch.Tensor, left_qubit: int, *, reverse: bool = False
    ) -> None:
        """Apply a two-site gate to `left_qubit` and the qubit after it.

        The two tensors are contracted into one, the gate is applied to the joint
        index, and the result is split back by SVD under the configured bond limit
        and cutoff. What is discarded by that split is recorded as truncation
        error, which is what the adaptive-bond planning reads later; when the
        fixed-rank QR route is taken instead, the discarded weight is not
        computable without materializing the very matrix that route exists to
        avoid, so a NaN is recorded rather than a misleading number.

        `reverse` swaps the two physical indices so the same routine serves the
        backward sweep.
        """
        self._validate_qubit(int(left_qubit))
        self._validate_qubit(int(left_qubit) + 1)
        if self._untouched:
            self._untouched.difference_update((left_qubit, left_qubit + 1))
        canonical_split = self._split_preserves_center(int(left_qubit))
        left = self.tensors[int(left_qubit)]
        right = self.tensors[int(left_qubit) + 1]
        full_rank = min(int(left.shape[1]) * 2, int(right.shape[3]) * 2)
        fixed_rank = self.config.max_bond
        fixed_rank_enabled = _opt_in_environment_flag("FQ_MPS_FIXED_RANK_QR")
        if (
            fixed_rank_enabled
            and fixed_rank is not None
            and int(fixed_rank) < full_rank
            and not reverse
        ):
            from .low_rank import fixed_rank_two_site_range_qr

            left_out, right_out = fixed_rank_two_site_range_qr(
                left, matrix, right, int(fixed_rank)
            )
            self.tensors[int(left_qubit)] = left_out
            self.tensors[int(left_qubit) + 1] = right_out
            self.orthogonality_center = int(left_qubit) + 1
            self._canonical_center_valid = canonical_split
            self.fixed_rank_qr_regions += 1
            self.svd_gradient_method = "fixed_rank_range_qr"
            # Computing the exact discarded Frobenius weight would require
            # materializing the full matrix this route is designed to avoid.
            self.truncation_errors.append(float("nan"))
            self.truncation_records.append(
                MPSTruncationRecord(
                    bond=int(left_qubit),
                    kept_rank=int(fixed_rank),
                    original_rank=full_rank,
                    discarded_weight=float("nan"),
                    max_bond=self.config.max_bond,
                    cutoff=self.config.cutoff,
                    source="fixed_rank_range_qr_unmeasured",
                )
            )
            return
        if (
            not reverse
            and not _balanced_forward(self.config, self._cap_may_bind)
            and (
                pair := _try_gate_qr(
                    left, matrix, right, self.config, len(self.tensors)
                )
            )
            is not None
        ):
            self.tensors[left_qubit], self.tensors[left_qubit + 1] = pair
            self.orthogonality_center = left_qubit + 1
            self._canonical_center_valid = canonical_split
            self.triton_two_site_regions += 1
            return
        contraction_volume = (
            self.bsz * int(left.shape[1]) * int(left.shape[3]) * int(right.shape[3])
        )
        requires_grad = (
            left.requires_grad or matrix.requires_grad or right.requires_grad
        )
        triton_enabled = _mps_two_site_rollout_enabled()
        if (
            triton_enabled
            and not requires_grad
            and not reverse
            and contraction_volume >= 2**12
            # The scalar fallback for narrow pairs autotunes on first use.
            # A single forward sample cannot amortize its 256 MiB scratch.
            and not (
                self.bsz == 1
                and not torch.is_grad_enabled()
                and min(left.shape[1], left.shape[3], right.shape[3]) < 16
                and left.dtype == torch.complex64
                and _auto_enabled(left.device)
            )
            and (implementation := _mps_two_site_implementation(left, matrix, right))
            is not None
        ):
            fused = _apply_cataloged_mps_two_site(
                left, matrix, right, implementation=implementation
            )
            self._split_pair(
                fused.reshape(self.bsz, left.shape[1], 2, 2, right.shape[3]),
                int(left_qubit),
            )
            self.triton_two_site_regions += 1
            return
        self.eager_two_site_regions += 1
        theta = torch.einsum("blsm,bmtr->blstr", left, right)
        if reverse:
            theta = theta.transpose(2, 3)
        theta = theta.reshape(self.bsz, left.shape[1], 4, right.shape[3])
        if matrix.ndim == 2:
            theta = torch.einsum("ij,bljr->blir", matrix, theta)
        else:
            theta = torch.einsum("bij,bljr->blir", matrix, theta)
        theta = theta.reshape(self.bsz, left.shape[1], 2, 2, right.shape[3])
        if reverse:
            theta = theta.transpose(2, 3)
        self._split_pair(theta, int(left_qubit))

    def apply_two_bucket(
        self, matrices: Sequence[torch.Tensor], left_qubits: Sequence[int]
    ) -> None:
        """Apply disjoint adjacent gates in equal-shape spatial buckets."""

        buckets: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = {}
        for position, qubit in enumerate(left_qubits):
            if self._untouched:
                self._untouched.difference_update((qubit, qubit + 1))
            left = self.tensors[int(qubit)]
            right = self.tensors[int(qubit) + 1]
            key = (tuple(left.shape), tuple(right.shape))
            buckets.setdefault(key, []).append(position)
        balanced = _balanced_forward(self.config, self._cap_may_bind)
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
            split_config = self.config
            if balanced and self._structural_rank:
                split_config = controlled_split_config(
                    self.config, middle_dim, left_dim, right_dim
                )
                if split_config is not self.config:
                    self.structural_rank_count += bond_count
            split = _split_pair_matrix_bucket(
                matrix.reshape(bond_count, batch, left_dim * 2, 2 * right_dim),
                left_dim=left_dim,
                right_dim=right_dim,
                allow_triton_qr=_allow_pair_qr(self.config, len(self.tensors)),
                balanced=balanced,
                config=split_config,
                structural_cap=split_config is not self.config,
            )
            for qubit, (left_out, right_out, split_info) in zip(
                qubits, split, strict=True
            ):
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
                            source="controlled_rank"
                            if split_config is not self.config
                            else "two_site_bucket",
                        )
                    )
                if discarded_weight > 0:
                    self.truncation_errors.append(discarded_weight)

    def apply_two_remote(self, matrix: torch.Tensor, qubits: Sequence[int]) -> None:
        first, second = int(qubits[0]), int(qubits[1])
        if first == second:
            raise ValueError("A two-qubit gate requires distinct qubits.")
        left = min(first, second)
        right = max(first, second)
        # With truncation each routing split changes the state. Move both
        # endpoints towards the central bond, giving the left endpoint the
        # extra step for an even distance. Exact paths keep their original
        # order so that the forward shape proof still applies.
        pivot = (
            (left + right) // 2
            if _balanced_forward(self.config, self._cap_may_bind)
            else left
        )
        grouped = (
            3 <= right - left <= 65
            and self.config.max_bond is not None
            and 1 <= self.config.max_bond <= 8
            and self.device.type == "cuda"
            and _jacobi_dtype_enabled(self.dtype)
            and self.bsz == 1
            and self.config.svd_driver == "gesvd"
            and not self._structural_rank
            and _balanced_forward(self.config, self._cap_may_bind)
            and (
                (self.config.max_bond >= 2 and _auto_enabled(self.device))
                if os.getenv("FQ_MPS_GROUP_SWAP_REPORTS", "auto") == "auto"
                else _opt_in_environment_flag("FQ_MPS_GROUP_SWAP_REPORTS")
            )
            and _training_mode("FQ_TRITON_MPS_JACOBI", self.device) == "1"
            and not torch.cuda.is_current_stream_capturing()
            and 0 <= left < right < self.n_qubits
        )
        if grouped:
            route = (*range(left, pivot), *range(right - 1, pivot, -1))
            self._apply_swap_run(route)
            self.apply_two(matrix, pivot, reverse=first > second)
            self._apply_swap_run(route[::-1])
            return
        for qubit in range(left, pivot):
            self.apply_swap(qubit)
        for qubit in range(right - 1, pivot, -1):
            self.apply_swap(qubit)
        self.apply_two(matrix, pivot, reverse=first > second)
        for qubit in range(pivot + 1, right):
            self.apply_swap(qubit)
        for qubit in range(pivot - 1, left - 1, -1):
            self.apply_swap(qubit)

    def _apply_swap_run(self, route: tuple[int, ...]) -> None:
        if not try_swap_run(self, route):
            for bond in route:
                self.apply_swap(bond)

    def apply_swap(self, left_qubit: int) -> None:
        if (
            self.config.max_bond is not None
            and self.config.max_bond <= 8
            and _balanced_forward(self.config, self._cap_may_bind)
        ):
            # SWAP only exchanges the two physical axes. Keep the same
            # per-bond factorization and truncation record as a dense gate.
            self._validate_qubit(int(left_qubit))
            self._validate_qubit(int(left_qubit) + 1)
            left, right = self.tensors[left_qubit : left_qubit + 2]
            theta = torch.bmm(left.flatten(1, 2), right.flatten(2))
            theta = theta.reshape(self.bsz, left.shape[1], 2, 2, right.shape[3])
            self.eager_two_site_regions += 1
            bound = None
            if self._untouched:
                width = min(self.config.max_bond, 2 * left.shape[1], 2 * right.shape[3])
                rank = product_swap_rank(
                    self._untouched,
                    left_qubit,
                    left.shape[1],
                    left.shape[3],
                    right.shape[3],
                    width,
                )
                if rank < width:
                    bound = rank
                    self.product_rank_count += 1
            self._split_pair(theta.transpose(2, 3), left_qubit, product_bound=bound)
        else:
            self.apply_two(self._fixed_gate_matrix("swap"), left_qubit)
        self.local_swap_count += 1

    def _split_preserves_center(self, left_qubit: int) -> bool:
        return self._canonical_center_valid and self.orthogonality_center in (
            left_qubit,
            left_qubit + 1,
        )

    def _split_pair(
        self, theta: torch.Tensor, left_qubit: int, *, product_bound: int | None = None
    ) -> None:
        canonical_split = self._split_preserves_center(int(left_qubit))
        bsz, left_dim, _, _, right_dim = theta.shape
        matrix = theta.reshape(bsz, left_dim * 2, 2 * right_dim)
        balanced = _balanced_forward(self.config, self._cap_may_bind)
        split_config = self.config
        if product_bound is not None:
            split_config = _with_cap(self.config, product_bound)
        elif self._cycle_rank and min(left_dim, right_dim) > 2:
            split_config = cycle_split_config(self.config)
            self.cycle_rank_count += 1
        elif balanced and self._structural_rank:
            split_config = controlled_split_config(
                self.config, self.tensors[left_qubit].shape[3], left_dim, right_dim
            )
            if split_config is not self.config:
                self.structural_rank_count += 1
        left_tensor, right_tensor, split_info = _split_pair_matrix(
            matrix,
            left_dim=left_dim,
            right_dim=right_dim,
            allow_triton_qr=_allow_pair_qr(self.config, len(self.tensors)),
            balanced=balanced,
            config=split_config,
        )
        self.tensors[left_qubit] = left_tensor
        self.tensors[left_qubit + 1] = right_tensor
        self.orthogonality_center = int(left_qubit) + 1
        self._canonical_center_valid = canonical_split and not balanced
        discarded_weight = float(split_info["discarded_weight"])
        if split_info["method"] == "svd" and not (
            balanced
            and split_info["rank"] == split_info["original_rank"]
            and discarded_weight == 0
        ):
            self.svd_gradient_method = str(split_info.get("gradient_method", "exact"))
            self.truncation_records.append(
                MPSTruncationRecord(
                    bond=int(left_qubit),
                    kept_rank=int(split_info["rank"]),
                    original_rank=int(split_info["original_rank"]),
                    discarded_weight=discarded_weight,
                    max_bond=self.config.max_bond,
                    cutoff=self.config.cutoff,
                    source=(
                        "product_rank"
                        if product_bound is not None
                        else (
                            "cycle_rank"
                            if self._cycle_rank and split_config is not self.config
                            else (
                                "controlled_rank"
                                if split_config is not self.config
                                else "two_site"
                            )
                        )
                    ),
                )
            )
        if discarded_weight > 0:
            self.truncation_errors.append(discarded_weight)
