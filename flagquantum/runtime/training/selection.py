"""Opt-in automatic backend selection for ``fq.Module``.

This is the first, deliberately narrow selection slice.  It considers only the
two Module backends that exist today, PyTorch and JAX, and only the CPU
statevector development workload recorded in
``selection_evidence``.  Request shapes outside that evidence keep the
conservative PyTorch route.  A result is a decision record, not a fallback:
explicit backend choices bypass this module and a selected route that fails is
reported through the existing error/fallback contract.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from .selection_evidence import EVIDENCE_BY_KEY as _CPU_EVIDENCE_BY_KEY
from .selection_evidence import ModuleRouteEvidence, RouteCosts
from .selection_evidence_cuda import CUDA_EVIDENCE_BY_KEY

EVIDENCE_BY_KEY = {**_CPU_EVIDENCE_BY_KEY, **CUDA_EVIDENCE_BY_KEY}

AUTO_BACKEND = "auto"
_PYTORCH = "pytorch"
_JAX = "jax"
_TRITON = "triton"
_CUDA = "cuda"
_DEMANDS = frozenset({"parameters", "inputs", "both", "no_grad", "inference"})


@dataclass(frozen=True, slots=True)
class ModuleAutoBackendRequest:
    """The value-independent facts a Module auto-backend decision depends on."""

    demand: str
    expected_calls: int
    method: str
    observable: str
    observable_qubits: tuple[int, ...]
    n_qubits: int
    n_instructions: int
    depth: int
    two_qubit_gates: int
    precision: str
    batch_size: int
    jax_available: bool
    cpu_only: bool
    named_parameters: bool
    trainable_constants: bool
    correctness_debug: bool
    distributed: bool
    callable_builder: bool
    has_captured_builder: bool
    device_type: str = "cpu"
    triton_available: bool = False

    def key(self) -> tuple[int, int, int, int, str]:
        return (
            self.n_qubits,
            self.n_instructions,
            self.depth,
            self.two_qubit_gates,
            self.demand,
        )


@dataclass(frozen=True, slots=True)
class AutoBackendSelection:
    """One explainable auto-backend decision."""

    selected_backend: str
    reason: str
    excluded: Mapping[str, str]
    expected_calls: int
    evidence_id: str | None = None
    recheck_at: int | None = None

    def summary(self) -> dict[str, object]:
        """Return the stable diagnostics payload carried by ExecutionResult."""

        return {
            "reason": self.reason,
            "excluded": dict(self.excluded),
            "expected_calls": self.expected_calls,
            "evidence_id": self.evidence_id,
        }


def _break_even_costs(pytorch: RouteCosts, candidate: RouteCosts) -> int | None:
    """Smallest call count at which candidate total cost is below PyTorch's.

    ``first_call + (n - 1) * steady`` is the only cost model used here.  The
    candidate's steady-state advantage must be positive; otherwise no large
    enough horizon makes it the cheaper route and the selector keeps PyTorch.
    """

    saving = pytorch.steady_state_seconds - candidate.steady_state_seconds
    if saving <= 0.0:
        return None
    extra_start = candidate.first_call_seconds - pytorch.first_call_seconds
    if extra_start < 0.0:
        return 1
    return max(1, math.floor(extra_start / saving) + 2)


def _break_even(row: ModuleRouteEvidence) -> int | None:
    """Smallest call count at which the row's JAX route beats PyTorch."""

    return _break_even_costs(row.pytorch, row.jax)


def select_auto_backend(request: ModuleAutoBackendRequest) -> AutoBackendSelection:
    """Choose PyTorch or JAX for one ``backend="auto"`` Module request.

    Every exclusion is recorded.  Unknown workloads are not optimistically
    routed to JAX: no matching evidence means PyTorch with a reason.  ``recheck_at``
    tells the caller when a one-off call count reaches the evidence break-even;
    the caller may then repeat this decision without timing anything.
    """

    if request.expected_calls < 1:
        raise ValueError("expected_calls must be a positive integer")
    if request.demand not in _DEMANDS:
        raise ValueError(f"unsupported derivative demand {request.demand!r}")

    if request.device_type != "cpu":
        return _select_cuda_backend(request)

    excluded: dict[str, str] = {}
    if not request.jax_available:
        excluded[_JAX] = "jax_not_installed"
    if request.distributed:
        excluded[_JAX] = "distributed_execution_unsupported"
    if request.observable != "z_sum" or request.observable_qubits != tuple(
        range(request.n_qubits)
    ):
        excluded[_JAX] = "observable_not_in_evidence"
    if request.precision != "complex128":
        excluded[_JAX] = "precision_not_in_evidence"
    if request.batch_size != 1:
        excluded[_JAX] = "batch_shape_not_in_evidence"
    if not request.cpu_only:
        excluded[_JAX] = "device_not_in_evidence"
    if request.named_parameters:
        excluded[_JAX] = "named_parameter_groups_unsupported"
    if request.trainable_constants:
        excluded[_JAX] = "trainable_constants_unsupported"
    if request.correctness_debug:
        excluded[_JAX] = "correctness_debug_requires_eager"
    if not request.callable_builder or not request.has_captured_builder:
        excluded[_JAX] = "builder_not_in_evidence"

    if excluded:
        return AutoBackendSelection(
            selected_backend=_PYTORCH,
            reason="only_pytorch_eligible",
            excluded=excluded,
            expected_calls=request.expected_calls,
        )

    row = EVIDENCE_BY_KEY.get(
        (
            request.device_type,
            request.method,
            request.precision,
            *request.key(),
        )
    )
    if row is None:
        return AutoBackendSelection(
            selected_backend=_PYTORCH,
            reason="no_matching_evidence",
            excluded={_JAX: "no_matching_evidence"},
            expected_calls=request.expected_calls,
        )

    break_even = _break_even(row)
    if break_even is None:
        return AutoBackendSelection(
            selected_backend=_PYTORCH,
            reason="jax_steady_state_not_faster",
            excluded={_JAX: "jax_steady_state_not_faster"},
            expected_calls=request.expected_calls,
            evidence_id=row.evidence_id,
        )
    if request.expected_calls < break_even:
        return AutoBackendSelection(
            selected_backend=_PYTORCH,
            reason="expected_calls_below_break_even",
            excluded={_JAX: "expected_calls_below_break_even"},
            expected_calls=request.expected_calls,
            evidence_id=row.evidence_id,
            recheck_at=break_even,
        )
    return AutoBackendSelection(
        selected_backend=_JAX,
        reason="evidence_break_even_reached",
        excluded={},
        expected_calls=request.expected_calls,
        evidence_id=row.evidence_id,
    )


def _cuda_backend_exclusion(
    backend: str, request: ModuleAutoBackendRequest
) -> str | None:
    """Return the first ineligibility reason for one CUDA auto candidate."""

    if request.device_type != _CUDA:
        return "device_not_in_evidence"
    if backend == _JAX and not request.jax_available:
        return "jax_not_installed"
    if backend == _TRITON and not request.triton_available:
        return "triton_not_available"
    if request.distributed:
        return "distributed_execution_unsupported"
    if request.observable != "z_sum" or request.observable_qubits != tuple(
        range(request.n_qubits)
    ):
        return "observable_not_in_evidence"
    if request.batch_size != 1:
        return "batch_shape_not_in_evidence"
    if request.named_parameters:
        return "named_parameter_groups_unsupported"
    if request.trainable_constants:
        return "trainable_constants_unsupported"
    if request.correctness_debug:
        return "correctness_debug_requires_eager"
    if not request.callable_builder or not request.has_captured_builder:
        return "builder_not_in_evidence"
    return None


def _select_cuda_backend(request: ModuleAutoBackendRequest) -> AutoBackendSelection:
    """Choose among the evidenced CUDA candidates for one auto request.

    PyTorch is the baseline and the selector's cost model is the same
    first-call plus steady-state model as the CPU evidence path. A candidate is
    selected only when its total cost at the request's declared call horizon is
    below PyTorch's. No matching evidence keeps the conservative PyTorch route.
    """

    excluded: dict[str, str] = {}
    candidates: list[str] = []
    for backend in (_JAX, _TRITON):
        reason = _cuda_backend_exclusion(backend, request)
        if reason is None:
            candidates.append(backend)
        else:
            excluded[backend] = reason
    if not candidates:
        return AutoBackendSelection(
            selected_backend=_PYTORCH,
            reason="only_pytorch_eligible",
            excluded=excluded,
            expected_calls=request.expected_calls,
        )

    row = EVIDENCE_BY_KEY.get(
        (
            request.device_type,
            request.method,
            request.precision,
            *request.key(),
        )
    )
    if row is None:
        missing = dict.fromkeys(candidates, "no_matching_evidence")
        return AutoBackendSelection(
            selected_backend=_PYTORCH,
            reason="no_matching_evidence",
            excluded={**excluded, **missing},
            expected_calls=request.expected_calls,
        )

    candidate_costs: dict[str, RouteCosts] = {}
    for backend in candidates:
        costs = getattr(row, backend)
        if costs is None:
            excluded[backend] = "no_matching_evidence"
        else:
            candidate_costs[backend] = costs
    if not candidate_costs:
        return AutoBackendSelection(
            selected_backend=_PYTORCH,
            reason="no_matching_evidence",
            excluded={
                **excluded,
                **dict.fromkeys(candidates, "no_matching_evidence"),
            },
            expected_calls=request.expected_calls,
        )

    steps = request.expected_calls
    pytorch_total = row.pytorch.first_call_seconds + (steps - 1) * (
        row.pytorch.steady_state_seconds
    )
    totals = {
        backend: costs.first_call_seconds + (steps - 1) * costs.steady_state_seconds
        for backend, costs in candidate_costs.items()
    }
    winner = min(totals, key=totals.__getitem__)
    if totals[winner] < pytorch_total:
        return AutoBackendSelection(
            selected_backend=winner,
            reason="evidence_break_even_reached",
            excluded=excluded,
            expected_calls=steps,
            evidence_id=row.evidence_id,
        )

    break_evens = [
        value
        for backend, costs in candidate_costs.items()
        if (value := _break_even_costs(row.pytorch, costs)) is not None
    ]
    if break_evens:
        reason = "expected_calls_below_break_even"
        return AutoBackendSelection(
            selected_backend=_PYTORCH,
            reason=reason,
            excluded={
                **excluded,
                **dict.fromkeys(candidate_costs, reason),
            },
            expected_calls=steps,
            evidence_id=row.evidence_id,
            recheck_at=min(break_evens),
        )
    return AutoBackendSelection(
        selected_backend=_PYTORCH,
        reason="candidate_steady_state_not_faster",
        excluded={
            **excluded,
            **dict.fromkeys(candidate_costs, "candidate_steady_state_not_faster"),
        },
        expected_calls=steps,
        evidence_id=row.evidence_id,
    )


__all__ = (
    "AUTO_BACKEND",
    "AutoBackendSelection",
    "ModuleAutoBackendRequest",
    "select_auto_backend",
)
