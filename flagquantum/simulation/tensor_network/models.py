"""Native tensor network data structures and contraction runtime."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ..matrices import gate_entry

_Z_OBSERVABLE_NODE_CACHE: dict[
    tuple[int, tuple[int, ...], str, torch.dtype], tuple[torch.Tensor, ...]
] = {}

# One intermediate element is written once per contraction while a product
# combines a multiply and an addition. On an A800 in FP64 the write traffic
# costs roughly eight times as much as a product, so multistart candidates are
# ranked by peak first and ``cost + write_weight * writes`` second.
DEFAULT_WRITE_WEIGHT = 8


@dataclass(frozen=True)
class TensorNode:
    tensor: torch.Tensor
    axes: tuple[str, ...]
    name: str = ""


@dataclass(frozen=True)
class EinsumProgram:
    equation: str
    tensors: tuple[torch.Tensor, ...]

    def run(self) -> torch.Tensor:
        return torch.einsum(self.equation, *self.tensors)


class ContractionGraph:
    def __init__(self, nodes: Sequence[TensorNode] = ()) -> None:
        self.nodes = list(nodes)

    def add(
        self, tensor: torch.Tensor, axes: Sequence[str], name: str = ""
    ) -> TensorNode:
        node = TensorNode(tensor=tensor, axes=tuple(axes), name=name)
        self.nodes.append(node)
        return node

    def to_einsum(self, output_axes: Sequence[str]) -> EinsumProgram:
        inputs = ["".join(node.axes) for node in self.nodes]
        equation = ",".join(inputs) + "->" + "".join(output_axes)
        return EinsumProgram(equation, tuple(node.tensor for node in self.nodes))


@dataclass(frozen=True)
class TensorNetworkNode:
    """Integer-labeled tensor network node used by the PyTorch sublist einsum."""

    tensor: torch.Tensor
    labels: tuple[int, ...]
    name: str = ""
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ContractionPathStep:
    """A lightweight contraction path record for inspection and future tuning."""

    node_index: int
    name: str
    labels: tuple[int, ...]
    shape: tuple[int, ...]


@dataclass(frozen=True)
class PairContractionStep:
    """A concrete pairwise tensor contraction step."""

    step: int
    left: str
    right: str
    left_labels: tuple[int, ...]
    right_labels: tuple[int, ...]
    output_labels: tuple[int, ...]
    output_shape: tuple[int, ...]
    estimated_cost: int
    intermediate_size: int


@dataclass(frozen=True)
class TensorNetworkContractionProfile:
    """Cost profile for a planned tensor-network contraction path."""

    strategy: str
    estimated_cost: int
    peak_size: int
    n_steps: int
    output_size: int
    n_slices: int = 1
    sliced_labels: tuple[int, ...] = ()
    total_intermediate_size: int = 0
    contraction_path_source: str = "native"

    def summary(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "estimated_cost": self.estimated_cost,
            "peak_size": self.peak_size,
            "n_steps": self.n_steps,
            "output_size": self.output_size,
            "n_slices": self.n_slices,
            "sliced_labels": self.sliced_labels,
            "total_intermediate_size": self.total_intermediate_size,
            "contraction_path_source": self.contraction_path_source,
        }


@dataclass(frozen=True)
class TensorNetworkSlicingPlan:
    """Internal-edge slicing plan for bounded-memory contraction."""

    sliced_labels: tuple[int, ...]
    slice_shape: tuple[int, ...]
    n_slices: int
    per_slice_cost: int
    total_estimated_cost: int
    peak_size: int
    target_peak_size: int | None = None
    baseline_estimated_cost: int = 0
    recomputation_factor: float = 1.0
    budget_satisfied: bool = True
    element_size_bytes: int = 0
    peak_bytes: int = 0
    target_peak_bytes: int | None = None
    reduction_method: str = "kahan_compensated"
    contraction_path: tuple[PairContractionStep, ...] = ()
    contraction_path_source: str = "native"
    canonicalize_unit_extent_labels: bool = False

    def validate_economics(
        self,
        *,
        max_slices: int | None = 4096,
        max_recomputation_factor: float | None = 64.0,
    ) -> None:
        """Fail closed when slicing saves memory through excessive recomputation."""

        if max_slices is not None and int(max_slices) < 1:
            raise ValueError("max_slices must be >= 1 or None")
        if (
            max_recomputation_factor is not None
            and float(max_recomputation_factor) < 1.0
        ):
            raise ValueError("max_recomputation_factor must be >= 1 or None")
        blockers = []
        if max_slices is not None and self.n_slices > int(max_slices):
            blockers.append(
                f"slice_count={self.n_slices} exceeds max_slices={int(max_slices)}"
            )
        if max_recomputation_factor is not None and self.recomputation_factor > float(
            max_recomputation_factor
        ):
            blockers.append(
                f"recomputation_factor={self.recomputation_factor:.6g} exceeds "
                f"max_recomputation_factor={float(max_recomputation_factor):.6g}"
            )
        if blockers:
            raise ValueError(
                "tensor-network slicing rejected by economics preflight: "
                + "; ".join(blockers)
            )

    def summary(self) -> dict[str, Any]:
        return {
            "sliced_labels": self.sliced_labels,
            "slice_shape": self.slice_shape,
            "n_slices": self.n_slices,
            "per_slice_cost": self.per_slice_cost,
            "total_estimated_cost": self.total_estimated_cost,
            "peak_size": self.peak_size,
            "target_peak_size": self.target_peak_size,
            "baseline_estimated_cost": self.baseline_estimated_cost,
            "recomputation_factor": self.recomputation_factor,
            "budget_satisfied": self.budget_satisfied,
            "element_size_bytes": self.element_size_bytes,
            "peak_bytes": self.peak_bytes,
            "target_peak_bytes": self.target_peak_bytes,
            "reduction_method": self.reduction_method,
            "contraction_path_source": self.contraction_path_source,
            "contraction_path_steps": len(self.contraction_path),
            "canonicalize_unit_extent_labels": self.canonicalize_unit_extent_labels,
        }


class _TensorNetworkPathPlan:
    """Shared contraction-path and slicing surface for tensor-network plans.

    ``TensorNetworkContractionPlan`` and ``TensorNetworkExpectationPlan`` select
    contraction paths, estimate their cost, and plan slicing over the same
    ``nodes`` and ``output_labels``. Only the network being contracted differs,
    so those methods are defined once here. Subclasses remain frozen dataclasses
    that declare their own fields, and each defines its own ``contract`` and
    ``summary`` because a state network returns amplitudes while a direct
    expectation network returns an observable expectation tensor.
    """

    nodes: tuple[TensorNetworkNode, ...]
    output_labels: tuple[int, ...]

    def greedy_path(self) -> tuple[PairContractionStep, ...]:
        """Return the native greedy pairwise contraction path."""

        from .path_search import _contract_nodes_greedy

        _, steps = _contract_nodes_greedy(self.nodes, self.output_labels, dry_run=True)
        return steps

    def memory_greedy_path(self) -> tuple[PairContractionStep, ...]:
        """Return a memory-first greedy path that minimizes peak intermediates."""

        from .path_search import _contract_nodes_greedy

        _, steps = _contract_nodes_greedy(
            self.nodes, self.output_labels, dry_run=True, objective="memory"
        )
        return steps

    def quality_greedy_path(self) -> tuple[PairContractionStep, ...]:
        """Return a connected-first greedy path for large sparse networks."""

        from .path_search import _contract_nodes_greedy

        _, steps = _contract_nodes_greedy(
            self.nodes, self.output_labels, dry_run=True, objective="quality"
        )
        return steps

    def quality_multistart_path(
        self,
        *,
        repeats: int = 4,
        triton_device: torch.device | None = None,
        write_weight: int = DEFAULT_WRITE_WEIGHT,
    ) -> tuple[PairContractionStep, ...]:
        """Choose among a baseline and seeded greedy paths.

        Pass a CUDA device to batch the final score reductions with Triton.
        Candidate generation stays on the host. The default uses Python integers.
        Candidates are ranked by peak first, then product count plus
        ``write_weight`` times the intermediate write traffic.
        """

        from .path_search import _contract_nodes_quality_multistart

        return _contract_nodes_quality_multistart(
            self.nodes,
            self.output_labels,
            repeats=repeats,
            triton_device=triton_device,
            write_weight=write_weight,
        )

    def device_multistart_path(
        self,
        *,
        device: torch.device,
        repeats: int = 128,
        seed: int = 0,
        max_time: float | None = None,
        write_weight: int = DEFAULT_WRITE_WEIGHT,
    ) -> tuple[PairContractionStep, ...]:
        """Search binary networks of up to 512 nodes with device-native random trials.

        Requires CUDA and Triton. The device RNG differs from Python's RNG.
        Only the selected path is reconstructed as host step records.
        Above 128 nodes the network must use connected binary bonds.
        max_time is a soft deadline in seconds checked after each batch.
        repeats caps random trials regardless of the deadline.
        """
        from .device_search import search_device_trials

        return search_device_trials(
            self.nodes,
            self.output_labels,
            device=device,
            repeats=repeats,
            seed=seed,
            max_time=max_time,
            write_weight=write_weight,
        ).steps

    def quality_reconfigured_path(self) -> tuple[PairContractionStep, ...]:
        """Return a multi-start path with bounded exact subtree replacement."""

        from .path_search import _contract_nodes_quality_reconfigured

        return _contract_nodes_quality_reconfigured(self.nodes, self.output_labels)

    def beam_path(
        self,
        *,
        beam_width: int = 8,
        write_weight: int = DEFAULT_WRITE_WEIGHT,
    ) -> tuple[PairContractionStep, ...]:
        """Return a beam-search contraction path."""

        from .path_search import _contract_nodes_beam

        _, steps = _contract_nodes_beam(
            self.nodes,
            self.output_labels,
            dry_run=True,
            beam_width=beam_width,
            write_weight=write_weight,
        )
        return steps

    def optimal_path(
        self,
        *,
        max_nodes: int = 7,
        write_weight: int = DEFAULT_WRITE_WEIGHT,
    ) -> tuple[PairContractionStep, ...]:
        """Return an exact small-network path, falling back to beam for larger networks."""

        from .path_search import _contract_nodes_optimal

        _, steps = _contract_nodes_optimal(
            self.nodes,
            self.output_labels,
            dry_run=True,
            max_nodes=max_nodes,
            write_weight=write_weight,
        )
        return steps

    def contraction_profile(
        self,
        strategy: str = "greedy",
        *,
        max_intermediate_size: int | None = None,
        max_intermediate_bytes: int | None = None,
        sliced_labels: Sequence[int] | None = None,
        beam_width: int = 8,
    ) -> TensorNetworkContractionProfile:
        """Return a detailed native contraction profile for planning and benchmarking."""

        from .contraction import _contraction_profile

        return _contraction_profile(
            self.nodes,
            self.output_labels,
            strategy=strategy,
            max_intermediate_size=max_intermediate_size,
            max_intermediate_bytes=max_intermediate_bytes,
            sliced_labels=sliced_labels,
            beam_width=beam_width,
        )

    def contraction_cost(self, strategy: str = "greedy") -> dict[str, int]:
        """Estimate contraction cost and peak intermediate tensor size."""

        profile = self.contraction_profile(strategy)
        out = {
            "estimated_cost": profile.estimated_cost,
            "peak_size": profile.peak_size,
        }
        if profile.n_slices != 1:
            out["n_slices"] = profile.n_slices
        return out

    def slicing_plan(
        self,
        *,
        max_intermediate_size: int | None = None,
        max_intermediate_bytes: int | None = None,
        sliced_labels: Sequence[int] | None = None,
        contraction_strategy: str = "quality_multistart",
    ) -> TensorNetworkSlicingPlan:
        """Plan internal-edge slicing for bounded-memory contraction."""

        from .contraction import _build_slicing_plan

        return _build_slicing_plan(
            self.nodes,
            self.output_labels,
            max_intermediate_size=max_intermediate_size,
            max_intermediate_bytes=max_intermediate_bytes,
            sliced_labels=sliced_labels,
            contraction_strategy=contraction_strategy,
        )

    def cotengra_slicing_plan(
        self,
        *,
        target_peak_elements: int,
        max_repeats: int = 16,
        minimize: str = "write",
        parallel: bool | int | str = False,
        methods: Sequence[str] | str | None = None,
        seed: int = 0,
        target_slices: int | None = None,
        planner_backend: str | None = None,
    ) -> TensorNetworkSlicingPlan:
        """Plan contraction and slicing using native greedy search by default.

        Omit methods for internal-only slicing. Select a greedy-family method
        list for hyperparameter trials. Use planner_backend="reference" for
        the optional external cotengra optimizer and its method defaults.
        """

        from .contraction import _cotengra_slicing_plan

        return _cotengra_slicing_plan(
            self.nodes,
            self.output_labels,
            target_peak_elements=target_peak_elements,
            max_repeats=max_repeats,
            minimize=minimize,
            parallel=parallel,
            methods=methods,
            seed=seed,
            target_slices=target_slices,
            planner_backend=planner_backend,
        )

    def contract_slicing_plan(self, slicing: TensorNetworkSlicingPlan) -> torch.Tensor:
        """Execute a precomputed native or external slicing plan."""

        from .contraction import _contract_nodes_with_slicing_plan

        return _contract_nodes_with_slicing_plan(
            self.nodes, self.output_labels, slicing
        )

    def reslice_external_plan(
        self,
        slicing: TensorNetworkSlicingPlan,
        *,
        target_slices: int,
    ) -> TensorNetworkSlicingPlan:
        """Add low-cost slice axes to an imported contraction path."""

        from .contraction import _reslice_external_slicing_plan

        return _reslice_external_slicing_plan(
            self.nodes,
            self.output_labels,
            slicing,
            target_slices=target_slices,
        )


@dataclass(frozen=True)
class TensorNetworkContractionPlan(_TensorNetworkPathPlan):
    """Tensor network contraction plan generated from a circuit IR."""

    n_qubits: int
    bsz: int
    nodes: tuple[TensorNetworkNode, ...]
    output_labels: tuple[int, ...]
    path: tuple[ContractionPathStep, ...]
    program_cache: dict[tuple[Any, ...], Any] | None = None

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        return len({label for node in self.nodes for label in node.labels})

    def contract(
        self,
        *,
        strategy: str = "greedy",
        max_intermediate_size: int | None = None,
        max_intermediate_bytes: int | None = None,
        sliced_labels: Sequence[int] | None = None,
        beam_width: int = 8,
    ) -> torch.Tensor:
        from .contraction import _contract_nodes_sliced
        from .path_search import (
            _contract_nodes_beam,
            _contract_nodes_greedy,
            _contract_nodes_optimal,
        )

        if strategy in {"greedy", "memory_greedy", "quality_greedy"}:
            objective = {
                "greedy": "balanced",
                "memory_greedy": "memory",
                "quality_greedy": "quality",
            }[strategy]
            result, _ = _contract_nodes_greedy(
                self.nodes, self.output_labels, objective=objective
            )
            return result.reshape(self.bsz, 2**self.n_qubits)
        if strategy == "beam":
            result, _ = _contract_nodes_beam(
                self.nodes, self.output_labels, beam_width=beam_width
            )
            return result.reshape(self.bsz, 2**self.n_qubits)
        if strategy == "optimal":
            result, _ = _contract_nodes_optimal(self.nodes, self.output_labels)
            return result.reshape(self.bsz, 2**self.n_qubits)
        if strategy in {"sliced", "auto_sliced", "beam_sliced", "quality_sliced"}:
            sliced_strategy = {
                "beam_sliced": "beam",
                "quality_sliced": "quality_multistart",
            }.get(strategy, "greedy")
            result, _ = _contract_nodes_sliced(
                self.nodes,
                self.output_labels,
                max_intermediate_size=max_intermediate_size,
                max_intermediate_bytes=max_intermediate_bytes,
                sliced_labels=sliced_labels,
                contraction_strategy=sliced_strategy,
                beam_width=beam_width,
            )
            return result.reshape(self.bsz, 2**self.n_qubits)
        if strategy != "einsum":
            raise ValueError(
                "strategy must be 'greedy', 'memory_greedy', 'quality_greedy', 'beam', 'optimal', 'einsum', 'sliced', 'auto_sliced', or 'beam_sliced'."
            )
        operands: list[Any] = []
        for node in self.nodes:
            operands.extend([node.tensor, list(node.labels)])
        operands.append(list(self.output_labels))
        result = torch.einsum(*operands)
        return result.reshape(self.bsz, 2**self.n_qubits)

    def summary(self) -> dict[str, Any]:
        return {
            "state_mode": "tensor_network",
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "n_qubits": self.n_qubits,
            "path_length": len(self.path),
            "greedy_cost": self.contraction_cost("greedy")["estimated_cost"],
            "greedy_peak_size": self.contraction_cost("greedy")["peak_size"],
            "memory_greedy_cost": self.contraction_cost("memory_greedy")[
                "estimated_cost"
            ],
            "memory_greedy_peak_size": self.contraction_cost("memory_greedy")[
                "peak_size"
            ],
            "beam_cost": self.contraction_profile("beam").estimated_cost,
            "beam_peak_size": self.contraction_profile("beam").peak_size,
        }


@dataclass(frozen=True)
class CompiledTNNode:
    labels: tuple[int, ...]
    name: str
    metadata: Mapping[str, Any] | None


@dataclass(frozen=True)
class CompiledTNContractionBucket:
    equation: str
    batched_equation: str
    operations: tuple[tuple[Any, ...], ...]


@dataclass(frozen=True)
class CompiledTNContractionStage:
    buckets: tuple[CompiledTNContractionBucket, ...]


@dataclass(frozen=True)
class CompiledTNStagePlan:
    stages: tuple[CompiledTNContractionStage, ...]
    output_labels: tuple[int, ...]


@dataclass(frozen=True)
class CompiledTNProgram:
    """Immutable TN topology with dynamic tensor binding slots."""

    n_qubits: int
    bsz: int
    nodes: tuple[CompiledTNNode, ...]
    output_labels: tuple[int, ...]
    path: tuple[ContractionPathStep, ...]

    @classmethod
    def compile(cls, plan: TensorNetworkContractionPlan) -> "CompiledTNProgram":
        return cls(
            n_qubits=plan.n_qubits,
            bsz=plan.bsz,
            nodes=tuple(
                CompiledTNNode(node.labels, node.name, node.metadata)
                for node in plan.nodes
            ),
            output_labels=plan.output_labels,
            path=plan.path,
        )

    def bind(
        self,
        tensors: Sequence[torch.Tensor],
        *,
        program_cache: dict[tuple[Any, ...], Any] | None = None,
    ) -> TensorNetworkContractionPlan:
        if len(tensors) != len(self.nodes):
            raise RuntimeError("compiled TN tensor slot count changed")
        return TensorNetworkContractionPlan(
            n_qubits=self.n_qubits,
            bsz=self.bsz,
            nodes=tuple(
                TensorNetworkNode(tensor, node.labels, node.name, node.metadata)
                for tensor, node in zip(tensors, self.nodes, strict=True)
            ),
            output_labels=self.output_labels,
            path=self.path,
            program_cache=program_cache,
        )


@dataclass(frozen=True)
class CompiledTNObservableProgram:
    """Shared bra-ket program for a batch of single-qubit Z observables."""

    n_qubits: int
    qubits: tuple[int, ...]

    def bind(
        self, ket_plan: TensorNetworkContractionPlan
    ) -> TensorNetworkExpectationPlan:
        """Attach concrete tensors to this observable program's slots.

        The program fixes an order for its slots, so the tensors are matched by
        position and a wrong count is refused rather than truncated or padded: a
        short list would otherwise bind the wrong tensor to a qubit and produce a
        plausible-looking expectation value.
        """
        from .contraction import _clone_nodes_with_offset

        if ket_plan.n_qubits != self.n_qubits:
            raise RuntimeError("compiled TN observable qubit count changed")
        max_label = max(
            (label for node in ket_plan.nodes for label in node.labels), default=0
        )
        offset = max_label + 1
        observable_label = 2 * offset
        ket_nodes = _clone_nodes_with_offset(ket_plan.nodes, offset=0, conjugate=False)
        bra_nodes = _clone_nodes_with_offset(
            ket_plan.nodes, offset=offset, conjugate=True
        )
        ket_outputs = ket_plan.output_labels
        bra_outputs = tuple(label + offset for label in ket_outputs)
        batch_label = ket_outputs[0]
        bra_batch_label = bra_outputs[0]
        nodes: list[TensorNetworkNode] = list(ket_nodes) + list(bra_nodes)
        reference = ket_plan.nodes[0].tensor
        nodes.append(
            TensorNetworkNode(
                tensor=_identity_size_like(reference, ket_plan.bsz),
                labels=(batch_label, bra_batch_label),
                name="batch_identity",
            )
        )
        key = (
            self.n_qubits,
            self.qubits,
            str(reference.device),
            reference.dtype,
        )
        matrices = _Z_OBSERVABLE_NODE_CACHE.get(key)
        if matrices is None:
            identity = _identity_matrix_like(reference)
            z_gate = gate_entry("z")
            if not isinstance(z_gate, torch.Tensor):
                raise ValueError("Z observables require a fixed gate matrix.")
            z_matrix = z_gate.to(device=reference.device, dtype=reference.dtype)
            built = []
            for qubit in range(self.n_qubits):
                batch = identity.expand(len(self.qubits), 2, 2).clone()
                for observable, target in enumerate(self.qubits):
                    if qubit == target:
                        batch[observable] = z_matrix
                built.append(batch)
            matrices = tuple(built)
            _Z_OBSERVABLE_NODE_CACHE[key] = matrices
        for qubit, matrix in enumerate(matrices):
            nodes.append(
                TensorNetworkNode(
                    tensor=matrix,
                    labels=(
                        observable_label,
                        bra_outputs[qubit + 1],
                        ket_outputs[qubit + 1],
                    ),
                    name=f"z_batch_{qubit}",
                    metadata={"qubit": qubit},
                )
            )
        path = tuple(
            ContractionPathStep(
                node_index=index,
                name=node.name,
                labels=node.labels,
                shape=tuple(node.tensor.shape),
            )
            for index, node in enumerate(nodes)
        )
        return TensorNetworkExpectationPlan(
            n_qubits=self.n_qubits,
            bsz=ket_plan.bsz,
            nodes=tuple(nodes),
            output_labels=(batch_label, observable_label),
            observable_qubits=self.qubits,
            path=path,
        )


@dataclass(frozen=True)
class TensorNetworkExpectationPlan(_TensorNetworkPathPlan):
    """Direct bra-operator-ket tensor-network expectation plan."""

    n_qubits: int
    bsz: int
    nodes: tuple[TensorNetworkNode, ...]
    output_labels: tuple[int, ...]
    observable_qubits: tuple[int, ...]
    path: tuple[ContractionPathStep, ...]

    def contract(
        self,
        *,
        strategy: str = "greedy",
        max_intermediate_size: int | None = None,
        max_intermediate_bytes: int | None = None,
        sliced_labels: Sequence[int] | None = None,
        beam_width: int = 8,
    ) -> torch.Tensor:
        from .contraction import _contract_nodes_sliced
        from .path_search import (
            _contract_nodes_beam,
            _contract_nodes_greedy,
            _contract_nodes_optimal,
        )

        if strategy in {"greedy", "memory_greedy", "quality_greedy"}:
            objective = {
                "greedy": "balanced",
                "memory_greedy": "memory",
                "quality_greedy": "quality",
            }[strategy]
            result, _ = _contract_nodes_greedy(
                self.nodes, self.output_labels, objective=objective
            )
            return result
        if strategy == "beam":
            result, _ = _contract_nodes_beam(
                self.nodes, self.output_labels, beam_width=beam_width
            )
            return result
        if strategy == "optimal":
            result, _ = _contract_nodes_optimal(self.nodes, self.output_labels)
            return result
        if strategy in {"sliced", "auto_sliced", "beam_sliced", "quality_sliced"}:
            sliced_strategy = {
                "beam_sliced": "beam",
                "quality_sliced": "quality_multistart",
            }.get(strategy, "greedy")
            result, _ = _contract_nodes_sliced(
                self.nodes,
                self.output_labels,
                max_intermediate_size=max_intermediate_size,
                max_intermediate_bytes=max_intermediate_bytes,
                sliced_labels=sliced_labels,
                contraction_strategy=sliced_strategy,
                beam_width=beam_width,
            )
            return result
        if strategy != "einsum":
            raise ValueError(
                "strategy must be 'greedy', 'memory_greedy', 'quality_greedy', 'beam', 'optimal', 'einsum', 'sliced', 'auto_sliced', or 'beam_sliced'."
            )
        operands: list[Any] = []
        for node in self.nodes:
            operands.extend([node.tensor, list(node.labels)])
        operands.append(list(self.output_labels))
        return torch.einsum(*operands)

    def summary(self) -> dict[str, Any]:
        return {
            "state_mode": "tensor_network",
            "contraction": "expectation",
            "n_nodes": len(self.nodes),
            "n_edges": len({label for node in self.nodes for label in node.labels}),
            "n_qubits": self.n_qubits,
            "observable_wires": self.observable_qubits,
            "path_length": len(self.path),
            "greedy_cost": self.contraction_cost("greedy")["estimated_cost"],
            "greedy_peak_size": self.contraction_cost("greedy")["peak_size"],
            "memory_greedy_cost": self.contraction_cost("memory_greedy")[
                "estimated_cost"
            ],
            "memory_greedy_peak_size": self.contraction_cost("memory_greedy")[
                "peak_size"
            ],
            "beam_cost": self.contraction_profile("beam").estimated_cost,
            "beam_peak_size": self.contraction_profile("beam").peak_size,
        }


def _identity_matrix_like(reference: torch.Tensor) -> torch.Tensor:
    return torch.eye(2, dtype=reference.dtype, device=reference.device)


def _identity_size_like(reference: torch.Tensor, size: int) -> torch.Tensor:
    return torch.eye(int(size), dtype=reference.dtype, device=reference.device)
