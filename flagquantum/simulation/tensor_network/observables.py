"""Tensor-network observable plans and Pauli MPO construction."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from typing import Any

import torch

from ..matrices import gate_entry
from .contraction import (
    _build_slicing_plan,
    _clone_nodes_with_offset,
    _contract_nodes_sliced,
    contract_nodes_with_byte_budget,
)
from .local import ensure_local_tensor_network_plan
from .models import (
    ContractionPathStep,
    TensorNetworkContractionPlan,
    TensorNetworkExpectationPlan,
    TensorNetworkNode,
)
from .path_search import _contract_nodes_greedy

_PAULI_MPO_CORE_CACHE: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, ...]] = (
    OrderedDict()
)
_PAULI_MPO_CORE_CACHE_LIMIT = 32


def _identity_matrix_like(reference: torch.Tensor) -> torch.Tensor:
    return torch.eye(2, dtype=reference.dtype, device=reference.device)


def _identity_size_like(reference: torch.Tensor, size: int) -> torch.Tensor:
    return torch.eye(int(size), dtype=reference.dtype, device=reference.device)


def _fixed_gate_matrix_like(name: str, reference: torch.Tensor) -> torch.Tensor:
    matrix = gate_entry(name)
    if not isinstance(matrix, torch.Tensor):
        raise ValueError("Tensor-network observables require fixed gate matrices.")
    return matrix.to(device=reference.device, dtype=reference.dtype)


def _compress_pauli_sum_mpo(
    coefficients: torch.Tensor,
    local_products: Sequence[Sequence[torch.Tensor]],
    *,
    relative_tolerance: float = 1e-14,
    compression_device: torch.device | str | None = None,
) -> tuple[torch.Tensor, ...]:
    """Exactly compress a direct-sum Pauli MPO on an explicit device."""

    output_device = coefficients.device
    if compression_device is not None:
        compression_device = torch.device(compression_device)
        coefficients = coefficients.to(compression_device)
        local_products = tuple(
            tuple(matrix.to(compression_device) for matrix in product)
            for product in local_products
        )

    term_count = len(local_products)
    n_qubits = len(local_products[0])
    physical_dim = 4
    local_by_wire = tuple(
        torch.stack(tuple(product[qubit] for product in local_products))
        for qubit in range(n_qubits)
    )
    cores = [
        (coefficients[:, None, None] * local_by_wire[0]).reshape(
            1, term_count, physical_dim
        )
    ]
    diagonal = torch.eye(
        term_count, dtype=coefficients.dtype, device=coefficients.device
    )
    for qubit in range(1, n_qubits - 1):
        core = diagonal[:, :, None, None] * local_by_wire[qubit][:, None, :, :]
        cores.append(core.reshape(term_count, term_count, physical_dim))
    cores.append(local_by_wire[-1].reshape(term_count, 1, physical_dim))

    for qubit in range(n_qubits - 1):
        left_rank, right_rank, _ = cores[qubit].shape
        matrix = (
            cores[qubit].permute(0, 2, 1).reshape(left_rank * physical_dim, right_rank)
        )
        left, singular, right = torch.linalg.svd(matrix, full_matrices=False)
        threshold = relative_tolerance * singular[0]
        rank = max(1, int(torch.count_nonzero(singular > threshold)))
        left = left[:, :rank]
        transfer = singular[:rank, None] * right[:rank, :]
        cores[qubit] = left.reshape(left_rank, physical_dim, rank).permute(0, 2, 1)
        next_right = cores[qubit + 1].shape[1]
        cores[qubit + 1] = torch.matmul(
            transfer, cores[qubit + 1].reshape(right_rank, -1)
        ).reshape(rank, next_right, physical_dim)
    return tuple(
        core.reshape(core.shape[0], core.shape[1], 2, 2).to(output_device)
        for core in cores
    )


def _cached_pauli_sum_mpo(
    coefficients: torch.Tensor,
    local_products: Sequence[Sequence[torch.Tensor]],
    *,
    signature: tuple[Any, ...],
    compression_device: torch.device | str | None = None,
) -> tuple[torch.Tensor, ...]:
    """Reuse static observable compression within one process."""

    key = (
        signature,
        str(coefficients.device),
        coefficients.dtype,
        None if compression_device is None else str(torch.device(compression_device)),
        tuple(tuple(matrix.dtype for matrix in product) for product in local_products),
    )
    cached = _PAULI_MPO_CORE_CACHE.get(key)
    if cached is not None:
        _PAULI_MPO_CORE_CACHE.move_to_end(key)
        return cached
    cores = _compress_pauli_sum_mpo(
        coefficients,
        local_products,
        compression_device=compression_device,
    )
    _PAULI_MPO_CORE_CACHE[key] = cores
    _PAULI_MPO_CORE_CACHE.move_to_end(key)
    while len(_PAULI_MPO_CORE_CACHE) > _PAULI_MPO_CORE_CACHE_LIMIT:
        _PAULI_MPO_CORE_CACHE.popitem(last=False)
    return cores


def _path(
    nodes: Sequence[TensorNetworkNode], *, start: int = 0
) -> tuple[ContractionPathStep, ...]:
    return tuple(
        ContractionPathStep(
            node_index=index,
            name=node.name,
            labels=node.labels,
            shape=tuple(node.tensor.shape),
        )
        for index, node in enumerate(nodes, start)
    )


def _require_observable_qubits(qubits: Iterable[int], n_qubits: int) -> None:
    """Refuse an observable qubit the state does not have.

    Each per-qubit loop covers ``range(n_qubits)``, so a qubit outside that range
    addresses no leg of the network and is dropped rather than refused: the
    contraction then returns the identity on that qubit, which is a finite value
    belonging to a different operator than the caller named. The state's own
    ``expectation_ps`` already refuses this; the plan builders are reachable
    directly, so they refuse it too.
    """

    if any(qubit < 0 or qubit >= n_qubits for qubit in qubits):
        raise ValueError("observable qubit index out of range")


@lru_cache(maxsize=4)
def _expectation_prefix(
    layout: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
) -> tuple[int, tuple[ContractionPathStep, ...]]:
    """Cache only immutable ket and bra descriptors, never tensors or metadata."""
    offset = 1 + max((label for _, labels, _ in layout for label in labels), default=0)
    ket = tuple(
        ContractionPathStep(i, "ket:" + name, labels, shape)
        for i, (name, labels, shape) in enumerate(layout)
    )
    bra = tuple(
        ContractionPathStep(
            len(layout) + i, "bra:" + name, tuple(k + offset for k in labels), shape
        )
        for i, (name, labels, shape) in enumerate(layout)
    )
    return offset, ket + bra


def build_tensor_network_expectation(
    plan_or_circuit: TensorNetworkContractionPlan | Any,
    *,
    z: Sequence[int] | None = None,
    x: Sequence[int] | None = None,
    y: Sequence[int] | None = None,
) -> TensorNetworkExpectationPlan:
    """Build a direct tensor-network expectation plan for a Pauli product."""

    return _bind_expectation(
        ensure_local_tensor_network_plan(plan_or_circuit), x=x, y=y, z=z
    )


def _bind_expectation(
    ket_plan: TensorNetworkContractionPlan,
    *,
    x: Sequence[int] | None,
    y: Sequence[int] | None,
    z: Sequence[int] | None,
    share_constants: bool = False,
) -> TensorNetworkExpectationPlan:
    """Only the trainer consumes a private, read-only plan within one step."""
    x_set, y_set, z_set = set(x or ()), set(y or ()), set(z or ())
    if (x_set & y_set) or (x_set & z_set) or (y_set & z_set):
        raise ValueError("A qubit can appear in only one of x, y, or z.")
    _require_observable_qubits(x_set | y_set | z_set, ket_plan.n_qubits)

    source = ket_plan.nodes
    # Bind each call's tensors and metadata, including fresh conjugate views.
    # Avoid caching large or shape-polymorphic plans.
    # Training can reuse the ket and bra descriptors across updates for
    # the full 4,096-node projection budget. The public builder keeps its limit.
    prefix: tuple[ContractionPathStep, ...] = ()
    if (
        ket_plan.program_cache is not None
        and 0 < len(source) <= (2048 if share_constants else 1024)
        and not torch.compiler.is_compiling()
    ):
        offset, prefix = _expectation_prefix(
            tuple((n.name, tuple(n.labels), tuple(n.tensor.shape)) for n in source)
        )
        nodes = [
            TensorNetworkNode(n.tensor, step.labels, step.name, n.metadata)
            for n, step in zip(source, prefix[: len(source)], strict=True)
        ]
        # The training ket already shares zero states and fixed gates.
        # Reuse their conjugate views by object identity within this binding.
        views: dict[int, torch.Tensor] = {}
        for n, step in zip(source, prefix[len(source) :], strict=True):
            if share_constants and not n.tensor.requires_grad:
                key = id(n.tensor)
                if key not in views:
                    views[key] = torch.conj(n.tensor)
                bra = views[key]
            else:
                bra = torch.conj(n.tensor)
            nodes.append(TensorNetworkNode(bra, step.labels, step.name, n.metadata))
    else:
        offset = 1 + max((label for n in source for label in n.labels), default=0)
        nodes = list(_clone_nodes_with_offset(source, offset=0, conjugate=False))
        nodes.extend(_clone_nodes_with_offset(source, offset=offset, conjugate=True))
    ket_outputs = ket_plan.output_labels
    bra_outputs = tuple(label + offset for label in ket_outputs)
    batch_label = ket_outputs[0]
    reference = (
        ket_plan.nodes[0].tensor
        if ket_plan.nodes
        else torch.empty((), dtype=torch.complex64)
    )
    nodes.append(
        TensorNetworkNode(
            tensor=_identity_size_like(reference, ket_plan.bsz),
            labels=(batch_label, bra_outputs[0]),
            name="batch_identity",
        )
    )
    observable_qubits = tuple(sorted(x_set | y_set | z_set))
    matrices: dict[str | None, torch.Tensor] = {}
    for qubit in range(ket_plan.n_qubits):
        name = (
            "x"
            if qubit in x_set
            else "y" if qubit in y_set else "z" if qubit in z_set else None
        )
        if name not in matrices or not share_constants:
            matrices[name] = (
                _identity_matrix_like(reference)
                if name is None
                else _fixed_gate_matrix_like(name, reference)
            )
        matrix = matrices[name]
        nodes.append(
            TensorNetworkNode(
                tensor=matrix,
                labels=(bra_outputs[qubit + 1], ket_outputs[qubit + 1]),
                name=f"obs_{qubit}",
                metadata={"qubit": qubit},
            )
        )
    return TensorNetworkExpectationPlan(
        n_qubits=ket_plan.n_qubits,
        bsz=ket_plan.bsz,
        nodes=tuple(nodes),
        output_labels=(batch_label,),
        observable_qubits=observable_qubits,
        path=prefix + _path(nodes[len(prefix) :], start=len(prefix)),
    )


def build_tensor_network_hamiltonian_expectation(
    plan_or_circuit: TensorNetworkContractionPlan | Any,
    hamiltonian: Any,
    *,
    compression_device: torch.device | str | None = None,
) -> TensorNetworkExpectationPlan:
    """Build one exact MPO tensor network for a sum of Pauli products."""

    ket_plan = ensure_local_tensor_network_plan(plan_or_circuit)
    terms = tuple(getattr(hamiltonian, "terms", ()))
    if not terms:
        raise ValueError("tensor-network Hamiltonian expectation requires terms")
    max_label = max(
        (label for node in ket_plan.nodes for label in node.labels), default=0
    )
    offset = max_label + 1
    ket_nodes = _clone_nodes_with_offset(ket_plan.nodes, offset=0, conjugate=False)
    bra_nodes = _clone_nodes_with_offset(ket_plan.nodes, offset=offset, conjugate=True)
    ket_outputs = ket_plan.output_labels
    bra_outputs = tuple(label + offset for label in ket_outputs)
    batch_label = ket_outputs[0]
    nodes: list[TensorNetworkNode] = list(ket_nodes) + list(bra_nodes)
    reference = ket_plan.nodes[0].tensor
    nodes.append(
        TensorNetworkNode(
            tensor=_identity_size_like(reference, ket_plan.bsz),
            labels=(batch_label, bra_outputs[0]),
            name="batch_identity",
        )
    )
    identity = _identity_matrix_like(reference)
    pauli_matrices = {
        name: _fixed_gate_matrix_like(name, reference) for name in ("x", "y", "z")
    }
    local_products = []
    observable_qubits: set[int] = set()
    for term in terms:
        by_wire = {int(qubit): str(name).lower() for qubit, name in term.ops}
        # A term naming a qubit the state does not have must refuse here rather
        # than contribute its identity product to the sum.
        _require_observable_qubits(by_wire, ket_plan.n_qubits)
        observable_qubits.update(by_wire)
        local_products.append(
            tuple(
                pauli_matrices.get(by_wire.get(qubit, "i"), identity)
                for qubit in range(ket_plan.n_qubits)
            )
        )
    coefficients = tuple(
        torch.as_tensor(
            term.coefficient, dtype=reference.dtype, device=reference.device
        )
        for term in terms
    )
    if ket_plan.n_qubits == 1:
        matrix = torch.stack(
            tuple(
                coefficient * product[0]
                for coefficient, product in zip(
                    coefficients, local_products, strict=True
                )
            )
        ).sum(dim=0)
        nodes.append(
            TensorNetworkNode(
                tensor=matrix,
                labels=(bra_outputs[1], ket_outputs[1]),
                name="hamiltonian_mpo_0",
            )
        )
    else:
        next_label = max((*bra_outputs, *ket_outputs)) + 1
        bond_labels = tuple(range(next_label, next_label + ket_plan.n_qubits - 1))
        cores = _cached_pauli_sum_mpo(
            torch.stack(coefficients),
            local_products,
            compression_device=compression_device,
            signature=(
                ket_plan.n_qubits,
                tuple(
                    (
                        complex(term.coefficient),
                        tuple(
                            (int(qubit), str(name).lower()) for qubit, name in term.ops
                        ),
                    )
                    for term in terms
                ),
            ),
        )
        nodes.append(
            TensorNetworkNode(
                tensor=cores[0].squeeze(0),
                labels=(bond_labels[0], bra_outputs[1], ket_outputs[1]),
                name="hamiltonian_mpo_0",
            )
        )
        for qubit in range(1, ket_plan.n_qubits - 1):
            nodes.append(
                TensorNetworkNode(
                    tensor=cores[qubit],
                    labels=(
                        bond_labels[qubit - 1],
                        bond_labels[qubit],
                        bra_outputs[qubit + 1],
                        ket_outputs[qubit + 1],
                    ),
                    name=f"hamiltonian_mpo_{qubit}",
                )
            )
        nodes.append(
            TensorNetworkNode(
                tensor=cores[-1].squeeze(1),
                labels=(bond_labels[-1], bra_outputs[-1], ket_outputs[-1]),
                name=f"hamiltonian_mpo_{ket_plan.n_qubits - 1}",
            )
        )
    return TensorNetworkExpectationPlan(
        n_qubits=ket_plan.n_qubits,
        bsz=ket_plan.bsz,
        nodes=tuple(nodes),
        output_labels=(batch_label,),
        observable_qubits=tuple(sorted(observable_qubits)),
        path=_path(nodes),
    )


def build_tensor_network_hamiltonian_expectations(
    plan_or_circuit: TensorNetworkContractionPlan | Any,
    hamiltonians: Sequence[Any],
) -> TensorNetworkExpectationPlan:
    """Build one exact block-MPO network for several Hamiltonian expectations."""

    observables = tuple(hamiltonians)
    if not observables:
        raise ValueError("tensor-network Hamiltonian batch requires observables")
    ket_plan = ensure_local_tensor_network_plan(plan_or_circuit)
    term_keys: list[tuple[tuple[int, str], ...]] = []
    term_index: dict[tuple[tuple[int, str], ...], int] = {}
    for observable in observables:
        for term in tuple(getattr(observable, "terms", ())):
            key = tuple((int(qubit), str(name).lower()) for qubit, name in term.ops)
            if key not in term_index:
                term_index[key] = len(term_keys)
                term_keys.append(key)
    if not term_keys:
        raise ValueError("tensor-network Hamiltonian batch requires terms")

    max_label = max(
        (label for node in ket_plan.nodes for label in node.labels), default=0
    )
    offset = max_label + 1
    ket_nodes = _clone_nodes_with_offset(ket_plan.nodes, offset=0, conjugate=False)
    bra_nodes = _clone_nodes_with_offset(ket_plan.nodes, offset=offset, conjugate=True)
    ket_outputs = ket_plan.output_labels
    bra_outputs = tuple(label + offset for label in ket_outputs)
    batch_label = ket_outputs[0]
    nodes: list[TensorNetworkNode] = list(ket_nodes) + list(bra_nodes)
    reference = ket_plan.nodes[0].tensor
    nodes.append(
        TensorNetworkNode(
            tensor=_identity_size_like(reference, ket_plan.bsz),
            labels=(batch_label, bra_outputs[0]),
            name="batch_identity",
        )
    )
    coefficients = torch.zeros(
        len(observables), len(term_keys), dtype=reference.dtype, device=reference.device
    )
    for observable_index, observable in enumerate(observables):
        for term in tuple(getattr(observable, "terms", ())):
            key = tuple((int(qubit), str(name).lower()) for qubit, name in term.ops)
            coefficients[observable_index, term_index[key]] += torch.as_tensor(
                term.coefficient, dtype=reference.dtype, device=reference.device
            )

    identity = _identity_matrix_like(reference)
    matrices = {
        name: _fixed_gate_matrix_like(name, reference) for name in ("x", "y", "z")
    }
    local_products = []
    for key in term_keys:
        by_wire = dict(key)
        local_products.append(
            tuple(
                matrices.get(by_wire.get(qubit, "i"), identity)
                for qubit in range(ket_plan.n_qubits)
            )
        )
    observable_qubits = tuple(sorted({qubit for key in term_keys for qubit, _ in key}))
    observable_label = max((*bra_outputs, *ket_outputs)) + 1
    if ket_plan.n_qubits == 1:
        local = torch.stack(tuple(product[0] for product in local_products))
        matrix = torch.einsum("ot,tij->oij", coefficients, local)
        nodes.append(
            TensorNetworkNode(
                tensor=matrix,
                labels=(observable_label, bra_outputs[1], ket_outputs[1]),
                name="hamiltonian_block_mpo_0",
            )
        )
    else:
        bond_labels = tuple(
            range(observable_label + 1, observable_label + ket_plan.n_qubits)
        )
        local = torch.stack(tuple(product[0] for product in local_products))
        first = coefficients[:, :, None, None] * local[None, :, :, :]
        nodes.append(
            TensorNetworkNode(
                tensor=first,
                labels=(
                    observable_label,
                    bond_labels[0],
                    bra_outputs[1],
                    ket_outputs[1],
                ),
                name="hamiltonian_block_mpo_0",
            )
        )
        diagonal = torch.eye(
            len(term_keys), dtype=reference.dtype, device=reference.device
        )
        for qubit in range(1, ket_plan.n_qubits - 1):
            local = torch.stack(tuple(product[qubit] for product in local_products))
            core = diagonal[:, :, None, None] * local[:, None, :, :]
            nodes.append(
                TensorNetworkNode(
                    tensor=core,
                    labels=(
                        bond_labels[qubit - 1],
                        bond_labels[qubit],
                        bra_outputs[qubit + 1],
                        ket_outputs[qubit + 1],
                    ),
                    name=f"hamiltonian_block_mpo_{qubit}",
                )
            )
        last = torch.stack(tuple(product[-1] for product in local_products))
        nodes.append(
            TensorNetworkNode(
                tensor=last,
                labels=(bond_labels[-1], bra_outputs[-1], ket_outputs[-1]),
                name=f"hamiltonian_block_mpo_{ket_plan.n_qubits - 1}",
            )
        )
    return TensorNetworkExpectationPlan(
        n_qubits=ket_plan.n_qubits,
        bsz=ket_plan.bsz,
        nodes=tuple(nodes),
        output_labels=(batch_label, observable_label),
        observable_qubits=observable_qubits,
        path=_path(nodes),
    )


def tensor_network_expectation_ps(
    plan_or_circuit: TensorNetworkContractionPlan | Any,
    *,
    z: Sequence[int] | None = None,
    x: Sequence[int] | None = None,
    y: Sequence[int] | None = None,
    strategy: str = "greedy",
    max_peak_bytes: int | None = None,
) -> torch.Tensor:
    """Directly contract a Pauli-product expectation from a tensor network.

    The bra-operator-ket network this builds is a separate contraction from the
    state one and has a peak of its own, so a caller holding a capacity passes it
    as ``max_peak_bytes``: the contraction is sliced to hold that peak and raises
    when no slicing can, or when the slicing needed would cost more than the
    memory it saves. With no budget the contraction runs in ``strategy`` order
    exactly as before, so no unlimited expectation changes.
    """

    plan = build_tensor_network_expectation(plan_or_circuit, x=x, y=y, z=z)
    if max_peak_bytes is None:
        return torch.real(plan.contract(strategy=strategy))
    result, _ = contract_nodes_with_byte_budget(
        plan.nodes,
        plan.output_labels,
        max_peak_bytes=int(max_peak_bytes),
        contraction_strategy=strategy,
    )
    return torch.real(result)


def _expectation_batch_projection(
    plan: TensorNetworkContractionPlan,
    observables: Sequence[Mapping[str, Sequence[int]]],
) -> tuple[tuple[TensorNetworkNode, ...], tuple[int, ...]]:
    """Build one bra-operator-ket network with a shared observable axis."""

    if not observables:
        raise ValueError("observables must contain at least one Pauli product")
    normalized = []
    for observable in observables:
        unknown = set(observable) - {"x", "y", "z"}
        if unknown:
            raise ValueError(f"unsupported Pauli axes: {sorted(unknown)}")
        axes = {
            axis: set(int(qubit) for qubit in observable.get(axis, ()))
            for axis in ("x", "y", "z")
        }
        if (
            (axes["x"] & axes["y"])
            or (axes["x"] & axes["z"])
            or (axes["y"] & axes["z"])
        ):
            raise ValueError("a qubit can appear in only one Pauli axis")
        if any(
            qubit < 0 or qubit >= plan.n_qubits
            for qubits in axes.values()
            for qubit in qubits
        ):
            raise ValueError("observable qubit is outside the circuit")
        normalized.append(axes)

    max_label = max((label for node in plan.nodes for label in node.labels), default=0)
    offset = max_label + 1
    ket_nodes = _clone_nodes_with_offset(plan.nodes, offset=0, conjugate=False)
    bra_nodes = _clone_nodes_with_offset(plan.nodes, offset=offset, conjugate=True)
    ket_outputs = plan.output_labels
    bra_outputs = tuple(label + offset for label in plan.output_labels)
    target_label = max(bra_outputs) + 1
    reference = plan.nodes[0].tensor
    nodes = list(ket_nodes) + list(bra_nodes)
    nodes.append(
        TensorNetworkNode(
            tensor=_identity_size_like(reference, plan.bsz),
            labels=(ket_outputs[0], bra_outputs[0]),
            name="batch_identity",
        )
    )
    for qubit in range(plan.n_qubits):
        operators = []
        for axes in normalized:
            name = (
                "x"
                if qubit in axes["x"]
                else "y" if qubit in axes["y"] else "z" if qubit in axes["z"] else None
            )
            operators.append(
                _identity_matrix_like(reference)
                if name is None
                else _fixed_gate_matrix_like(name, reference)
            )
        nodes.append(
            TensorNetworkNode(
                tensor=torch.stack(operators),
                labels=(target_label, bra_outputs[qubit + 1], ket_outputs[qubit + 1]),
                name=f"observable_batch_{qubit}",
                metadata={"qubit": qubit, "targets": len(normalized)},
            )
        )
    return tuple(nodes), (ket_outputs[0], target_label)


def tensor_network_expectations(
    plan_or_circuit: TensorNetworkContractionPlan | Any,
    observables: Sequence[Mapping[str, Sequence[int]]],
    *,
    max_intermediate_size: int | None = None,
    max_intermediate_bytes: int | None = None,
    sliced_labels: Sequence[int] | None = None,
    contraction_strategy: str = "quality_multistart",
    max_slices: int | None = 4096,
    max_recomputation_factor: float | None = 64.0,
) -> torch.Tensor:
    """Contract several Pauli products through one shared bra-ket network."""

    plan = ensure_local_tensor_network_plan(plan_or_circuit)
    nodes, output_labels = _expectation_batch_projection(plan, observables)
    if (
        max_intermediate_size is not None
        or max_intermediate_bytes is not None
        or sliced_labels is not None
    ):
        slicing = _build_slicing_plan(
            nodes,
            output_labels,
            max_intermediate_size=max_intermediate_size,
            max_intermediate_bytes=max_intermediate_bytes,
            sliced_labels=sliced_labels,
            contraction_strategy=contraction_strategy,
        )
        slicing.validate_economics(
            max_slices=max_slices,
            max_recomputation_factor=max_recomputation_factor,
        )
        result, _ = _contract_nodes_sliced(
            nodes,
            output_labels,
            max_intermediate_size=max_intermediate_size,
            max_intermediate_bytes=max_intermediate_bytes,
            sliced_labels=slicing.sliced_labels,
            contraction_strategy=contraction_strategy,
        )
    else:
        result, _ = _contract_nodes_greedy(
            nodes,
            output_labels,
            objective="quality",
        )
    return torch.real(result.reshape(plan.bsz, len(observables)))
