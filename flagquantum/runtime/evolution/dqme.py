"""Lindblad and dissipaton workflows."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from flagquantum.core._register import RegisterLayout
from flagquantum.core.drives import DrivenHamiltonian, TimeDependent
from flagquantum.core.dynamics import (
    DQME,
    BosonicBath,
    DrudeParameters,
    FermionicBath,
    Lindblad,
    LorentzianParameters,
    OpenQuantumSystem,
)
from flagquantum.core.measurement import OutputRequest
from flagquantum.core.noise import NoiseModel
from flagquantum.errors import CapabilityError, PlanningError
from flagquantum.runtime.options import ExecutionOptions
from flagquantum.simulation.dynamics import drives, registers
from flagquantum.simulation.dynamics.dqme.bath import independent_modes
from flagquantum.simulation.dynamics.dqme.checkpoint import HierarchyState, check_time
from flagquantum.simulation.dynamics.dqme.correlation import (
    CorrelationResult,
    correlation,
)
from flagquantum.simulation.dynamics.dqme.evolution import (
    Problem,
    initial_blocks,
    observe,
    propagate,
)
from flagquantum.simulation.dynamics.dqme.generator import (
    Operator,
    SearchWorkspace,
    supports_csr,
)
from flagquantum.simulation.dynamics.dqme.graded import edge_count as graded_edges
from flagquantum.simulation.dynamics.dqme.packing import HermitianPacking
from flagquantum.simulation.dynamics.integrators import (
    DEFAULT_INTEGRATOR,
    INTEGRATOR_NAMES,
)
from flagquantum.simulation.dynamics.integrators.adaptive import RK4Interval, RK4Report
from flagquantum.simulation.dynamics.problem import (
    _normalize_hamiltonian,
    _normalize_initial_state,
    _normalize_times,
    _resolve_batch_size,
    _resolve_state_space,
    _solve_tolerance,
)

from . import _execution_settings, _infer_n_qubits, _observables
from .accuracy import AccuracyPolicy, refine
from .tiers import TierConvergence, TierSearch, search

if TYPE_CHECKING:
    from flagquantum.simulation.numerics.pauli_lcu import ProjectedBlock

    from ..distributed.context import TorchDistributedContext
    from .sharded import Shard

__all__ = ("BosonicBath", "plan", "run", "DQMEPlan", "DQMEResult")


def _direct_storage(
    blocks: int, edges: int, size: int, block: int, copies: int, graded: bool = False
) -> int:
    """Lower bound shared by the runtime selector and each direct candidate."""
    return blocks * (block * copies + size) + edges * (
        (32 + 4 * size) if graded else (16 + 3 * size)
    )


@dataclass(frozen=True)
class DQMEPlan:
    """In-process tensor plan. Rebuild after updating trainable parameters."""

    problem: Problem
    layout: RegisterLayout
    memory_limit_bytes: int | None = None
    solver: str = "direct"
    representation: str = "density_matrix_hierarchy"

    noise_model: NoiseModel | None = None
    cuda_graph: bool = False
    max_bond: int | None = None
    cutoff: float | None = None
    shard: Shard | None = None
    tier_search: TierSearch | None = None
    accuracy_policy: AccuracyPolicy | None = None
    selection_reason: str | None = None
    dense_cap_bytes: int | None = None
    distribution_estimate: dict[str, int] | None = None
    adaptive_group: TorchDistributedContext | None = None

    @property
    def comparison_group(self) -> TorchDistributedContext | None:
        """Replicated trials still participate in group-wide refinement."""
        return self.shard.context if self.shard else self.adaptive_group

    @property
    def circuit_qubits(self) -> int:
        """Leading ancilla, auxiliary bits and two system registers."""
        return (
            1
            + (self.auxiliary_count - 1).bit_length()
            + 2 * (self.problem.initial.size(-1).bit_length() - 1)
        )

    @property
    def edge_count(self) -> int:
        """Count links that respect the occupancy limit of each mode."""
        p = self.problem
        return graded_edges(
            sum(p.mode_counts) - p.fermion_modes, p.fermion_modes, p.max_tier
        )

    @property
    def local_kernel(self) -> str | None:
        """Use the vectorized full domain only for large direct RK4 solves."""
        p = self.problem
        if (
            self.shard
            or self.max_bond is not None
            or self.solver != "direct"
            or p.method != "runge-kutta"
            or self.auxiliary_count < 1024
            or p.initial.device.type != "cuda"
            or p.drives
        ):
            return None
        # Preserve higher derivatives for local training. Fall back to index_add
        # if the optional CSR arrays would exceed a caller's storage budget.
        from .tiers import has_live_inputs

        if (
            p.require_gradients
            or has_live_inputs(p)
            or p.times.requires_grad
            or (p.initial_blocks is not None and p.initial_blocks.requires_grad)
            or not supports_csr(p.initial, self.auxiliary_count, False)
            or (
                self.memory_limit_bytes is not None
                and self._base_bytes + self._csr_bytes > self.memory_limit_bytes
            )
        ):
            return "torch_index_add"
        return "triton_csr"

    @property
    def _csr_bytes(self) -> int:
        return 8 * (self.auxiliary_count + 1) * (
            len(self.problem.couplings) + sum(self.problem.fermionic)
        ) + 2 * self.edge_count * (16 + 2 * self.problem.initial.element_size())

    @property
    def minimum_bytes(self) -> int:
        return self._base_bytes + (
            self._csr_bytes if self.local_kernel == "triton_csr" else 0
        )

    @property
    def _base_bytes(self) -> int:
        """Lower bound for the working state and solver-specific operator storage."""
        if self.max_bond is not None:
            from flagquantum.simulation.dynamics.dqme.tensor_train import mpo_bytes

            return self.state_bytes + mpo_bytes(self.problem)
        if self.shard is not None:
            return self.shard.minimum_bytes
        if not self.problem.couplings:
            return self.state_bytes
        size = self.problem.initial.element_size()
        if self.solver == "circuit":
            return (
                self.state_bytes
                + 3 * size * (1 << (self.auxiliary_count - 1).bit_length()) ** 2
            )
        return _direct_storage(
            self.auxiliary_count,
            self.edge_count,
            size,
            self.state_bytes // self.auxiliary_count,
            len(self.problem.times) if self.problem.store_hierarchy == "all" else 1,
            graded=bool(self.problem.fermionic),
        )

    @property
    def history_bytes(self) -> int:
        """Additional retained hierarchies beyond the working state."""
        if self.problem.store_hierarchy == "all":
            return self.state_bytes * (len(self.problem.times) - 1)
        return 0

    @property
    def auxiliary_count(self) -> int:
        return self.problem.auxiliary_count

    @property
    def state_bytes(self) -> int:
        """State storage lower bound. MPS uses the minimum possible bond dimension."""
        rho = self.problem.initial
        if self.shard is not None:
            return self.shard.local_bytes
        if self.max_bond is not None:
            return (
                len(self.problem.coefficients[0]) * (self.problem.max_tier + 1)
                + rho.numel()
            ) * rho.element_size()
        if self.solver == "circuit":
            if self.representation == "density_matrix":
                batch = rho.numel() // rho.size(-1) ** 2
                return batch * rho.element_size() * (1 << (2 * self.circuit_qubits))
            if self.representation == "mps":
                return (
                    2
                    * self.circuit_qubits
                    * rho.element_size()
                    * (rho.numel() // rho.size(-1) ** 2)
                )
            return (
                (2 if self.representation == "statevector" else 1)
                * (1 << (self.auxiliary_count - 1).bit_length())
                * rho.numel()
                * rho.element_size()
            )
        size = (
            rho.real.element_size() if self.problem.compression else rho.element_size()
        )
        return self.auxiliary_count * rho.numel() * size

    def to_dict(self) -> dict[str, object]:
        """Report execution properties without serializing the live graph."""
        p = self.problem
        kernel = self.local_kernel
        selection: dict[str, object] = {}
        if p.fermionic:
            selection.update(
                fermionic_modes=p.fermion_modes,
                bath_statistics=["fermionic" if f else "bosonic" for f in p.fermionic],
                coupling_kernel=kernel or "torch_index_add",
                coupling_csr_bytes=self._csr_bytes if kernel == "triton_csr" else 0,
                block_order="graded_tier",
            )
        if self.selection_reason:
            selection.update(
                selection_reason=self.selection_reason,
                dense_cap_bytes=self.dense_cap_bytes,
            )
        if self.adaptive_group is not None:
            selection["placement_scope"] = "per_trial"
        if self.distribution_estimate:
            selection["distribution_estimate"] = dict(self.distribution_estimate)
            if not self.shard:
                selection["distribution_semantics"] = "replicated_per_rank"
                selection["active_ranks"] = 1
        return dict(
            **selection,
            **(
                dict(
                    coupling_kernel=kernel,
                    coupling_csr_bytes=self._csr_bytes if kernel == "triton_csr" else 0,
                    block_order="tier_then_mode",
                )
                if kernel and not p.fermionic
                else {}
            ),
            execution_path="distributed" if self.shard else "single_device_fast_path",
            distributed=self.shard is not None,
            **(
                self.shard.summary(
                    cuda_graph=self.cuda_graph, adaptive=p.rk_tolerance is not None
                )
                if self.shard
                else {}
            ),
            dense_hierarchy_bytes=self.auxiliary_count
            * p.initial.numel()
            * p.initial.element_size(),
            max_bond=self.max_bond,
            cutoff=self.cutoff,
            solver=self.solver,
            equation="dqme" if p.couplings else "lindblad",
            collapse_count=len(p.collapse),
            drive_count=len(p.drives),
            dimensions=list(self.layout.dimensions),
            tensor_order=list(self.layout.labels),
            representation=self.representation,
            noise_model=self.noise_model is not None,
            readout=(
                "density_matrix"
                if not p.couplings
                else ("trace_reference" if self.noise_model is not None else "vacuum")
            ),
            circuit_qubits=self.circuit_qubits if self.solver == "circuit" else None,
            postselection="ancilla_zero" if self.solver == "circuit" else None,
            integrator=p.method,
            method=p.method,
            device=str(p.initial.device),
            precision=str(p.initial.dtype),
            modes=len(p.coefficients[0]),
            interactions=len(p.couplings),
            modes_per_interaction=list(p.mode_counts),
            max_tier="auto" if self.tier_search else p.max_tier,
            **({"tier_search": self.tier_search.summary()} if self.tier_search else {}),
            **(
                {"accuracy": self.accuracy_policy.summary()}
                if self.accuracy_policy
                else {}
            ),
            auxiliary_count=self.auxiliary_count,
            batch_size=p.initial.numel() // p.initial.size(-1) ** 2,
            state_bytes=self.state_bytes,
            store_hierarchy=self.problem.store_hierarchy,
            compression=p.compression,
            cuda_graph=self.cuda_graph,
            history_bytes=self.history_bytes,
            edge_count=self.edge_count,
            minimum_bytes=self.minimum_bytes,
            memory_limit_bytes=self.memory_limit_bytes,
            solve_tolerance=(
                p.solve_tolerance
                if self.solver == "direct" and p.rk_tolerance is None
                else None
            ),
            **({"rk4_tolerance": p.rk_tolerance} if p.rk_tolerance is not None else {}),
            require_gradients=p.require_gradients,
            truncation="total_tier" if p.couplings else None,
            approximate=True,
        )


@dataclass(frozen=True)
class DQMEResult:
    """Physical trajectory with time first and an optional second batch axis."""

    plan: DQMEPlan
    times: torch.Tensor
    density_matrices: torch.Tensor
    observables: dict[str, torch.Tensor]
    maximum_relative_defect: float | None
    log_success_probabilities: torch.Tensor | None = None
    pauli_terms: int | None = None
    final_encoded_density_matrix: torch.Tensor | None = None

    _snapshots: tuple[torch.Tensor, ...] = ()
    compression_stats: dict[str, Any] | None = None
    convergence: TierConvergence | None = None
    rk4: RK4Report | None = None

    def checkpoint(self, t: float | None = None) -> HierarchyState:
        """Retrieve the full state at a retained output time, defaulting to the end."""
        if self.plan.shard or self.plan.max_bond is not None:
            raise CapabilityError(
                "MPS and sharded trajectories do not retain full hierarchy checkpoints"
            )
        if self.plan.solver == "circuit":
            raise CapabilityError("checkpoint and correlation require direct evolution")
        p = self.plan.problem
        i = len(self.times) - 1
        if t is not None:
            if isinstance(t, torch.Tensor) and t.ndim:
                raise ValueError("t must be a scalar output time")
            matches = torch.where(self.times == t)[0]
            if not matches.numel():
                matches = torch.where(
                    torch.isclose(
                        self.times,
                        self.times.new_tensor(float(t)),
                        rtol=4 * torch.finfo(self.times.dtype).eps,
                        atol=0,
                    )
                )[0]
            if matches.numel() != 1:
                raise ValueError("t must match an output time")
            i = int(matches[0])
        if not p.couplings:
            blocks = self.density_matrices[i].unsqueeze(0)
        elif p.store_hierarchy == "all":
            blocks = self._snapshots[i]
        elif i == 0:
            blocks = initial_blocks(p)
        elif i == len(self.times) - 1 and self._snapshots:
            blocks = self._snapshots[-1]
        else:
            raise ValueError("time not retained. Run with store_hierarchy='all'")
        if not blocks.is_complex():
            blocks = HermitianPacking(blocks).unpack(blocks)
        return HierarchyState(
            float(self.times[i]),
            blocks,
            self.plan.layout.dimensions,
            self.plan.layout.labels,
            p.max_tier,
            p.mode_counts,
            p.coefficients,
            p.fermionic,
        )

    def resume(self, *, times: Any, t: float | None = None) -> DQMEResult:
        """Continue the same model on an absolute grid starting at the checkpoint."""
        origin = self.checkpoint(t)
        grid = _normalize_times(
            times,
            device=self.times.device,
            real_dtype=self.times.dtype,
            allow_gradients=False,
        )
        check_time(grid, origin.time)
        p = replace(
            self.plan.problem,
            initial=origin.blocks[0],
            initial_blocks=origin.blocks,
            times=grid,
        )
        return run(_check_budget(replace(self.plan, problem=p)))

    def correlation(
        self, a: Any, b: Any, *, delays: Any, t: float | None = None, side: str = "left"
    ) -> CorrelationResult:
        """Evaluate <A(t+tau) B(t)> or use side='right' for <B(t) A(t+tau)>."""
        if self.plan.problem.fermionic:
            raise CapabilityError(
                "fermionic correlation insertions require a parity-aware regression solver"
            )
        return correlation(
            self.plan.problem, self.plan.layout, self.checkpoint(t), a, b, delays, side
        )

    @property
    def success_probabilities(self) -> torch.Tensor | None:
        """Conditional success for each output interval, with optional batch axis."""
        return (
            None
            if self.log_success_probabilities is None
            else self.log_success_probabilities.exp()
        )

    @property
    def probabilities(self) -> torch.Tensor:
        return self.density_matrices.diagonal(dim1=-2, dim2=-1).real

    def reduced_density_matrix(self, target: object) -> torch.Tensor:
        """Keep selected registers in caller order, preserving time and batch axes."""
        return registers.reduced(self.density_matrices, self.plan.layout, target)

    def purity(self, target: object = None) -> torch.Tensor:
        """Return Tr(rho²) for a selection or the full system."""
        return registers.purity(
            self.density_matrices
            if target is None
            else self.reduced_density_matrix(target)
        )

    def vn_entropy(
        self, target: object = None, *, log_base: float | None = None
    ) -> torch.Tensor:
        """Return von Neumann entropy for a selection or the full system."""
        return registers.entropy(
            (
                self.density_matrices
                if target is None
                else self.reduced_density_matrix(target)
            ),
            log_base,
        )

    def mutual_information(
        self, left: object, right: object, *, log_base: float | None = None
    ) -> torch.Tensor:
        """Quantum mutual information between disjoint selections."""
        layout = self.plan.layout
        joint = layout.select(layout.select(left) + layout.select(right))
        return (
            self.vn_entropy(left, log_base=log_base)
            + self.vn_entropy(right, log_base=log_base)
            - self.vn_entropy(joint, log_base=log_base)
        )

    def marginal_probabilities(self, target: object) -> torch.Tensor:
        """Return subsystem populations without clipping or renormalizing."""
        return self.reduced_density_matrix(target).diagonal(dim1=-2, dim2=-1).real

    def expectation(self, name: Any = None) -> torch.Tensor:
        """Select a named output or evaluate an observable on the stored trajectory."""
        if name is not None and not isinstance(name, str):
            return registers.expectation(self.density_matrices, self.plan.layout, name)
        if name is None:
            if len(self.observables) != 1:
                raise ValueError("select an observable by name")
            return next(iter(self.observables.values()))
        return self.observables[name]

    def diagnostics(self) -> dict[str, float]:
        """Inspect physical errors without clipping negative eigenvalues."""
        rho = self.density_matrices.detach()
        return dict(
            maximum_trace_drift=(rho.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
            .abs()
            .max()
            .item(),
            maximum_hermiticity_error=(rho - rho.mH).abs().max().item(),
            minimum_eigenvalue=torch.linalg.eigvalsh((rho + rho.mH) / 2).min().item(),
        )


def plan(
    hamiltonian: Any,
    initial_state: Any,
    times: Any,
    *,
    coupling: Any,
    bath: BosonicBath,
    max_tier: int,
    outputs: OutputRequest | Sequence[OutputRequest] | None = None,
    dimensions: Sequence[int] | None = None,
    solver: str = "direct",
    method: str | None = None,
    solve_tolerance: float | None = None,
    options: ExecutionOptions | None = None,
    noise_model: NoiseModel | None = None,
) -> DQMEPlan:
    """Prepare a factorized initial state and a finite total-tier hierarchy.

    Examples:
        >>> import flagquantum as fq
        >>> from flagquantum.runtime.evolution import dqme
        >>> bath = dqme.BosonicBath([0.1], [1.0])
        >>> p = dqme.plan(fq.X(0), "0", [0., .01], coupling=fq.Z(0), bath=bath, max_tier=3)
        >>> dqme.run(p).probabilities.shape
        torch.Size([2, 2])
    """
    return plan_model(
        DQME(
            hamiltonian=hamiltonian,
            coupling=coupling,
            bath=bath,
            max_tier=max_tier,
            dimensions=dimensions,
        ),
        initial_state=initial_state,
        times=times,
        outputs=outputs,
        options=options,
        noise_model=noise_model,
        solver=solver,
        method=method,
        solve_tolerance=solve_tolerance,
    )


def plan_model(
    model: DQME | OpenQuantumSystem,
    *,
    initial_state: Any,
    times: Any,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    options: ExecutionOptions | None,
    noise_model: NoiseModel | None = None,
    solver: str | DQME | Lindblad,
    method: str | None,
    solve_tolerance: float | None,
    trajectory: bool = True,
) -> DQMEPlan:
    """Validate and bind one model to a physical trajectory."""
    if initial_state is None or times is None:
        raise TypeError("Dynamics planning requires initial_state and times")
    config: Lindblad | DQME
    if isinstance(model, OpenQuantumSystem):
        if isinstance(solver, Lindblad):
            if model.interactions:
                raise CapabilityError(
                    "Lindblad cannot ignore bath interactions. Use DQME"
                )
            config = solver
            solver = "direct"
        elif not isinstance(solver, DQME) or solver.bath is not None:
            raise TypeError(
                "OpenQuantumSystem requires solver=DQME(max_tier=...) without physical inputs"
            )
        else:
            if not model.interactions:
                raise ValueError(
                    "DQME requires a bath interaction. Use Lindblad for collapse_ops alone"
                )
            config = solver
            solver = config.path
    else:
        if model.bath is None or not isinstance(solver, str):
            raise TypeError("pass OpenQuantumSystem as the program and DQME as solver")
        config = model
        model = OpenQuantumSystem(
            hamiltonian=model.hamiltonian,
            dimensions=model.dimensions,
            coupling=model.coupling,
            bath=model.bath,
        )
    if config.integrator is not None:
        if method is not None:
            raise TypeError(
                "choose integrator on the solver or method on the plan, not both"
            )
        method = config.integrator
    if config.solve_tolerance is not None:
        if solve_tolerance is not None:
            raise TypeError("set solve_tolerance only once on the solver or plan")
        solve_tolerance = config.solve_tolerance
    dimensions = model.dimensions
    checkpoint = initial_state if isinstance(initial_state, HierarchyState) else None
    if checkpoint is not None:
        if solver == "circuit":
            raise CapabilityError("checkpoint input requires direct evolution")
        if dimensions is None:
            dimensions = checkpoint.dimensions
        initial_state = checkpoint.blocks[0]
    if solver not in ("direct", "circuit"):
        raise ValueError("solver must be direct or circuit")
    representation = (
        "density_matrix_hierarchy" if model.interactions else "density_matrix"
    )
    if solver == "circuit":
        if model.collapse_ops:
            raise CapabilityError("collapse_ops require direct evolution")
        if method not in (None, "trotter") or solve_tolerance is not None:
            raise CapabilityError("circuit DQME uses trotter without solve_tolerance")
        method = "trotter"
        representation = "statevector"
    accuracy = None
    selection_reason = None
    auto_pack = False
    dense_bytes = None
    auto_group = False
    statistics = tuple(
        isinstance(item.bath, (FermionicBath, LorentzianParameters))
        for item in model.interactions
    )
    fermionic = statistics if any(statistics) else ()
    if fermionic and (
        solver != "direct"
        or not isinstance(config, DQME)
        or config.shard_hierarchy
        or config.compression is not None
    ):
        raise CapabilityError(
            "fermionic baths require direct uncompressed DQME on one device"
        )
    if (
        trajectory
        and not fermionic
        and isinstance(config, DQME)
        and solver == "direct"
        and isinstance(options, ExecutionOptions)
        and options.method == "auto"
        and not config.shard_hierarchy
        and config.compression is None
        and checkpoint is None
        and not config.cuda_graph
        and not isinstance(model.hamiltonian, (DrivenHamiltonian, TimeDependent))
        and method in (None, "runge-kutta")
        and solve_tolerance is None
    ):
        from ..distributed.scope_state import active_distributed_context

        context = active_distributed_context()
        auto_group = bool(
            context
            and context.initialized
            and context.world_size > 1
            and config.store_hierarchy in (None, "none")
        )
        auto_pack = options.memory_limit_bytes is not None
        selection_reason = "single_device_default"
    if isinstance(config, DQME) and config.max_tier is None:
        if (
            solver != "direct"
            or method not in (None, "krylov-exponential", "runge-kutta")
            or config.compression == "mps"
            or config.cuda_graph
        ):
            raise CapabilityError(
                "DQME(tolerance=...) requires direct krylov-exponential or runge-kutta without MPS or CUDA graphs. Set max_tier='auto' for tier-only selection"
            )
        if method is None:
            method = (
                "runge-kutta"
                if auto_group
                or config.shard_hierarchy
                or config.compression == "hermitian"
                or isinstance(model.hamiltonian, (DrivenHamiltonian, TimeDependent))
                else "krylov-exponential"
            )
        automatic = tuple(
            i
            for i, item in enumerate(model.interactions)
            if isinstance(item.bath, (DrudeParameters, LorentzianParameters))
        )
        if config.order_limit is not None and not automatic:
            raise ValueError(
                "order_limit requires a DrudeLorentzBath or LorentzianBath without prior decomposition"
            )
        assert config.tolerance is not None
        accuracy = AccuracyPolicy(
            config.tolerance,
            tuple(model.interactions),
            automatic,
            (config.order_limit or 8) if automatic else None,
        )
    method = DEFAULT_INTEGRATOR if method is None else method
    if solver == "direct" and method not in INTEGRATOR_NAMES:
        raise ValueError(
            f"unsupported method {method!r}. Choose from {INTEGRATOR_NAMES}"
        )
    budget = None
    if options is not None:
        if not isinstance(options, ExecutionOptions):
            raise TypeError("expected fq.ExecutionOptions")
        if options.allow_approximate is False and not model.interactions:
            raise CapabilityError("Lindblad evolution requires numerical integration")
        if options.allow_approximate is False:
            raise CapabilityError("DQME requires a finite hierarchy truncation")
        if solver == "circuit":
            if options.method not in (
                None,
                "auto",
                "statevector",
                "density_matrix",
                "mps",
                "tensor_network",
            ):
                raise CapabilityError(
                    "circuit DQME requires statevector, density_matrix, mps or tensor_network"
                )
            if options.method not in (None, "auto"):
                representation = options.method
        elif options.method not in (None, "auto", "density_matrix"):
            raise CapabilityError(
                f"Direct evolution does not support method={options.method!r}. "
                "Use density_matrix or auto."
            )
        budget = options.memory_limit_bytes
        options = replace(
            options,
            method="density_matrix",
            allow_approximate=None,
            memory_limit_bytes=None,
        )
    if noise_model is not None:
        if solver != "circuit" or representation != "density_matrix":
            raise CapabilityError(
                "noise_model requires circuit DQME with method='density_matrix'"
            )
        if not isinstance(noise_model, NoiseModel):
            raise TypeError("expected a NoiseModel")
        if noise_model.readout_rules:
            raise CapabilityError("DQME postselection requires ideal readout")
        if not noise_model.rules and noise_model.device_profile is None:
            raise ValueError("empty DQME noise_model")
        noise_model = replace(
            noise_model, rules=list(noise_model.rules), readout_rules=[]
        )
    target, dtype, batch, grad = _execution_settings(options)
    if checkpoint is not None and (options is None or options.precision is None):
        dtype = checkpoint.blocks.dtype
    device = torch.device(target)
    sharded = isinstance(config, DQME) and config.shard_hierarchy
    if sharded or auto_group:
        from .sharded import scope

        ctx = scope()
        if (
            options
            and options.device is not None
            and (
                device.type != ctx.device.type
                or device.index not in (None, ctx.device.index)
            )
        ):
            raise CapabilityError("device conflicts with fq.distributed scope")
        device = ctx.device
    cuda_graph = isinstance(config, DQME) and config.cuda_graph
    if cuda_graph and sharded and ctx.backend != "nccl":
        raise CapabilityError("sharded cuda_graph requires CUDA with NCCL")
    if cuda_graph and (device.type != "cuda" or grad or method != "runge-kutta"):
        raise CapabilityError("cuda_graph requires CUDA runge-kutta inference")
    from flagquantum.core.ir.state_space import ProductStateSpace

    space = _resolve_state_space(
        _infer_n_qubits(initial_state) if dimensions is None else None, dimensions
    )
    assert isinstance(space, ProductStateSpace)
    tol = 1e-5 if dtype == torch.complex64 else 1e-10
    real = torch.float32 if dtype == torch.complex64 else torch.float64
    grid = _normalize_times(
        times, device=device, real_dtype=real, allow_gradients=False
    )
    layout = RegisterLayout(model.registers or (), tuple(space.dimensions))
    rho = _normalize_initial_state(
        registers.product_input(initial_state, layout, device, dtype),
        dim=space.dimension,
        dtype=dtype,
        device=device,
        tolerance=tol,
        qubit_space=space.is_qubit_space,
    )
    _resolve_batch_size(batch, 1 if rho.ndim == 2 else rho.shape[0])

    def operator(value: Any) -> Operator:
        return _normalize_hamiltonian(
            registers.bind(value, layout, rho),
            n_wires=len(space.dimensions),
            dim=space.dimension,
            dtype=dtype,
            device=rho.device,
            tolerance=tol,
            qubit_space=space.is_qubit_space,
            dimensions=dimensions,
        )

    measured = registers.measurements(_observables(outputs), layout, rho)
    counts, modes = independent_modes(
        model.interactions,
        dtype,
        rho.device,
        order=2 if accuracy and accuracy.automatic_baths else None,
    )
    h, drive_terms = drives.split(model.hamiltonian, operator, rho)
    if drive_terms and method != "runge-kutta":
        raise CapabilityError("TimeDependent requires direct runge-kutta evolution")
    if cuda_graph and drive_terms:
        raise CapabilityError("cuda_graph requires a static Hamiltonian")
    compression = config.compression if isinstance(config, DQME) else None
    if isinstance(config, DQME) and (auto_group or auto_pack):
        fixed = isinstance(config.max_tier, int)
        cap = (
            config.max_tier
            if isinstance(config.max_tier, int)
            else config.tier_limit or 16
        )
        thermal = len(accuracy.automatic_baths) if accuracy else 0
        mode_cap = sum(counts) + thermal * ((config.order_limit or 8) - 2)
        blocks = math.comb(mode_cap + cap, cap)
        edges = graded_edges(mode_cap, 0, cap)
        block_bytes = rho.numel() * rho.element_size()
        dense_bytes = _direct_storage(
            blocks,
            edges,
            rho.element_size(),
            block_bytes,
            len(grid) if config.store_hierarchy == "all" else 1,
        )
        if auto_group:
            from .sharded import group_budget

            minimum_modes = sum(counts) - thermal
            budget = group_budget(
                ctx,
                budget,
                (
                    mode_cap,
                    cap,
                    minimum_modes,
                    int(fixed),
                    block_bytes,
                    rho.element_size(),
                    len(grid),
                ),
            )
        if (
            not auto_group
            and budget is not None
            and dense_bytes > budget
            and not (modes[2].imag != 0).any()
        ):
            compression = "hermitian"
            method = "runge-kutta"
            selection_reason = "dense_cap_exceeds_budget"
    if compression == "hermitian":
        if method != "runge-kutta" or drive_terms:
            raise CapabilityError(
                "Hermitian compression requires static runge-kutta evolution"
            )
        if (modes[2].imag != 0).any():
            raise CapabilityError(
                "Hermitian compression requires real bath decay rates"
            )
        if checkpoint is not None and not torch.allclose(
            checkpoint.blocks, checkpoint.blocks.mH, atol=tol, rtol=0
        ):
            raise ValueError("compression requires Hermitian checkpoint blocks")
    policy = None
    tier = 0
    if isinstance(config, DQME):
        if config.max_tier is None or config.max_tier == "auto":
            if solver != "direct" or checkpoint is not None:
                raise CapabilityError(
                    "automatic tiers require direct evolution from a factorized initial state"
                )
            policy = TierSearch(
                config.tolerance or 1e-6,
                config.tier_limit or 16,
                config.gradient_checkpointing,
            )
            if sharded:
                # The lower-order comparison must also have a block on every rank.
                minimum_modes = len(modes[0]) - (
                    len(accuracy.automatic_baths) if accuracy else 0
                )
                policy = policy.for_shards(minimum_modes, ctx.world_size)
            if (sharded or auto_group) and accuracy:
                policy = replace(
                    policy,
                    thermal_policy=(accuracy.order_limit, accuracy.automatic_baths),
                )
            if accuracy is not None:
                if method == "krylov-exponential":
                    defect_target = min(
                        1e-2, policy.tolerance / (10 * max(1, len(grid) - 1))
                    )
                    if solve_tolerance is None:
                        solve_tolerance = defect_target
                    elif (
                        _solve_tolerance(solve_tolerance, dtype=dtype, method=method)
                        > defect_target
                    ):
                        raise ValueError(
                            f"solve_tolerance must be <= {defect_target:g} for this accuracy target"
                        )
                policy = replace(policy, tolerance=accuracy.output_tolerance)
            tier = policy.start
        else:
            tier = config.max_tier
    problem = Problem(
        h,
        tuple(
            (
                registers.operator_matrix(
                    i.operator, layout, rho, field="fermionic coupling"
                )
                if isinstance(i.bath, (FermionicBath, LorentzianParameters))
                else operator(i.operator)
            )
            for i in model.interactions
        ),
        counts,
        modes,
        rho,
        grid,
        measured,
        tier,
        method,
        _solve_tolerance(solve_tolerance, dtype=dtype, method=method),
        grad,
        registers.collapse_operators(model.collapse_ops, layout, rho),
        drive_terms,
        compression=compression,
        fermionic=fermionic,
        rk_tolerance=(
            accuracy.tolerance / 10 if accuracy and method == "runge-kutta" else None
        ),
        store_hierarchy=(
            (config.store_hierarchy or "final")
            if isinstance(config, DQME) and solver == "direct"
            else "none"
        ),
    )
    if sharded or compression == "mps":
        if (
            method != "runge-kutta"
            or drive_terms
            or checkpoint is not None
            or (grad and not sharded)
        ):
            raise CapabilityError(
                "Sharding requires static RK4 and MPS requires static forward RK4, "
                "both with a factorized initial state"
            )
        if compression == "mps" and rho.ndim != 2:
            raise CapabilityError("MPS requires a single initial state")
        operands = (rho, h, *problem.couplings, *problem.collapse, *modes)
        if (
            (not sharded or cuda_graph)
            and torch.is_grad_enabled()
            and any(isinstance(v, torch.Tensor) and v.requires_grad for v in operands)
        ):
            raise CapabilityError("MPS and CUDA graph replay are forward only")
        problem = replace(problem, store_hierarchy="none")
        representation = (
            "mps_hierarchy" if compression == "mps" else "sharded_hierarchy"
        )
    if checkpoint is not None:
        problem = replace(problem, initial_blocks=checkpoint.restore(layout, problem))
    if solver == "circuit":
        if not space.is_qubit_space:
            raise CapabilityError("circuit DQME requires qubit system registers")
        if representation == "mps" and rho.requires_grad:
            raise CapabilityError(
                "MPS DQME requires a fixed initial state for SVD preparation"
            )
    prepared = DQMEPlan(
        problem,
        layout,
        budget,
        solver,
        representation,
        noise_model,
        cuda_graph,
        tier_search=policy,
        accuracy_policy=accuracy,
        selection_reason=selection_reason,
        dense_cap_bytes=dense_bytes,
        adaptive_group=ctx if auto_group and policy is not None else None,
    )
    if auto_group:
        return place_candidate(prepared, problem, ctx)
    if sharded:
        from .sharded import prepare

        assert isinstance(config, DQME)
        prepared = replace(
            prepared,
            shard=prepare(problem, budget, config.gradient_checkpointing, policy),
        )
    if compression == "mps":
        assert isinstance(config, DQME)
        prepared = replace(
            prepared,
            max_bond=config.max_bond or 32,
            cutoff=config.cutoff if config.cutoff is not None else 1.0e-12,
        )
    return _check_budget(prepared)


def place_candidate(
    plan: DQMEPlan, problem: Problem, ctx: TorchDistributedContext
) -> DQMEPlan:
    """Plan a fresh factorized solve at this candidate's actual mode count and tier."""
    from .sharded import choose_workers, prepare, scope, select_distribution

    if scope() is not ctx:
        raise CapabilityError(
            "execute automatic DQME in its original distributed scope"
        )
    modes = sum(problem.mode_counts)
    blocks = problem.auxiliary_count
    edges = graded_edges(modes, 0, problem.max_tier)
    block_bytes = problem.initial.numel() * problem.initial.element_size()
    dense = _direct_storage(
        blocks, edges, problem.initial.element_size(), block_bytes, 1
    )
    budget = plan.memory_limit_bytes
    use_shard, reason, estimate = select_distribution(
        modes=modes,
        tier=problem.max_tier,
        blocks=blocks,
        edges=edges,
        block_bytes=block_bytes,
        ranks=ctx.world_size,
        cuda=problem.initial.is_cuda,
        dense_bytes=dense,
        budget=budget,
    )
    estimate["dense_bytes"] = dense
    problem = replace(problem, compression=None)
    shard = None
    if use_shard:
        problem = replace(problem, store_hierarchy="none")
        workers = choose_workers(ctx, problem, budget, estimate)
        estimate["active_ranks"] = workers
        if workers < ctx.world_size:
            reason = "limited_shard_width"
        shard = prepare(problem, budget, False, plan.tier_search, workers=workers)
    elif (
        budget is not None
        and dense > budget
        and not (problem.coefficients[2].imag != 0).any()
    ):
        problem = replace(problem, compression="hermitian")
        reason = "dense_trial_exceeds_budget"
    return _check_budget(
        replace(
            plan,
            problem=problem,
            shard=shard,
            representation="sharded_hierarchy" if shard else "density_matrix_hierarchy",
            selection_reason=reason,
            distribution_estimate=estimate,
        )
    )


def _check_budget(prepared: DQMEPlan) -> DQMEPlan:
    budget = prepared.memory_limit_bytes
    if prepared.shard:
        from .sharded import check_memory

        check_memory(prepared.shard.context, prepared.minimum_bytes, budget)
    if budget is not None and prepared.minimum_bytes > budget:
        raise PlanningError(
            f"Evolution needs at least {prepared.minimum_bytes} bytes, "
            f"exceeding memory_limit_bytes={budget} before solver workspace"
        )
    return prepared


def _lower_interval(
    model: NoiseModel, blocks: tuple[ProjectedBlock, ...]
) -> tuple[ProjectedBlock, ...]:
    """Apply the planner at reset boundaries. Rules may match only some blocks."""
    from flagquantum.runtime.planner import lower_noise_model

    idle_only = replace(model, rules=[])
    matched = False
    result = []
    for block in blocks:
        ir = block.circuit
        active = any(any(model.channels_for(gate)) for gate in ir)
        matched |= active
        lowered = lower_noise_model(ir, model if active else idle_only)
        result.append(replace(block, circuit=lowered))
    if model.rules and not matched:
        raise ValueError("noise model has no effect on this DQME interval")
    return tuple(result)


def run(plan: DQMEPlan) -> DQMEResult:
    """Execute a prepared hierarchy on the requested device."""
    if not isinstance(plan, DQMEPlan):
        raise TypeError("expected a DQMEPlan")
    if (plan.accuracy_policy or plan.tier_search) and plan.problem.workspace is None:
        workspace = SearchWorkspace(
            device_cache=plan.memory_limit_bytes is None and not plan.problem.drives
        )
        try:
            result = _execute(
                replace(plan, problem=replace(plan.problem, workspace=workspace))
            )
            fixed = replace(
                result.plan, problem=replace(result.plan.problem, workspace=None)
            )
            return replace(result, plan=fixed)
        finally:
            # Checkpoint closures may outlive the search.
            workspace.clear_topology()
            workspace.physical = None
    return _execute(plan)


def _execute(plan: DQMEPlan) -> DQMEResult:
    if plan.adaptive_group is not None and plan.tier_search is not None:
        from .sharded import verify_search

        verify_search(plan.problem, plan.adaptive_group, plan.tier_search)
    if plan.accuracy_policy is not None:
        return refine(plan, plan.accuracy_policy)
    if plan.tier_search is not None:
        return search(plan, plan.tier_search)
    steps: list[RK4Interval] = []
    if plan.max_bond is not None or plan.shard:
        stats = None
        if plan.shard:
            from .sharded import run_shard

            states = run_shard(
                plan.problem, plan.shard, cuda_graph=plan.cuda_graph, rk_steps=steps
            )
        else:
            from flagquantum.simulation.dynamics.dqme.tensor_train import evolve_mps

            assert plan.max_bond is not None and plan.cutoff is not None
            states, stats = evolve_mps(plan.problem, plan.max_bond, plan.cutoff)
        return DQMEResult(
            plan,
            plan.problem.times,
            states,
            observe(plan.problem, states),
            None,
            compression_stats=stats,
            rk4=(
                RK4Report(plan.problem.rk_tolerance, tuple(steps))
                if plan.problem.rk_tolerance is not None
                else None
            ),
        )
    if plan.solver == "circuit":
        from functools import partial

        from flagquantum.simulation.dynamics.dqme.circuit import evolve_circuit

        lower = (
            partial(_lower_interval, plan.noise_model)
            if plan.noise_model is not None
            else None
        )
        states, logs, count, encoded = evolve_circuit(
            plan.problem, plan.representation, lower
        )
        return DQMEResult(
            plan,
            plan.problem.times,
            states,
            observe(plan.problem, states),
            None,
            logs,
            count,
            encoded,
        )
    from .graph import capture_interval

    reduce_max = None
    if plan.adaptive_group is not None:
        from functools import partial

        from .sharded import global_max, scope

        if scope() is not plan.adaptive_group:
            raise CapabilityError(
                "execute automatic DQME in its original distributed scope"
            )
        reduce_max = partial(global_max, context=plan.adaptive_group)
    states, defect, snapshots = propagate(
        plan.problem,
        capture=capture_interval if plan.cuda_graph else None,
        local_kernel=plan.local_kernel,
        reduce_max=reduce_max,
        rk_steps=steps,
    )
    return DQMEResult(
        plan,
        plan.problem.times,
        states,
        observe(plan.problem, states),
        defect if plan.problem.rk_tolerance is None else None,
        rk4=(
            RK4Report(plan.problem.rk_tolerance, tuple(steps))
            if plan.problem.rk_tolerance is not None
            else None
        ),
        _snapshots=snapshots,
    )
