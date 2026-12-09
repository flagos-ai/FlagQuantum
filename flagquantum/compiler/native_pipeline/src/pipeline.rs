// This code is derived from Qiskit 2.6.2 transpiler.rs.
// (C) Copyright IBM 2025
//
// Licensed under the Apache License, Version 2.0. See LICENSE.
// Adapted to reuse compiler resources and follow the Python optimization presets.

use crate::control_flow::{
    BranchRoutingTrace, contract_idle_wires, mark_branch_swaps, verify_branch_joins,
};
use crate::fixed_layout::FixedRouter;
use crate::merge_adjacent_rotations;
use anyhow::{Result, bail};
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::dag_circuit::{DAGCircuit, NodeType};
use qiskit_circuit::operations::{
    Operation, OperationRef, Param, StandardGate, StandardInstruction,
};
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_circuit::{PhysicalQubit, Qubit, VirtualQubit};
use qiskit_transpiler::commutation_checker::CommutationChecker;
use qiskit_transpiler::equivalence::EquivalenceLibrary;
use qiskit_transpiler::passes::sabre::heuristic::{Heuristic, SetScaling};
use qiskit_transpiler::passes::sabre::{
    RoutingResult, TrialCost, sabre_layout_and_routing_with_cost, sabre_layout_with_baseline,
};
use qiskit_transpiler::passes::vf2::{
    Vf2PassConfiguration, Vf2PassReturn, vf2_layout_pass_average, vf2_layout_pass_exact,
};
use qiskit_transpiler::passes::{
    Optimize1qGatesDecompositionState, UnitarySynthesisConfig, UnitarySynthesisState, apply_layout,
    cancel_commutations, gates_missing_from_target, run_barrier_before_final_measurements,
    run_basis_translator, run_check_map, run_consolidate_blocks, run_elide_permutations,
    run_inverse_cancellation_standard_gates, run_optimize_1q_gates_decomposition,
    run_remove_diagonal_before_measure, run_remove_identity_equiv, run_split_2q_unitaries,
    run_unitary_synthesis, run_unroll_3q_or_more, two_qubit_unitary_peephole_optimize,
    unitary_synthesis, update_layout,
};
use qiskit_transpiler::standard_equivalence_library::generate_standard_equivalence_library;
use qiskit_transpiler::standard_gates_commutations::get_commutation_library;
use qiskit_transpiler::target::Target;
use qiskit_transpiler::transpile_layout::TranspileLayout;
use qiskit_transpiler::transpiler::{get_sabre_heuristic, translation_stage};
use std::cell::RefCell;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SampleRouteRanking {
    SwapCount,
    EstimatedDepth,
    VerifiedDepth,
}

type RoutedAlternative = (DAGCircuit, TranspileLayout);

const ROUTING_BARRIER_LABEL: &str = "qiskit.transpiler.internal.routing.protection.barrier";

pub struct StageResources {
    optimization_level: u8,
    checker: CommutationChecker,
    init_checker: CommutationChecker,
    library: EquivalenceLibrary,
    heuristic: Heuristic,
    one_qubit: Optimize1qGatesDecompositionState,
    basis_names: Vec<String>,
    fixed_router: Option<FixedRouter>,
}

fn transform_blocks(
    dag: &mut DAGCircuit,
    transform: &mut impl FnMut(&mut DAGCircuit) -> Result<()>,
) -> Result<()> {
    let blocks: Vec<_> = dag.blocks().items().map(|(block, _)| block).collect();
    for block in blocks {
        transform_blocks(dag.view_block_mut(block), transform)?;
    }
    transform(dag)
}

fn check_trivial_layout(dag: &DAGCircuit, target: &Target, mapping: &[Qubit]) -> bool {
    dag.op_nodes(false).all(|(_, op)| {
        let wires = dag.get_qargs(op.qubits);
        if let Some(flow) = dag.try_view_control_flow(op) {
            let operands: Vec<_> = wires.iter().map(|q| mapping[q.index()]).collect();
            flow.blocks()
                .into_iter()
                .all(|block| check_trivial_layout(block, target, &operands))
        } else if let [left, right] = wires {
            let left = PhysicalQubit::new(mapping[left.index()].0);
            let right = PhysicalQubit::new(mapping[right.index()].0);
            target.contains_qargs(&[left, right]) || target.contains_qargs(&[right, left])
        } else {
            true
        }
    })
}

fn layout_for_level(
    dag: &mut DAGCircuit,
    target: &Target,
    seed: u64,
    heuristic: &Heuristic,
    layout: &mut TranspileLayout,
    level: u8,
    ranking: SampleRouteRanking,
) -> Result<(bool, Option<RoutedAlternative>)> {
    let trials = if level == 1 { 5 } else { 20 };
    if level == 1 {
        let trivial: Vec<_> = (0..dag.num_qubits() as u32).map(Qubit).collect();
        if check_trivial_layout(dag, target, &trivial) {
            apply_layout(dag, layout, target.num_qubits.unwrap(), |qubit| {
                PhysicalQubit::new(qubit.0)
            });
            return Ok((false, None));
        }
    }
    let config = Vf2PassConfiguration {
        call_limit: match level {
            1 => (Some(50_000), Some(1_000)),
            2 => (Some(5_000_000), Some(10_000)),
            3 => (Some(30_000_000), Some(100_000)),
            _ => unreachable!("level zero starts from the trivial layout"),
        },
        time_limit: None,
        max_trials: None,
        shuffle_seed: None,
        score_initial_layout: false,
    };
    if let Vf2PassReturn::Solution(placement) =
        vf2_layout_pass_average(dag, target, &config, false, None)?
    {
        apply_layout(dag, layout, target.num_qubits.unwrap(), |qubit| {
            placement[&qubit]
        });
        return Ok((false, None));
    }

    // The Python preset protects terminal measurements before running SABRE.
    run_barrier_before_final_measurements(dag, Some(ROUTING_BARRIER_LABEL.into()))?;
    let depth = |trial: &RoutingResult<'_>| {
        trial.routed_depth(3, |inst, wires| {
            if wires.len() != 2 || inst.op.directive() {
                0
            } else if matches!(
                inst.op.view(),
                OperationRef::StandardGate(StandardGate::Swap)
            ) {
                3
            } else {
                1
            }
        })
    };
    let score = |trial: &RoutingResult<'_>| (trial.swap_count(), depth(trial));
    let rank_depth = ranking != SampleRouteRanking::SwapCount
        && level == 2
        && dag.num_clbits() == 0
        && target
            .operation_names()
            .all(|name| matches!(name, "rx" | "rz" | "cz"))
        && target.operation_names().any(|name| name == "cz");
    let ((routed, initial, final_layout), alternate) =
        if rank_depth && ranking == SampleRouteRanking::VerifiedDepth {
            sabre_layout_with_baseline(dag, target, heuristic, 2, trials, trials, seed, &depth)?
        } else {
            (
                sabre_layout_and_routing_with_cost(
                    dag,
                    target,
                    heuristic,
                    if level == 3 { 4 } else { 2 },
                    trials,
                    trials,
                    Some(seed),
                    Vec::new(),
                    false,
                    rank_depth.then_some(&score as &TrialCost<'_>),
                )?,
                None,
            )
        };
    let original_permutation = layout.output_permutation();
    let routed_layout = |routed: &DAGCircuit, initial, final_layout| {
        let mut output = TranspileLayout::from_layouts(
            initial,
            &final_layout,
            routed.qubits().objects().clone(),
            layout.num_input_qubits(),
            routed.qregs().to_vec(),
        );
        if let Some(ref permutation) = original_permutation {
            output.add_permutation_outside(|qubit| VirtualQubit(permutation[qubit.index()].0));
        }
        output
    };
    let baseline = alternate.map(|(dag, initial, final_layout)| {
        let layout = routed_layout(&dag, initial, final_layout);
        (dag, layout)
    });
    *layout = routed_layout(&routed, initial, final_layout);
    *dag = routed;
    Ok((true, baseline))
}

fn improve_routed_layout(
    dag: &mut DAGCircuit,
    target: &Target,
    layout: &mut TranspileLayout,
    level: u8,
    strict: bool,
) -> Result<()> {
    let (call_limit, max_trials) = match (level, strict) {
        (3, true) => (300_000, 2_500),
        (3, false) => (30_000_000, 250_000),
        (_, false) => (50_000, 2_500),
        (_, true) => unreachable!("strict post-layout is only run at level three"),
    };
    let config = Vf2PassConfiguration {
        call_limit: (Some(call_limit), Some(call_limit)),
        time_limit: None,
        max_trials: Some(max_trials),
        shuffle_seed: None,
        score_initial_layout: true,
    };
    let result = if strict {
        vf2_layout_pass_exact(dag, target, &config)?
    } else {
        vf2_layout_pass_average(dag, target, &config, false, None)?
    };
    if let Vf2PassReturn::Solution(placement) = result {
        update_layout(dag, layout, |qubit| {
            placement[&VirtualQubit::new(qubit.0)].into()
        });
    }
    Ok(())
}

fn cancellation_checker() -> CommutationChecker {
    let gates = [
        "cx", "cy", "cz", "h", "y", "p", "z", "u1", "rz", "t", "s", "tdg", "sdg", "x", "rx", "sx",
        "sxdg",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    CommutationChecker::new(Some(get_commutation_library()), Some(gates))
}

fn initialize_level_two(
    dag: &mut DAGCircuit,
    checker: &mut CommutationChecker,
    approximation: Option<f64>,
    consolidate_two_qubit: bool,
) -> Result<()> {
    transform_blocks(dag, &mut |block| {
        run_remove_diagonal_before_measure(block);
        Ok(())
    })?;
    run_remove_identity_equiv(dag, approximation, None)?;
    transform_blocks(dag, &mut |block| {
        run_inverse_cancellation_standard_gates(block);
        Ok(())
    })?;
    contract_idle_wires(dag)?;
    transform_blocks(dag, &mut |block| {
        cancel_commutations(block, checker, None, 1.0)?;
        Ok(())
    })?;
    if consolidate_two_qubit {
        transform_blocks(dag, &mut |block| {
            run_consolidate_blocks(block, false, approximation, None)?;
            Ok(())
        })?;
    }
    Ok(())
}

struct TargetlessResources {
    init_checker: CommutationChecker,
    checker: CommutationChecker,
    one_qubit: Optimize1qGatesDecompositionState,
    unconstrained: Target,
}

thread_local! {
    static TARGETLESS_RESOURCES: RefCell<TargetlessResources> = RefCell::new(TargetlessResources {
        init_checker: cancellation_checker(),
        checker: cancellation_checker(),
        one_qubit: Optimize1qGatesDecompositionState::new(0),
        unconstrained: Target::default(),
    });
}

fn cancel_retained_inverses(dag: &mut DAGCircuit) {
    let counts = dag.get_op_counts();
    if !counts.contains_key("unitary")
        || !(counts.contains_key("csx") || counts.contains_key("iswap"))
    {
        return;
    }
    fn identity(op: &PackedInstruction) -> Option<(StandardGate, bool)> {
        match op.op.view() {
            OperationRef::StandardGate(gate @ (StandardGate::CSX | StandardGate::ISwap)) => {
                Some((gate, false))
            }
            OperationRef::Unitary(_) => match op
                .label
                .as_deref()?
                .strip_prefix("order:")?
                .split_once(':')?
                .1
            {
                "csxdg" => Some((StandardGate::CSX, true)),
                "iswapdg" => Some((StandardGate::ISwap, true)),
                _ => None,
            },
            _ => None,
        }
    }
    let nodes: Vec<_> = dag.topological_op_nodes(false).collect();
    for node in nodes {
        let current = dag[node].unwrap_operation();
        let Some((gate, inverse)) = identity(current) else {
            continue;
        };
        let previous = {
            let mut predecessors = dag.quantum_predecessors(node);
            let Some(previous) = predecessors.next() else {
                continue;
            };
            if !predecessors.all(|candidate| candidate == previous) {
                continue;
            }
            previous
        };
        let NodeType::Operation(prior) = &dag[previous] else {
            continue;
        };
        if prior.qubits == current.qubits && identity(prior) == Some((gate, !inverse)) {
            dag.remove_op_node(node);
            dag.remove_op_node(previous);
        }
    }
}

fn remove_leading_resets(dag: &mut DAGCircuit) -> Result<bool> {
    let resets: Vec<_> = dag
        .topological_op_nodes(false)
        .filter(|node| {
            matches!(
                dag[*node].unwrap_operation().op.view(),
                OperationRef::StandardInstruction(StandardInstruction::Reset)
            )
        })
        .collect();
    let mut removed = false;
    for node in resets {
        let leading = dag
            .quantum_predecessors(node)
            .all(|previous| matches!(dag[previous], NodeType::QubitIn(_)));
        if leading {
            dag.remove_op_node(node);
            removed = true;
        }
    }
    Ok(removed)
}

fn optimize_targetless_level_one(
    dag: &mut DAGCircuit,
    one_qubit: &Optimize1qGatesDecompositionState,
    merge_angles: &mut impl FnMut(&Param, &Param) -> Result<Param>,
) -> Result<()> {
    loop {
        let before_round = dag.clone();
        let initial_size = dag.size(true)?;
        transform_blocks(dag, &mut |block| {
            run_inverse_cancellation_standard_gates(block);
            cancel_retained_inverses(block);
            merge_adjacent_rotations(block, merge_angles)?;
            run_remove_identity_equiv(block, Some(1.0), None)?;
            let before_decomposition = block.clone();
            run_optimize_1q_gates_decomposition(
                block,
                one_qubit,
                None,
                None,
                Some(targetless_euler_bases()),
            )?;
            if block.num_ops() >= before_decomposition.num_ops() {
                // Target-independent decomposition chooses by gate count. A
                // same-count rewrite can still change Euler angles in the last
                // bits and flip between equivalent local minima on the next
                // call. Since it cannot improve the targetless program, keep
                // the input form and make a fixed point strict rather than
                // tolerance-based.
                *block = before_decomposition;
            }
            Ok(())
        })?;
        contract_idle_wires(dag)?;
        // Only the root starts in zero. A branch can inherit a live qubit.
        remove_leading_resets(dag)?;
        if dag.size(true)? == initial_size {
            *dag = before_round;
            return Ok(());
        }
    }
}

pub fn optimize_targetless(
    circuit: &CircuitData,
    level: u8,
    synthesize_two_qubit: bool,
    mut merge_angles: impl FnMut(&Param, &Param) -> Result<Param>,
) -> Result<DAGCircuit> {
    let approximation = Some(1.0);
    let mut dag = DAGCircuit::from_circuit_data(circuit, false, None, None)?;
    TARGETLESS_RESOURCES.with(|resources| {
        let TargetlessResources {
            init_checker,
            checker,
            one_qubit,
            unconstrained,
        } = &mut *resources.borrow_mut();
        let level_one_ceiling = match level {
            1 => {
                optimize_targetless_level_one(&mut dag, one_qubit, &mut merge_angles)?;
                return Ok(dag);
            }
            2 => {
                // Higher optimization levels extend the lower ladder. Keep the
                // level-one result as a fallback when sampled two-qubit
                // synthesis leaves a longer one-qubit decomposition.
                let mut ceiling = dag.clone();
                optimize_targetless_level_one(&mut ceiling, one_qubit, &mut merge_angles)?;
                Some(ceiling)
            }
            _ => bail!("unsupported native targetless optimization level: {level}"),
        };
        transform_blocks(&mut dag, &mut |block| {
            cancel_retained_inverses(block);
            merge_adjacent_rotations(block, &mut merge_angles)
        })?;
        initialize_level_two(&mut dag, init_checker, approximation, synthesize_two_qubit)?;
        // With routing disabled, the Python preset keeps explicit wire permutations.
        if synthesize_two_qubit {
            if let Some((output, _)) = run_split_2q_unitaries(&mut dag, 1.0 - f64::EPSILON, false)?
            {
                dag = output;
            }
        }
        optimize_with_synthesis(
            &mut dag,
            one_qubit,
            checker,
            unconstrained,
            None,
            approximation,
            false,
            synthesize_two_qubit,
            |dag| {
                transform_blocks(dag, &mut |block| {
                    merge_adjacent_rotations(block, &mut merge_angles)?;
                    // Repeat after cancellation and synthesis expose new readout edges.
                    loop {
                        let count = block.num_ops();
                        run_remove_diagonal_before_measure(block);
                        if block.num_ops() == count {
                            return Ok(());
                        }
                    }
                })
            },
        )?;
        // The sampled synthesis path can leave several one-qubit forms next to
        // each other. A level-one cleanup restores the shorter ladder result
        // without discarding the two-qubit reduction already achieved.
        let before_cleanup = dag.clone();
        optimize_targetless_level_one(&mut dag, one_qubit, &mut merge_angles)?;
        if dag.size(true)? > before_cleanup.size(true)? {
            dag = before_cleanup;
        }
        // Synthesis can expose a reset whose qubit is back at |0>.
        while remove_leading_resets(&mut dag)? {}
        if let Some(ceiling) = level_one_ceiling {
            if dag.size(true)? >= ceiling.size(true)? {
                dag = ceiling;
            }
        }
        Ok(dag)
    })
}

fn targetless_euler_bases() -> Vec<String> {
    [
        "U3", "U321", "U", "PSX", "U1X", "RR", "ZYZ", "ZXZ", "XZX", "XYX", "ZSXX", "ZSX",
    ]
    .map(str::to_owned)
    .to_vec()
}

fn optimize_device_level_one(
    dag: &mut DAGCircuit,
    one_qubit: &Optimize1qGatesDecompositionState,
    target: &Target,
    mut repair_basis: impl FnMut(&mut DAGCircuit) -> Result<()>,
) -> Result<()> {
    let mut point = (dag.size(true)?, dag.depth(true)?);
    loop {
        transform_blocks(dag, &mut |block| {
            run_optimize_1q_gates_decomposition(block, one_qubit, Some(target), None, None)?;
            run_inverse_cancellation_standard_gates(block);
            Ok(())
        })?;
        contract_idle_wires(dag)?;
        repair_basis(dag)?;
        let next = (dag.size(true)?, dag.depth(true)?);
        if next == point {
            return Ok(());
        }
        point = next;
    }
}

fn optimize_with_synthesis(
    dag: &mut DAGCircuit,
    one_qubit: &Optimize1qGatesDecompositionState,
    checker: &mut CommutationChecker,
    target: &Target,
    basis_names: Option<&[String]>,
    approximation: Option<f64>,
    minimum_point: bool,
    synthesize_two_qubit: bool,
    mut repair_basis: impl FnMut(&mut DAGCircuit) -> Result<()>,
) -> Result<()> {
    let synthesize = |dag: &mut DAGCircuit| {
        transform_blocks(dag, &mut |block| {
            if let Some(output) = two_qubit_unitary_peephole_optimize(block, target, approximation)?
            {
                *block = output;
            }
            Ok(())
        })
    };
    if synthesize_two_qubit && !minimum_point {
        synthesize(dag)?;
    }
    let optimization_target = basis_names.map(|_| target);
    let mut fixed_point = if minimum_point {
        None
    } else {
        Some((dag.depth(true)?, dag.size(true)?))
    };
    let mut best: Option<((usize, usize), DAGCircuit)> = None;
    let mut since_improvement = 0;
    loop {
        if synthesize_two_qubit && minimum_point {
            synthesize(dag)?;
        }
        run_remove_identity_equiv(dag, approximation, optimization_target)?;
        transform_blocks(dag, &mut |block| {
            run_optimize_1q_gates_decomposition(
                block,
                one_qubit,
                optimization_target,
                None,
                optimization_target.is_none().then(targetless_euler_bases),
            )?;
            Ok(())
        })?;
        transform_blocks(dag, &mut |block| {
            cancel_commutations(block, checker, basis_names.map(<[String]>::to_vec), 1.0)?;
            Ok(())
        })?;
        contract_idle_wires(dag)?;
        repair_basis(dag)?;
        let score = (dag.depth(true)?, dag.size(true)?);
        if let Some(previous) = fixed_point.as_mut() {
            if score == *previous {
                return Ok(());
            }
            *previous = score;
            continue;
        }
        // MinimumPoint first admits the result of an optimization round. A tie
        // selects the current DAG; four worse rounds restore the saved minimum.
        if let Some((best_score, best_dag)) = best.as_mut() {
            match score.cmp(best_score) {
                std::cmp::Ordering::Less => {
                    *best_score = score;
                    *best_dag = dag.clone();
                    since_improvement = 1;
                }
                std::cmp::Ordering::Equal => return Ok(()),
                std::cmp::Ordering::Greater => {
                    since_improvement += 1;
                    if since_improvement == 5 {
                        std::mem::swap(dag, best_dag);
                        return Ok(());
                    }
                }
            }
        } else {
            best = Some((score, dag.clone()));
            since_improvement = 1;
        }
    }
}

impl StageResources {
    pub fn new(target: &Target, optimization_level: u8) -> Result<Self> {
        if optimization_level > 3 {
            bail!("unsupported native device optimization level: {optimization_level}");
        }
        let mut basis_names = target
            .operation_names()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        basis_names.sort_unstable();
        let heuristic = if optimization_level == 0 {
            Heuristic::new(
                None,
                None,
                None,
                target.num_qubits.map(|width| width as usize * 10),
                1e-10,
            )
            .with_basic(1.0, SetScaling::Size)
        } else {
            get_sabre_heuristic(target)?
        };
        Ok(Self {
            optimization_level,
            checker: cancellation_checker(),
            init_checker: cancellation_checker(),
            library: generate_standard_equivalence_library(),
            heuristic,
            one_qubit: Optimize1qGatesDecompositionState::new(
                target.num_qubits.unwrap_or(0) as usize
            ),
            basis_names,
            fixed_router: None,
        })
    }

    pub fn route_operand_dag(
        &mut self,
        dag: &mut DAGCircuit,
        target: &Target,
        seed: u64,
        initial_layout: Option<Vec<u32>>,
    ) -> Result<(DAGCircuit, Vec<u32>, Vec<u32>)> {
        self.route_operand_dag_with_cost(dag, target, seed, initial_layout, None)
    }

    pub fn route_operand_dag_with_cost(
        &mut self,
        dag: &mut DAGCircuit,
        target: &Target,
        seed: u64,
        initial_layout: Option<Vec<u32>>,
        cost: Option<&qiskit_transpiler::passes::sabre::TrialCost<'_>>,
    ) -> Result<(DAGCircuit, Vec<u32>, Vec<u32>)> {
        let router = match self.fixed_router {
            Some(ref router) => router,
            None => self
                .fixed_router
                .insert(FixedRouter::new(target, &self.heuristic)?),
        };
        if let Some(initial) = initial_layout {
            let permutation = router.run_with_cost(dag, seed, 20, cost)?;
            let final_layout = initial.iter().map(|&q| permutation[q as usize].0).collect();
            return Ok((std::mem::take(dag), initial, final_layout));
        }
        anyhow::ensure!(
            router.supports_connected_layout_search(),
            "manual SABRE layout search requires a connected topology"
        );
        let (routed, initial, final_layout) =
            qiskit_transpiler::passes::sabre::sabre_layout_and_routing_with_cost(
                dag,
                target,
                &self.heuristic,
                2,
                20,
                20,
                Some(seed),
                Vec::new(),
                false,
                cost,
            )?;
        let read = |layout: &qiskit_circuit::nlayout::NLayout| {
            (0..dag.num_qubits() as u32)
                .map(|q| layout.virtual_to_physical(VirtualQubit(q)).0)
                .collect()
        };
        Ok((routed, read(&initial), read(&final_layout)))
    }

    pub fn transpile(
        &mut self,
        circuit: &CircuitData,
        target: &Target,
        seed: u64,
        initial_layout: Option<&[u32]>,
        ranking: SampleRouteRanking,
    ) -> Result<(CircuitData, TranspileLayout, Vec<BranchRoutingTrace>)> {
        let approximation = Some(1.0);
        let mut dag = DAGCircuit::from_circuit_data(circuit, false, None, None)?;
        let mut synthesis = UnitarySynthesisState::new(UnitarySynthesisConfig {
            approximation: unitary_synthesis::Approximation::from_py_approximation_degree(
                approximation,
            ),
            run_python_decomposers: false,
            ..Default::default()
        });
        let mut layout = TranspileLayout::new(
            None,
            None,
            dag.qubits().objects().to_owned(),
            dag.num_qubits() as u32,
            dag.qregs().to_vec(),
        );
        let physical_qubits = (0..target.num_qubits.unwrap_or(0))
            .map(PhysicalQubit::new)
            .collect::<Vec<_>>();
        if let Some(output) = run_unitary_synthesis(
            &mut dag,
            &["unitary", "swap"].map(String::from).into_iter().collect(),
            3,
            &physical_qubits,
            &mut synthesis,
            target.into(),
            false,
        )? {
            dag = output;
        }
        // The Python preset keeps gates with standard equivalences opaque during
        // HLS, then translates them into the chosen basis before layout.
        if let Some(output) = run_basis_translator(&dag, &mut self.library, 3, Some(target), None)?
        {
            dag = output;
        }
        // Uncovered large definitions still need unrolling for SABRE.
        transform_blocks(&mut dag, &mut |block| {
            run_unroll_3q_or_more(block, Some(target))?;
            Ok(())
        })?;
        match self.optimization_level {
            0 => {}
            1 => {
                transform_blocks(&mut dag, &mut |block| {
                    run_inverse_cancellation_standard_gates(block);
                    Ok(())
                })?;
                contract_idle_wires(&mut dag)?;
            }
            2 | 3 => {
                if let Some((output, order)) = run_elide_permutations(&dag)? {
                    dag = output;
                    layout.add_permutation_inside(|q| Qubit::new(order[q.index()]));
                }
                initialize_level_two(&mut dag, &mut self.init_checker, approximation, true)?;
                if let Some((output, order)) =
                    run_split_2q_unitaries(&mut dag, 1.0 - f64::EPSILON, true)?
                {
                    dag = output;
                    layout.add_permutation_inside(|q| Qubit::new(order[q.index()]));
                }
            }
            _ => unreachable!("validated optimization level"),
        }
        mark_branch_swaps(&mut dag, true)?;
        // Level 0 embeds the source in its original order when the caller
        // did not request a placement. Routing can still insert SWAPs.
        let trivial = (self.optimization_level == 0 && initial_layout.is_none())
            .then(|| (0..dag.num_qubits() as u32).collect::<Vec<_>>());
        let requested_layout = initial_layout.or(trivial.as_deref());
        let mut baseline = None;
        let protected_measurements = if let Some(initial) = requested_layout {
            apply_layout(&mut dag, &mut layout, physical_qubits.len() as u32, |q| {
                PhysicalQubit::new(initial[q.index()])
            });
            // The native map check visits top-level gates only. Fixed-placement
            // feedback can require routing entirely inside a branch.
            if dag.has_control_flow() || run_check_map(&dag, target).is_some() {
                run_barrier_before_final_measurements(
                    &mut dag,
                    Some(ROUTING_BARRIER_LABEL.into()),
                )?;
                let router = match self.fixed_router {
                    Some(ref router) => router,
                    None => self
                        .fixed_router
                        .insert(FixedRouter::new(target, &self.heuristic)?),
                };
                let trials = if self.optimization_level >= 2 { 20 } else { 5 };
                let permutation = router.run(&mut dag, seed, trials)?;
                layout.add_permutation_inside(|q| permutation[q.index()]);
                true
            } else {
                false
            }
        } else {
            let (used_sabre, alternative) = layout_for_level(
                &mut dag,
                target,
                seed,
                &self.heuristic,
                &mut layout,
                self.optimization_level,
                ranking,
            )?;
            if used_sabre {
                improve_routed_layout(
                    &mut dag,
                    target,
                    &mut layout,
                    self.optimization_level,
                    false,
                )?;
            }
            baseline = alternative;
            used_sabre
        };
        if protected_measurements {
            dag.filter_op_nodes(|op| {
                op.label.as_deref().map(String::as_str) != Some(ROUTING_BARRIER_LABEL)
            });
        }
        let mut branches =
            self.finish_routed_word(&mut dag, target, &mut synthesis, approximation)?;
        if let Some((mut alternate, mut alternate_layout)) = baseline {
            improve_routed_layout(
                &mut alternate,
                target,
                &mut alternate_layout,
                self.optimization_level,
                false,
            )?;
            let alternate_branches =
                self.finish_routed_word(&mut alternate, target, &mut synthesis, approximation)?;
            if !improves_entangling_depth(&dag, &alternate)? {
                dag = alternate;
                layout = alternate_layout;
                branches = alternate_branches;
            }
        }
        if self.optimization_level == 3 && initial_layout.is_none() {
            improve_routed_layout(&mut dag, target, &mut layout, 3, true)?;
        }
        let circuit = CircuitData::from_dag_ref(&dag)?;
        Ok((circuit, layout, branches))
    }

    fn finish_routed_word(
        &mut self,
        dag: &mut DAGCircuit,
        target: &Target,
        synthesis: &mut UnitarySynthesisState,
        approximation: Option<f64>,
    ) -> Result<Vec<BranchRoutingTrace>> {
        let branches = verify_branch_joins(dag)?;
        mark_branch_swaps(dag, false)?;
        translation_stage(dag, target, synthesis, &mut self.library)?;
        let repair_basis = |dag: &mut DAGCircuit| {
            if gates_missing_from_target(dag, target)? {
                translation_stage(dag, target, synthesis, &mut self.library)?;
            }
            Ok(())
        };
        match self.optimization_level {
            0 => {}
            1 => optimize_device_level_one(dag, &self.one_qubit, target, repair_basis)?,
            2 | 3 => optimize_with_synthesis(
                dag,
                &self.one_qubit,
                &mut self.checker,
                target,
                Some(&self.basis_names),
                approximation,
                self.optimization_level == 3,
                true,
                repair_basis,
            )?,
            _ => unreachable!("validated optimization level"),
        }
        Ok(branches)
    }
}

fn improves_entangling_depth(preferred: &DAGCircuit, baseline: &DAGCircuit) -> Result<bool> {
    let resources = |dag: &DAGCircuit| {
        let mut count = 0;
        let mut depth = vec![0; dag.num_qubits()];
        for node in dag.topological_op_nodes(false) {
            let inst = dag[node].unwrap_operation();
            if let [a, b] = dag.get_qargs(inst.qubits) {
                count += 1;
                let layer = depth[a.index()].max(depth[b.index()]) + 1;
                depth[a.index()] = layer;
                depth[b.index()] = layer;
            }
        }
        (count, depth.into_iter().max().unwrap_or(0))
    };
    let (preferred_count, preferred_depth) = resources(preferred);
    let (baseline_count, baseline_depth) = resources(baseline);
    Ok(preferred_count <= baseline_count
        && preferred_depth <= baseline_depth
        && (preferred_count, preferred_depth) < (baseline_count, baseline_depth)
        && preferred.size(false)? <= baseline.size(false)?
        && preferred.depth(false)? <= baseline.depth(false)?)
}
