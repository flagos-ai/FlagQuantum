// Adapted from Qiskit 2.6.2 contract_idle_wires_in_control_flow.py.
// (C) Copyright IBM 2025
//
// Licensed under the Apache License, Version 2.0. See LICENSE.
// This adaptation operates on the native Rust DAG.

use anyhow::{Result, ensure};
use hashbrown::HashMap;
use qiskit_circuit::Qubit;
use qiskit_circuit::dag_circuit::{DAGCircuit, Wire};
use qiskit_circuit::instruction::Parameters;
use qiskit_circuit::operations::{ControlFlow, OperationRef, StandardGate};

const INPUT_SWAP: &str = "flagquantum.branch.input_swap";

pub type BranchRoutingTrace = (Vec<(usize, usize)>, Vec<usize>, Vec<(usize, usize)>);

/// Keep algorithmic SWAPs distinct from the unlabeled SWAPs emitted by SABRE.
pub fn mark_branch_swaps(dag: &mut DAGCircuit, marking: bool) -> Result<()> {
    let blocks: Vec<_> = dag.blocks().items().map(|(id, _)| id).collect();
    for id in blocks {
        let block = dag.view_block_mut(id);
        let swaps: Vec<_> = block
            .op_nodes(false)
            .filter_map(|(node, inst)| {
                (inst.op.try_standard_gate() == Some(StandardGate::Swap)
                    && (marking || inst.label.as_deref().map(String::as_str) == Some(INPUT_SWAP)))
                .then_some(node)
            })
            .collect();
        for node in swaps {
            block.substitute_op(
                node,
                StandardGate::Swap.into(),
                None,
                marking.then_some(INPUT_SWAP),
            )?;
        }
        mark_branch_swaps(block, marking)?;
    }
    Ok(())
}

/// Verify branch joins and retain the ordered routing SWAPs in physical coordinates.
pub fn verify_branch_joins(dag: &DAGCircuit) -> Result<Vec<BranchRoutingTrace>> {
    let mut traces = Vec::new();
    if dag.num_blocks() != 0 {
        record_branch_joins(
            dag,
            &(0..dag.num_qubits()).collect::<Vec<_>>(),
            &mut Vec::new(),
            &mut traces,
        )?;
    }
    Ok(traces)
}

fn record_branch_joins(
    dag: &DAGCircuit,
    physical_slots: &[usize],
    path: &mut Vec<(usize, usize)>,
    traces: &mut Vec<BranchRoutingTrace>,
) -> Result<()> {
    let mut control_flow_index = 0;
    for node in dag.topological_op_nodes(false) {
        let inst = dag[node].unwrap_operation();
        let blocks = inst.blocks_view();
        if blocks.is_empty() {
            continue;
        }
        let slots: Vec<_> = dag
            .get_qargs(inst.qubits)
            .iter()
            .map(|qubit| physical_slots[qubit.index()])
            .collect();
        for (index, id) in blocks.iter().enumerate() {
            let block = &dag.blocks()[*id];
            let mut order = slots.clone();
            let mut swaps = Vec::new();
            for node in block.topological_op_nodes(false) {
                let inst = block[node].unwrap_operation();
                if inst.op.try_standard_gate() == Some(StandardGate::Swap)
                    && inst.label.as_deref().map(String::as_str) != Some(INPUT_SWAP)
                {
                    let wires = block.get_qargs(inst.qubits);
                    let (left, right) = (wires[0].index(), wires[1].index());
                    order.swap(left, right);
                    swaps.push((slots[left], slots[right]));
                }
            }
            ensure!(
                order == slots,
                "SABRE did not restore the caller's layout at a control-flow join"
            );
            path.push((control_flow_index, index));
            traces.push((path.clone(), slots.clone(), swaps));
            if block.num_blocks() != 0 {
                record_branch_joins(block, &slots, path, traces)?;
            }
            path.pop();
        }
        control_flow_index += 1;
    }
    Ok(())
}

/// Remove quantum operands that are idle in every block while preserving classical dependencies.
pub fn contract_idle_wires(dag: &mut DAGCircuit) -> Result<()> {
    if dag.num_blocks() == 0 {
        return Ok(());
    }
    let blocks: Vec<_> = dag.blocks().items().map(|(id, _)| id).collect();
    for block in blocks {
        contract_idle_wires(dag.view_block_mut(block))?;
    }
    let nodes: Vec<_> = dag
        .op_nodes(true)
        .filter_map(|(node, inst)| inst.op.try_control_flow().is_some().then_some(node))
        .collect();
    for node in nodes {
        let inst = dag[node].unwrap_operation();
        let OperationRef::ControlFlow(flow) = inst.op.view() else {
            unreachable!("collected control-flow node");
        };
        if flow.num_qubits == 0 || matches!(flow.control_flow, ControlFlow::Box { .. }) {
            continue;
        }
        let children = inst.blocks_view();
        let idle: Vec<_> = (0..flow.num_qubits as usize)
            .map(Qubit::new)
            .filter(|&qubit| {
                children
                    .iter()
                    .all(|&id| dag.blocks()[id].is_wire_idle(Wire::Qubit(qubit)))
            })
            .collect();
        if idle.is_empty() {
            continue;
        }

        let mut replacement = DAGCircuit::new();
        let mut qubit_map = HashMap::new();
        let mut operands = Vec::new();
        for (index, &outer) in dag.get_qargs(inst.qubits).iter().enumerate() {
            let local = replacement
                .add_qubit_unchecked(dag.qubits().get(outer).expect("registered qubit").clone())?;
            qubit_map.insert(local, outer);
            if idle.binary_search(&Qubit::new(index)).is_err() {
                operands.push(local);
            }
        }
        let mut clbit_map = HashMap::new();
        let mut classical_operands = Vec::new();
        for &outer in dag.get_cargs(inst.clbits) {
            let local = replacement
                .add_clbit_unchecked(dag.clbits().get(outer).expect("registered clbit").clone())?;
            clbit_map.insert(local, outer);
            classical_operands.push(local);
        }
        let mut new_flow = flow.clone();
        new_flow.num_qubits = operands.len() as u32;
        let label = inst.label.as_deref().cloned();
        let contracted = children
            .iter()
            .map(|&id| {
                let mut block = dag.blocks()[id].clone();
                block.remove_qubits(idle.iter().copied())?;
                Ok(block)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut block_map = HashMap::new();
        let new_blocks = contracted
            .into_iter()
            .map(|block| {
                let local = replacement.add_block(block.clone());
                block_map.insert(local, dag.add_block(block));
                local
            })
            .collect();
        replacement.apply_operation_back(
            new_flow.into(),
            &operands,
            &classical_operands,
            Some(Parameters::Blocks(new_blocks)),
            label,
        )?;
        // Keep the idle wires in the replacement DAG's interface so substitution
        // reconnects their predecessors and successors around the narrower node.
        dag.substitute_node_with_dag(
            node,
            &replacement,
            Some(&qubit_map),
            Some(&clbit_map),
            None,
            Some(&block_map),
        )?;
    }
    Ok(())
}
