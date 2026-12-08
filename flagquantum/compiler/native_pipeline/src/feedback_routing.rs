//! Route indexed feedback operations without rewriting their source instructions.

use anyhow::{Context, Result, bail, ensure};
use qiskit_circuit::Qubit;
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::dag_circuit::DAGCircuit;
use qiskit_circuit::operations::{ControlFlow, StandardGate};
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_transpiler::target::Target;

use crate::control_flow::verify_branch_joins;
use crate::feedback::{self, FeedbackWord};
use crate::feedback_predicate::{self, Predicate};
use crate::pipeline::StageResources;

type RouteStep = (Option<usize>, Vec<u32>);
pub type RoutedFeedback = (Vec<(Option<Predicate>, Vec<RouteStep>)>, Vec<u32>);

pub fn route(
    resources: &mut StageResources,
    target: &Target,
    width: u32,
    classical_width: u32,
    word: FeedbackWord,
    seed: u64,
) -> Result<RoutedFeedback> {
    let count: usize = word.iter().map(|(_, steps)| steps.len()).sum();
    let circuit = feedback::pack(width, classical_width, word, false)?;
    let mut circuit = DAGCircuit::from_circuit_data(&circuit, false, None, None)?;
    let mut position = 0;
    label_sources(&mut circuit, &mut position)?;
    ensure!(
        position == count,
        "feedback routing indexed {position} of {count} source instructions"
    );
    let (routed, _, output) =
        resources.route_operand_dag(&mut circuit, target, seed, Some((0..width).collect()))?;
    verify_branch_joins(&routed)?;
    let circuit = CircuitData::from_dag_ref(&routed)?;
    let mut groups = Vec::with_capacity(circuit.len());
    for instruction in circuit.iter() {
        let step =
            |inst: &PackedInstruction, wires: &[Qubit], map: &[Qubit]| -> Result<RouteStep> {
                let source = match inst.label.as_deref() {
                    Some(label) => Some(label.parse::<usize>()?),
                    None if inst.op.try_standard_gate() == Some(StandardGate::Swap) => None,
                    _ => bail!("feedback routing emitted an untracked operation"),
                };
                let wires = wires
                    .iter()
                    .map(|q| map.get(q.index()).unwrap_or(q).0)
                    .collect();
                Ok((source, wires))
            };
        let wires = circuit.get_qargs(instruction.qubits);
        if let Some(flow) = instruction.op.try_control_flow() {
            let ControlFlow::IfElse { condition } = &flow.control_flow else {
                bail!("unexpected feedback routing control flow");
            };
            let [block] = instruction.blocks_view() else {
                bail!("unexpected feedback routing branch shape");
            };
            let block = circuit
                .blocks()
                .get(*block)
                .context("missing routed feedback branch")?;
            let predicate = feedback_predicate::unpack(condition, &circuit)?;
            let steps = block
                .iter()
                .map(|op| step(op, block.get_qargs(op.qubits), wires))
                .collect::<Result<_>>()?;
            groups.push((Some(predicate), steps));
        } else {
            groups.push((None, vec![step(instruction, wires, &[])?]));
        }
    }
    Ok((groups, output))
}

// Packed feedback constructs blocks in source order. Label their leaves before
// routing so the route output can take its gates directly from CircuitIR.
fn label_sources(dag: &mut DAGCircuit, position: &mut usize) -> Result<()> {
    let nodes: Vec<_> = dag.op_node_indices(true).collect();
    for node in nodes {
        let inst = dag[node].unwrap_operation();
        if inst.op.try_control_flow().is_some() {
            let [body] = inst.blocks_view() else {
                bail!("missing indexed feedback branch");
            };
            label_sources(dag.view_block_mut(*body), position)?;
        } else {
            let operation = inst.op.clone();
            let params = inst.params.as_deref().cloned();
            dag.substitute_op(node, operation, params, Some(&position.to_string()))?;
            *position += 1;
        }
    }
    Ok(())
}
