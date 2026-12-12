//! Construct and validate a manual routing plan without materializing Python events.

use anyhow::{Context, Result, bail, ensure};
use qiskit_circuit::dag_circuit::DAGCircuit;
use qiskit_circuit::operations::{StandardGate, StandardInstruction};
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_circuit::{PhysicalQubit, Qubit};
use qiskit_transpiler::target::Target;

use crate::empty_circuit;
use crate::manual_sabre_cost::{Orientation, RestoredCost};
use crate::pipeline::StageResources;

pub type RoutePlan = (
    Vec<usize>,
    Vec<Vec<u32>>,
    Vec<(u32, u32)>,
    Vec<usize>,
    Vec<usize>,
    Vec<u32>,
    Vec<u32>,
);

#[allow(clippy::too_many_arguments)]
pub fn plan(
    resources: &mut StageResources,
    target: &Target,
    width: u32,
    operands: &[Vec<u32>],
    seed: u64,
    initial_layout: Option<Vec<u32>>,
    restore_cost: bool,
    orientation: Option<Orientation>,
    barrier_positions: &[usize],
    cost_ceiling: Option<usize>,
) -> Result<RoutePlan> {
    let mut circuit = empty_circuit(width)?;
    if let Some(layout) = &initial_layout {
        let mut sorted = layout.clone();
        sorted.sort_unstable();
        ensure!(
            sorted.into_iter().eq(0..width),
            "invalid manual SABRE layout"
        );
    }
    let mut barriers = vec![false; operands.len()];
    for &index in barrier_positions {
        let barrier = barriers
            .get_mut(index)
            .context("invalid manual SABRE barrier index")?;
        ensure!(
            !std::mem::replace(barrier, true),
            "repeated manual SABRE barrier index"
        );
    }
    for (position, operands) in operands.iter().enumerate() {
        ensure!(
            operands.iter().all(|&wire| wire < width),
            "invalid manual SABRE operands"
        );
        let wire = |&index: &u32| {
            Qubit(
                initial_layout
                    .as_ref()
                    .map_or(index, |layout| layout[index as usize]),
            )
        };
        let qubits = circuit.add_qargs(&operands.iter().map(wire).collect::<Vec<_>>());
        let mut inst = if barriers[position] {
            let mut distinct = operands.clone();
            distinct.sort_unstable();
            distinct.dedup();
            ensure!(
                !distinct.is_empty() && distinct.len() == operands.len(),
                "invalid manual SABRE barrier operands"
            );
            PackedInstruction {
                op: StandardInstruction::Barrier(u32::try_from(operands.len())?).into(),
                qubits,
                clbits: Default::default(),
                params: None,
                label: None,
            }
        } else {
            let gate = match operands.as_slice() {
                [_] => StandardGate::I,
                [left, right] if left != right => StandardGate::CX,
                _ => bail!("manual SABRE requires one or two distinct operands"),
            };
            PackedInstruction::from_standard_gate(gate, None, qubits)
        };
        inst.label = Some(Box::new(position.to_string()));
        circuit.push(inst)?;
    }
    let mut dag = DAGCircuit::from_circuit_data(&circuit, false, None, None)?;
    let (routed, initial, final_layout) = if restore_cost {
        let cost = RestoredCost::new(
            target,
            width,
            initial_layout.as_deref(),
            orientation,
            operands.len(),
            cost_ceiling,
        )?;
        resources.route_operand_dag_with_cost(
            &mut dag,
            target,
            seed,
            initial_layout.clone(),
            Some(&|trial| cost.score(trial)),
        )?
    } else {
        resources.route_operand_dag(&mut dag, target, seed, initial_layout)?
    };
    validate(operands, &barriers, target, &routed, initial, final_layout)
}

fn validate(
    operands: &[Vec<u32>],
    barriers: &[bool],
    target: &Target,
    routed: &DAGCircuit,
    initial: Vec<u32>,
    final_layout: Vec<u32>,
) -> Result<RoutePlan> {
    let mut wire_heads = vec![None; initial.len()];
    let mut starts = Vec::with_capacity(operands.len() + 1);
    starts.push(0);
    for wires in operands {
        starts.push(starts.last().unwrap() + wires.len());
    }
    let mut successors = vec![None; *starts.last().unwrap()];
    for (index, wires) in operands.iter().enumerate().rev() {
        for (&wire, successor) in wires
            .iter()
            .zip(&mut successors[starts[index]..starts[index + 1]])
        {
            *successor = wire_heads[wire as usize].replace(index);
        }
    }
    let ready = |index: usize, wire_heads: &[Option<usize>]| {
        operands[index]
            .iter()
            .all(|&wire| wire_heads[wire as usize] == Some(index))
    };
    let connected = |left: u32, right: u32| {
        let (left, right) = (PhysicalQubit::new(left), PhysicalQubit::new(right));
        target.contains_qargs(&[left, right]) || target.contains_qargs(&[right, left])
    };
    let mut physical = initial.clone();
    let mut logical = vec![0; initial.len()];
    for (wire, &slot) in initial.iter().enumerate() {
        logical[slot as usize] = wire;
    }
    let mut sequence = Vec::with_capacity(operands.len());
    let mut placements = vec![Vec::new(); operands.len()];
    let mut swaps = Vec::new();
    let mut offsets = Vec::new();
    let mut anchors = Vec::new();
    // SABRE rebuilds an empty DAG by appending operations in routing order.
    for (_, inst) in routed.op_nodes(true) {
        let wires = routed.get_qargs(inst.qubits);
        if let Some(label) = inst.label.as_deref() {
            let source = label.parse::<usize>()?;
            let original = operands
                .get(source)
                .context("manual SABRE source index is invalid")?;
            ensure!(
                ready(source, &wire_heads)
                    && original.len() == wires.len()
                    && original
                        .iter()
                        .zip(wires)
                        .all(|(&q, placed)| physical[q as usize] == placed.0),
                "native SABRE changed instruction dependencies or placement"
            );
            if !barriers[source]
                && let [left, right] = wires
            {
                ensure!(
                    connected(left.0, right.0),
                    "native SABRE emitted an interaction outside the topology"
                );
            }
            for (&wire, &next) in original
                .iter()
                .zip(&successors[starts[source]..starts[source + 1]])
            {
                wire_heads[wire as usize] = next;
            }
            sequence.push(source);
            placements[source] = wires.iter().map(|q| q.0).collect();
            continue;
        }
        let [left, right] = wires else {
            bail!("manual SABRE emitted an untracked instruction");
        };
        ensure!(
            inst.op.try_standard_gate() == Some(StandardGate::Swap),
            "manual SABRE emitted an untracked instruction"
        );
        ensure!(
            connected(left.0, right.0),
            "native SABRE emitted a SWAP outside the topology"
        );
        let count = sequence.len();
        if offsets.last() != Some(&count) {
            let anchor = wire_heads
                .iter()
                .copied()
                .flatten()
                .filter(|&source| {
                    let [left, right] = operands[source].as_slice() else {
                        return false;
                    };
                    !barriers[source]
                        && ready(source, &wire_heads)
                        && !connected(physical[*left as usize], physical[*right as usize])
                })
                .min()
                .context("native SABRE emitted a SWAP without a blocked operation")?;
            anchors.push(anchor);
        } else {
            let anchor = *anchors.last().context("missing manual SABRE SWAP anchor")?;
            anchors.push(anchor);
        }
        swaps.push((left.0, right.0));
        offsets.push(count);
        physical.swap(logical[left.index()], logical[right.index()]);
        logical.swap(left.index(), right.index());
    }
    ensure!(
        sequence.len() == operands.len() && physical == final_layout,
        "native SABRE changed instruction count or final layout"
    );
    Ok((
        sequence,
        placements,
        swaps,
        offsets,
        anchors,
        initial,
        final_layout,
    ))
}
