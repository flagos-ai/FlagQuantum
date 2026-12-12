//! Compile operations and feedback using native control-flow blocks.

use anyhow::{Context, Result, bail, ensure};
use indexmap::IndexSet;
use pyo3::prelude::*;
use qiskit_circuit::bit::{ShareableClbit, ShareableQubit};
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::instruction::Parameters;
use qiskit_circuit::operations::{
    ControlFlow, ControlFlowInstruction, Operation, OperationRef, Param, StandardInstruction,
};
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_circuit::{Clbit, Qubit};
use qiskit_transpiler::target::Target;

use crate::static_input::push_passthrough;

use crate::matrix_input::{MatrixValues, matrix_rows, push_matrix};
use crate::{
    deferred_angle, deferred_slot, feedback_predicate, feedback_store, number,
    push_gate_parameters, requires_logical_matrix,
};

#[derive(FromPyObject, IntoPyObject)]
pub enum FeedbackAngle {
    #[pyo3(transparent)]
    Number(f64),
    #[pyo3(transparent)]
    Symbol((u32,)),
}

type FeedbackGate = ((String, Vec<u32>, Vec<FeedbackAngle>), Option<u32>);
#[derive(FromPyObject, IntoPyObject)]
pub enum FeedbackOp {
    #[pyo3(transparent)]
    Gate(FeedbackGate),
    #[pyo3(transparent)]
    Store(feedback_store::Assignment),
    #[pyo3(transparent)]
    Matrix((Vec<u32>, MatrixValues)),
    #[pyo3(transparent)]
    Passthrough((u32,)),
}

pub type FeedbackWord = Vec<(Option<feedback_predicate::Predicate>, Vec<FeedbackOp>)>;

fn retained_inverse(op: &FeedbackOp) -> Option<(&str, &[u32], bool)> {
    let FeedbackOp::Gate(((opcode, wires, angles), None)) = op else {
        return None;
    };
    if !angles.is_empty() {
        return None;
    }
    let (gate, inverse) = match opcode.as_str() {
        "csx" => ("csx", false),
        "csxdg" => ("csx", true),
        "iswap" => ("iswap", false),
        "iswapdg" => ("iswap", true),
        _ => return None,
    };
    Some((gate, wires, inverse))
}

fn feedback_wires(op: &FeedbackOp) -> Option<&[u32]> {
    match op {
        FeedbackOp::Gate(((_, wires, _), _)) | FeedbackOp::Matrix((wires, _)) => Some(wires),
        FeedbackOp::Store(_) | FeedbackOp::Passthrough(_) => None,
    }
}

fn blocks_retained_inverse_cancellation(op: &FeedbackOp, wires: &[u32]) -> bool {
    match op {
        // Predicates are sampled when their branch executes. Any operation
        // that can mutate classical state between branches is a barrier.
        FeedbackOp::Store(_) => true,
        FeedbackOp::Gate(((opcode, _, _), Some(_))) if opcode == "measure" => true,
        // Passthrough placeholders preserve pass positions and have no local
        // quantum semantics beyond the compiled operation they represent.
        FeedbackOp::Passthrough(_) => true,
        _ => feedback_wires(op).is_some_and(|operands| {
            operands
                .iter()
                .any(|operand| wires.iter().any(|wire| wire == operand))
        }),
    }
}

/// Cancel inverse pairs that Qiskit represents as adjacent control-flow blocks.
///
/// Each feedback predicate becomes a separate `IfElse` block before routing.
/// The block-local DAG cannot see that identical predicates on the same
/// operands form an inverse pair. This normalization removes the pair while
/// treating quantum operations on unrelated wires as commuting and every
/// intervening classical write as a barrier.
pub fn cancel_retained_inverses(word: &mut FeedbackWord) {
    loop {
        let mut cancelled = false;
        'pairs: for left_index in 0..word.len() {
            let (Some(left_predicate), [left]) = (&word[left_index].0, &word[left_index].1[..])
            else {
                continue;
            };
            let Some((left_gate, left_wires, left_inverse)) = retained_inverse(left) else {
                continue;
            };
            for right_index in left_index + 1..word.len() {
                let (right_predicate, right_operations) = &word[right_index];
                let Some((right_gate, right_wires, right_inverse)) =
                    right_operations.first().and_then(|right| {
                        (right_operations.len() == 1)
                            .then(|| retained_inverse(right))
                            .flatten()
                    })
                else {
                    let blocked = right_operations
                        .iter()
                        .any(|op| blocks_retained_inverse_cancellation(op, left_wires));
                    if blocked {
                        break;
                    }
                    continue;
                };
                if right_predicate.as_ref() == Some(left_predicate)
                    && left_gate == right_gate
                    && left_wires == right_wires
                    && left_inverse != right_inverse
                {
                    word.remove(right_index);
                    word.remove(left_index);
                    cancelled = true;
                    break 'pairs;
                }
                if right_operations
                    .iter()
                    .any(|op| blocks_retained_inverse_cancellation(op, left_wires))
                {
                    break;
                }
            }
        }
        if !cancelled {
            return;
        }
    }
}

#[pyclass]
struct IfElseCapability;

pub fn enable_feedback(mut target: Target) -> Result<Target> {
    for opcode in [StandardInstruction::Measure, StandardInstruction::Reset] {
        target.add_instruction(opcode.into(), None, None, None)?;
    }
    // The upstream Target accepts variadic capabilities through its compiled
    // binding. The type is only a marker in the Target, not a circuit operation.
    Python::attach(|py| -> PyResult<_> {
        let target = Py::new(py, target)?;
        target.bind(py).call_method1(
            "add_instruction",
            (py.get_type::<IfElseCapability>(), "if_else"),
        )?;
        let mut target = target.bind(py).try_borrow_mut()?;
        Ok(std::mem::take(&mut *target))
    })
    .map_err(Into::into)
}

fn empty_circuit(width: u32, clbits: Vec<ShareableClbit>) -> Result<CircuitData> {
    let qubits = (0..width)
        .map(|_| ShareableQubit::new_anonymous())
        .collect();
    Ok(CircuitData::new(
        Some(qubits),
        Some(clbits),
        Param::Float(0.0),
    )?)
}

fn push_gate(
    circuit: &mut CircuitData,
    opcode: &str,
    wires: Vec<u32>,
    angles: Vec<FeedbackAngle>,
    retain_inverse: bool,
) -> Result<()> {
    let qubits = wires.into_iter().map(Qubit).collect::<Vec<_>>();
    let params = angles
        .into_iter()
        .map(|angle| match angle {
            FeedbackAngle::Number(value) => Param::Float(value),
            FeedbackAngle::Symbol((slot,)) => deferred_angle(slot),
        })
        .collect::<Vec<_>>();
    push_gate_parameters(circuit, opcode, &qubits, &params, retain_inverse)
}

fn push(circuit: &mut CircuitData, op: FeedbackOp, retain_inverse: bool) -> Result<()> {
    match op {
        FeedbackOp::Passthrough((position,)) => push_passthrough(circuit, position)?,
        FeedbackOp::Gate(((opcode, wires, angles), dest)) => match (opcode.as_str(), dest) {
            ("measure", Some(bit))
                if (bit as usize) < circuit.num_clbits()
                    && angles.is_empty()
                    && wires.len() == 1
                    && (wires[0] as usize) < circuit.num_qubits() =>
            {
                circuit.push_packed_operation(
                    StandardInstruction::Measure.into(),
                    None,
                    &[Qubit(wires[0])],
                    &[Clbit(bit)],
                )?;
            }
            ("reset", None)
                if angles.is_empty()
                    && wires.len() == 1
                    && (wires[0] as usize) < circuit.num_qubits() =>
            {
                circuit.push_packed_operation(
                    StandardInstruction::Reset.into(),
                    None,
                    &[Qubit(wires[0])],
                    &[],
                )?;
            }
            (_, None) => push_gate(circuit, &opcode, wires, angles, retain_inverse)?,
            _ => bail!("invalid classical destination in feedback circuit"),
        },
        FeedbackOp::Store(assignment) => {
            let store = feedback_store::pack(assignment, circuit.clbits().objects())?;
            circuit.push_packed_operation(store.into(), None, &[], &[])?;
        }
        FeedbackOp::Matrix((wires, values)) => {
            let qubits = wires.into_iter().map(Qubit).collect::<Vec<_>>();
            push_matrix(circuit, &qubits, values)?;
        }
    }
    Ok(())
}

pub fn pack(
    width: u32,
    classical_width: u32,
    word: FeedbackWord,
    retain_inverse: bool,
) -> Result<CircuitData> {
    let clbits = (0..classical_width)
        .map(|_| ShareableClbit::new_anonymous())
        .collect::<Vec<_>>();
    let mut circuit = empty_circuit(width, clbits.clone())?;
    for (predicate, operations) in word {
        if let Some(predicate) = predicate {
            ensure!(!operations.is_empty(), "feedback branch cannot be empty");
            let (condition, mut reads) = feedback_predicate::pack(predicate, &clbits)?;
            // Qiskit's control-flow builder numbers block wires by first use.
            // Target-aware passes can depend on these block-local indices.
            let mut operands = IndexSet::new();
            for operation in &operations {
                match operation {
                    FeedbackOp::Gate(((_, wires, _), None)) | FeedbackOp::Matrix((wires, _)) => {
                        operands.extend(wires.iter().copied());
                    }
                    FeedbackOp::Gate(((opcode, wires, _), Some(dest)))
                        if opcode == "measure" && operations.len() == 1 =>
                    {
                        operands.extend(wires.iter().copied());
                        reads.push(*dest);
                    }
                    FeedbackOp::Store((sources, target, _)) if operations.len() == 1 => {
                        reads.extend(sources.iter().copied());
                        reads.push(*target);
                    }
                    _ => bail!("guarded classical assignment must be in a separate branch"),
                }
            }
            reads.sort_unstable();
            reads.dedup();
            ensure!(
                operands.iter().all(|wire| *wire < width)
                    && reads.iter().all(|bit| *bit < classical_width),
                "invalid feedback operand"
            );
            let body_bits = reads
                .iter()
                .map(|slot| clbits[*slot as usize].clone())
                .collect();
            let mut block = empty_circuit(operands.len() as u32, body_bits)?;
            let local_wire =
                |wire: u32| operands.get_index_of(&wire).expect("collected branch wire") as u32;
            let local_bit = |slot| reads.binary_search(&slot).expect("collected branch bit") as u32;
            for operation in operations {
                match operation {
                    FeedbackOp::Passthrough(_) => bail!("conditional passthrough is unsupported"),
                    FeedbackOp::Gate(((opcode, wires, angles), dest)) => {
                        let local_wires = wires.into_iter().map(local_wire).collect();
                        push(
                            &mut block,
                            FeedbackOp::Gate(((opcode, local_wires, angles), dest.map(local_bit))),
                            retain_inverse,
                        )?;
                    }
                    FeedbackOp::Matrix((wires, values)) => {
                        let local_wires = wires
                            .into_iter()
                            .map(local_wire)
                            .map(Qubit)
                            .collect::<Vec<_>>();
                        push_matrix(&mut block, &local_wires, values)?;
                    }
                    FeedbackOp::Store((sources, target, constant)) => {
                        push(
                            &mut block,
                            FeedbackOp::Store((
                                sources.into_iter().map(local_bit).collect(),
                                local_bit(target),
                                constant,
                            )),
                            retain_inverse,
                        )?;
                    }
                }
            }
            let instruction = ControlFlowInstruction {
                control_flow: ControlFlow::IfElse { condition },
                num_qubits: operands.len() as u32,
                num_clbits: reads.len() as u32,
            };
            let body = circuit.add_block(block);
            let qargs = operands.into_iter().map(Qubit).collect::<Vec<_>>();
            let cargs = reads.into_iter().map(Clbit).collect::<Vec<_>>();
            circuit.push_packed_operation(
                instruction.into(),
                Some(Parameters::Blocks(vec![body])),
                &qargs,
                &cargs,
            )?;
        } else {
            for operation in operations {
                push(&mut circuit, operation, retain_inverse)?;
            }
        }
    }
    Ok(circuit)
}

fn unpack_op(
    circuit: &CircuitData,
    instruction: &PackedInstruction,
    wire: impl Fn(Qubit) -> u32,
    classical_bit: impl Fn(u32) -> u32,
    registered: Option<u64>,
) -> Result<FeedbackOp> {
    if let OperationRef::Store(store) = instruction.op.view() {
        return Ok(FeedbackOp::Store(feedback_store::unpack(
            store,
            circuit,
            classical_bit,
        )?));
    }
    ensure!(
        instruction.op.try_control_flow().is_none(),
        "nested feedback output is unsupported"
    );
    let dest = match circuit.get_cargs(instruction.clbits) {
        [] => None,
        [bit] if instruction.op.name() == "measure" => Some(classical_bit(bit.0)),
        _ => bail!("unexpected classical operand in feedback output"),
    };
    if instruction.op.name() == "barrier" {
        let label = instruction
            .label
            .as_deref()
            .context("untracked feedback barrier")?;
        return Ok(FeedbackOp::Passthrough((label.parse()?,)));
    }
    let wires: Vec<u32> = circuit
        .get_qargs(instruction.qubits)
        .iter()
        .copied()
        .map(wire)
        .collect();
    if requires_logical_matrix(
        instruction.op.view(),
        instruction.is_parameterized(),
        registered.unwrap_or(u64::MAX),
    ) {
        ensure!(
            dest.is_none(),
            "unexpected classical operand on feedback matrix"
        );
        let matrix = instruction
            .try_matrix()
            .context("missing feedback unitary matrix")?;
        let rows = matrix_rows(&matrix, wires.len())?;
        return Ok(FeedbackOp::Matrix((wires, rows)));
    }
    let angles = instruction
        .params_view()
        .iter()
        .map(|angle| match angle {
            Param::ParameterExpression(expression) => {
                Ok(FeedbackAngle::Symbol((deferred_slot(expression)?,)))
            }
            _ => number(angle).map(FeedbackAngle::Number),
        })
        .collect::<Result<_>>()?;
    Ok(FeedbackOp::Gate((
        (instruction.op.name().to_owned(), wires, angles),
        dest,
    )))
}

pub fn unpack(circuit: &CircuitData, registered: Option<u64>) -> Result<FeedbackWord> {
    let mut word = Vec::new();
    for instruction in circuit.iter() {
        if let Some(control) = instruction.op.try_control_flow() {
            let ControlFlow::IfElse { condition } = &control.control_flow else {
                bail!("unsupported compiled feedback condition");
            };
            let predicate = feedback_predicate::unpack(condition, circuit)?;
            let [body] = instruction.blocks_view() else {
                bail!("unexpected feedback branch shape");
            };
            let body = circuit
                .blocks()
                .get(*body)
                .context("feedback body absent in output")?;
            let wires = circuit.get_qargs(instruction.qubits);
            let cargs = circuit.get_cargs(instruction.clbits);
            let operations = body
                .iter()
                .map(|op| {
                    unpack_op(
                        body,
                        op,
                        |wire| wires[wire.index()].0,
                        |bit| cargs[bit as usize].0,
                        registered,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            word.push((Some(predicate), operations));
        } else {
            let op = unpack_op(circuit, instruction, |wire| wire.0, |bit| bit, registered)?;
            word.push((None, vec![op]));
        }
    }
    Ok(word)
}
