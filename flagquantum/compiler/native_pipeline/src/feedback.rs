//! Compile operations and feedback using native control-flow blocks.

use anyhow::{Context, Result, bail, ensure};
use indexmap::IndexSet;
use pyo3::prelude::*;
use qiskit_circuit::bit::{ShareableClbit, ShareableQubit};
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::instruction::Parameters;
use qiskit_circuit::operations::{
    ControlFlow, ControlFlowInstruction, Operation, OperationRef, Param, StandardGate,
    StandardInstruction,
};
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_circuit::{Clbit, Qubit};
use qiskit_transpiler::target::Target;

use crate::static_input::push_passthrough;

use crate::matrix_input::{MatrixValues, matrix_rows, push_matrix};
use crate::{
    deferred_angle, deferred_slot, feedback_predicate, feedback_store, number, push_gate_parameters,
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
) -> Result<()> {
    let qubits = wires.into_iter().map(Qubit).collect::<Vec<_>>();
    let params = angles
        .into_iter()
        .map(|angle| match angle {
            FeedbackAngle::Number(value) => Param::Float(value),
            FeedbackAngle::Symbol((slot,)) => deferred_angle(slot),
        })
        .collect::<Vec<_>>();
    push_gate_parameters(circuit, opcode, &qubits, &params)
}

fn push(circuit: &mut CircuitData, op: FeedbackOp) -> Result<()> {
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
            (_, None) => push_gate(circuit, &opcode, wires, angles)?,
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

pub fn pack(width: u32, classical_width: u32, word: FeedbackWord) -> Result<CircuitData> {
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
            let local_bit =
                |slot| reads.binary_search(&slot).expect("collected branch bit") as u32;
            for operation in operations {
                match operation {
                    FeedbackOp::Passthrough(_) => bail!("conditional passthrough is unsupported"),
                    FeedbackOp::Gate(((opcode, wires, angles), dest)) => {
                        let local_wires = wires.into_iter().map(local_wire).collect();
                        push(
                            &mut block,
                            FeedbackOp::Gate((
                                (opcode, local_wires, angles),
                                dest.map(local_bit),
                            )),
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
                push(&mut circuit, operation)?;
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
    if matches!(instruction.op.view(), OperationRef::Unitary(_))
        || (matches!(
            instruction.op.view(),
            OperationRef::StandardGate(StandardGate::R)
        ) && !instruction.is_parameterized())
    {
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

pub fn unpack(circuit: &CircuitData) -> Result<FeedbackWord> {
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
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            word.push((Some(predicate), operations));
        } else {
            let op = unpack_op(circuit, instruction, |wire| wire.0, |bit| bit)?;
            word.push((None, vec![op]));
        }
    }
    Ok(word)
}
