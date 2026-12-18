//! Typed in-process adapter to the Qiskit 2.6.2 Rust compiler stages.

#[cfg(feature = "wheel-mimalloc")]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[path = "../../../../flagquantum/compiler/rust/src/calibrated_routing.rs"]
mod calibrated_routing;
mod control_flow;
mod feedback;
#[path = "../../../../flagquantum/compiler/rust/src/feedback_word.rs"]
mod feedback_word;
#[path = "../../../../flagquantum/compiler/rust/src/feedback_dataflow.rs"]
mod feedback_dataflow;
mod feedback_predicate;
mod feedback_routing;
mod feedback_store;
mod fixed_layout;
mod layout_restore;
mod manual_sabre;
mod manual_sabre_cost;
mod manual_sabre_search;
mod matrix_input;
mod pipeline;
mod static_input;

use anyhow::{Context, Result, bail};
use indexmap::IndexMap;
use num_complex::Complex64;
use pipeline::{SampleRouteRanking, StageResources};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use qiskit_circuit::bit::ShareableQubit;
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::dag_circuit::DAGCircuit;
use qiskit_circuit::instruction::Parameters;
use qiskit_circuit::operations::{
    ArrayType, Operation, OperationRef, Param, StandardGate, UnitaryGate,
};
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_circuit::parameter::parameter_expression::ParameterExpression;
use qiskit_circuit::parameter::symbol_expr::Symbol;
use qiskit_circuit::standard_gate::{STANDARD_GATE_SIZE, get_standard_gate_names};
use qiskit_circuit::{PhysicalQubit, Qubit};
use qiskit_transpiler::target::{InstructionProperties, Qargs, Target};
use qiskit_transpiler::transpile_layout::TranspileLayout;
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

type Gate = (String, Vec<u32>, Vec<f64>);
type Program = (Vec<Gate>, Vec<usize>, Vec<usize>, f64);
type PackedProgram<'py> = (Bound<'py, PyBytes>, Vec<usize>, Vec<usize>, f64);
type FeedbackProgram = (
    feedback::FeedbackWord,
    Vec<usize>,
    Vec<usize>,
    Vec<control_flow::BranchRoutingTrace>,
);

fn standard_gate(opcode: &str) -> Result<StandardGate> {
    use StandardGate as Gate;
    match opcode {
        "i" => Ok(Gate::I),
        "y" => Ok(Gate::Y),
        "z" => Ok(Gate::Z),
        "s" => Ok(Gate::S),
        "sdg" => Ok(Gate::Sdg),
        "t" => Ok(Gate::T),
        "tdg" => Ok(Gate::Tdg),
        "u1" => Ok(Gate::U1),
        "u2" => Ok(Gate::U2),
        "u3" => Ok(Gate::U),
        "h" => Ok(Gate::H),
        "rx" => Ok(Gate::RX),
        "ry" => Ok(Gate::RY),
        "rz" => Ok(Gate::RZ),
        "sx" => Ok(Gate::SX),
        "sxdg" => Ok(Gate::SXdg),
        "x" => Ok(Gate::X),
        "phase" => Ok(Gate::Phase),
        "cx" => Ok(Gate::CX),
        "cy" => Ok(Gate::CY),
        "cz" => Ok(Gate::CZ),
        "swap" => Ok(Gate::Swap),
        "iswap" => Ok(Gate::ISwap),
        "ch" => Ok(Gate::CH),
        "csx" => Ok(Gate::CSX),
        "dcx" => Ok(Gate::DCX),
        "ecr" => Ok(Gate::ECR),
        "crx" => Ok(Gate::CRX),
        "cry" => Ok(Gate::CRY),
        "crz" => Ok(Gate::CRZ),
        "cphase" => Ok(Gate::CPhase),
        "rxx" => Ok(Gate::RXX),
        "ryy" => Ok(Gate::RYY),
        "rzz" => Ok(Gate::RZZ),
        "ccx" => Ok(Gate::CCX),
        "cswap" => Ok(Gate::CSwap),
        _ => bail!("unsupported opcode for the upstream compiler: {opcode}"),
    }
}

fn target_for(
    width: u32,
    edges: &[(u32, u32)],
    basis: &[String],
    link_errors: Option<&[f64]>,
) -> Result<Target> {
    if width == 0
        || edges
            .iter()
            .any(|&(a, b)| a == b || a >= width || b >= width)
    {
        bail!("invalid static target connectivity");
    }
    if let Some(rates) = link_errors {
        if rates.len() != edges.len() || rates.iter().any(|rate| !(0.0..=1.0).contains(rate)) {
            bail!("link errors must specify a probability in [0, 1] for each target edge");
        }
    }
    let mut target = Target::new(None, Some(width), None, None, None, None, None, None, None)?;
    for opcode in basis {
        let gate = standard_gate(opcode)?;
        let properties = if gate.num_qubits() == 2 {
            Some(IndexMap::from_iter(edges.iter().enumerate().map(
                |(i, &(a, b))| {
                    (
                        Qargs::from([PhysicalQubit::new(a), PhysicalQubit::new(b)]),
                        link_errors.map(|rates| InstructionProperties::new(None, Some(rates[i]))),
                    )
                },
            )))
        } else {
            None
        };
        let params = (gate.num_params() != 0).then(|| {
            Parameters::Params(
                (0..gate.num_params())
                    .map(|index| {
                        Param::ParameterExpression(Arc::new(ParameterExpression::from_symbol(
                            Symbol::standalone(format!("{opcode}_{index}"), None),
                        )))
                    })
                    .collect(),
            )
        });
        target.add_instruction(gate.into(), params, None, properties)?;
    }
    Ok(target)
}

fn empty_circuit(width: u32) -> Result<CircuitData> {
    let bits = (0..width)
        .map(|_| ShareableQubit::new_anonymous())
        .collect();
    Ok(CircuitData::new(Some(bits), None, Param::Float(0.0))?)
}

fn circuit_data(width: u32, operations: Vec<Gate>) -> Result<CircuitData> {
    let mut circuit = empty_circuit(width)?;
    for gate in operations {
        push_gate(&mut circuit, gate)?;
    }
    Ok(circuit)
}

fn push_gate(circuit: &mut CircuitData, (opcode, wires, angles): Gate) -> Result<()> {
    let qubits: Vec<_> = wires.into_iter().map(Qubit).collect();
    let params: Vec<_> = angles.into_iter().map(Param::Float).collect();
    push_gate_parameters(circuit, &opcode, &qubits, &params, false)
}

fn push_gate_parameters(
    circuit: &mut CircuitData,
    opcode: &str,
    qubits: &[Qubit],
    params: &[Param],
    retain_inverse: bool,
) -> Result<()> {
    let (gate, invert_definition) = match opcode {
        "iswapdg" => (StandardGate::ISwap, true),
        "csxdg" => (StandardGate::CSX, true),
        _ => (standard_gate(opcode)?, false),
    };
    if qubits.len() != gate.num_qubits() as usize
        || params.len() != gate.num_params() as usize
        || qubits
            .iter()
            .any(|&wire| wire.index() >= circuit.num_qubits())
        || qubits
            .iter()
            .enumerate()
            .any(|(index, wire)| qubits[..index].contains(wire))
        || params.iter().any(|param| match param {
            Param::Float(value) => !value.is_finite(),
            Param::ParameterExpression(_) => false,
            _ => true,
        })
    {
        bail!("invalid operands for opcode {opcode}");
    }
    if invert_definition && retain_inverse {
        // Preserve gate identity for cancellation before two-qubit synthesis.
        let array = gate
            .matrix(params)
            .context("missing inverse source matrix")?;
        let op = Box::new(UnitaryGate {
            array: ArrayType::NDArray(array.t().mapv(|entry| entry.conj())),
        });
        let label = Some(Box::new(format!("order:{}:{opcode}", circuit.len())));
        let qubits = circuit.add_qargs(qubits);
        circuit.push(PackedInstruction {
            op: op.into(),
            qubits,
            clbits: Default::default(),
            params: None,
            label,
        })?;
    } else if invert_definition {
        let definition = gate
            .definition(params)
            .context("missing upstream gate definition")?;
        for instruction in definition.data().iter().rev() {
            let inner = instruction
                .op
                .try_standard_gate()
                .context("nonstandard upstream definition")?;
            let (inverse, params) = inner
                .inverse(instruction.params_view())
                .context("unsupported inverse in upstream definition")?;
            let mapped = definition
                .get_qargs(instruction.qubits)
                .iter()
                .map(|qubit| qubits[qubit.index()])
                .collect::<Vec<_>>();
            circuit.push_standard_gate(inverse, &params, &mapped)?;
        }
        let phase = number(definition.global_phase())?;
        circuit.add_global_phase(&Param::Float(-phase))?;
    } else {
        circuit.push_standard_gate(gate, params, qubits)?;
    }
    Ok(())
}

fn deferred_angle(slot: u32) -> Param {
    Param::ParameterExpression(Arc::new(ParameterExpression::from_symbol(
        Symbol::standalone(slot.to_string(), None),
    )))
}

fn deferred_slot(expression: &ParameterExpression) -> Result<u32> {
    let symbol = expression
        .try_to_symbol_ref()
        .context("native optimization rewrote a deferred angle")?;
    symbol
        .name()
        .parse()
        .context("unexpected native angle symbol")
}

// Merge same-axis rotations only when both operands have the same immediate
// predecessor. The DAG determines legality. The bridge evaluates the sum on
// the original FlagQuantum objects, retaining autograd and parameter binding.
fn merge_adjacent_rotations(
    dag: &mut DAGCircuit,
    merge_angles: &mut impl FnMut(&Param, &Param) -> Result<Param>,
) -> Result<()> {
    use StandardGate::*;
    let nodes: Vec<_> = dag.topological_op_nodes(false).collect();
    for node in nodes {
        let current = dag[node].unwrap_operation();
        let OperationRef::StandardGate(
            gate @ (RX | RY | RZ | Phase | U1 | RXX | RYY | RZZ | CRX | CRY | CRZ | CPhase),
        ) = current.op.view()
        else {
            continue;
        };
        let previous = {
            let mut predecessors = dag.quantum_predecessors(node);
            match (predecessors.next(), predecessors.next()) {
                (Some(previous), None) => previous,
                _ => continue,
            }
        };
        let qiskit_circuit::dag_circuit::NodeType::Operation(prior) = &dag[previous] else {
            continue;
        };
        if prior.op.try_standard_gate() != Some(gate) || prior.qubits != current.qubits {
            continue;
        }
        let left = &prior.params_view()[0];
        let right = &current.params_view()[0];
        let angle = match (left, right) {
            (Param::Float(a), Param::Float(b)) => {
                let sum = a + b;
                if !sum.is_finite() {
                    continue;
                }
                if sum == 0.0 {
                    dag.remove_op_node(node);
                    dag.remove_op_node(previous);
                    continue;
                }
                // Defer a small nonzero result to protect its amplitude during synthesis.
                let residual = (sum - (sum / PI).round() * PI).abs();
                if sum.abs() < 16.0 * PI && residual > 0.0 && residual <= 8e-6 {
                    merge_angles(left, right)?
                } else {
                    Param::Float(sum)
                }
            }
            _ => merge_angles(left, right)?,
        };
        let label = prior.label.clone();
        dag.substitute_op(
            previous,
            gate.into(),
            Some(Parameters::Params([angle].into_iter().collect())),
            label.as_deref().map(String::as_str),
        )?;
        dag.remove_op_node(node);
    }
    Ok(())
}

fn merge_deferred_angles(merge: &Bound<'_, PyAny>, left: &Param, right: &Param) -> Result<Param> {
    let py = merge.py();
    let argument = |angle: &Param| -> Result<Py<PyAny>> {
        Ok(match angle {
            Param::ParameterExpression(expr) => (deferred_slot(expr)?,)
                .into_pyobject(py)?
                .into_any()
                .unbind(),
            _ => number(angle)?.into_pyobject(py)?.into_any().unbind(),
        })
    };
    let slot = merge
        .call1((argument(left)?, argument(right)?))?
        .extract()?;
    Ok(deferred_angle(slot))
}

fn number(param: &Param) -> Result<f64> {
    match param {
        Param::Float(value) if value.is_finite() => Ok(*value),
        _ => bail!("upstream compiler produced an unbound or nonfinite parameter"),
    }
}

#[pyclass(module = "flagquantum.compiler._native_compiler", unsendable)]
struct PreparedTarget {
    target: Target,
    resources: StageResources,
    width: u32,
    feedback: bool,
}

#[pymethods]
impl PreparedTarget {
    #[new]
    #[pyo3(signature = (width, edges, basis, feedback=false, *, link_errors=None, optimization_level=2))]
    fn new(
        width: u32,
        edges: Vec<(u32, u32)>,
        basis: Vec<String>,
        feedback: bool,
        link_errors: Option<Vec<f64>>,
        optimization_level: u8,
    ) -> PyResult<Self> {
        let mut target = target_for(width, &edges, &basis, link_errors.as_deref())
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        if feedback {
            target = feedback::enable_feedback(target)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
        }
        let resources = StageResources::new(&target, optimization_level)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            target,
            resources,
            width,
            feedback,
        })
    }

    // Route an operand DAG without translating or synthesizing the source gates.
    #[pyo3(signature = (operands, seed, initial_layout=None, *, restore_cost=false, orientation=None, barriers=vec![], cost_ceiling=None))]
    #[allow(clippy::too_many_arguments)]
    fn route_static_plan(
        &mut self,
        operands: Vec<Vec<u32>>,
        seed: u64,
        initial_layout: Option<Vec<u32>>,
        restore_cost: bool,
        orientation: Option<manual_sabre_cost::Orientation>,
        barriers: Vec<usize>,
        cost_ceiling: Option<usize>,
    ) -> PyResult<manual_sabre::RoutePlan> {
        manual_sabre::plan(
            &mut self.resources,
            &self.target,
            self.width,
            &operands,
            seed,
            initial_layout,
            restore_cost,
            orientation,
            &barriers,
            cost_ceiling,
        )
        .map_err(|error| PyValueError::new_err(format!("{error:#}")))
    }

    fn shorten_manual_route(
        &self,
        interactions: Vec<(u32, u32)>,
        incumbent: usize,
        identity_output: bool,
    ) -> PyResult<Option<Vec<(u32, u32)>>> {
        manual_sabre_search::search(
            &self.target,
            self.width,
            interactions,
            incumbent,
            identity_output,
        )
        .map_err(|error| PyValueError::new_err(format!("{error:#}")))
    }

    fn route_feedback_word(
        &mut self,
        classical_width: u32,
        word: feedback::FeedbackWord,
        seed: u64,
    ) -> PyResult<feedback_routing::RoutedFeedback> {
        feedback_routing::route(
            &mut self.resources,
            &self.target,
            self.width,
            classical_width,
            word,
            seed,
        )
        .map_err(|error| PyValueError::new_err(format!("{error:#}")))
    }

    fn restore_static_layout(
        &self,
        layout: Vec<u32>,
        incumbent: usize,
    ) -> PyResult<Option<Vec<(u32, u32)>>> {
        layout_restore::find_shorter(&self.target, self.width, &layout, incumbent)
            .map_err(|error| PyValueError::new_err(format!("{error:#}")))
    }

    #[pyo3(signature = (operations, seed, logical_width=None, initial_layout=None))]
    fn compile(
        &mut self,
        operations: Vec<Gate>,
        seed: u64,
        logical_width: Option<u32>,
        initial_layout: Option<Vec<u32>>,
    ) -> PyResult<Program> {
        let (output, layout, logical_width) =
            self.transpile_static(operations, seed, logical_width, initial_layout)?;
        unpack_program(&output, &layout, logical_width)
            .map_err(|error| PyRuntimeError::new_err(format!("{error:#}")))
    }

    #[pyo3(signature = (source, schemas, scalar_angle, seed, initial_layout, matrix_values=None, *, prefer_entangling_depth=false, verify_entangling_depth=true, canonical_instructions=None))]
    fn compile_device_circuit<'py>(
        &mut self,
        py: Python<'py>,
        source: &Bound<'py, PyAny>,
        schemas: &Bound<'py, PyDict>,
        scalar_angle: &Bound<'py, PyAny>,
        seed: u64,
        initial_layout: Option<Vec<u32>>,
        matrix_values: Option<&Bound<'py, PyAny>>,
        prefer_entangling_depth: bool,
        verify_entangling_depth: bool,
        canonical_instructions: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<PackedProgram<'py>> {
        let logical_width = source.getattr(pyo3::intern!(py, "n_wires"))?.extract()?;
        self.validate_layout(logical_width, initial_layout.as_deref())?;
        let input = if let Some(rows) = canonical_instructions {
            static_input::pack_payload(rows, logical_width, schemas)
        } else {
            static_input::pack(
                source,
                logical_width,
                schemas,
                scalar_angle,
                matrix_values,
                None,
                false,
            )
            .map(|(circuit, _)| circuit)
        }
        .map_err(|error| PyValueError::new_err(format!("{error:#}")))?;
        let ranking = match (prefer_entangling_depth, verify_entangling_depth) {
            (false, _) => SampleRouteRanking::SwapCount,
            (true, false) => SampleRouteRanking::EstimatedDepth,
            (true, true) => SampleRouteRanking::VerifiedDepth,
        };
        let (output, layout, logical_width) =
            self.transpile_bound(&input, seed, initial_layout.as_deref(), ranking)?;
        let packed = pack_device_word(&output)
            .map_err(|error| PyRuntimeError::new_err(format!("{error:#}")))?;
        let (initial, final_layout) = logical_placements(&layout, logical_width);
        let phase = number(output.global_phase())
            .map_err(|error| PyRuntimeError::new_err(format!("{error:#}")))?;
        Ok((PyBytes::new(py, &packed), initial, final_layout, phase))
    }

    #[pyo3(signature = (word, logical_width, classical_width, seed, initial_layout=None))]
    fn compile_feedback(
        &mut self,
        word: feedback::FeedbackWord,
        logical_width: u32,
        classical_width: u32,
        seed: u64,
        initial_layout: Option<Vec<u32>>,
    ) -> PyResult<FeedbackProgram> {
        if !self.feedback {
            return Err(PyValueError::new_err("target does not support feedback"));
        }
        self.validate_layout(logical_width, initial_layout.as_deref())?;
        (|| -> Result<_> {
            let input = feedback::pack(logical_width, classical_width, word, false)?;
            if input.num_parameters() != 0 {
                bail!("device feedback requires finite bound angles");
            }
            let (output, layout, branches) = self.resources.transpile(
                &input,
                &self.target,
                seed,
                initial_layout.as_deref(),
                SampleRouteRanking::SwapCount,
            )?;
            if output.num_qubits() != self.width as usize
                || output.num_clbits() != classical_width as usize
            {
                bail!("upstream feedback changed device or classical width");
            }
            let (initial, final_layout) = logical_placements(&layout, input.num_qubits());
            Ok((
                feedback::unpack(&output, None)?,
                initial,
                final_layout,
                branches,
            ))
        })()
        .map_err(|error| PyRuntimeError::new_err(format!("{error:#}")))
    }
}

impl PreparedTarget {
    fn transpile_static(
        &mut self,
        operations: Vec<Gate>,
        seed: u64,
        logical_width: Option<u32>,
        initial_layout: Option<Vec<u32>>,
    ) -> PyResult<(CircuitData, TranspileLayout, usize)> {
        let logical_width = logical_width.unwrap_or(self.width);
        self.validate_layout(logical_width, initial_layout.as_deref())?;
        let input = circuit_data(logical_width, operations)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        self.transpile_bound(
            &input,
            seed,
            initial_layout.as_deref(),
            SampleRouteRanking::SwapCount,
        )
    }

    fn validate_layout(&self, logical_width: u32, initial_layout: Option<&[u32]>) -> PyResult<()> {
        if logical_width == 0 || logical_width > self.width {
            return Err(PyValueError::new_err(
                "logical width must be positive and fit the physical target",
            ));
        }
        if let Some(initial) = initial_layout {
            let mut used = vec![false; self.width as usize];
            if initial.len() != logical_width as usize
                || initial.iter().any(|&slot| {
                    slot >= self.width || std::mem::replace(&mut used[slot as usize], true)
                })
            {
                return Err(PyValueError::new_err(
                    "initial layout must assign each logical qubit to a distinct physical slot",
                ));
            }
        }
        Ok(())
    }

    fn transpile_bound(
        &mut self,
        input: &CircuitData,
        seed: u64,
        initial_layout: Option<&[u32]>,
        ranking: SampleRouteRanking,
    ) -> PyResult<(CircuitData, TranspileLayout, usize)> {
        let (output, layout, _) = self
            .resources
            .transpile(input, &self.target, seed, initial_layout, ranking)
            .context("upstream static compilation failed")
            .map_err(|error| PyRuntimeError::new_err(format!("{error:#}")))?;
        if output.num_qubits() != self.width as usize {
            return Err(PyRuntimeError::new_err(
                "upstream output width does not match the physical target",
            ));
        }
        Ok((output, layout, input.num_qubits()))
    }
}

fn unpack_program(
    output: &CircuitData,
    layout: &TranspileLayout,
    logical_width: usize,
) -> Result<Program> {
    let mut gates = Vec::with_capacity(output.len());
    for instruction in output.iter() {
        let opcode = instruction.op.name();
        let wires = output
            .get_qargs(instruction.qubits)
            .iter()
            .map(|wire| wire.0)
            .collect();
        let angles = instruction
            .params_view()
            .iter()
            .map(number)
            .collect::<Result<_>>()?;
        gates.push((opcode.to_owned(), wires, angles));
    }
    let (initial, final_layout) = logical_placements(layout, logical_width);
    Ok((gates, initial, final_layout, number(output.global_phase())?))
}

// The Python device adapter decodes a gate tag, two u32 wire slots and an f64
// angle. Each multibyte field is little-endian and absent operands are zero.
fn pack_device_word(output: &CircuitData) -> Result<Vec<u8>> {
    let mut word = Vec::with_capacity(output.len() * 17);
    for instruction in output.iter() {
        let wires = output.get_qargs(instruction.qubits);
        let (tag, left, right, angle) = match (
            instruction.op.try_standard_gate(),
            wires,
            instruction.params_view(),
        ) {
            (Some(StandardGate::RX), [left], [angle]) => (b'R', left.0, 0, number(angle)?),
            (Some(StandardGate::RZ), [left], [angle]) => (b'Z', left.0, 0, number(angle)?),
            (Some(StandardGate::SX), [left], []) => (b'S', left.0, 0, 0.0),
            (Some(StandardGate::X), [left], []) => (b'X', left.0, 0, 0.0),
            (Some(StandardGate::CX), [left, right], []) => (b'C', left.0, right.0, 0.0),
            (Some(StandardGate::CZ), [left, right], []) => (b'P', left.0, right.0, 0.0),
            _ => bail!("upstream device word contains an unsupported instruction"),
        };
        word.push(tag);
        word.extend_from_slice(&left.to_le_bytes());
        word.extend_from_slice(&right.to_le_bytes());
        word.extend_from_slice(&angle.to_le_bytes());
    }
    Ok(word)
}

fn logical_placements(layout: &TranspileLayout, logical_width: usize) -> (Vec<usize>, Vec<usize>) {
    let initial = layout.initial_physical_layout(true).map_or_else(
        || (0..logical_width).collect(),
        |wires| wires.into_iter().map(|wire| wire.index()).collect(),
    );
    let final_layout = layout
        .final_index_layout(true)
        .into_iter()
        .map(|wire| wire.index())
        .collect();
    (initial, final_layout)
}

// A process-local record consists of a gate tag, u32 wires, and f64 parameters.
// Matrix tags carry row-major pairs of f64 values in CircuitIR operand order.
// A symbolic record prefixes the standard record with a gate tag and a bit mask.
// A masked angle holds an index into the caller's original operands.
// Passthrough records identify original instructions protected by DAG directives.
const PASSTHROUGH: u8 = 252;
const SYMBOLIC_GATE: u8 = 253;
const MATRIX_1Q: u8 = 254;
const MATRIX_2Q: u8 = 255;
const _: () = assert!(STANDARD_GATE_SIZE <= u64::BITS as usize);

// The logical schema supplies a bit per registered standard-gate tag.
fn requires_logical_matrix(op: OperationRef<'_>, parameterized: bool, registered: u64) -> bool {
    match op {
        OperationRef::Unitary(_) => true,
        OperationRef::StandardGate(gate) => {
            !parameterized
                && gate.num_qubits() <= 2
                && (gate == StandardGate::R || registered & (1 << gate as u8) == 0)
        }
        _ => false,
    }
}

fn append_targetless_matrix(
    word: &mut Vec<u8>,
    wires: &[Qubit],
    matrix: &ndarray::Array2<Complex64>,
) -> Result<()> {
    word.push(match wires.len() {
        1 => MATRIX_1Q,
        2 => MATRIX_2Q,
        _ => bail!("unsupported matrix operand width"),
    });
    for wire in wires {
        word.extend_from_slice(&wire.0.to_ne_bytes());
    }
    matrix_input::append_matrix(word, matrix, wires.len())
}

fn append_targetless_rotation(word: &mut Vec<u8>, gate: StandardGate, wire: Qubit, angles: &[f64]) {
    word.push(gate as u8);
    word.extend_from_slice(&wire.0.to_ne_bytes());
    for angle in angles {
        let angle = if matches!(gate, StandardGate::U | StandardGate::U3) {
            stable_u_angle(*angle)
        } else {
            *angle
        };
        word.extend_from_slice(&angle.to_ne_bytes());
    }
}

fn stable_u_angle(value: f64) -> f64 {
    // Euler re-synthesis can alternate between representations separated by a
    // few ULP. Clear the lowest four mantissa bits so those representations
    // serialize to the same value and the next optimization is a strict fixed
    // point. The resulting perturbation is below 2e-15 for usual gate angles.
    f64::from_bits(value.to_bits() & !0b1111)
}

fn scalar_rotations(phase: f64) -> Vec<(StandardGate, Vec<f64>)> {
    // U3(pi, 0, pi) is X. Shifting both phases multiplies X by a scalar.
    if phase == PI {
        return vec![(StandardGate::RX, vec![TAU])];
    }
    vec![
        (StandardGate::U, vec![PI, 0.0, PI]),
        (StandardGate::U, vec![PI, phase, phase + PI]),
    ]
}

fn principal_angle(value: f64) -> f64 {
    let phase = value.rem_euclid(TAU);
    if phase > PI { phase - TAU } else { phase }
}

fn compact_source_rotation(
    input: &CircuitData,
    wire: Qubit,
    matrix: &ndarray::Array2<Complex64>,
    factor: Complex64,
) -> Option<Vec<(StandardGate, Vec<f64>)>> {
    // An isolated, bound one-qubit word can supply its original vocabulary
    // without spending more gates than the two-U3 phase carrier.
    let mut gates: Vec<(StandardGate, Vec<f64>)> = Vec::with_capacity(2);
    for inst in input.iter() {
        let wires = input.get_qargs(inst.qubits);
        if !wires.contains(&wire) {
            continue;
        }
        if wires.len() != 1 || inst.is_parameterized() {
            return None;
        }
        let gate = inst.op.try_standard_gate()?;
        if gate == StandardGate::I {
            continue;
        }
        let angles = inst
            .params_view()
            .iter()
            .map(number)
            .collect::<Result<Vec<_>>>()
            .ok()?;
        if matches!(gate, StandardGate::RX | StandardGate::RY | StandardGate::RZ) {
            if let Some((previous, earlier)) = gates.last_mut() {
                if *previous == gate {
                    earlier[0] += angles[0];
                    if earlier[0] == 0.0 {
                        gates.pop();
                    }
                    continue;
                }
            }
            if angles[0] == 0.0 {
                continue;
            }
        }
        if gates.len() == 2 {
            return None;
        }
        gates.push((gate, angles));
    }
    if gates.is_empty() {
        return None;
    }
    let mut product = ndarray::Array2::eye(2);
    for (gate, angles) in &gates {
        let params = angles.iter().copied().map(Param::Float).collect::<Vec<_>>();
        product = gate.matrix(&params)?.dot(&product);
    }
    // Include the absolute phase. Another wire may have contributed a scalar
    // that this source spelling cannot represent.
    // Repeating an already canonical two-rotation carrier can move its
    // recomposed matrix by a few ULP. Keep that source spelling when it is an
    // equivalent phase carrier so a second optimization is byte-for-byte
    // stable instead of decomposing the same unitary again.
    product
        .iter()
        .zip(matrix)
        .all(|(actual, expected)| (*actual - expected * factor).norm() <= 128.0 * f64::EPSILON)
        .then_some(gates)
}

fn append_phased_rotation(
    word: &mut Vec<u8>,
    wire: Qubit,
    matrix: &ndarray::Array2<Complex64>,
    factor: Complex64,
) {
    // U = V W, where W = U3(pi, 0, lambda). Choose lambda so that the
    // top-left entry of V = U W† is real and nonnegative. V is then U3.
    let matrix = matrix.mapv(|entry| entry * factor);
    let lambda = (-matrix[(0, 1)]).arg();
    let conjugate = Complex64::from_polar(1.0, -lambda);
    let diagonal = matrix[(0, 1)].norm();
    let lower_left = -matrix[(1, 1)] * conjugate;
    let theta = 2.0 * lower_left.norm().atan2(diagonal);
    let (phi, last) = if lower_left.norm() <= f64::EPSILON {
        (matrix[(1, 0)].arg(), 0.0)
    } else {
        (lower_left.arg(), (-matrix[(0, 0)]).arg())
    };
    append_targetless_rotation(word, StandardGate::U, wire, &[PI, 0.0, lambda]);
    append_targetless_rotation(word, StandardGate::U, wire, &[theta, phi, last]);
}

fn phase_carrier(dag: &DAGCircuit) -> Option<usize> {
    let mut layers = vec![0; dag.num_qubits()];
    let mut forward = Vec::with_capacity(dag.num_ops());
    for node in dag.topological_op_nodes(false) {
        let op = dag[node].unwrap_operation();
        let wires = dag.get_qargs(op.qubits);
        let depth = 1 + wires
            .iter()
            .map(|wire| layers[wire.index()])
            .max()
            .unwrap_or(0);
        for wire in wires {
            layers[wire.index()] = depth;
        }
        forward.push((node, depth));
    }

    // The longest dependency path through a gate is its forward depth plus
    // its downstream depth. Inserting one gate there adds one to that path.
    layers.fill(0);
    let mut best = None;
    let mut shortest = usize::MAX;
    for (node, depth) in forward.into_iter().rev() {
        let op = dag[node].unwrap_operation();
        let wires = dag.get_qargs(op.qubits);
        let downstream = wires
            .iter()
            .map(|wire| layers[wire.index()])
            .max()
            .unwrap_or(0);
        for wire in wires {
            layers[wire.index()] = downstream + 1;
        }
        if depth + downstream <= shortest
            && wires.len() == 1
            && matches!(op.op.view(), OperationRef::StandardGate(_))
            && !op.is_parameterized()
        {
            shortest = depth + downstream;
            best = Some(node.index());
        }
    }
    best
}

fn targetless_order_priority(instruction: &PackedInstruction) -> Option<usize> {
    instruction
        .label
        .as_deref()?
        .strip_prefix("order:")?
        .parse()
        .ok()
}

#[pyfunction]
fn targetless_gate_names() -> &'static [&'static str] {
    get_standard_gate_names()
}

#[pyfunction]
#[pyo3(signature = (source, schemas, scalar_angle, matrix_values, symbol_slot, merge_angles, registered, level=2, synthesize_two_qubit=true))]
fn compile_targetless_circuit<'py>(
    source: &Bound<'py, PyAny>,
    schemas: &Bound<'py, PyDict>,
    scalar_angle: &Bound<'py, PyAny>,
    matrix_values: &Bound<'py, PyAny>,
    symbol_slot: &Bound<'py, PyAny>,
    merge_angles: &Bound<'py, PyAny>,
    registered: u64,
    level: u8,
    synthesize_two_qubit: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let result = || -> Result<_> {
        let py = source.py();
        let width = source.getattr(pyo3::intern!(py, "n_wires"))?.extract()?;
        let (mut input, preserved) = static_input::pack(
            source,
            width,
            schemas,
            scalar_angle,
            Some(matrix_values),
            Some(symbol_slot),
            true,
        )?;
        input.label_instruction_order();
        let dag =
            pipeline::optimize_targetless(&input, level, synthesize_two_qubit, |left, right| {
                merge_deferred_angles(merge_angles, left, right)
            })?;
        let phase = principal_angle(number(dag.global_phase())?);
        let mut phase = (phase != 0.0).then_some(phase);
        let has_matrix = phase.is_some()
            && dag.op_nodes(false).any(|(_, op)| {
                requires_logical_matrix(op.op.view(), op.is_parameterized(), registered)
            });
        let carrier = if phase.is_some() && !has_matrix {
            phase_carrier(&dag)
        } else {
            None
        };
        let mut preserved = preserved.into_iter();
        let mut word = Vec::with_capacity(dag.num_ops() * 17);
        for node in dag.topological_op_nodes_by_priority(targetless_order_priority) {
            let instruction = dag[node].unwrap_operation();
            if matches!(
                instruction.op.view(),
                OperationRef::StandardInstruction(
                    qiskit_circuit::operations::StandardInstruction::Barrier(_)
                )
            ) {
                let position: u32 = instruction
                    .label
                    .as_deref()
                    .context("missing passthrough instruction position")?
                    .parse()?;
                if preserved.next() != Some(position) {
                    bail!("native optimization reordered or duplicated a passthrough instruction");
                }
                word.push(PASSTHROUGH);
                word.extend_from_slice(&position.to_ne_bytes());
                continue;
            }
            let wires = dag.get_qargs(instruction.qubits);
            let parameterized = instruction.is_parameterized();
            if requires_logical_matrix(instruction.op.view(), parameterized, registered) {
                let mut matrix = instruction
                    .try_matrix()
                    .context("missing upstream unitary matrix")?;
                if let Some(phase) = phase.take() {
                    let factor = Complex64::from_polar(1.0, phase);
                    matrix.mapv_inplace(|entry| entry * factor);
                }
                append_targetless_matrix(&mut word, wires, &matrix)?;
                continue;
            }
            let OperationRef::StandardGate(gate) = instruction.op.view() else {
                bail!(
                    "unsupported targetless output instruction: {}",
                    instruction.op.name()
                );
            };
            if carrier == Some(node.index()) {
                if let Some(phase) = phase.take() {
                    let matrix = instruction
                        .try_matrix()
                        .context("missing rotation matrix")?;
                    let factor = Complex64::from_polar(1.0, phase);
                    if let Some(gates) = compact_source_rotation(&input, wires[0], &matrix, factor)
                    {
                        for (gate, angles) in gates {
                            append_targetless_rotation(&mut word, gate, wires[0], &angles);
                        }
                    } else {
                        append_phased_rotation(&mut word, wires[0], &matrix, factor);
                    }
                    continue;
                }
            }
            let tag = gate as u8;
            if parameterized {
                let mask = instruction.params_view().iter().enumerate().fold(
                    0,
                    |mask, (index, parameter)| match parameter {
                        Param::ParameterExpression(_) => mask | (1 << index),
                        _ => mask,
                    },
                );
                word.extend_from_slice(&[SYMBOLIC_GATE, tag, mask]);
            } else {
                word.push(tag);
            }
            for wire in wires {
                word.extend_from_slice(&wire.0.to_ne_bytes());
            }
            for angle in instruction.params_view() {
                let payload = match angle {
                    Param::ParameterExpression(expression) => f64::from(deferred_slot(expression)?),
                    _ => number(angle)?,
                };
                let payload = if matches!(gate, StandardGate::U | StandardGate::U3) {
                    stable_u_angle(payload)
                } else {
                    payload
                };
                word.extend_from_slice(&payload.to_ne_bytes());
            }
        }
        if preserved.next().is_some() {
            bail!("native optimization removed a passthrough instruction");
        }
        if let Some(phase) = phase {
            for (gate, angles) in scalar_rotations(phase) {
                append_targetless_rotation(&mut word, gate, Qubit(0), &angles);
            }
        }
        Ok(PyBytes::new(py, &word))
    };
    result().map_err(|error| PyRuntimeError::new_err(format!("{error:#}")))
}

#[pyfunction]
#[pyo3(signature = (width, classical_width, word, merge_angles, registered, level=2, synthesize_two_qubit=true))]
fn compile_targetless_feedback(
    width: u32,
    classical_width: u32,
    mut word: feedback::FeedbackWord,
    merge_angles: &Bound<'_, PyAny>,
    registered: u64,
    level: u8,
    synthesize_two_qubit: bool,
) -> PyResult<feedback::FeedbackWord> {
    let compile = || -> Result<_> {
        feedback::cancel_retained_inverses(&mut word);
        let mut input = feedback::pack(width, classical_width, word, true)?;
        input.label_instruction_order();
        let dag =
            pipeline::optimize_targetless(&input, level, synthesize_two_qubit, |left, right| {
                merge_deferred_angles(merge_angles, left, right)
            })?;
        if dag.num_qubits() != width as usize || dag.num_clbits() != classical_width as usize {
            bail!("target-independent feedback changed the register widths");
        }
        let mut output = CircuitData::from_dag_ref_with_priority(&dag, targetless_order_priority)?;
        if level == 1
            && classical_width == 0
            && !dag.has_control_flow()
            && !dag.op_nodes(false).any(|(_, op)| op.op.name() == "reset")
        {
            // Removing the last leading reset can turn feedback input into
            // an exact unitary output. Retain the phase for statevector users.
            let phase = principal_angle(number(output.global_phase())?);
            if phase != 0.0 {
                for (gate, angles) in scalar_rotations(phase) {
                    let params: Vec<_> = angles.into_iter().map(Param::Float).collect();
                    push_gate_parameters(
                        &mut output,
                        if gate == StandardGate::U { "u3" } else { "rx" },
                        &[Qubit(0)],
                        &params,
                        false,
                    )?;
                }
            }
        }
        let word = feedback::unpack(&output, Some(registered))?;
        Ok(if level == 2 {
            feedback_dataflow::simplify(word, classical_width as usize)
        } else {
            word
        })
    };
    compile().map_err(|error| PyRuntimeError::new_err(format!("{error:#}")))
}

#[pymodule]
fn _native_compiler(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        calibrated_routing::route_calibrated_operands,
        module
    )?)?;
    module.add_class::<PreparedTarget>()?;
    module.add_function(wrap_pyfunction!(targetless_gate_names, module)?)?;
    module.add_function(wrap_pyfunction!(compile_targetless_circuit, module)?)?;
    module.add_function(wrap_pyfunction!(compile_targetless_feedback, module)?)?;
    Ok(())
}
