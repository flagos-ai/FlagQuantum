use anyhow::{Context, Result, bail};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyString, PyTuple};
use qiskit_circuit::Qubit;
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::operations::{Param, StandardInstruction};
use qiskit_circuit::packed_instruction::PackedInstruction;

use crate::matrix_input::push_matrix;
use crate::{deferred_angle, empty_circuit, push_gate_parameters};

pub(crate) fn push_passthrough(circuit: &mut CircuitData, position: u32) -> Result<()> {
    // Use a directive on the whole register. Operations outside the native
    // compiler can have side effects, such as drawing from the runtime RNG.
    let width = u32::try_from(circuit.num_qubits())?;
    let wires: Vec<_> = (0..width).map(Qubit).collect();
    let qubits = circuit.add_qargs(&wires);
    circuit.push(PackedInstruction {
        op: StandardInstruction::Barrier(width).into(),
        qubits,
        clbits: Default::default(),
        params: None,
        label: Some(Box::new(position.to_string())),
    })?;
    Ok(())
}

pub(crate) fn pack_payload(
    rows: &Bound<'_, PyAny>,
    width: u32,
    schemas: &Bound<'_, PyDict>,
) -> Result<CircuitData> {
    let mut circuit = empty_circuit(width)?;
    for row in rows.try_iter()? {
        let row = row?;
        let opcode: String = row.get_item("opcode")?.extract()?;
        let wires: Vec<u32> = row.get_item("wires")?.extract()?;
        if wires.iter().any(|wire| *wire >= width) {
            bail!("source operand is outside the logical register");
        }
        if !row.get_item("matrix")?.is_none() || row.get_item("metadata")?.is_truthy()? {
            bail!("unsupported canonical source instruction: {opcode}");
        }
        let params = row.get_item("params")?;
        let keys = schemas
            .get_item(&opcode)?
            .context("unsupported source opcode")?;
        let keys = keys.cast_into::<PyTuple>().map_err(PyErr::from)?;
        if params.len()? != keys.len() {
            bail!("invalid source parameters: {opcode}");
        }
        let angles = keys
            .iter()
            .map(|key| {
                let angle: f64 = params.get_item(key)?.extract()?;
                if !angle.is_finite() {
                    bail!("source angles must be finite");
                }
                Ok(Param::Float(angle))
            })
            .collect::<Result<Vec<_>>>()?;
        let qubits = wires.into_iter().map(Qubit).collect::<Vec<_>>();
        push_gate_parameters(&mut circuit, &opcode, &qubits, &angles, false)?;
    }
    Ok(circuit)
}

pub(crate) fn pack<'py>(
    source: &Bound<'py, PyAny>,
    width: u32,
    schemas: &Bound<'py, PyDict>,
    scalar_angle: &Bound<'py, PyAny>,
    matrix_values: Option<&Bound<'py, PyAny>>,
    symbol_slot: Option<&Bound<'py, PyAny>>,
    preserve_opaque: bool,
) -> Result<(CircuitData, Vec<u32>)> {
    let py = source.py();
    if source.getattr(intern!(py, "observables"))?.is_truthy()? {
        bail!("upstream compilation requires a circuit without observables");
    }
    let mut circuit = empty_circuit(width)?;
    let instructions = source
        .getattr(intern!(py, "instructions"))?
        .cast_into::<PyTuple>()
        .map_err(PyErr::from)?;
    circuit.reserve(instructions.len());
    let mut preserved = Vec::new();
    for (position, instruction) in instructions.iter().enumerate() {
        let mut passthrough = |circuit: &mut CircuitData| -> Result<()> {
            let position = u32::try_from(position)?;
            push_passthrough(circuit, position)?;
            preserved.push(position);
            Ok(())
        };
        let name = instruction
            .getattr(intern!(py, "name"))?
            .cast_into::<PyString>()
            .map_err(PyErr::from)?;
        let opcode = name.to_str()?;
        if instruction.getattr(intern!(py, "metadata"))?.is_truthy()? {
            if preserve_opaque {
                passthrough(&mut circuit)?;
                continue;
            }
            bail!("unsupported upstream source instruction: {opcode}");
        }
        let wires = instruction
            .getattr(intern!(py, "wires"))?
            .cast_into::<PyTuple>()
            .map_err(PyErr::from)?;
        let params = instruction
            .getattr(intern!(py, "params"))?
            .cast_into::<PyDict>()
            .map_err(PyErr::from)?;
        let matrix = instruction.getattr(intern!(py, "matrix"))?;
        if !matrix.is_none() {
            if preserve_opaque && (!(1..=2).contains(&wires.len()) || !params.is_empty()) {
                passthrough(&mut circuit)?;
                continue;
            }
            let convert = matrix_values.context("upstream matrix converter is unavailable")?;
            let qubits = wires
                .iter()
                .map(|wire| wire.extract().map(Qubit))
                .collect::<PyResult<Vec<_>>>()?;
            if let Some(values) = convert.call1((&instruction,))?.extract()? {
                let result = push_matrix(&mut circuit, &qubits, values);
                if result.is_ok() || !preserve_opaque {
                    result?;
                    continue;
                }
            }
            if !preserve_opaque {
                bail!("upstream matrix converter did not return a unitary");
            }
            passthrough(&mut circuit)?;
            continue;
        }
        let Some(keys) = schemas.get_item(&name)? else {
            if preserve_opaque {
                passthrough(&mut circuit)?;
                continue;
            }
            bail!("unsupported upstream source instruction: {opcode}");
        };
        let keys = keys.cast_into::<PyTuple>().map_err(PyErr::from)?;
        // CircuitIR accepts extra parameter keys. Preserve the original operand
        // record when the native gate cannot represent all of it.
        if preserve_opaque && params.len() > keys.len() {
            for key in keys.iter() {
                if !params.contains(key)? {
                    bail!("invalid operands for upstream instruction: {opcode}");
                }
            }
            passthrough(&mut circuit)?;
            continue;
        }
        let mut qubits = [Qubit::new(0); 3];
        let mut angles = std::array::from_fn::<_, 3, _>(|_| Param::Float(0.0));
        if wires.len() > qubits.len() || keys.len() > angles.len() || keys.len() != params.len() {
            bail!("invalid operands for upstream instruction: {opcode}");
        }
        for (slot, wire) in qubits.iter_mut().zip(wires.iter()) {
            *slot = Qubit(wire.extract()?);
        }
        for (slot, key) in angles.iter_mut().zip(keys.iter()) {
            let value = params
                .get_item(key)?
                .context("upstream compilation requires finite bound angles")?;
            // Targetless simulation can defer a bound float to preserve an
            // amplitude. Device compilation keeps the bound float fast path.
            let number = match (preserve_opaque, value.cast_exact::<PyFloat>()) {
                (false, Ok(float)) => Some(float.value()),
                _ => scalar_angle.call1((&value,))?.extract::<Option<f64>>()?,
            };
            *slot = if let Some(number) = number {
                Param::Float(number)
            } else {
                let index = symbol_slot
                    .context("upstream compilation requires finite bound angles")?
                    .call1((&value,))?
                    .extract::<Option<u32>>()?
                    .context(
                        "upstream compilation requires a supported scalar or deferred angle",
                    )?;
                deferred_angle(index)
            };
        }
        push_gate_parameters(
            &mut circuit,
            opcode,
            &qubits[..wires.len()],
            &angles[..keys.len()],
            preserve_opaque,
        )?;
    }
    Ok((circuit, preserved))
}
