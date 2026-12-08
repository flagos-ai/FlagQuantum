use anyhow::{Context, Result, bail};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyString, PyTuple};
use qiskit_circuit::Qubit;
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::operations::Param;
use qiskit_circuit::parameter::parameter_expression::ParameterExpression;
use qiskit_circuit::parameter::symbol_expr::Symbol;
use std::sync::Arc;

use crate::matrix_input::push_matrix;
use crate::{empty_circuit, push_gate_parameters};

pub(crate) fn pack<'py>(
    source: &Bound<'py, PyAny>,
    width: u32,
    schemas: &Bound<'py, PyDict>,
    scalar_angle: &Bound<'py, PyAny>,
    matrix_values: Option<&Bound<'py, PyAny>>,
    symbol_slot: Option<&Bound<'py, PyAny>>,
) -> Result<CircuitData> {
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
    for instruction in instructions.iter() {
        let name = instruction
            .getattr(intern!(py, "name"))?
            .cast_into::<PyString>()
            .map_err(PyErr::from)?;
        let opcode = name.to_str()?;
        if instruction.getattr(intern!(py, "metadata"))?.is_truthy()? {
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
            let convert = matrix_values.context("upstream matrix converter is unavailable")?;
            let qubits = wires
                .iter()
                .map(|wire| wire.extract().map(Qubit))
                .collect::<PyResult<Vec<_>>>()?;
            push_matrix(
                &mut circuit,
                &qubits,
                convert.call1((&instruction,))?.extract()?,
            )?;
            continue;
        }
        let Some(keys) = schemas.get_item(&name)? else {
            bail!("unsupported upstream source instruction: {opcode}");
        };
        let keys = keys.cast_into::<PyTuple>().map_err(PyErr::from)?;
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
            *slot = if let Ok(value) = value.cast_exact::<PyFloat>() {
                Param::Float(value.value())
            } else if let Some(number) = scalar_angle.call1((&value,))?.extract::<Option<f64>>()? {
                Param::Float(number)
            } else {
                let index = symbol_slot
                    .context("upstream compilation requires finite bound angles")?
                    .call1((&value,))?
                    .extract::<Option<u32>>()?
                    .context(
                        "upstream compilation requires a supported scalar or deferred angle",
                    )?;
                Param::ParameterExpression(Arc::new(ParameterExpression::from_symbol(
                    Symbol::standalone(index.to_string(), None),
                )))
            };
        }
        push_gate_parameters(
            &mut circuit,
            opcode,
            &qubits[..wires.len()],
            &angles[..keys.len()],
        )?;
    }
    Ok(circuit)
}
