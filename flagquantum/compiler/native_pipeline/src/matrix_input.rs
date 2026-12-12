//! Preserve FlagQuantum's local operand order at the native synthesis boundary.

use anyhow::{Result, ensure};
use ndarray::Array2;
use num_complex::Complex64;
use qiskit_circuit::Qubit;
use qiskit_circuit::circuit_data::CircuitData;
use qiskit_circuit::operations::{ArrayType, UnitaryGate};

pub(crate) type MatrixValues = Vec<Vec<Complex64>>;

fn reverse_local_bits(index: usize, width: usize) -> usize {
    index.reverse_bits() >> (usize::BITS as usize - width)
}

pub(crate) fn append_matrix(
    word: &mut Vec<u8>,
    array: &Array2<Complex64>,
    width: usize,
) -> Result<()> {
    ensure!((1..=2).contains(&width), "unsupported matrix operand width");
    let dimension = 1 << width;
    ensure!(
        array.dim() == (dimension, dimension),
        "invalid upstream unitary shape"
    );
    let reverse = |index| reverse_local_bits(index, width);
    for row in 0..dimension {
        for col in 0..dimension {
            let value = array[(reverse(row), reverse(col))];
            word.extend_from_slice(&value.re.to_ne_bytes());
            word.extend_from_slice(&value.im.to_ne_bytes());
        }
    }
    Ok(())
}

pub(crate) fn matrix_rows(array: &Array2<Complex64>, width: usize) -> Result<MatrixValues> {
    ensure!((1..=2).contains(&width), "unsupported matrix operand width");
    let dimension = 1 << width;
    ensure!(
        array.dim() == (dimension, dimension),
        "invalid upstream unitary shape"
    );
    let reverse = |index| reverse_local_bits(index, width);
    Ok((0..dimension)
        .map(|row| {
            (0..dimension)
                .map(|col| array[(reverse(row), reverse(col))])
                .collect()
        })
        .collect())
}

pub(crate) fn push_matrix(
    circuit: &mut CircuitData,
    wires: &[Qubit],
    rows: MatrixValues,
) -> Result<()> {
    ensure!(
        (1..=2).contains(&wires.len()),
        "unsupported matrix operand width"
    );
    ensure!(
        wires.iter().all(|wire| wire.index() < circuit.num_qubits())
            && !(wires.len() == 2 && wires[0] == wires[1]),
        "invalid matrix operands"
    );
    let dimension = 1 << wires.len();
    ensure!(
        rows.len() == dimension && rows.iter().all(|row| row.len() == dimension),
        "invalid upstream unitary shape"
    );
    ensure!(
        rows.iter().flatten().all(|value| value.is_finite()),
        "upstream unitary requires finite entries"
    );
    for left in 0..dimension {
        for right in 0..dimension {
            let product: Complex64 = rows.iter().map(|row| row[left].conj() * row[right]).sum();
            let expected = if left == right { 1.0 } else { 0.0 };
            ensure!(
                (product - expected).norm() <= 1e-9,
                "upstream unitary matrix must satisfy U†U = I"
            );
        }
    }
    // The first operand is the most significant local bit in CircuitIR.
    let reverse = |index| reverse_local_bits(index, wires.len());
    let array = Array2::from_shape_fn((dimension, dimension), |(row, col)| {
        rows[reverse(row)][reverse(col)]
    });
    let gate = Box::new(UnitaryGate {
        array: ArrayType::NDArray(array),
    });
    circuit.push_packed_operation(gate.into(), None, wires, &[])?;
    Ok(())
}
