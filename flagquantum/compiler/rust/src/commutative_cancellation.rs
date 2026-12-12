// Adapted from Qiskit 2.6.2 crates/transpiler/src/passes/commutation_cancellation.rs.
// Copyright IBM 2024. Licensed under Apache-2.0.
// Restricted to numeric RX/RZ/CZ in FlagQuantum's static target representation.
// Exact full turns are retained when their scalar phase is observable.

use super::static_pipeline::{Gate, Operand, CZ, RX, RZ};
use num_complex::Complex64;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Axis {
    X,
    Diagonal,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Group {
    Rotation(Axis, usize, usize),
    Cz(usize, usize, usize, usize),
}

#[pyfunction]
pub(super) fn cancel_static_commutations(
    width: usize,
    operations: Vec<Operand>,
) -> PyResult<Vec<Option<f64>>> {
    let mut gates = Vec::with_capacity(operations.len());
    for (name, wires, params) in operations {
        if wires.iter().any(|&wire| wire >= width) {
            return Err(PyValueError::new_err(
                "commutation operand is outside the circuit",
            ));
        }
        let gate = match (name.as_str(), wires.as_slice(), params.as_slice()) {
            ("rx" | "rz", &[wire], &[angle]) if angle.is_finite() => {
                (if name == "rx" { RX } else { RZ }, wire, wire, angle)
            }
            ("cz", &[left, right], []) if left != right => (CZ, left, right, 0.0),
            _ => {
                return Err(PyValueError::new_err(
                    "invalid RX/RZ/CZ commutation operand",
                ))
            }
        };
        gates.push(gate);
    }
    Ok(cancel_native_commutations(width, &gates))
}

pub(super) fn cancel_native_commutations(width: usize, gates: &[Gate]) -> Vec<Option<f64>> {
    cancel_with_cz_order(width, gates, true)
}

pub(super) fn cancel_with_cz_order(
    width: usize,
    gates: &[Gate],
    symmetric_cz: bool,
) -> Vec<Option<f64>> {
    // RZ and CZ share the diagonal set on each wire. A local RX advances
    // that wire to the X set without affecting independent wires.
    let mut current = vec![None; width];
    let mut groups = BTreeMap::<Group, Vec<usize>>::new();
    let mut output = Vec::with_capacity(gates.len());
    for (index, &(opcode, left, right, angle)) in gates.iter().enumerate() {
        let mut mark = |wire: usize, axis| match current[wire] {
            Some((previous, group)) if previous == axis => group,
            _ => {
                current[wire] = Some((axis, index));
                index
            }
        };
        let group = if opcode == CZ {
            // Operand order is semantic for asymmetric gates, but CZ is
            // symmetric. Routing can emit both orientations of the same edge.
            let (left, right) = if symmetric_cz && left > right {
                (right, left)
            } else {
                (left, right)
            };
            Group::Cz(
                left,
                right,
                mark(left, Axis::Diagonal),
                mark(right, Axis::Diagonal),
            )
        } else {
            let axis = if opcode == RX {
                Axis::X
            } else {
                Axis::Diagonal
            };
            Group::Rotation(axis, left, mark(left, axis))
        };
        groups.entry(group).or_default().push(index);
        output.push(Some(angle));
    }
    for (group, members) in groups {
        if members.len() < 2 {
            continue;
        }
        match group {
            Group::Cz(..) => {
                for &index in &members[..(members.len() / 2) * 2] {
                    output[index] = None;
                }
            }
            Group::Rotation(..) => {
                let total: f64 = members.iter().map(|&index| output[index].unwrap()).sum();
                if !total.is_finite() {
                    continue;
                }
                let half_turn = |angle| Complex64::from_polar(1.0, 0.5 * angle);
                let original = members
                    .iter()
                    .map(|&index| half_turn(output[index].unwrap()))
                    .product::<Complex64>();
                if (original - half_turn(total)).norm() > 1e-12 {
                    // A floating-point sum can lose a small rotation next to a large one.
                    continue;
                }
                // The identity check keeps a 2π word's -1 phase in the output.
                let phase_free_identity = (original - Complex64::new(1.0, 0.0)).norm() <= 1e-13;
                output[members[0]] = (!phase_free_identity).then_some(total);
                for &index in &members[1..] {
                    output[index] = None;
                }
            }
        }
    }
    output
}
