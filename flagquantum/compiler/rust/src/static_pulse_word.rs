//! Convert a compacted physical word to RZ/SX/X and directed CX.

use super::static_pipeline::{schedule_native, Gate, Schedule, CZ, RX, RZ};
use super::{principal, product, rotation_matrix, rx_rz_recipe, Matrix};
use num_complex::Complex64;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashSet;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

pub(super) const SX: u8 = 3;
pub(super) const X: u8 = 4;
const CX: u8 = 5;
const ROUND_OFF: f64 = 8.0 * f64::EPSILON;

pub(super) fn hadamard() -> Matrix {
    let scale = Complex64::new(FRAC_1_SQRT_2, 0.0);
    (scale, scale, scale, -scale)
}

fn same_up_to_phase(left: Matrix, right: Matrix) -> bool {
    let left = [left.0, left.1, left.2, left.3];
    let right = [right.0, right.1, right.2, right.3];
    let overlap: Complex64 = left.iter().zip(right).map(|(a, b)| a.conj() * b).sum();
    let magnitude = overlap.norm();
    if magnitude == 0.0 {
        return false;
    }
    let phase = overlap.conj() / magnitude;
    left.into_iter()
        .zip(right)
        .all(|(a, b)| (a - b * phase).norm() <= 2e-14)
}

fn commute_cx_operand(pending: &mut Vec<Matrix>, is_control: bool) -> bool {
    if pending.is_empty() {
        return true;
    }
    let matrix = product(pending.iter().copied());
    let (a, b, c, d) = matrix;
    let commutes = if is_control {
        b == Complex64::new(0.0, 0.0) && c == Complex64::new(0.0, 0.0)
    } else {
        a == d && b == c
    };
    if commutes {
        // Collapse an already commuting run so successive CX gates do not
        // repeatedly multiply its entire history.
        pending.clear();
        pending.push(matrix);
    }
    commutes
}

pub(super) fn close_run(
    pending: &mut Vec<Matrix>,
    wire: usize,
    output: &mut Vec<Gate>,
) -> PyResult<()> {
    if pending.is_empty() {
        return Ok(());
    }
    let matrix = product(pending.drain(..));
    let mut before = 0.0;
    let mut polar = 0.0;
    let mut after = 0.0;
    let mut seen_polar = false;
    for (about_x, angle) in rx_rz_recipe(matrix) {
        if about_x {
            polar = angle;
            seen_polar = true;
        } else if seen_polar {
            after = angle;
        } else {
            before = angle;
        }
    }
    let simple = if polar.abs() <= ROUND_OFF {
        Some(vec![(RZ, before + after)])
    } else if (polar - FRAC_PI_2).abs() <= ROUND_OFF {
        Some(vec![(RZ, before), (SX, 0.0), (RZ, after)])
    } else if (polar - PI).abs() <= ROUND_OFF {
        Some(vec![(RZ, before - after), (X, 0.0)])
    } else {
        None
    };
    let general = vec![
        (RZ, before + FRAC_PI_2),
        (SX, 0.0),
        (RZ, polar - PI),
        (SX, 0.0),
        (RZ, after + FRAC_PI_2),
    ];
    for mut recipe in simple.into_iter().chain(std::iter::once(general)) {
        for (opcode, angle) in &mut recipe {
            if *opcode == RZ {
                *angle = principal(*angle);
            }
        }
        recipe.retain(|&(opcode, angle)| opcode != RZ || angle != 0.0);
        let reconstructed = product(recipe.iter().map(|&(opcode, angle)| match opcode {
            RZ => rotation_matrix((false, angle)),
            SX => rotation_matrix((true, FRAC_PI_2)),
            X => rotation_matrix((true, PI)),
            _ => unreachable!(),
        }));
        if same_up_to_phase(matrix, reconstructed) {
            output.extend(
                recipe
                    .into_iter()
                    .map(|(opcode, angle)| (opcode, wire, wire, angle)),
            );
            return Ok(());
        }
    }
    Err(PyValueError::new_err(
        "pulse synthesis did not reproduce the wire-local operator",
    ))
}

/// Move each CZ into the available CX direction and fold H into adjacent runs.
#[pyfunction]
pub(super) fn lower_static_directed_cx(
    width: usize,
    edges: Vec<(usize, usize)>,
    gates: Vec<Gate>,
) -> PyResult<(Vec<Gate>, Schedule)> {
    if width == 0
        || edges
            .iter()
            .any(|&(a, b)| a == b || a >= width || b >= width)
    {
        return Err(PyValueError::new_err("invalid directed CX topology"));
    }
    let edges: HashSet<_> = edges.into_iter().collect();
    let mut pending = vec![Vec::new(); width];
    let mut output = Vec::new();
    for (opcode, left, right, angle) in gates {
        if left >= width || right >= width || !angle.is_finite() {
            return Err(PyValueError::new_err("invalid directed CX word operand"));
        }
        match opcode {
            RX | RZ if left == right => {
                pending[left].push(rotation_matrix((opcode == RX, angle)));
            }
            CZ if left != right && angle == 0.0 => {
                let (control, target) = if edges.contains(&(left, right)) {
                    (left, right)
                } else if edges.contains(&(right, left)) {
                    (right, left)
                } else {
                    return Err(PyValueError::new_err("CZ has no allowed CX direction"));
                };
                pending[target].push(hadamard());
                if !commute_cx_operand(&mut pending[control], true) {
                    close_run(&mut pending[control], control, &mut output)?;
                }
                if !commute_cx_operand(&mut pending[target], false) {
                    close_run(&mut pending[target], target, &mut output)?;
                }
                output.push((CX, control, target, 0.0));
                pending[target].push(hadamard());
            }
            _ => return Err(PyValueError::new_err("invalid directed CX word gate")),
        }
    }
    for (wire, run) in pending.iter_mut().enumerate() {
        close_run(run, wire, &mut output)?;
    }
    let scheduling_word = output
        .iter()
        .map(|&(opcode, a, b, angle)| (if opcode == CX { CZ } else { opcode }, a, b, angle));
    let schedule = schedule_native(width, scheduling_word.collect::<Vec<_>>().iter());
    Ok((output, schedule))
}
