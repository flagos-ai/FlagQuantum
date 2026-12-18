// Adapted from Qiskit 2.6.2 crates/transpiler/src/passes/commutation_cancellation.rs.
// Copyright IBM 2024. Licensed under Apache-2.0.
// Modified for FlagQuantum's static RX/RZ/CZ and packed RZ/SX/X/CX words.
// The packed pass also adapts analyze_commutations from commutation_analysis.rs
// at the same revision. See tools/reference/native_pipeline/vendor/qiskit/LICENSE.txt.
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
        let mut mark = |q, axis| mark_axis(&mut current, q, axis, index);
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

// Within these two alphabets, a wire stays in one mutually commuting
// set exactly while its axis is unchanged (conservatively treating even
// zero-angle rotations as gates).
fn mark_axis(
    current: &mut [Option<(Axis, usize)>],
    wire: usize,
    axis: Axis,
    index: usize,
) -> usize {
    match current[wire] {
        Some((previous, group)) if previous == axis => group,
        _ => {
            current[wire] = Some((axis, index));
            index
        }
    }
}

/// Apply the two-wire cancellation step to the selected device word.
/// A CX is diagonal on its control and X-like on its target. Pair the
/// first two nodes in each ordered edge's two commutation sets, retaining
/// the last node for odd multiplicities. No scalar correction is needed.
#[pyfunction]
pub(super) fn cancel_packed_cx(width: usize, word: &[u8]) -> PyResult<Option<Vec<u8>>> {
    const SIZE: usize = 17;
    let invalid = || PyValueError::new_err("invalid packed device word");
    if width == 0 || word.len() % SIZE != 0 {
        return Err(invalid());
    }
    // Bound scratch storage for this optional optimization, as in source replay.
    if width > 4096 {
        return Ok(None);
    }
    let mut current = vec![None; width];
    // Commutation groups are contiguous in the subsequence touching
    // each wire. A prior CX is in both current groups exactly when it
    // is no earlier than either start. Keep one index per directed edge.
    let mut small = [usize::MAX; 64];
    let mut sparse = std::collections::HashMap::new();
    let mut removed = None;
    for (i, gate) in word.chunks_exact(SIZE).enumerate() {
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
        if a >= width {
            return Err(invalid());
        }
        match gate[0] {
            b'Z' => {
                mark_axis(&mut current, a, Axis::Diagonal, i);
            }
            b'S' | b'X' => {
                mark_axis(&mut current, a, Axis::X, i);
            }
            b'C' => {
                let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
                if b >= width || a == b {
                    return Err(invalid());
                }
                let control = mark_axis(&mut current, a, Axis::Diagonal, i);
                let target = mark_axis(&mut current, b, Axis::X, i);
                let slot = if width <= 8 {
                    &mut small[a * 8 + b]
                } else {
                    sparse.entry((a, b)).or_insert(usize::MAX)
                };
                if *slot != usize::MAX && *slot >= control.max(target) {
                    let mask = removed.get_or_insert_with(|| vec![false; word.len() / SIZE]);
                    mask[*slot] = true;
                    mask[i] = true;
                    *slot = usize::MAX;
                } else {
                    *slot = i;
                }
            }
            _ => return Err(invalid()),
        }
    }
    Ok(removed.map(|mask| {
        let mut out = Vec::with_capacity(word.len());
        for (gate, drop) in word.chunks_exact(SIZE).zip(mask) {
            if !drop {
                out.extend_from_slice(gate);
            }
        }
        out
    }))
}
