//! Wire-local block collection and exact matrix consolidation.
//!
//! The per-wire run ownership follows the bicolor run algorithm in
//! rustworkx-core 0.18.1, which Qiskit 2.6.2 uses for DAG block collection.
//! Adapted to FlagQuantum's ordered static instruction stream and basis order.
//! The upstream algorithm is licensed under Apache-2.0.

use super::rotation_matrix;
use super::static_pipeline::Operand;
use num_complex::Complex64;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::time::Instant;

type Matrix4 = [[Complex64; 4]; 4];
pub(super) type Receipt = (usize, usize, Vec<usize>, Matrix4);
type Profile = (Vec<Receipt>, Vec<usize>, u64, u64);

pub(super) struct Members {
    pub(super) wires: [usize; 2],
    pub(super) indices: Vec<usize>,
}

impl Members {
    pub(super) fn collect(width: usize, operations: &[Operand]) -> (Vec<Self>, Vec<usize>) {
        let mut pending = vec![Vec::new(); width];
        let mut owner: Vec<Option<usize>> = vec![None; width];
        let mut blocks: Vec<Self> = Vec::new();
        for (position, (_, wires, _)) in operations.iter().enumerate() {
            match wires.as_slice() {
                &[wire] => {
                    if let Some(block) = owner[wire] {
                        blocks[block].indices.push(position);
                    } else {
                        pending[wire].push(position);
                    }
                }
                &[first, second] => {
                    let [left, right] = [first.min(second), first.max(second)];
                    if let Some(block) = owner[left].filter(|_| owner[left] == owner[right]) {
                        blocks[block].indices.push(position);
                    } else {
                        let mut indices = std::mem::take(&mut pending[left]);
                        indices.append(&mut pending[right]);
                        indices.sort_unstable();
                        indices.push(position);
                        owner[left] = Some(blocks.len());
                        owner[right] = Some(blocks.len());
                        blocks.push(Self {
                            wires: [left, right],
                            indices,
                        });
                    }
                }
                _ => unreachable!("static block operands were checked"),
            }
        }
        let mut untouched: Vec<_> = pending.into_iter().flatten().collect();
        untouched.sort_unstable();
        (blocks, untouched)
    }
}

pub(super) fn verified_partition<'a>(
    width: usize,
    operations: &[Operand],
    blocks: impl IntoIterator<Item = &'a Members>,
    untouched: &'a [usize],
) -> Option<Vec<&'a [usize]>> {
    let mut placement = vec![None; operations.len()];
    for block in blocks {
        let mut anchor = None;
        for &index in &block.indices {
            let Some((_, wires, _)) = operations.get(index) else {
                return None;
            };
            if !wires.iter().all(|wire| block.wires.contains(wire)) {
                return None;
            }
            if wires.len() == 2 && anchor.is_none() {
                anchor = Some(index);
            }
        }
        let anchor = anchor?;
        if placement[anchor]
            .replace(block.indices.as_slice())
            .is_some()
        {
            return None;
        }
    }
    for index in untouched {
        operations.get(*index)?;
        if placement[*index]
            .replace(std::slice::from_ref(index))
            .is_some()
        {
            return None;
        }
    }

    // Replay block membership at its first entangler. If every original
    // instruction appears once and each wire sees its original order, the
    // regrouping only commutes operations with disjoint support.
    let mut seen = vec![false; operations.len()];
    let mut last = vec![None; width];
    let ordered: Vec<_> = placement.into_iter().flatten().collect();
    for &index in ordered.iter().flat_map(|group| group.iter()) {
        if std::mem::replace(&mut seen[index], true) {
            return None;
        }
        for &wire in &operations[index].1 {
            if last[wire]
                .replace(index)
                .is_some_and(|prior| prior >= index)
            {
                return None;
            }
        }
    }
    seen.into_iter().all(|used| used).then_some(ordered)
}

fn diagonal(values: [f64; 4]) -> Matrix4 {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            Complex64::new(if row == column { values[row] } else { 0.0 }, 0.0)
        })
    })
}

fn permutation(outputs: [usize; 4]) -> Matrix4 {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            Complex64::new(if row == outputs[column] { 1.0 } else { 0.0 }, 0.0)
        })
    })
}

fn lift(matrix: [[Complex64; 2]; 2], on_left: bool) -> Matrix4 {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            if on_left && row % 2 == column % 2 {
                matrix[row / 2][column / 2]
            } else if !on_left && row / 2 == column / 2 {
                matrix[row % 2][column % 2]
            } else {
                Complex64::new(0.0, 0.0)
            }
        })
    })
}

fn one_qubit_matrix(name: &str, params: &[f64]) -> Option<[[Complex64; 2]; 2]> {
    let real = |value| Complex64::new(value, 0.0);
    match (name, params) {
        ("rx" | "rz", &[angle]) => {
            let (a, b, c, d) = rotation_matrix((name == "rx", angle));
            Some([[a, b], [c, d]])
        }
        ("ry", &[angle]) => {
            let (s, c) = (angle / 2.0).sin_cos();
            Some([[real(c), real(-s)], [real(s), real(c)]])
        }
        ("u3", &[theta, phi, lambda]) => {
            let (s, c) = (theta / 2.0).sin_cos();
            Some([
                [real(c), Complex64::from_polar(-s, lambda)],
                [
                    Complex64::from_polar(s, phi),
                    Complex64::from_polar(c, phi + lambda),
                ],
            ])
        }
        ("h", []) => {
            let value = real(std::f64::consts::FRAC_1_SQRT_2);
            Some([[value, value], [value, -value]])
        }
        ("x", []) => Some([[real(0.0), real(1.0)], [real(1.0), real(0.0)]]),
        _ => None,
    }
}

fn gate_matrix(operation: &Operand, wires: [usize; 2]) -> Option<Matrix4> {
    let (name, qargs, params) = operation;
    match (name.as_str(), qargs.as_slice(), params.as_slice()) {
        ("cx", &[control, _], []) => Some(permutation(if control == wires[0] {
            [0, 1, 3, 2]
        } else {
            [0, 3, 2, 1]
        })),
        ("cz", [_, _], []) => Some(diagonal([1.0, 1.0, 1.0, -1.0])),
        ("swap", [_, _], []) => Some(permutation([0, 2, 1, 3])),
        (name, &[wire], params) => {
            one_qubit_matrix(name, params).map(|m| lift(m, wire == wires[0]))
        }
        _ => None,
    }
}

fn product(left: Matrix4, right: Matrix4) -> Matrix4 {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            (0..4)
                .map(|middle| left[row][middle] * right[middle][column])
                .sum()
        })
    })
}

pub(super) fn validate(width: usize, operations: &[Operand]) -> PyResult<()> {
    for (name, wires, params) in operations {
        let expected = match name.as_str() {
            "cx" | "cz" | "swap" => (2, 0),
            "h" | "x" => (1, 0),
            "rx" | "ry" | "rz" => (1, 1),
            "u3" => (1, 3),
            _ => return Err(PyValueError::new_err("unsupported static block opcode")),
        };
        if (wires.len(), params.len()) != expected
            || wires.iter().any(|&wire| wire >= width)
            || (wires.len() == 2 && wires[0] == wires[1])
            || params.iter().any(|angle| !angle.is_finite())
        {
            return Err(PyValueError::new_err("invalid static block operand"));
        }
    }
    Ok(())
}

pub(super) fn block_matrix(operations: &[Operand], block: &Members) -> Matrix4 {
    block
        .indices
        .iter()
        .fold(diagonal([1.0; 4]), |current, &index| {
            let gate = gate_matrix(&operations[index], block.wires)
                .expect("static block operands were checked");
            product(gate, current)
        })
}

type BlockWitness = (Vec<usize>, Vec<usize>, Option<Matrix4>);

/// Verify supplied source membership and operators independently of collection.
#[pyfunction]
pub(super) fn verify_static_two_qubit_blocks(
    width: usize,
    operations: Vec<Operand>,
    witnesses: Vec<BlockWitness>,
) -> PyResult<()> {
    validate(width, &operations)?;
    let error = || PyValueError::new_err("static block source evidence does not replay");
    let mut blocks = Vec::new();
    let mut untouched = Vec::new();
    for (wires, indices, matrix) in &witnesses {
        match (wires.as_slice(), indices.as_slice(), matrix) {
            (wires, &[index], None) if operations.get(index).is_some_and(|op| op.1 == wires) => {
                untouched.push(index);
            }
            (&[left, right], _, Some(_)) if left < right && right < width => {
                blocks.push(Members {
                    wires: [left, right],
                    indices: indices.clone(),
                });
            }
            _ => return Err(error()),
        }
    }
    let groups = verified_partition(width, &operations, &blocks, &untouched).ok_or_else(error)?;
    if !groups
        .iter()
        .copied()
        .eq(witnesses.iter().map(|(_, members, _)| members.as_slice()))
    {
        return Err(error());
    }
    let matrices = witnesses
        .iter()
        .filter_map(|(_, _, matrix)| matrix.as_ref());
    for (block, claimed) in blocks.iter().zip(matrices) {
        let actual = block_matrix(&operations, block);
        if !actual
            .iter()
            .flatten()
            .zip(claimed.iter().flatten())
            .all(|(a, b)| (*a - *b).norm() <= 2e-12)
        {
            return Err(error());
        }
    }
    Ok(())
}

pub(super) fn original_cz_count(operations: &[Operand], members: &[usize]) -> usize {
    members
        .iter()
        .map(|&index| match operations[index].0.as_str() {
            "cx" | "cz" => 1,
            "swap" => 3,
            _ => 0,
        })
        .sum()
}

fn saves_cz(operations: &[Operand], members: &[usize], value: Matrix4) -> bool {
    let original_cz = original_cz_count(operations, members);
    original_cz > 3
        || (original_cz > 1
            && super::unitary_synthesis::synthesize(value).is_some_and(|(word, _)| {
                word.iter()
                    .filter(|gate| gate.0 == super::static_pipeline::CZ)
                    .count()
                    < original_cz
            }))
}

/// Return exact block operators, source membership, and separate stage timings.
#[pyfunction(signature = (width, operations, entangling_profit=false))]
pub(super) fn collect_static_two_qubit_blocks(
    width: usize,
    operations: Vec<Operand>,
    entangling_profit: bool,
) -> PyResult<Profile> {
    validate(width, &operations)?;
    let start = Instant::now();
    let (blocks, mut untouched) = Members::collect(width, &operations);
    if verified_partition(width, &operations, &blocks, &untouched).is_none() {
        return Err(PyValueError::new_err(
            "static block partition did not preserve source wire order",
        ));
    }
    let collect_ns = start.elapsed().as_nanos() as u64;
    let start = Instant::now();
    let mut consolidated = Vec::new();
    for block in blocks {
        let value = block_matrix(&operations, &block);
        if entangling_profit {
            let profitable = saves_cz(&operations, &block.indices, value);
            if !profitable {
                untouched.extend(block.indices);
                continue;
            }
        }
        consolidated.push((block, value));
    }
    if entangling_profit {
        if verified_partition(
            width,
            &operations,
            consolidated.iter().map(|(block, _)| block),
            &untouched,
        )
        .is_none()
        {
            return Err(PyValueError::new_err(
                "selected static blocks did not preserve source wire order",
            ));
        }
        untouched.sort_unstable();
    }
    Ok((
        consolidated
            .into_iter()
            .map(|(block, value)| (block.wires[0], block.wires[1], block.indices, value))
            .collect(),
        untouched,
        collect_ns,
        start.elapsed().as_nanos() as u64,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_replay_checks_per_wire_order_and_complete_membership() {
        let ops = [
            ("cx".into(), vec![0, 1], vec![]),
            ("cx".into(), vec![0, 2], vec![]),
            ("rx".into(), vec![0], vec![0.1]),
            ("rx".into(), vec![3], vec![0.2]),
        ];
        let (mut blocks, untouched) = Members::collect(4, &ops);
        assert!(verified_partition(4, &ops, &blocks, &untouched).is_some());
        assert!(verified_partition(4, &ops, &blocks, &[]).is_none());
        blocks[1].indices.pop();
        blocks[0].indices.push(2);
        // Instruction 2 uses wire 0 and cannot move before instruction 1.
        assert!(verified_partition(4, &ops, &blocks, &untouched).is_none());
    }
}
