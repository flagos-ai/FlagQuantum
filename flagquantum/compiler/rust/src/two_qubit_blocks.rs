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

pub(super) fn one_qubit_matrix(name: &str, params: &[f64]) -> Option<[[Complex64; 2]; 2]> {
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
        ("y", []) => Some([
            [Complex64::ZERO, -Complex64::I],
            [Complex64::I, Complex64::ZERO],
        ]),
        ("z", []) => Some([
            [Complex64::ONE, Complex64::ZERO],
            [Complex64::ZERO, -Complex64::ONE],
        ]),
        ("s" | "sdg" | "phase", angles) => {
            let phase = match (name, angles) {
                ("s", []) => Complex64::I,
                ("sdg", []) => -Complex64::I,
                ("phase", &[theta]) => Complex64::from_polar(1., theta),
                _ => return None,
            };
            Some([[Complex64::ONE, Complex64::ZERO], [Complex64::ZERO, phase]])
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

// A local factor carries its IR phase. A pair without a local factor
// is an ordered CX. Preserve the original multiplication order near
// degenerate eigenspaces, where a rounding change affects later gates.
type Pulse = (Vec<usize>, Option<[[Complex64; 2]; 2]>);

// Match the host interpreter's complex arithmetic. Rounding at a
// degenerate eigenspace can change the emitted basis word.
pub(super) fn pulse_mul(a: Complex64, b: Complex64, fused: bool) -> Complex64 {
    if fused {
        Complex64::new(
            a.re.mul_add(b.re, -a.im * b.im),
            a.re.mul_add(b.im, a.im * b.re),
        )
    } else {
        a * b
    }
}

pub(super) fn pulse_div(value: Complex64, pivot: Complex64, fused: bool) -> Complex64 {
    // Scaled complex division preserves the IR convention at a near tie.
    let (a, b, c, d) = (value.re, value.im, pivot.re, pivot.im);
    let madd = |x: f64, y: f64, z: f64| if fused { x.mul_add(y, z) } else { x * y + z };
    if c.abs() >= d.abs() {
        let r = d / c;
        Complex64::new(madd(b, r, a), madd(-a, r, b)) / madd(d, r, c)
    } else {
        let r = c / d;
        Complex64::new(madd(a, r, b), madd(b, r, -a)) / madd(c, r, d)
    }
}

fn pulse_product(pair: [usize; 2], gates: &[Pulse], fused: bool) -> Option<Matrix4> {
    if pair[0] == pair[1] {
        return None;
    }
    let mut result = diagonal([1.; 4]);
    for (wires, local) in gates {
        let factor = match (wires.as_slice(), local) {
            (&[a, b], None) if a != b && pair.contains(&a) && pair.contains(&b) => {
                permutation(if a == pair[0] {
                    [0, 1, 3, 2]
                } else {
                    [0, 3, 2, 1]
                })
            }
            (&[q], Some(matrix))
                if pair.contains(&q) && matrix.iter().flatten().all(|z| z.is_finite()) =>
            {
                lift(*matrix, q == pair[0])
            }
            _ => return None,
        };
        result = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                (0..4)
                    .map(|k| pulse_mul(factor[r][k], result[k][c], fused))
                    .sum()
            })
        });
    }
    Some(result)
}

/// Multiply a validated packed block by acting on rows directly.
/// Pair membership and pulse arity have been checked by the collector.
/// Preserve the non-fused arithmetic and the order of nonzero factors.
pub(super) fn device_product(
    pair: [usize; 2],
    gates: impl Iterator<Item = super::device_pulses::Pulse>,
) -> Matrix4 {
    use super::device_pulses::Pulse::*;
    let mut u = diagonal([1.; 4]);
    for gate in gates {
        let (q, m) = match gate {
            Cx(a, _) => {
                u.swap(if a == pair[0] { 2 } else { 1 }, 3);
                continue;
            }
            Rz(q, t) => (q, super::device_word::pulse_matrix(b'Z', t)),
            Sx(q) => {
                let a = Complex64::new(0.5, 0.5);
                (q, (a, a.conj(), a.conj(), a))
            }
            X(q) => {
                let step = if q == pair[0] { 2 } else { 1 };
                u.swap(0, step);
                u.swap(3 - step, 3);
                continue;
            }
        };
        let step = if q == pair[0] { 2 } else { 1 };
        for a in [0, 3 - step] {
            let b = a + step;
            for c in 0..4 {
                let (x, y) = (u[a][c], u[b][c]);
                u[a][c] = m.0 * x + m.1 * y;
                u[b][c] = m.2 * x + m.3 * y;
            }
        }
    }
    // The dense sum starts with +0 and includes zero coefficients.
    for x in u.iter_mut().flatten() {
        *x += Complex64::ZERO;
    }
    u
}

/// Return the ordered operator and a conservative screen for redundant synthesis.
#[pyfunction]
pub(super) fn pulse_block(
    pair: [usize; 2],
    gates: Vec<Pulse>,
    fused: bool,
) -> Option<(Matrix4, bool)> {
    let matrix = pulse_product(pair, &gates, fused)?;
    let count = gates.iter().filter(|g| g.1.is_none()).count();
    Some((
        matrix,
        super::unitary_synthesis::cannot_reduce_cx(matrix, count),
    ))
}

/// Recover the absolute phase using the first largest entry, as in the IR.
/// The caller still applies the stricter residual limit for replacement.
#[pyfunction]
pub(super) fn pulse_witness(
    source: Matrix4,
    pair: [usize; 2],
    gates: Vec<Pulse>,
    fused: bool,
) -> Option<(Complex64, f64)> {
    let candidate = pulse_product(pair, &gates, fused)?;
    phase_witness(source, candidate, fused)
}

/// Verify a local recipe using the same arithmetic as the two-wire path.
#[pyfunction]
pub(super) fn local_witness(
    source: [[Complex64; 2]; 2],
    gates: Vec<Pulse>,
    fused: bool,
) -> Option<(Complex64, f64)> {
    let mut result = [
        [Complex64::ONE, Complex64::ZERO],
        [Complex64::ZERO, Complex64::ONE],
    ];
    for (wires, factor) in gates {
        if wires.len() != 1 {
            return None;
        }
        let m = factor?;
        result = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                pulse_mul(m[r][0], result[0][c], fused) + pulse_mul(m[r][1], result[1][c], fused)
            })
        });
    }
    phase_witness(source, result, fused)
}

fn phase_witness<const N: usize>(
    source: [[Complex64; N]; N],
    candidate: [[Complex64; N]; N],
    fused: bool,
) -> Option<(Complex64, f64)> {
    let mut pivot = Complex64::ZERO;
    let mut value = Complex64::ZERO;
    for (&a, &b) in source.iter().flatten().zip(candidate.iter().flatten()) {
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        if b.norm() > pivot.norm() {
            pivot = b;
            value = a;
        }
    }
    if pivot.norm() < 1e-15 {
        return None;
    }
    let phase = pulse_div(value, pivot, fused);
    let residual = source
        .iter()
        .flatten()
        .zip(candidate.iter().flatten())
        .map(|(&a, &b)| (a - pulse_mul(phase, b, fused)).norm())
        .fold(0., f64::max);
    ((phase.norm() - 1.).abs() <= 1e-11 && residual <= 1e-11).then_some((phase, residual))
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
    fn rotation_screen_is_local_to_the_pair() {
        let mut ops = vec![
            ("rxx".into(), vec![1, 0], vec![0.5]),
            ("rz".into(), vec![2], vec![1e-14]),
            ("ryy".into(), vec![0, 1], vec![-0.2]),
        ];
        let blocks = rotation_blocks(3, &ops).unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].2, vec![0, 2]);
        ops[1].1 = vec![1];
        assert!(rotation_blocks(3, &ops).unwrap().is_empty());
    }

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

    #[test]
    fn partition_accepts_disjoint_blocks_separated_by_independent_operations() {
        let ops = [
            ("h".into(), vec![4], vec![]),
            ("ry".into(), vec![0], vec![0.25]),
            ("cy".into(), vec![0, 1], vec![]),
            ("x".into(), vec![4], vec![]),
            ("ry".into(), vec![2], vec![0.31]),
            ("cx".into(), vec![2, 3], vec![]),
            ("rz".into(), vec![1], vec![-0.125]),
            ("cy".into(), vec![1, 0], vec![]),
            ("ry".into(), vec![3], vec![0.17]),
            ("rxx".into(), vec![3, 2], vec![0.7]),
        ];
        let blocks = [
            Members {
                wires: [0, 1],
                indices: vec![1, 2, 6, 7],
            },
            Members {
                wires: [2, 3],
                indices: vec![4, 5, 8, 9],
            },
        ];
        assert_eq!(
            verified_partition(5, &ops, &blocks, &[0, 3]),
            Some(vec![
                &[0][..],
                &[1, 2, 6, 7][..],
                &[3][..],
                &[4, 5, 8, 9][..],
            ])
        );
    }

    #[test]
    fn partition_rejects_moved_or_reordered_membership_across_a_wire() {
        let ops = [
            ("cx".into(), vec![0, 1], vec![]),
            ("rx".into(), vec![0], vec![0.1]),
            ("cx".into(), vec![0, 2], vec![]),
            ("ry".into(), vec![1], vec![0.2]),
            ("rz".into(), vec![0], vec![0.3]),
            ("rx".into(), vec![2], vec![0.4]),
            ("rz".into(), vec![0], vec![0.5]),
        ];
        let moved = [
            Members {
                wires: [0, 1],
                indices: vec![0, 1, 2, 3, 4],
            },
            Members {
                wires: [2, 3],
                indices: vec![5],
            },
        ];
        assert!(verified_partition(3, &ops, &moved, &[]).is_none());

        let crossed = [
            Members {
                wires: [0, 1],
                indices: vec![0, 1, 3, 6],
            },
            Members {
                wires: [0, 2],
                indices: vec![2, 4, 5],
            },
        ];
        assert!(verified_partition(3, &ops, &crossed, &[]).is_none());
    }

    #[test]
    fn partition_binds_duplicate_and_split_membership() {
        let ops = [
            ("cx".into(), vec![0, 1], vec![]),
            ("rx".into(), vec![0], vec![0.1]),
            ("cx".into(), vec![1, 0], vec![]),
        ];
        let duplicate = [Members {
            wires: [0, 1],
            indices: vec![0, 1, 1, 2],
        }];
        assert!(verified_partition(2, &ops, &duplicate, &[]).is_none());

        let split = [
            Members {
                wires: [0, 1],
                indices: vec![0, 1],
            },
            Members {
                wires: [0, 1],
                indices: vec![2],
            },
        ];
        let groups = verified_partition(2, &ops, &split, &[]).unwrap();
        assert_eq!(groups, vec![&[0, 1][..], &[2][..]]);
        // Reusing instruction 2 as untouched would claim it twice.
        assert!(verified_partition(2, &ops, &split, &[2]).is_none());
    }

    #[test]
    fn product_records_bind_membership_anchor_order_and_matrix() {
        let ops = vec![
            ("ry".into(), vec![0], vec![0.25]),
            ("cy".into(), vec![0, 1], vec![]),
            ("x".into(), vec![2], vec![]),
            ("cy".into(), vec![0, 1], vec![]),
            ("rz".into(), vec![1], vec![-0.125]),
        ];
        let (candidates, untouched) = collect_product_members(3, &ops).unwrap();
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].indices, [0, 1, 3, 4]);
        assert_eq!(candidates[0].anchor, 3);
        assert_eq!(untouched, [2]);

        let records = verified_product_records(3, &ops, &candidates, &untouched).unwrap();
        assert_eq!(records.len(), 1);
        let source = Members {
            wires: records[0].pair,
            indices: records[0].members.clone(),
        };
        assert_eq!(
            records[0].matrix,
            targetless_block_matrix(&ops, &source).unwrap()
        );

        let mut duplicate = candidates.clone();
        let repeated = duplicate[0].indices[1];
        duplicate[0].indices.push(repeated);
        assert!(verified_product_records(3, &ops, &duplicate, &untouched).is_none());

        let mut missing = candidates.clone();
        missing[0].indices.pop();
        assert!(verified_product_records(3, &ops, &missing, &untouched).is_none());

        let mut moved = candidates.clone();
        moved[0].indices.swap(0, 1);
        assert!(verified_product_records(3, &ops, &moved, &untouched).is_none());

        let mut wrong_anchor = candidates;
        wrong_anchor[0].anchor = 1;
        assert!(verified_product_records(3, &ops, &wrong_anchor, &untouched).is_none());
    }
}

// Matrix form is reserved for bound, target-free words. Preserve the
// ordered tensor factors, including the phase of each local rotation.
fn targetless_factor(op: &Operand, wires: [usize; 2]) -> Option<Matrix4> {
    match (op.0.as_str(), op.1.as_slice(), op.2.as_slice()) {
        ("rxx" | "ryy", [_, _], &[angle]) => {
            let (s, c) = (angle * 0.5).sin_cos();
            Some(std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    if i == j {
                        Complex64::new(c, 0.)
                    } else if i + j == 3 {
                        let sign = if op.0 == "ryy" && (i == 0 || i == 3) {
                            1.
                        } else {
                            -1.
                        };
                        Complex64::new(0., sign * s)
                    } else {
                        Complex64::ZERO
                    }
                })
            }))
        }
        ("cy", [control, _], []) => {
            let mask = if *control == wires[0] { 2 } else { 1 };
            let mut value = diagonal([1.; 4]);
            value[mask][mask] = Complex64::ZERO;
            value[3][3] = Complex64::ZERO;
            value[3][mask] = Complex64::I;
            value[mask][3] = -Complex64::I;
            Some(value)
        }
        _ => gate_matrix(op, wires),
    }
}

fn targetless_block_matrix(operations: &[Operand], block: &Members) -> Option<Matrix4> {
    block
        .indices
        .iter()
        .try_fold(diagonal([1.0; 4]), |current, &index| {
            let gate = targetless_factor(operations.get(index)?, block.wires)?;
            Some(product(gate, current))
        })
}

/// Select expensive interaction runs without serializing a product record.
/// A generic two-qubit synthesis needs at most three CXs. Only consider
/// blocks whose direct expansion already requires at least four.
pub(super) fn rotation_blocks(width: usize, ops: &[Operand]) -> Option<Vec<Receipt>> {
    let (blocks, untouched) = Members::collect(width, ops);
    let mut selected = Vec::new();
    for block in &blocks {
        if block.indices.len() > 32
            || block
                .indices
                .iter()
                .any(|&i| ops[i].2.iter().any(|t| t.abs() <= 1e-10 && *t != 0.))
        {
            continue;
        }
        let mut count = 0;
        let mut rotation = false;
        for &i in &block.indices {
            if ops[i].1.len() == 2 {
                count += 1;
                if matches!(ops[i].0.as_str(), "rxx" | "ryy") {
                    count += 1;
                    rotation = true;
                }
            }
        }
        if rotation && count >= 4 {
            selected.push(block);
        }
    }
    if selected.is_empty() {
        return Some(Vec::new());
    }
    verified_partition(width, ops, &blocks, &untouched)?;
    selected
        .into_iter()
        .map(|block| {
            let [a, b] = block.wires;
            Some((
                a,
                b,
                block.indices.clone(),
                targetless_block_matrix(ops, block)?,
            ))
        })
        .collect()
}

/// Adapt the reference ConsolidateBlocks basis-cost test to short
/// products. A rotation uses two CX in the original decomposition. Keep
/// a block only when exact synthesis can improve that cost.
pub(super) fn short_products(width: usize, ops: &[Operand]) -> Option<Vec<Receipt>> {
    let (blocks, untouched) = Members::collect(width, ops);
    let mut chosen = Vec::new();
    for block in &blocks {
        if block.indices.len() > 32 {
            continue;
        }
        let mut interactions = 0;
        let mut cost = 0;
        for &i in &block.indices {
            if ops[i].1.len() == 2 {
                interactions += 1;
                cost += if matches!(ops[i].0.as_str(), "rxx" | "ryy") {
                    2
                } else {
                    1
                };
            }
        }
        if interactions < 2
            || cost > 3
            || block
                .indices
                .iter()
                .any(|&i| ops[i].2.iter().any(|t| *t != 0. && t.abs() <= 1e-10))
        {
            continue;
        }
        let matrix = targetless_block_matrix(ops, block)?;
        if super::unitary_synthesis::cannot_reduce_cx(matrix, cost) {
            continue;
        }
        let [a, b] = block.wires;
        chosen.push((a, b, block.indices.clone(), matrix));
    }
    if !chosen.is_empty() {
        verified_partition(width, ops, &blocks, &untouched)?;
    }
    Some(chosen)
}

#[pyfunction]
pub(super) fn targetless_blocks(width: usize, ops: Vec<Operand>) -> Option<Vec<Receipt>> {
    collect_products(width, &ops)
        .map(|records| records.iter().map(ProductRecord::receipt).collect())
}

#[derive(Clone)]
struct ProductMembers {
    pair: [usize; 2],
    indices: Vec<usize>,
    anchor: usize,
}

struct ProductRecord {
    pair: [usize; 2],
    members: Vec<usize>,
    anchor: usize,
    matrix: Matrix4,
}

impl ProductRecord {
    fn receipt(&self) -> Receipt {
        (
            self.pair[0],
            self.pair[1],
            self.members.clone(),
            self.matrix,
        )
    }
}

fn collect_product_members(
    width: usize,
    ops: &[Operand],
) -> Option<(Vec<ProductMembers>, Vec<usize>)> {
    if ops.iter().any(|(_, w, p)| {
        !matches!(w.len(), 1 | 2)
            || w.iter().any(|&q| q >= width)
            || (w.len() == 2 && w[0] == w[1])
            || p.iter().any(|x| !x.is_finite())
    }) {
        return None;
    }
    let (blocks, mut untouched) = Members::collect(width, ops);
    let mut result = Vec::new();
    for block in blocks {
        let count = block
            .indices
            .iter()
            .filter(|&&i| ops[i].1.len() == 2)
            .count();
        if block.indices.len() < 4
            || (count < 2 && block.indices.len() < 5)
            || block.indices.len() > 32
        {
            untouched.extend(block.indices);
            continue;
        }
        let mut valid = true;
        for &i in &block.indices {
            if targetless_factor(&ops[i], block.wires).is_none() {
                valid = false;
                break;
            }
        }
        if valid {
            let anchor = block
                .indices
                .iter()
                .rev()
                .copied()
                .find(|&index| ops[index].1.len() == 2)?;
            result.push(ProductMembers {
                pair: block.wires,
                indices: block.indices,
                anchor,
            });
        } else {
            untouched.extend(block.indices);
        }
    }
    untouched.sort_unstable();
    Some((result, untouched))
}

fn verified_product_records(
    width: usize,
    ops: &[Operand],
    candidates: &[ProductMembers],
    untouched: &[usize],
) -> Option<Vec<ProductRecord>> {
    let mut previous_start = None;
    let mut blocks = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let [left, right] = candidate.pair;
        let first = *candidate.indices.first()?;
        if left >= right
            || right >= width
            || previous_start.is_some_and(|start| start >= first)
            || !candidate.indices.windows(2).all(|pair| pair[0] < pair[1])
        {
            return None;
        }
        previous_start = Some(first);
        let anchor = candidate
            .indices
            .iter()
            .rev()
            .copied()
            .find(|&index| ops.get(index).is_some_and(|op| op.1.len() == 2))?;
        if anchor != candidate.anchor {
            return None;
        }
        blocks.push(Members {
            wires: candidate.pair,
            indices: candidate.indices.clone(),
        });
    }

    let groups = verified_partition(width, ops, &blocks, untouched)?;
    if !groups
        .iter()
        .copied()
        .filter(|group| group.len() > 1)
        .eq(candidates
            .iter()
            .map(|candidate| candidate.indices.as_slice()))
    {
        return None;
    }
    candidates
        .iter()
        .zip(blocks)
        .map(|(candidate, block)| {
            Some(ProductRecord {
                pair: candidate.pair,
                members: candidate.indices.clone(),
                anchor: candidate.anchor,
                matrix: targetless_block_matrix(ops, &block)?,
            })
        })
        .collect()
}

fn collect_products(width: usize, ops: &[Operand]) -> Option<Vec<ProductRecord>> {
    let (candidates, untouched) = collect_product_members(width, ops)?;
    verified_product_records(width, ops, &candidates, &untouched)
}

pub(super) fn supported_record(ops: &[Operand]) -> bool {
    !ops.iter().any(|(name, w, p)| {
        let shape = match name.as_str() {
            "x" | "y" | "z" | "h" | "sx" | "s" | "sdg" => (1, 0),
            "rx" | "ry" | "rz" => (1, 1),
            "u3" => (1, 3),
            "cx" | "cy" | "cz" => (2, 0),
            "rxx" | "ryy" => (2, 1),
            _ => return true,
        };
        (w.len(), p.len()) != shape || p.iter().any(|v| v.abs() > 1e4)
    })
}

type BoundGate = (String, Vec<usize>, Vec<f64>, Option<Matrix4>);

/// Replay immutable named records against every bound instruction. A receipt
/// never supplies a trusted matrix. Recompute it at the last interaction and
/// compare the full complex entries, including their absolute phase.
#[pyfunction]
pub(super) fn verified_products(
    width: usize,
    ops: Vec<Operand>,
    bound: Vec<BoundGate>,
) -> Option<(Vec<Receipt>, Vec<usize>)> {
    if !(1..=4096).contains(&width)
        || ops.len() < bound.len()
        || ops.len() > 32 * bound.len()
        || !supported_record(&ops)
    {
        return None;
    }
    let records = collect_products(width, &ops)?;
    if records.is_empty() {
        return None;
    }
    let mut covered = vec![false; ops.len()];
    let mut anchors = vec![None; ops.len()];
    for (record_index, record) in records.iter().enumerate() {
        for &i in &record.members {
            covered[i] = true;
        }
        anchors[record.anchor] = Some(record_index);
    }
    let mut actual = bound.iter();
    for (i, op) in ops.iter().enumerate() {
        if let Some(record_index) = anchors[i] {
            let record = &records[record_index];
            let (name, w, p, m) = actual.next()?;
            if name != "unitary"
                || w.as_slice() != record.pair
                || !p.is_empty()
                || m.as_ref() != Some(&record.matrix)
            {
                return None;
            }
        } else if !covered[i] {
            let (name, w, p, m) = actual.next()?;
            if m.is_some() || (name, w, p) != (&op.0, &op.1, &op.2) {
                return None;
            }
        }
    }
    if actual.next().is_some() {
        return None;
    }
    Some((
        records.iter().map(ProductRecord::receipt).collect(),
        super::local_reduction::direct_indices(width, &ops, true),
    ))
}
