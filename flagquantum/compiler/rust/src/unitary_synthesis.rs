//! Exact CZ-basis synthesis for static FlagQuantum operators.
//! The Weyl and supercontrolled factors follow FlagQuantum's two_qubit_synthesis
//! and Qiskit 2.6.2 (C) Copyright IBM 2026, Apache-2.0. This adaptation
//! uses fixed-size arrays and emits FlagQuantum's ordered operands.
//! https://github.com/Qiskit/qiskit/tree/2.6.2/crates/synthesis/src/two_qubit_decompose

use super::static_pipeline::{Gate, CZ, RX, RZ};
use super::{rotation_matrix, Matrix};
use num_complex::Complex64 as C;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::array::from_fn;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI, TAU};

type Square<const N: usize> = [[C; N]; N];
pub(super) type Matrix4 = Square<4>;
type Matrix2 = Square<2>;

const O: C = C::ZERO;
const E: C = C::ONE;
const I: C = C::I;
const NEG: C = C::new(-1.0, 0.0);
const NI: C = C::new(0.0, -1.0);
const ID: Matrix2 = [[E, O], [O, E]];
const IX: Matrix2 = [[O, I], [I, O]];
const IY: Matrix2 = [[O, E], [NEG, O]];
const IZ: Matrix2 = [[I, O], [O, NI]];
const MAGIC: Matrix4 = [[E, I, O, O], [O, O, I, E], [O, O, I, NEG], [E, NI, O, O]];
const CZ_MATRIX: Matrix4 = [[E, O, O, O], [O, E, O, O], [O, O, E, O], [O, O, O, NEG]];
const SWAP_MATRIX: Matrix4 = [[E, O, O, O], [O, O, E, O], [O, E, O, O], [O, O, O, E]];
const M2_TOL: f64 = 1e-13;
const EULER_TOL: f64 = 1e-12;

pub(super) fn product<const N: usize>(left: Square<N>, right: Square<N>) -> Square<N> {
    from_fn(|row| from_fn(|col| (0..N).map(|k| left[row][k] * right[k][col]).sum()))
}

fn transpose<const N: usize>(matrix: Square<N>) -> Square<N> {
    from_fn(|row| from_fn(|col| matrix[col][row]))
}

fn dagger<const N: usize>(matrix: Square<N>) -> Square<N> {
    from_fn(|row| from_fn(|col| matrix[col][row].conj()))
}

fn scaled<const N: usize>(matrix: Square<N>, scale: C) -> Square<N> {
    matrix.map(|row| row.map(|entry| entry * scale))
}

fn kron(left: Matrix2, right: Matrix2) -> Matrix4 {
    from_fn(|r| from_fn(|c| left[r / 2][c / 2] * right[r % 2][c % 2]))
}

fn determinant2(m: Matrix2) -> C {
    m[0][0] * m[1][1] - m[0][1] * m[1][0]
}

fn determinant4(m: Matrix4) -> C {
    const MINOR_COLUMNS: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
    (0..4)
        .map(|column| {
            let cols = MINOR_COLUMNS[column];
            let minor: [[C; 3]; 3] = from_fn(|r| from_fn(|c| m[r + 1][cols[c]]));
            let det = (0..3)
                .map(|c| {
                    minor[0][c]
                        * (minor[1][(c + 1) % 3] * minor[2][(c + 2) % 3]
                            - minor[1][(c + 2) % 3] * minor[2][(c + 1) % 3])
                })
                .sum::<C>();
            m[0][column] * det * if column % 2 == 0 { 1.0 } else { -1.0 }
        })
        .sum()
}

fn jacobi(mut work: [[f64; 4]; 4]) -> Matrix4 {
    let mut vectors: [[f64; 4]; 4] = from_fn(|r| from_fn(|c| f64::from(r == c)));
    for _ in 0..60 {
        let mut continued = false;
        for row in 0..3 {
            for column in row + 1..4 {
                let entry = work[row][column];
                if entry.abs() <= 1e-16 {
                    continue;
                }
                continued = true;
                let theta = (work[column][column] - work[row][row]) / (2.0 * entry);
                let tangent = 1.0_f64.copysign(theta) / (theta.abs() + theta.hypot(1.0));
                let cosine = tangent.hypot(1.0).recip();
                let sine = tangent * cosine;
                for item in 0..4 {
                    if item != row && item != column {
                        let (left, right) = (work[item][row], work[item][column]);
                        work[item][row] = cosine * left - sine * right;
                        work[item][column] = sine * left + cosine * right;
                        work[row][item] = work[item][row];
                        work[column][item] = work[item][column];
                    }
                    let (left, right) = (vectors[item][row], vectors[item][column]);
                    vectors[item][row] = cosine * left - sine * right;
                    vectors[item][column] = sine * left + cosine * right;
                }
                work[row][row] -= tangent * entry;
                work[column][column] += tangent * entry;
                work[row][column] = 0.0;
                work[column][row] = 0.0;
            }
        }
        if !continued {
            break;
        }
    }
    let mut order = [0, 1, 2, 3];
    order.sort_by(|&left, &right| work[left][left].total_cmp(&work[right][right]));
    vectors.map(|row| order.map(|index| C::from(row[index])))
}

fn diagonalize(m2: Matrix4) -> Option<(Matrix4, [C; 4])> {
    for attempt in 0..100 {
        let (imag, real) = if attempt == 0 {
            (0.22317849046722027, 1.2602066112249388)
        } else {
            (f64::from(attempt) * 2.399963229728653).sin_cos()
        };
        let vectors = jacobi(m2.map(|row| row.map(|v| real * v.re + imag * v.im)));
        let transformed = product(product(transpose(vectors), m2), vectors);
        let diagonal: [C; 4] = from_fn(|q| transformed[q][q]);
        let rebuilt = product(
            from_fn(|r| from_fn(|c| vectors[r][c] * diagonal[c])),
            transpose(vectors),
        );
        if max_error(m2, rebuilt) <= M2_TOL {
            return Some((vectors, diagonal));
        }
    }
    None
}

fn max_error<const N: usize>(left: Square<N>, right: Square<N>) -> f64 {
    left.into_iter()
        .flatten()
        .zip(right.into_iter().flatten())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max)
}

fn split_product(matrix: Matrix4) -> Option<(Matrix2, Matrix2)> {
    let leading = [[matrix[0][0], matrix[0][1]], [matrix[1][0], matrix[1][1]]];
    let trailing = [[matrix[2][0], matrix[2][1]], [matrix[3][0], matrix[3][1]]];
    let right = if determinant2(leading).norm() >= 0.1 {
        leading
    } else {
        trailing
    };
    let det = determinant2(right);
    if det.norm() < 0.1 {
        return None;
    }
    let right = scaled(right, E / det.sqrt());
    let residual = product(matrix, kron(ID, dagger(right)));
    let left = [
        [residual[0][0], residual[0][2]],
        [residual[2][0], residual[2][2]],
    ];
    let det = determinant2(left);
    (det.norm() >= 0.9).then(|| (scaled(left, E / det.sqrt()), right))
}

struct Weyl {
    a: f64,
    b: f64,
    c: f64,
    k1l: Matrix2,
    k1r: Matrix2,
    k2l: Matrix2,
    k2r: Matrix2,
}

// The controlled-equivalent gauge of the fixed CZ reference. Pinning these
// factors avoids selecting an arbitrary gauge in its degenerate eigenspaces.
const CZ_BASIS: Weyl = {
    let h = C::new(0.5, 0.5);
    let ch = C::new(0.5, -0.5);
    let nh = C::new(-0.5, -0.5);
    let nch = C::new(-0.5, 0.5);
    let s = C::new(FRAC_1_SQRT_2, 0.0);
    let ns = C::new(-FRAC_1_SQRT_2, 0.0);
    let si = C::new(0.0, FRAC_1_SQRT_2);
    let nsi = C::new(0.0, -FRAC_1_SQRT_2);
    Weyl {
        a: FRAC_PI_4,
        b: 0.0,
        c: 0.0,
        k1l: [[h, h], [nch, ch]],
        k1r: [[nch, ch], [nh, nh]],
        k2l: [[s, ns], [s, s]],
        k2r: [[nsi, si], [si, si]],
    }
};

fn weyl(matrix: Matrix4) -> Option<Weyl> {
    let det = determinant4(matrix);
    if det.norm() < 1e-10 {
        return None;
    }
    let transform_in = |m| scaled(product(product(dagger(MAGIC), m), MAGIC), C::from(0.5));
    let transform_out = |m| scaled(product(product(MAGIC, m), dagger(MAGIC)), C::from(0.5));
    let magic = transform_in(scaled(matrix, det.powf(-0.25)));
    let (vectors, eigenvalues) = diagonalize(product(transpose(magic), magic))?;
    let mut angles = eigenvalues.map(|value| -value.arg() / 2.0);
    angles[3] = -angles[..3].iter().sum::<f64>();
    let mut coords: [f64; 3] = from_fn(|q| ((angles[q] + angles[3]) / 2.0).rem_euclid(TAU));
    let folded = |q: usize| {
        let coord = coords[q].rem_euclid(FRAC_PI_2);
        coord.min(FRAC_PI_2 - coord)
    };
    let mut sorted = [0, 1, 2];
    sorted.sort_by(|&a, &b| folded(a).total_cmp(&folded(b)));
    let order = [sorted[1], sorted[2], sorted[0], 3];
    coords = from_fn(|q| coords[order[q]]);
    let angles = order.map(|q| C::from_polar(1.0, angles[q]));
    let mut vectors = vectors.map(|row| order.map(|q| row[q]));
    if determinant4(vectors).re < 0.0 {
        for row in &mut vectors {
            row[3] = -row[3];
        }
    }
    let rhs = product(magic, vectors);
    let (mut k1l, mut k1r) = split_product(transform_out(from_fn(|r| {
        from_fn(|c| rhs[r][c] * angles[c])
    })))?;
    let (k2l, mut k2r) = split_product(transform_out(transpose(vectors)))?;

    for (q, pauli) in [IY, IX].into_iter().enumerate() {
        if coords[q] > FRAC_PI_2 {
            coords[q] -= 3.0 * FRAC_PI_2;
            k1l = product(k1l, pauli);
            k1r = product(k1r, pauli);
        }
    }
    let mut reflected = 0;
    for (q, pauli) in [IY, IX].into_iter().enumerate() {
        if coords[q] > FRAC_PI_4 {
            coords[q] = FRAC_PI_2 - coords[q];
            k1l = product(k1l, pauli);
            k2r = product(pauli, k2r);
            reflected += 1;
        }
    }
    if coords[2] > FRAC_PI_2 {
        coords[2] -= 3.0 * FRAC_PI_2;
        k1l = product(k1l, IZ);
        k1r = product(k1r, IZ);
    }
    if reflected == 1 {
        coords[2] = FRAC_PI_2 - coords[2];
        k1l = product(k1l, IZ);
        k2r = product(IZ, k2r);
    }
    if coords[2] > FRAC_PI_4 {
        coords[2] -= FRAC_PI_2;
        k1l = product(k1l, IZ);
        k1r = product(k1r, IZ);
    }
    Some(Weyl {
        a: coords[1],
        b: coords[0],
        c: coords[2],
        k1l,
        k1r,
        k2l,
        k2r,
    })
}

fn as_square((a, b, c, d): Matrix) -> Matrix2 {
    [[a, b], [c, d]]
}
fn rz(angle: f64) -> Matrix2 {
    as_square(rotation_matrix((false, angle)))
}

// CZ has b = 0, so the general supercontrolled constants specialize to
// signed Pauli entries and the two normalizations below.
fn factors(target: Weyl, basis: &Weyl, count: usize) -> Vec<Matrix2> {
    let (k1ld, k1rd) = (dagger(basis.k1l), dagger(basis.k1r));
    let (k2ld, k2rd) = (dagger(basis.k2l), dagger(basis.k2r));
    let k11l = scaled([[NI, E], [NI, NEG]], E / (E + I));
    let k11r = scaled([[I, NEG], [E, NI]], C::from(FRAC_1_SQRT_2));
    let k12l = scaled([[I, I], [NEG, E]], E / (E + I));
    let k12r = scaled([[I, E], [NEG, NI]], C::from(FRAC_1_SQRT_2));
    let sandwich = |a, b, c| product(product(a, b), c);
    match count {
        0 => vec![
            product(target.k1r, target.k2r),
            product(target.k1l, target.k2l),
        ],
        1 => vec![
            product(k2rd, target.k2r),
            product(k2ld, target.k2l),
            product(target.k1r, k1rd),
            product(target.k1l, k1ld),
        ],
        2 => vec![
            sandwich(k2rd, k12r, target.k2r),
            sandwich(k2ld, k12l, target.k2l),
            product(
                sandwich(product(k2rd, IZ), dagger(k11r), rz(2.0 * target.b)),
                product(k11r, k1rd),
            ),
            product(
                sandwich(k2ld, dagger(k11l), rz(-2.0 * target.a)),
                product(k11l, k1ld),
            ),
            sandwich(target.k1r, product(dagger(k12r), IZ), k1rd),
            sandwich(target.k1l, dagger(k12l), k1ld),
        ],
        _ => {
            let k21r = scaled([[NI, E], [I, E]], E / (E - I));
            let k22l = scaled([[E, NEG], [E, E]], C::from(FRAC_1_SQRT_2));
            let k31l = scaled([[E, E], [NEG, E]], C::from(FRAC_1_SQRT_2));
            let k32r = scaled([[E, NEG], [NI, NI]], E / (E - I));
            let k32l_k21l = scaled([[E + I, O], [O, E - I]], C::from(FRAC_1_SQRT_2));
            vec![
                sandwich(k2rd, k12r, target.k2r),
                sandwich(k2ld, k12l, target.k2l),
                product(sandwich(k2rd, IY, rz(2.0 * target.b)), product(k11r, k1rd)),
                product(
                    sandwich(k2ld, k22l, rz(-2.0 * target.a)),
                    product(k11l, k1ld),
                ),
                product(
                    sandwich(k2rd, k32r, rz(-2.0 * target.c)),
                    product(k21r, k1rd),
                ),
                sandwich(k2ld, k32l_k21l, k1ld),
                sandwich(target.k1r, IZ, k1rd),
                sandwich(target.k1l, k31l, k1ld),
            ]
        }
    }
}

// Qiskit 2.6.2's params_zxz/circuit_kak canonicalization. The phase is
// recovered once from the complete CZ word by verification below.
fn zxz(matrix: Matrix2, wire: usize, out: &mut Vec<Gate>) {
    let wrap = |angle: f64| {
        let angle = (angle + PI).rem_euclid(TAU) - PI;
        if (angle - PI).abs() < EULER_TOL {
            -PI
        } else {
            angle
        }
    };
    let mut theta = 2.0 * matrix[1][0].norm().atan2(matrix[0][0].norm());
    let a = matrix[1][1].arg();
    let b = matrix[1][0].arg();
    let mut phi = a + b - determinant2(matrix).arg() + FRAC_PI_2;
    let mut lam = a - b - FRAC_PI_2;
    if theta.abs() < EULER_TOL {
        let angle = wrap(lam + phi);
        if angle.abs() > EULER_TOL {
            out.push((RZ, wire, wire, angle));
        }
        return;
    }
    if (theta - PI).abs() < EULER_TOL {
        lam -= phi;
        phi = 0.0;
    }
    if wrap(lam + PI).abs() < EULER_TOL || wrap(phi + PI).abs() < EULER_TOL {
        lam += PI;
        phi += PI;
        theta = -theta;
    }
    let before = wrap(lam);
    if before.abs() > EULER_TOL {
        out.push((RZ, wire, wire, before));
    }
    out.push((RX, wire, wire, theta));
    let after = wrap(phi);
    if after.abs() > EULER_TOL {
        out.push((RZ, wire, wire, after));
    }
}

fn verify(matrix: Matrix4, word: &[Gate]) -> Option<f64> {
    let mut actual = kron(ID, ID);
    for &(opcode, wire, _, angle) in word {
        let gate = if opcode == CZ {
            CZ_MATRIX
        } else {
            let local = as_square(rotation_matrix((opcode == RX, angle)));
            if wire == 0 {
                kron(local, ID)
            } else {
                kron(ID, local)
            }
        };
        actual = product(gate, actual);
    }
    let inner: C = actual
        .into_iter()
        .flatten()
        .zip(matrix.into_iter().flatten())
        .map(|(a, b)| a.conj() * b)
        .sum();
    let phase = inner.arg();
    (max_error(matrix, scaled(actual, C::from_polar(1.0, phase))) <= 2e-12).then_some(phase)
}

pub(super) fn synthesize(matrix: Matrix4) -> Option<(Vec<Gate>, f64)> {
    if matrix
        .iter()
        .flatten()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
        || matrix
            .iter()
            .flatten()
            .any(|value| value.norm() > 1.0 + EULER_TOL)
        || max_error(product(dagger(matrix), matrix), kron(ID, ID)) > EULER_TOL
    {
        return None;
    }
    // The KAK closed forms number operands least significant first.
    let target = weyl(product(product(SWAP_MATRIX, matrix), SWAP_MATRIX))?;
    let count = if target.a.abs().max(target.b.abs()).max(target.c.abs()) <= M2_TOL {
        0
    } else if (target.a - FRAC_PI_4)
        .abs()
        .max(target.b.abs())
        .max(target.c.abs())
        <= M2_TOL
    {
        1
    } else if target.c.abs() <= M2_TOL {
        2
    } else {
        3
    };
    let factors = factors(target, &CZ_BASIS, count);
    let mut word = Vec::with_capacity(6 * (count + 1) + count);
    for (index, local) in factors.chunks_exact(2).enumerate() {
        zxz(local[0], 0, &mut word);
        zxz(local[1], 1, &mut word);
        if index < count {
            word.push((CZ, 0, 1, 0.0));
        }
    }
    let phase = verify(matrix, &word)?;
    Some((word, phase))
}

// The final device lowering may commute a block-local RZ through CZ.
// Keep the pass inside this source word so native artifact ancestry is exact.
pub(super) fn compact_block_word(matrix: Matrix4, (word, _): (Vec<Gate>, f64)) -> Vec<Gate> {
    let mut pending: [Option<usize>; 2] = [None; 2];
    let mut compacted: Vec<Gate> = Vec::with_capacity(word.len());
    for gate @ (opcode, wire, _, angle) in word.iter().copied() {
        match opcode {
            RZ => {
                if let Some(index) = pending[wire] {
                    compacted[index].3 += angle;
                } else {
                    pending[wire] = Some(compacted.len());
                    compacted.push(gate);
                }
            }
            RX => {
                pending[wire] = None;
                compacted.push(gate);
            }
            _ => compacted.push(gate),
        }
    }
    compacted.retain(|&(opcode, _, _, angle)| opcode == CZ || angle != 0.0);
    if compacted.len() < word.len() && verify(matrix, &compacted).is_some() {
        compacted
    } else {
        word
    }
}

#[pyfunction]
pub(super) fn synthesize_static_cz(
    py: Python<'_>,
    matrices: Vec<Matrix4>,
) -> PyResult<Vec<(Vec<Gate>, f64)>> {
    py.detach(move || {
        matrices
            .into_iter()
            .enumerate()
            .map(|(index, m)| {
                synthesize(m).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "static CZ synthesis could not verify operator {index}"
                    ))
                })
            })
            .collect()
    })
}
