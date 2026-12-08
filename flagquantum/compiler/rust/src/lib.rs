mod commutative_cancellation;
mod direct_static_candidates;
mod layout_restore;
mod sabre;
mod physical_rotation_compaction;
mod restored_lookahead_route;
mod small_exact_route;
mod static_pipeline;
mod static_pulse_word;
mod static_route_replay;
mod two_qubit_blocks;
mod unitary_synthesis;

use num_complex::Complex64;
use pyo3::prelude::*;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

type Matrix = (Complex64, Complex64, Complex64, Complex64);
type Rotation = (bool, f64);

fn product(matrices: impl IntoIterator<Item = Matrix>) -> Matrix {
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    matrices.into_iter().fold((one, zero, zero, one), |right, left| {
        let (a, b, c, d) = left;
        let (e, f, g, h) = right;
        (a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h)
    })
}

/// Multiply the row-major matrices in circuit application order.
#[pyfunction]
fn multiply_one_qubit_run(matrices: Vec<Matrix>) -> Matrix {
    product(matrices)
}

/// Multiply row-major matrices in circuit order without discarding phase.
#[pyfunction]
fn multiply_two_qubit_block(matrices: Vec<unitary_synthesis::Matrix4>) -> unitary_synthesis::Matrix4 {
    let identity = std::array::from_fn(|row| {
        std::array::from_fn(|column| if row == column { Complex64::ONE } else { Complex64::ZERO })
    });
    matrices.into_iter().fold(identity, |right, left| {
        unitary_synthesis::product(left, right)
    })
}

fn principal(angle: f64) -> f64 {
    let reduced = angle % TAU;
    if reduced > PI {
        reduced - TAU
    } else if reduced <= -PI {
        reduced + TAU
    } else {
        reduced
    }
}

fn rotation_matrix((about_x, angle): Rotation) -> Matrix {
    let (sine, cosine) = (0.5 * angle).sin_cos();
    let zero = Complex64::new(0.0, 0.0);
    let diagonal = Complex64::new(cosine, -sine);
    if about_x {
        let off_diagonal = Complex64::new(0.0, -sine);
        (
            Complex64::new(cosine, 0.0),
            off_diagonal,
            off_diagonal,
            Complex64::new(cosine, 0.0),
        )
    } else {
        (diagonal, zero, zero, diagonal.conj())
    }
}

fn matches(source: Matrix, candidate: Matrix, sign: f64) -> bool {
    [source.0, source.1, source.2, source.3]
        .into_iter()
        .zip([candidate.0, candidate.1, candidate.2, candidate.3])
        .all(|(left, right)| (left - sign * right).norm() <= 1e-12)
}

fn rx_rz_recipe(matrix: Matrix) -> Vec<Rotation> {
    let (a, b, c, d) = matrix;
    let mut rotations = if c.norm() == 0.0 {
        vec![(false, principal(d.arg() - a.arg()))]
    } else if a.norm() == 0.0 {
        vec![(false, principal(b.arg() - c.arg())), (true, PI)]
    } else {
        let theta = 2.0 * c.norm().atan2(a.norm());
        let determinant_phase = (a * d - b * c).arg();
        let before = principal(determinant_phase - c.arg() - a.arg() - FRAC_PI_2);
        let after = principal(c.arg() - a.arg() + FRAC_PI_2);
        vec![(false, before), (true, theta), (false, after)]
    };
    rotations.retain(|(_, angle)| *angle != 0.0);
    rotations
}

fn rotation_product(rotations: &[Rotation]) -> Matrix {
    product(rotations.iter().copied().map(rotation_matrix))
}

fn compact_run(run: Vec<Rotation>) -> Option<Vec<Rotation>> {
    let original = rotation_product(&run);
    let mut merged: Vec<Rotation> = Vec::new();
    for &(axis, angle) in &run {
        if let Some((last_axis, last_angle)) = merged.last_mut() {
            if *last_axis == axis {
                *last_angle += angle;
                continue;
            }
        }
        merged.push((axis, angle));
    }
    merged.retain(|(_, angle)| *angle != 0.0);

    let mut euler = rx_rz_recipe(original);
    let reconstructed = rotation_product(&euler);
    // RX and RZ have determinant one. A phase-aligned recipe can only differ
    // by a sign, which a full turn restores without adding a nonempty leaf.
    if matches(original, reconstructed, -1.0) {
        if let Some((_, angle)) = euler.last_mut() {
            *angle += TAU;
        } else {
            euler.push((false, TAU));
        }
    }
    [merged, euler]
        .into_iter()
        .filter(|candidate| {
            candidate.len() < run.len() && matches(original, rotation_product(candidate), 1.0)
        })
        .min_by_key(Vec::len)
}

/// Compact bound native runs, keeping the operator's absolute phase.
#[pyfunction]
fn compact_rx_rz_runs(runs: Vec<Vec<Rotation>>) -> Vec<Option<Vec<Rotation>>> {
    runs.into_iter().map(compact_run).collect()
}

#[pymodule]
fn _rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(sabre::route_static_sabre, module)?)?;
    module.add_function(wrap_pyfunction!(sabre::route_dynamic_sabre, module)?)?;
    module.add_function(wrap_pyfunction!(unitary_synthesis::synthesize_static_cz, module)?)?;
    module.add_function(wrap_pyfunction!(multiply_one_qubit_run, module)?)?;
    module.add_function(wrap_pyfunction!(multiply_two_qubit_block, module)?)?;
    module.add_function(wrap_pyfunction!(compact_rx_rz_runs, module)?)?;
    module.add_function(wrap_pyfunction!(physical_rotation_compaction::compact_physical_rotations, module)?)?;
    module.add_function(wrap_pyfunction!(static_pipeline::compile_static_rx_rz_cz, module)?)?;
    module.add_function(wrap_pyfunction!(static_pulse_word::lower_static_directed_cx, module)?)?;
    module.add_function(wrap_pyfunction!(static_route_replay::replay_static_route, module)?)?;
    module.add_function(wrap_pyfunction!(direct_static_candidates::compile_static_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(two_qubit_blocks::collect_static_two_qubit_blocks, module)?)?;
    module.add_function(wrap_pyfunction!(two_qubit_blocks::verify_static_two_qubit_blocks, module)?)?;
    module.add_function(wrap_pyfunction!(commutative_cancellation::cancel_static_commutations, module)?)?;
    Ok(())
}
