mod calibrated_routing;
mod commutative_cancellation;
mod cx_template;
mod device_pulses;
mod device_word;
mod direct_static_candidates;
mod feedback_dataflow;
mod feedback_word;
mod final_schedule;
mod interaction_search;
mod layout_restore;
mod local_reduction;
mod physical_rotation_compaction;
mod restored_lookahead_route;
mod sabre;
mod small_exact_route;
mod standard_blocks;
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
    matrices
        .into_iter()
        .fold((one, zero, zero, one), |right, left| {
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
fn multiply_two_qubit_block(
    matrices: Vec<unitary_synthesis::Matrix4>,
) -> unitary_synthesis::Matrix4 {
    let identity = std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            if row == column {
                Complex64::ONE
            } else {
                Complex64::ZERO
            }
        })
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

/// Search an undirected operand graph, optionally restoring the input layout.
/// Keep PyO3 out of interaction_search, which the reference adapter also imports.
#[pyfunction]
fn shorten_manual_route(
    py: Python<'_>,
    width: usize,
    edges: Vec<(usize, usize)>,
    interactions: Vec<(u32, u32)>,
    incumbent: usize,
    identity_output: bool,
) -> PyResult<Option<Vec<(u32, u32)>>> {
    if !(2..=6).contains(&width) || interactions.len() > 64 || incumbent < 2 {
        return Ok(None);
    }
    let graph = static_pipeline::checked_graph(width, edges)?;
    py.detach(move || interaction_search::search(&graph, interactions, incumbent, identity_output))
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Stable tag order for the targetless word format. Registration still
/// depends on which operators have a local unitary schema.
#[pyfunction]
fn targetless_gate_names() -> Vec<&'static str> {
    vec![
        "global_phase",
        "h",
        "id",
        "x",
        "y",
        "z",
        "p",
        "r",
        "rx",
        "ry",
        "rz",
        "s",
        "sdg",
        "sx",
        "sxdg",
        "t",
        "tdg",
        "u",
        "u1",
        "u2",
        "u3",
        "ch",
        "cx",
        "cy",
        "cz",
        "dcx",
        "ecr",
        "swap",
        "iswap",
        "cp",
        "crx",
        "cry",
        "crz",
        "cs",
        "csdg",
        "csx",
        "cu",
        "cu1",
        "cu3",
        "rxx",
        "ryy",
        "rzz",
        "rzx",
        "xx_minus_yy",
        "xx_plus_yy",
        "ccx",
        "ccz",
        "cswap",
        "rccx",
        "mcx",
        "c3sx",
        "rcccx",
    ]
}

#[pymodule]
fn _rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(targetless_gate_names, module)?)?;
    module.add_function(wrap_pyfunction!(
        calibrated_routing::route_calibrated_operands,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        layout_restore::restore_static_layout,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(shorten_manual_route, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::packed_cost, module)?)?;
    module.add_function(wrap_pyfunction!(
        final_schedule::bidirectional_schedule,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(final_schedule::phase_site, module)?)?;
    module.add_function(wrap_pyfunction!(
        final_schedule::critical_path_word,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(device_word::prepare_topology, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::cz_routes, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::consolidated_routes, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::product_routes, module)?)?;
    module.add_function(wrap_pyfunction!(device_pulses::verified_cx_word, module)?)?;
    module.add_function(wrap_pyfunction!(cx_template::cx_pulse_template, module)?)?;
    module.add_function(wrap_pyfunction!(
        device_pulses::lower_device_pulses,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(two_qubit_blocks::pulse_block, module)?)?;
    module.add_function(wrap_pyfunction!(two_qubit_blocks::pulse_witness, module)?)?;
    module.add_function(wrap_pyfunction!(two_qubit_blocks::local_witness, module)?)?;
    module.add_function(wrap_pyfunction!(
        two_qubit_blocks::verified_products,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(device_word::product_pulses, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::compile_sx_cx_word, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::exact_path_word, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::layout_word, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::retry_restored, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::reflected_placement, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::chain_routes, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::placement_pair, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::finish_sparse, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::retry_closed_route, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::restored_placement, module)?)?;
    module.add_function(wrap_pyfunction!(
        device_word::symmetric_decompositions,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(device_word::short_product_routes, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::compact_schedule, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::compact_path_windows, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::compact_swaps, module)?)?;
    module.add_function(wrap_pyfunction!(device_word::optimize_level_two, module)?)?;
    module.add_function(wrap_pyfunction!(
        device_word::resynthesize_schedule,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(static_pipeline::cz_swap, module)?)?;
    module.add_function(wrap_pyfunction!(
        static_pipeline::retime_closed_trace,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        static_pipeline::restored_candidates,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        standard_blocks::compact_standard_blocks,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        two_qubit_blocks::targetless_blocks,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        local_reduction::routed_conjugations,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        local_reduction::reduce_local_word,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        local_reduction::compact_phase_word,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        local_reduction::reduce_bound_word,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        local_reduction::source_candidate_indices,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(simplify_feedback, module)?)?;
    module.add_function(wrap_pyfunction!(sabre::manual_frontier, module)?)?;
    module.add_function(wrap_pyfunction!(sabre::manual_layout_trials, module)?)?;
    module.add_function(wrap_pyfunction!(sabre::route_static_sabre, module)?)?;
    module.add_function(wrap_pyfunction!(sabre::route_dynamic_sabre, module)?)?;
    module.add_function(wrap_pyfunction!(
        unitary_synthesis::kak_decomposition,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        unitary_synthesis::is_unitary_operator,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        unitary_synthesis::synthesize_static_cz,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(multiply_one_qubit_run, module)?)?;
    module.add_function(wrap_pyfunction!(multiply_two_qubit_block, module)?)?;
    module.add_function(wrap_pyfunction!(compact_rx_rz_runs, module)?)?;
    module.add_function(wrap_pyfunction!(
        physical_rotation_compaction::compact_physical_rotations,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        static_pipeline::compile_static_rx_rz_cz,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        static_pulse_word::lower_static_directed_cx,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        static_route_replay::replay_static_route,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        direct_static_candidates::compile_static_candidates,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        two_qubit_blocks::collect_static_two_qubit_blocks,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        two_qubit_blocks::verify_static_two_qubit_blocks,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        commutative_cancellation::cancel_packed_cx,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        commutative_cancellation::cancel_static_commutations,
        module
    )?)?;
    Ok(())
}

/// Validate the compact classical stream before indexing the data-flow tables.
#[pyfunction]
fn simplify_feedback(
    mut word: feedback_word::FeedbackWord,
    classical_width: usize,
    fold_constants: bool,
) -> PyResult<feedback_word::FeedbackWord> {
    use feedback_word::FeedbackOp;
    let valid = |bit: &u32| (*bit as usize) < classical_width;
    for (guard, operations) in &word {
        if !guard.iter().flatten().flatten().all(|(bit, _)| valid(bit))
            || !operations.iter().all(|op| match op {
                FeedbackOp::Store((sources, target, _)) => {
                    operations.len() == 1 && valid(target) && sources.iter().all(valid)
                }
                FeedbackOp::Gate((_, Some(bit))) => valid(bit),
                _ => true,
            })
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "invalid classical operand",
            ));
        }
    }
    feedback_word::cancel_retained_inverses(&mut word);
    Ok(if fold_constants {
        feedback_dataflow::simplify(word, classical_width)
    } else {
        word
    })
}
