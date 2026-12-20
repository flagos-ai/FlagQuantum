//! Deterministic internal-axis scoring for the default native planner.
//! Reduction weights follow cotengra 0.8.3 slicer.py and scoring.py
//! (Copyright 2018-2025 Johnnie Gray and contributors, Apache-2.0).
use pyo3::prelude::*;

type Row = (Vec<usize>, Vec<usize>, u128, u128);

// The tensor sizes and FLOP counts are exact products. If they cannot
// be represented, return control to Python before changing the tree.
#[pyfunction]
pub fn slice_indices(
    py: Python<'_>,
    mut rows: Vec<Row>,
    dims: Vec<u128>,
    mut blocked: Vec<bool>,
    peak: u128,
    slices: u128,
    weights: (f64, f64),
) -> Option<Vec<usize>> {
    py.detach(move || {
        if blocked.len() != dims.len() || dims.contains(&0) {
            return None;
        }
        let mut selected = Vec::new();
        let mut count = 1_u128;
        let mut reductions = vec![(0_u128, 0_u128); dims.len()];
        while count < slices || rows.iter().any(|row| row.2 > peak) {
            reductions.fill((0, 0));
            for (involved, legs, size, flops) in &rows {
                for &ix in involved {
                    let delta = flops - flops / dims.get(ix)?;
                    reductions[ix].0 = reductions[ix].0.checked_add(delta)?;
                }
                for &ix in legs {
                    let delta = size - size / dims.get(ix)?;
                    reductions[ix].1 = reductions[ix].1.checked_add(delta)?;
                }
            }
            let mut best = None;
            let mut best_score = f64::NEG_INFINITY;
            for (ix, &(flops, write)) in reductions.iter().enumerate() {
                if blocked[ix] {
                    continue;
                }
                let score = (flops as f64 * weights.0 + write as f64 * weights.1 + 1.0).ln();
                if score > best_score {
                    best = Some(ix);
                    best_score = score;
                }
            }
            let ix = best?;
            blocked[ix] = true;
            selected.push(ix);
            let dim = dims[ix];
            count = count.checked_mul(dim)?;
            for (involved, legs, size, flops) in &mut rows {
                if involved.contains(&ix) {
                    *flops /= dim;
                }
                if legs.contains(&ix) {
                    *size /= dim;
                }
            }
        }
        Some(selected)
    })
}
