//! Execute the weighted path policy on source operands, retaining per-step provenance.

use std::collections::HashSet;

use anyhow::{Result, ensure};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Operand = (Vec<usize>, bool, bool);
type Step = (usize, u8, Vec<usize>);

const SOURCE: u8 = 0;
const FORWARD: u8 = 1;
const GATE_RESTORE: u8 = 2;
const FINAL_RESTORE: u8 = 3;
const BRANCH_FORWARD: u8 = 4;
const BRANCH_RESTORE: u8 = 5;

fn edge(left: usize, right: usize) -> (usize, usize) {
    (left.min(right), left.max(right))
}

fn swap_slots(physical: &mut [usize], occupied: &mut [usize], left: usize, right: usize) {
    physical.swap(occupied[left], occupied[right]);
    occupied.swap(left, right);
}

#[pyfunction]
pub fn route_calibrated_operands(
    width: usize,
    edges: Vec<(usize, usize)>,
    operands: Vec<Operand>,
    persistent: bool,
    lowest_error_path: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Step>, Vec<usize>)> {
    let run = || -> Result<_> {
        let edges: HashSet<_> = edges.into_iter().map(|(a, b)| edge(a, b)).collect();
        let mut physical: Vec<_> = (0..width).collect();
        let mut occupied = physical.clone();
        let mut final_swaps = Vec::new();
        let mut steps = Vec::with_capacity(operands.len());
        for (source, (wires, route, guarded)) in operands.iter().enumerate() {
            ensure!(
                wires.iter().all(|&wire| wire < width),
                "invalid calibrated routing operand"
            );
            let mut local = Vec::new();
            let [left, right] = wires.as_slice() else {
                ensure!(!route, "calibrated routing requires two distinct operands");
                steps.push((
                    source,
                    SOURCE,
                    wires.iter().map(|&wire| physical[wire]).collect(),
                ));
                continue;
            };
            let (left, right) = (physical[*left], physical[*right]);
            let retain = persistent && !guarded;
            if *route && !edges.contains(&edge(left, right)) {
                ensure!(
                    left != right,
                    "calibrated routing requires two distinct operands"
                );
                let path: Vec<usize> = lowest_error_path.call1((left, right))?.extract()?;
                ensure!(
                    path.iter().all(|&wire| wire < width),
                    "Routing through physical ancilla qubits outside the circuit IR is not supported; provide an explicit layout/lowering step."
                );
                ensure!(
                    path.len() >= 2
                        && path.first() == Some(&left)
                        && path.last() == Some(&right)
                        && path
                            .windows(2)
                            .all(|pair| edges.contains(&edge(pair[0], pair[1]))),
                    "calibration returned an invalid route"
                );
                for pair in path[..path.len() - 1].windows(2) {
                    let (a, b) = (pair[0], pair[1]);
                    swap_slots(&mut physical, &mut occupied, a, b);
                    steps.push((
                        source,
                        if *guarded { BRANCH_FORWARD } else { FORWARD },
                        vec![a, b],
                    ));
                    if retain {
                        final_swaps.push((source, a, b));
                    } else {
                        local.push((a, b));
                    }
                }
            }
            steps.push((
                source,
                SOURCE,
                wires.iter().map(|&wire| physical[wire]).collect(),
            ));
            for (a, b) in local.into_iter().rev() {
                swap_slots(&mut physical, &mut occupied, a, b);
                steps.push((
                    source,
                    if *guarded {
                        BRANCH_RESTORE
                    } else {
                        GATE_RESTORE
                    },
                    vec![a, b],
                ));
            }
        }
        let before_restore = physical.clone();
        for (source, a, b) in final_swaps.into_iter().rev() {
            swap_slots(&mut physical, &mut occupied, a, b);
            steps.push((source, FINAL_RESTORE, vec![a, b]));
        }
        ensure!(
            physical.into_iter().eq(0..width),
            "calibrated routing failed to restore the output layout"
        );
        Ok((steps, before_restore))
    };
    run().map_err(|error| {
        // Preserve the policy's ValueError and its public message when a pair
        // cannot be routed, including its disconnected-topology diagnostics.
        if let Some(cause) = error.downcast_ref::<PyErr>() {
            cause.clone_ref(lowest_error_path.py())
        } else {
            PyValueError::new_err(format!("{error:#}"))
        }
    })
}
