//! Exact native rotation compaction to a fixed point.

use super::commutative_cancellation::cancel_with_cz_order;
use super::static_pipeline::{Gate, CZ, RX, RZ};
use super::{compact_run, two_qubit_blocks, unitary_synthesis, Rotation};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

type BlockKey = Vec<(u8, bool, bool, u64)>;
type BlockCache = HashMap<BlockKey, Option<Vec<Gate>>>;

fn close_run(pending: &mut Vec<(usize, Rotation)>, wire: usize, output: &mut [Option<Gate>]) {
    if pending.len() > 1 {
        if let Some(word) = compact_run(pending.iter().map(|&(_, rotation)| rotation).collect()) {
            let native = word
                .into_iter()
                .map(|(x, angle)| Some((if x { RX } else { RZ }, wire, wire, angle)));
            for ((index, _), replacement) in
                pending.iter().zip(native.chain(std::iter::repeat(None)))
            {
                output[*index] = replacement;
            }
        }
    }
    pending.clear();
}

fn compact_runs(width: usize, gates: &[Gate]) -> Vec<Gate> {
    let mut pending = vec![Vec::new(); width];
    let mut output: Vec<_> = gates.iter().copied().map(Some).collect();
    for (index, &(opcode, left, right, angle)) in gates.iter().enumerate() {
        if opcode == CZ {
            close_run(&mut pending[left], left, &mut output);
            close_run(&mut pending[right], right, &mut output);
        } else {
            pending[left].push((index, (opcode == RX, angle)));
        }
    }
    for (wire, run) in pending.iter_mut().enumerate() {
        close_run(run, wire, &mut output);
    }
    output.into_iter().flatten().collect()
}

fn resynthesize_groups(width: usize, gates: &[Gate], cache: &mut BlockCache) -> Option<Vec<Gate>> {
    let operations: Vec<_> = gates
        .iter()
        .map(|&(op, a, b, theta)| {
            let name = ["rx", "rz", "cz"][op as usize].to_owned();
            if op == CZ {
                (name, vec![a, b], Vec::new())
            } else {
                (name, vec![a], vec![theta])
            }
        })
        .collect();
    let (blocks, untouched) = two_qubit_blocks::Members::collect(width, &operations);
    let order = two_qubit_blocks::verified_partition(width, &operations, &blocks, &untouched)?;
    let mut replacements = vec![None; gates.len()];
    let mut changed = false;
    for block in &blocks {
        let cz_count = block
            .indices
            .iter()
            .filter(|&&index| gates[index].0 == CZ)
            .count();
        // Short blocks have minimal entangling cost and a simpler local pass.
        if cz_count < 2 {
            continue;
        }
        let resynthesize = || {
            let matrix = two_qubit_blocks::block_matrix(&operations, block);
            let synthesis = unitary_synthesis::synthesize(matrix)?;
            let word = unitary_synthesis::compact_block_word(matrix, synthesis);
            let cost = (word.iter().filter(|gate| gate.0 == CZ).count(), word.len());
            // Rank entangling gates first, as Qiskit 2.6.2's target peephole does.
            (cost < (cz_count, block.indices.len())).then_some(word)
        };
        let word = if block.indices.len() <= 64 {
            // Preserve the operand order and exact angle bits on local wires.
            let key: BlockKey = block
                .indices
                .iter()
                .map(|&index| {
                    let (op, left, right, angle) = gates[index];
                    (op, left == block.wires[1], right == block.wires[1], angle.to_bits())
                })
                .collect();
            if let Some(word) = cache.get(&key) {
                word.clone()
            } else {
                let word = resynthesize();
                if cache.len() < 512 {
                    cache.insert(key, word.clone());
                }
                word
            }
        } else {
            resynthesize()
        };
        let Some(word) = word else {
            continue;
        };
        replacements[block.indices[0]] = Some(
            word.into_iter()
                .map(|(op, left, right, angle)| (op, block.wires[left], block.wires[right], angle))
                .collect::<Vec<_>>(),
        );
        changed = true;
    }
    changed.then(|| {
        let mut output = Vec::with_capacity(gates.len());
        for group in order {
            if let Some(word) = replacements[group[0]].take() {
                output.extend(word);
            } else {
                output.extend(group.iter().map(|&index| gates[index]));
            }
        }
        output
    })
}

/// Compact one-qubit runs and commute diagonal rotations at absolute phase.
/// With resynthesis, also verify collective two-qubit words up to global phase.
#[pyfunction(signature = (width, gates, resynthesize=false))]
pub(super) fn compact_physical_rotations(
    width: usize,
    gates: Vec<Gate>,
    resynthesize: bool,
) -> PyResult<Vec<Gate>> {
    compact_native_word(width, gates, resynthesize, false)
}

pub(super) fn compact_native_word(
    width: usize,
    mut gates: Vec<Gate>,
    resynthesize: bool,
    original_receipt: bool,
) -> PyResult<Vec<Gate>> {
    if gates.iter().any(|&(opcode, a, b, theta)| {
        a >= width
            || b >= width
            || !theta.is_finite()
            || match opcode {
                CZ => a == b || theta != 0.0,
                RX | RZ => a != b,
                _ => true,
            }
    }) {
        return Err(PyValueError::new_err(
            "invalid static native rotation operand",
        ));
    }
    // Tiny angles generated by numerical synthesis can hide local
    // identities. Each omitted rotation contributes at most half its
    // magnitude to the operator norm error over the entire word.
    let mut roundoff_budget = 1e-12_f64;
    let mut optimize_groups = resynthesize;
    let mut cache = BlockCache::new();
    loop {
        let original_count = gates.len();
        gates = compact_runs(width, &gates);
        let replacements = cancel_with_cz_order(width, &gates, !original_receipt);
        gates = gates
            .into_iter()
            .zip(replacements)
            .filter_map(|((op, a, b, _), theta)| {
                let theta = theta?;
                if !original_receipt
                    && resynthesize
                    && op != CZ
                    && theta.abs() <= 1e-13
                    && theta.abs() <= roundoff_budget
                {
                    roundoff_budget -= theta.abs();
                    None
                } else {
                    Some((op, a, b, theta))
                }
            })
            .collect();
        if gates.len() == original_count {
            if optimize_groups {
                // v1 receipts recorded exactly one two-qubit pass.
                optimize_groups = !original_receipt;
                // Each accepted block strictly decreases the lexicographic
                // (CZ count, total gate count) cost. Saturate the pass when
                // its rewrites expose further wire-local simplifications.
                if let Some(shorter) = resynthesize_groups(width, &gates, &mut cache) {
                    gates = shorter;
                    continue;
                }
            }
            return Ok(gates);
        }
    }
}
