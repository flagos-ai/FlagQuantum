//! Compare complete native words before constructing any Python provenance.

use super::physical_rotation_compaction::compact_physical_rotations;
use super::small_exact_route;
use super::static_pipeline::{
    checked_graph, route_static_word, schedule, schedule_native, Compilation, Gate, Operand,
    RoutePreference, RoutedWord, Schedule, CZ,
};
use super::two_qubit_blocks::{collect_static_two_qubit_blocks, original_cz_count, Receipt};
use super::unitary_synthesis::{self, Matrix4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Edge = (usize, usize);
type SourceGroup = (Vec<usize>, Vec<usize>, Option<Matrix4>);
type Candidate = (Vec<SourceGroup>, RoutedWord, Vec<Gate>);
type ScheduledCandidate = (Vec<SourceGroup>, Compilation, Vec<Gate>, Schedule);

struct PreparedBlock {
    word: Vec<Gate>,
    cz_count: usize,
}

fn final_cost(width: usize, gates: &[Gate]) -> (usize, usize, usize) {
    let mut depths = vec![0_usize; width];
    let mut cz_count = 0;
    for &(code, left, right, _) in gates {
        if code == CZ {
            cz_count += 1;
            let depth = depths[left].max(depths[right]) + 1;
            depths[left] = depth;
            depths[right] = depth;
        } else {
            depths[left] += 1;
        }
    }
    (cz_count, depths.into_iter().max().unwrap_or(0), gates.len())
}

fn candidate(
    graph: &[Vec<usize>],
    operations: &[Operand],
    blocks: &[Receipt],
    prepared: &[Option<PreparedBlock>],
    sort_index: &[usize],
    keep: &[bool],
    routing_budget: usize,
    preference: RoutePreference,
) -> PyResult<Candidate> {
    let mut positions = vec![None; operations.len()];
    let mut claimed = vec![false; operations.len()];
    for (i, &(left, right, ref members, matrix)) in blocks.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        for &index in members {
            claimed[index] = true;
        }
        positions[sort_index[i]] = Some((vec![left, right], members.clone(), matrix, i));
    }
    let mut source = Vec::new();
    let mut instructions = Vec::new();
    let mut matrix_words = Vec::new();
    for (index, group) in positions.into_iter().enumerate() {
        if let Some((wires, members, matrix, block)) = group {
            let verified = prepared[block].as_ref().ok_or_else(|| {
                PyValueError::new_err(format!(
                    "static CZ synthesis could not verify operand {}",
                    instructions.len()
                ))
            })?;
            matrix_words.push(Some(verified.word.clone()));
            instructions.push(("unitary".into(), wires.clone(), Vec::new()));
            source.push((wires, members, Some(matrix)));
        } else if !claimed[index] {
            matrix_words.push(None);
            instructions.push(operations[index].clone());
            source.push((operations[index].1.clone(), vec![index], None));
        }
    }
    super::two_qubit_blocks::verify_static_two_qubit_blocks(
        graph.len(),
        operations.to_vec(),
        source.clone(),
    )?;
    let compiled = route_static_word(
        graph, &instructions, &matrix_words, routing_budget, true, false, preference,
    )?;
    let full = compiled
        .0
        .iter()
        .flat_map(|(_, _, _, word)| word.iter().copied())
        .collect();
    let compacted = compact_physical_rotations(graph.len(), full, true)?;
    Ok((source, compiled, compacted))
}

#[pyfunction(signature = (width, edges, operations, routing_budget, native_budget, compare_selective=true))]
pub(super) fn compile_static_candidates(
    width: usize,
    edges: Vec<Edge>,
    operations: Vec<Operand>,
    routing_budget: usize,
    native_budget: usize,
    compare_selective: bool,
) -> PyResult<ScheduledCandidate> {
    let (groups, (records, before_restore), gates) = select_candidate(
        width,
        edges,
        operations,
        routing_budget,
        native_budget,
        compare_selective,
    )?;
    let raw_schedule = schedule(width, &records);
    let final_schedule = schedule_native(width, &gates);
    Ok((groups, (records, before_restore, raw_schedule), gates, final_schedule))
}

fn select_candidate(
    width: usize,
    edges: Vec<Edge>,
    operations: Vec<Operand>,
    routing_budget: usize,
    native_budget: usize,
    compare_selective: bool,
) -> PyResult<Candidate> {
    let (blocks, _, _, _) = collect_static_two_qubit_blocks(width, operations.clone(), false)?;
    let graph = checked_graph(width, edges.clone())?;
    // The same source block can participate in several routing candidates.
    // Retain its verified local word and the pre-compaction selection cost.
    let prepared: Vec<_> = blocks
        .iter()
        .map(|(_, _, _, matrix)| {
            let synthesis = unitary_synthesis::synthesize(*matrix)?;
            let cz_count = synthesis.0.iter().filter(|gate| gate.0 == CZ).count();
            let word = unitary_synthesis::compact_block_word(*matrix, synthesis);
            Some(PreparedBlock { word, cz_count })
        })
        .collect();
    let anchors: Vec<_> = blocks
        .iter()
        .map(|(_, _, members, _)| {
            members
                .iter()
                .copied()
                .find(|&index| operations[index].1.len() == 2)
                .expect("collector creates a block at an entangler")
        })
        .collect();
    let get = |mask: &[bool], budget: usize, preference: RoutePreference| {
        let result = candidate(
            &graph,
            &operations,
            &blocks,
            &prepared,
            &anchors,
            mask,
            budget,
            preference,
        )?;
        let mut used = 0;
        for (index, (_, _, _, word)) in result.1 .0.iter().enumerate() {
            used += word.len();
            if used.saturating_sub(index + 1) > native_budget {
                return Err(PyValueError::new_err(
                    "native-gate decomposition exceeds max_added_operations",
                ));
            }
        }
        Ok(result)
    };
    let all_blocks = vec![true; blocks.len()];
    let all = get(&all_blocks, routing_budget, RoutePreference::Auto);
    if !compare_selective {
        return all;
    }
    let selected: Vec<_> = blocks
        .iter()
        .zip(&prepared)
        .map(|((_, _, members, _), block)| {
            let original = original_cz_count(&operations, members);
            original > 3
                || (original > 1 && block.as_ref().is_some_and(|block| block.cz_count < original))
        })
        .collect();
    let choose = |left: PyResult<Candidate>, right: PyResult<Candidate>| match (left, right) {
        (Ok(a), Ok(b)) if final_cost(width, &b.2) < final_cost(width, &a.2) => Ok(b),
        (Ok(a), _) => Ok(a),
        (Err(_), Ok(b)) => Ok(b),
        (Err(a), Err(_)) => Err(a),
    };
    let mut best = all;
    if selected != all_blocks {
        best = choose(best, get(&selected, routing_budget, RoutePreference::Auto));
        if width <= 4 && operations.len() <= 64 {
            best = choose(
                best,
                get(&selected, routing_budget, RoutePreference::SabreTrace),
            );
        }
    }
    if small_exact_route::admits(width, blocks.len()) {
        let incumbent_swaps = best.as_ref().ok().map(|(_, (records, _), _)| {
            records
                .iter()
                .filter(|(_, phase, _, _)| *phase != 0)
                .count()
        });
        let exact_budget =
            incumbent_swaps.map_or(Some(routing_budget), |swaps| swaps.checked_sub(1));
        if let Some(budget) = exact_budget {
            best = choose(best, get(&all_blocks, budget, RoutePreference::SmallExact));
        }
        // On a small branched tree a different frontier can cancel more
        // entanglers even when the restored route uses the same SWAP budget.
        let swaps = incumbent_swaps.unwrap_or(routing_budget);
        if swaps > 0
            && !blocks.is_empty()
            && edges.len() + 1 == width
            && (0..width).any(|wire| {
                edges
                    .iter()
                    .filter(|&&(a, b)| a == wire || b == wire)
                    .count()
                    > 2
            })
        {
            let ungrouped = vec![false; blocks.len()];
            best = choose(
                best,
                get(&ungrouped, swaps, RoutePreference::RestoredLookahead),
            );
        }
    }
    best
}
