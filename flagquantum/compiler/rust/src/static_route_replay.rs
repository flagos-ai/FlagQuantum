//! Validate and replay one selected physical word without running a search.

use super::physical_rotation_compaction::compact_native_word;
use super::sabre::Edge;
use super::static_pipeline::{
    checked_graph, checked_unitaries, cz_swap, native_word, schedule, schedule_native, Compilation,
    Gate, Layout, Operand, Schedule, Unitaries,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction(signature = (width, edges, instructions, unitaries, receipt, routing_budget, native_budget, compaction_revision=2))]
pub(super) fn replay_static_route(
    width: usize,
    edges: Vec<Edge>,
    instructions: Vec<Operand>,
    unitaries: Unitaries,
    receipt: Compilation,
    routing_budget: usize,
    native_budget: usize,
    compaction_revision: u8,
) -> PyResult<(Vec<Gate>, Schedule)> {
    if !matches!(compaction_revision, 1 | 2) {
        return Err(PyValueError::new_err(
            "unknown physical compaction revision",
        ));
    }
    let graph = checked_graph(width, edges)?;
    let words = checked_unitaries(width, &instructions, true, unitaries)?;
    let (records, pre_restore, layers) = receipt;
    let invalid = || PyValueError::new_err("static routing receipt does not replay");
    let mut layout = Layout::identity(width);
    let mut emitted = vec![false; instructions.len()];
    let mut last_on_wire = vec![None; width];
    let mut last_source = None;
    let mut forward_anchor = None;
    let mut restoring = false;
    let mut swap_count = 0;
    let mut gates = Vec::new();
    for (position, (source, phase, physical, word)) in records.iter().enumerate() {
        let source = *source;
        let (_, logical, _) = instructions.get(source).ok_or_else(invalid)?;
        if physical.iter().any(|&wire| wire >= width) {
            return Err(invalid());
        }
        if let [left, right] = physical.as_slice() {
            if graph[*left].binary_search(right).is_err() {
                return Err(invalid());
            }
        }
        let expected = match phase {
            0 if !restoring && forward_anchor.take().is_none_or(|anchor| anchor == source) => {
                if std::mem::replace(&mut emitted[source], true)
                    || logical
                        .iter()
                        .map(|&wire| layout.physical[wire])
                        .ne(physical.iter().copied())
                    || logical.iter().any(|&wire| {
                        last_on_wire[wire]
                            .replace(source)
                            .is_some_and(|last| last >= source)
                    })
                {
                    return Err(invalid());
                }
                last_source = Some(source);
                native_word(
                    &instructions[source],
                    physical,
                    words[source].as_deref(),
                    true,
                )
                .ok_or_else(invalid)?
            }
            1 | 2 => {
                let &[left, right] = physical.as_slice() else {
                    return Err(invalid());
                };
                if *phase == 1 {
                    if restoring
                        || forward_anchor
                            .replace(source)
                            .is_some_and(|anchor| anchor != source)
                    {
                        return Err(invalid());
                    }
                } else {
                    if forward_anchor.is_some()
                        || last_source != Some(source)
                        || (!restoring && layout.physical != pre_restore)
                    {
                        return Err(invalid());
                    }
                    restoring = true;
                }
                swap_count += 1;
                layout.swap((left, right));
                cz_swap(left, right)
            }
            _ => return Err(invalid()),
        };
        if &expected != word {
            return Err(invalid());
        }
        gates.extend_from_slice(word);
        if swap_count > routing_budget || gates.len().saturating_sub(position + 1) > native_budget {
            return Err(invalid());
        }
    }
    if forward_anchor.is_some()
        || emitted.contains(&false)
        || (!restoring && layout.physical != pre_restore)
        || layout.physical.iter().copied().ne(0..width)
        || schedule(width, &records) != layers
    {
        return Err(invalid());
    }
    let compacted = compact_native_word(width, gates, true, compaction_revision == 1)?;
    let layers = schedule_native(width, &compacted);
    Ok((compacted, layers))
}
