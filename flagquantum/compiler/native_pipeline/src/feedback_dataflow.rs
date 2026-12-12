//! Classical constant propagation and store liveness on the native feedback word.

use crate::feedback::{FeedbackOp, FeedbackWord};
use crate::feedback_predicate::Predicate;
use crate::feedback_store::Assignment;

fn predicate_value(
    predicate: Option<&Predicate>,
    bit: impl Fn(u32) -> Option<bool>,
) -> Option<bool> {
    let Some(predicate) = predicate else {
        return Some(true);
    };
    let mut possible = false;
    for clause in predicate {
        let mut value = Some(true);
        for &(slot, expected) in clause {
            match bit(slot) {
                Some(actual) if actual != expected => {
                    value = Some(false);
                    break;
                }
                None => value = None,
                _ => {}
            }
        }
        match value {
            Some(true) => return Some(true),
            None => possible = true,
            _ => {}
        }
    }
    if possible { None } else { Some(false) }
}

fn fold_predicate(predicate: Predicate, known: &[Option<bool>]) -> Option<Predicate> {
    let mut clauses = Vec::new();
    for mut clause in predicate {
        if clause
            .iter()
            .any(|&(slot, expected)| known[slot as usize].is_some_and(|value| value != expected))
        {
            continue;
        }
        clause.retain(|&(slot, _)| known[slot as usize].is_none());
        if clause.is_empty() {
            return None;
        }
        clause.sort_unstable();
        clauses.push(clause);
    }
    clauses.sort_unstable_by(|left, right| left.len().cmp(&right.len()).then(left.cmp(right)));
    let mut minimal: Predicate = Vec::with_capacity(clauses.len());
    for clause in clauses {
        if !minimal.iter().any(|retained| {
            retained
                .iter()
                .all(|test| clause.binary_search(test).is_ok())
        }) {
            minimal.push(clause);
        }
    }
    Some(minimal)
}

fn assignment_value(assignment: &Assignment, bit: impl Fn(u32) -> Option<bool>) -> Option<bool> {
    assignment
        .0
        .iter()
        .try_fold(assignment.2, |value, &source| {
            bit(source).map(|source| value ^ source)
        })
}

fn after_assignment(
    assignment: &Assignment,
    guard: Option<&Predicate>,
    known: &[Option<bool>],
) -> Option<bool> {
    let target = assignment.1;
    if guard.is_none() {
        return assignment_value(assignment, |slot| known[slot as usize]);
    }
    let update = |old| {
        let bit = |slot| {
            if slot == target {
                Some(old)
            } else {
                known[slot as usize]
            }
        };
        match predicate_value(guard, bit) {
            Some(false) => Some(old),
            Some(true) => assignment_value(assignment, bit),
            None => assignment_value(assignment, bit).filter(|&value| value == old),
        }
    };
    if let Some(old) = known[target as usize] {
        update(old)
    } else {
        update(false).filter(|&value| Some(value) == update(true))
    }
}

fn measurement_destination(op: &FeedbackOp) -> Option<usize> {
    match op {
        FeedbackOp::Gate(((opcode, _, _), Some(dest))) if opcode == "measure" => {
            Some(*dest as usize)
        }
        _ => None,
    }
}

pub fn simplify(word: FeedbackWord, classical_width: usize) -> FeedbackWord {
    let mut known = vec![None; classical_width];
    let mut output = Vec::with_capacity(word.len());
    for (guard, mut operations) in word {
        let mut guard = guard.and_then(|predicate| fold_predicate(predicate, &known));
        if guard.as_ref().is_some_and(Vec::is_empty) {
            continue;
        }
        if let [FeedbackOp::Store(assignment)] = operations.as_mut_slice() {
            let result = after_assignment(assignment, guard.as_ref(), &known);
            let target = assignment.1 as usize;
            if let Some(value) = result {
                if known[target] == Some(value) {
                    continue;
                }
                assignment.0.clear();
                assignment.2 = value;
                guard = None;
            } else {
                let mut constant = assignment.2;
                assignment.0.retain(|&source| {
                    if let Some(value) = known[source as usize] {
                        constant ^= value;
                        false
                    } else {
                        true
                    }
                });
                assignment.2 = constant;
            }
            known[target] = result;
        } else {
            // Preserve all measurements and their execution order. Their draws
            // are observable even when a later assignment overwrites the bit.
            for dest in operations.iter().filter_map(measurement_destination) {
                known[dest] = None;
            }
        }
        output.push((guard, operations));
    }

    // Every classical register slot is observable after the last instruction.
    let mut live = vec![true; classical_width];
    output.reverse();
    output.retain(|(guard, operations)| {
        if let [FeedbackOp::Store((sources, target, _))] = operations.as_slice() {
            let target = *target as usize;
            if !live[target] {
                return false;
            }
            if guard.is_none() {
                live[target] = false;
            }
            for &source in sources {
                live[source as usize] = true;
            }
        } else if guard.is_none() {
            for dest in operations.iter().filter_map(measurement_destination) {
                live[dest] = false;
            }
        }
        if let Some(predicate) = guard {
            for &(slot, _) in predicate.iter().flatten() {
                live[slot as usize] = true;
            }
        }
        true
    });
    output.reverse();
    output
}
