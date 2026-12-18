//! Shared FlagQuantum feedback operands. No DAG or backend objects cross this boundary.
use pyo3::prelude::*;
pub type Assignment = (Vec<u32>, u32, bool);
pub type Predicate = Vec<Vec<(u32, bool)>>;
type MatrixValues = Vec<Vec<num_complex::Complex64>>;

#[derive(FromPyObject, IntoPyObject)]
pub enum FeedbackAngle {
    #[pyo3(transparent)]
    Number(f64),
    #[pyo3(transparent)]
    Symbol((u32,)),
}

type FeedbackGate = ((String, Vec<u32>, Vec<FeedbackAngle>), Option<u32>);
#[derive(FromPyObject, IntoPyObject)]
pub enum FeedbackOp {
    #[pyo3(transparent)]
    Gate(FeedbackGate),
    #[pyo3(transparent)]
    Store(Assignment),
    #[pyo3(transparent)]
    Matrix((Vec<u32>, MatrixValues)),
    #[pyo3(transparent)]
    Passthrough((u32,)),
}

pub type FeedbackWord = Vec<(Option<Predicate>, Vec<FeedbackOp>)>;

fn retained_inverse(op: &FeedbackOp) -> Option<(&str, &[u32], bool)> {
    let FeedbackOp::Gate(((opcode, wires, angles), None)) = op else {
        return None;
    };
    if !angles.is_empty() {
        return None;
    }
    let (gate, inverse) = match opcode.as_str() {
        "csx" => ("csx", false),
        "csxdg" => ("csx", true),
        "iswap" => ("iswap", false),
        "iswapdg" => ("iswap", true),
        _ => return None,
    };
    Some((gate, wires, inverse))
}

fn feedback_wires(op: &FeedbackOp) -> Option<&[u32]> {
    match op {
        FeedbackOp::Gate(((_, wires, _), _)) | FeedbackOp::Matrix((wires, _)) => Some(wires),
        FeedbackOp::Store(_) | FeedbackOp::Passthrough(_) => None,
    }
}

fn blocks_retained_inverse_cancellation(op: &FeedbackOp, wires: &[u32]) -> bool {
    match op {
        // Predicates are sampled when their branch executes. Any operation
        // that can mutate classical state between branches is a barrier.
        FeedbackOp::Store(_) => true,
        FeedbackOp::Gate(((opcode, _, _), Some(_))) if opcode == "measure" => true,
        // Passthrough placeholders preserve pass positions and have no local
        // quantum semantics beyond the compiled operation they represent.
        FeedbackOp::Passthrough(_) => true,
        _ => feedback_wires(op).is_some_and(|operands| {
            operands
                .iter()
                .any(|operand| wires.iter().any(|wire| wire == operand))
        }),
    }
}

/// Cancel inverse pairs across disjoint guarded blocks.
///
/// Each feedback predicate becomes a separate `IfElse` block before routing.
/// The block-local DAG cannot see that identical predicates on the same
/// operands form an inverse pair. This normalization removes the pair while
/// treating quantum operations on unrelated wires as commuting and every
/// intervening classical write as a barrier.
pub fn cancel_retained_inverses(word: &mut FeedbackWord) {
    loop {
        let mut cancelled = false;
        'pairs: for left_index in 0..word.len() {
            let (Some(left_predicate), [left]) = (&word[left_index].0, &word[left_index].1[..])
            else {
                continue;
            };
            let Some((left_gate, left_wires, left_inverse)) = retained_inverse(left) else {
                continue;
            };
            for right_index in left_index + 1..word.len() {
                let (right_predicate, right_operations) = &word[right_index];
                let Some((right_gate, right_wires, right_inverse)) =
                    right_operations.first().and_then(|right| {
                        (right_operations.len() == 1)
                            .then(|| retained_inverse(right))
                            .flatten()
                    })
                else {
                    let blocked = right_operations
                        .iter()
                        .any(|op| blocks_retained_inverse_cancellation(op, left_wires));
                    if blocked {
                        break;
                    }
                    continue;
                };
                if right_predicate.as_ref() == Some(left_predicate)
                    && left_gate == right_gate
                    && left_wires == right_wires
                    && left_inverse != right_inverse
                {
                    word.remove(right_index);
                    word.remove(left_index);
                    cancelled = true;
                    break 'pairs;
                }
                if right_operations
                    .iter()
                    .any(|op| blocks_retained_inverse_cancellation(op, left_wires))
                {
                    break;
                }
            }
        }
        if !cancelled {
            return;
        }
    }
}
