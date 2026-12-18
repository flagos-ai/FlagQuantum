//! Final scheduling for packed RZ/SX/X/CX words with optional scalar repair.
use super::device_word::{reserve_layer, reverse_gates};
use pyo3::prelude::*;

// wire_depths validates the tags and both wire indices while scoring.
fn valid_shape(word: &[u8], width: usize) -> bool {
    (2..=8).contains(&width) && (3 * 17..=512 * 17).contains(&word.len()) && word.len() % 17 == 0
}

type Cost = (usize, usize, usize);

pub(super) fn emitted_cost(word: &[u8], width: usize, repair: bool) -> Option<Cost> {
    let (cx, depths) = wire_depths(word, width)?;
    let depth = *depths[..width].iter().max()?;
    let least = *depths[..width].iter().min()?;
    let size = word.len() / 17;
    if !repair {
        return Some((cx, depth, size));
    }
    if let Some((_, _, actual)) = phase_from_depths(word, &depths[..width]) {
        return Some((cx, actual, size + 1));
    }
    Some((cx, depth.max(least + 2), size + 2))
}

/// Compare complete emitted schedules, including the scalar tail. A
/// reordered suffix may gain or lose an eligible phase folding site.
#[pyfunction]
pub(super) fn critical_path_word(word: &[u8], width: usize, repair: bool) -> Option<Vec<u8>> {
    if !valid_shape(word, width) {
        return None;
    }
    schedule(word, width, repair).and_then(|(_, winner)| winner)
}

fn schedule(word: &[u8], width: usize, repair: bool) -> Option<(Cost, Option<Vec<u8>>)> {
    let mut best = emitted_cost(word, width, repair)?;
    let mut winner = None;
    for reverse in [false, true] {
        // Reordering preserves CX count and size before phase repair.
        // An equal-depth schedule must save a gate in the scalar tail.
        let minimum_size = word.len() / 17 + usize::from(repair);
        let limit = best.1.saturating_sub(usize::from(minimum_size >= best.2));
        let Some(trial) = bounded_schedule(word, reverse, limit) else {
            continue;
        };
        let key = emitted_cost(&trial, width, repair)?;
        if key < best && key.1 <= best.1 && key.2 <= best.2 {
            best = key;
            winner = Some(trial);
        }
    }
    Some((best, winner))
}

// Rank gates by the longest remaining chain of noncommuting operations.
// For each wire, a CX control has Z axis and its target has X axis.
// Sharing an axis only conflicts for a time slot, not for precedence.
// Stable buckets keep source order for equal ranks.
pub(super) fn critical_schedule(word: &[u8], reverse: bool) -> Vec<u8> {
    bounded_schedule(word, reverse, word.len() / 17).expect("one layer per gate suffices")
}

// A bit per layer on each wire replaces the linear scan over busy slots.
// For each axis, block every layer through the last opposite-axis gate.
// Only used when the depth limit fits in one machine word.
#[derive(Default)]
struct ShortLayers {
    occupied: [u64; 8],
    blocked: [[u64; 2]; 8],
}

impl ShortLayers {
    #[inline]
    fn reserve(&mut self, gate: &[u8]) -> usize {
        let a = gate[1] as usize;
        let axis = usize::from(matches!(gate[0], b'S' | b'X'));
        let mut busy = self.occupied[a] | self.blocked[a][axis];
        let cx = gate[0] == b'C';
        let b = gate[5] as usize;
        if cx {
            busy |= self.occupied[b] | self.blocked[b][1];
        }
        let free = !busy;
        let slot = free & free.wrapping_neg();
        let through = slot | slot.wrapping_sub(1);
        self.occupied[a] |= slot;
        self.blocked[a][1 - axis] |= through;
        if cx {
            self.occupied[b] |= slot;
            self.blocked[b][0] |= through;
        }
        free.trailing_zeros() as usize
    }
}

fn bounded_schedule(word: &[u8], reverse: bool, limit: usize) -> Option<Vec<u8>> {
    if limit <= 64 {
        place_by_rank::<true>(word, reverse, limit)
    } else {
        place_by_rank::<false>(word, reverse, limit)
    }
}

fn place_by_rank<const SHORT: bool>(word: &[u8], reverse: bool, limit: usize) -> Option<Vec<u8>> {
    let n = word.len() / 17;
    let mut heights = [[0usize; 2]; 8];
    // Both callers cap the word at 512 gates. A link is first used
    // for the rank bucket and then for the assigned layer.
    const END: u16 = u16::MAX;
    let mut heads = [END; 512];
    let mut next = [END; 512];
    let mut ranks = 0;
    for offset in 0..n {
        let i = if reverse { offset } else { n - 1 - offset };
        let g = &word[i * 17..][..17];
        let a = u32::from_le_bytes(g[1..5].try_into().unwrap()) as usize;
        let axis = usize::from(matches!(g[0], b'X' | b'S'));
        let mut h = heights[a][1 - axis];
        if g[0] == b'C' {
            let b = u32::from_le_bytes(g[5..9].try_into().unwrap()) as usize;
            h = h.max(heights[b][0]);
            heights[b][1] = heights[b][1].max(h + 1);
        }
        heights[a][axis] = heights[a][axis].max(h + 1);
        // A noncommuting chain is a lower bound in either direction.
        if h >= limit {
            return None;
        }
        ranks = ranks.max(h + 1);
        next[i] = heads[h];
        heads[h] = i as u16;
    }
    let mut ends = [[0usize; 2]; 8];
    let mut busy = [0u64; 512];
    let mut layers = ShortLayers::default();
    let mut slots = [END; 512];
    let mut depth = 0;
    for &head in heads[..ranks].iter().rev() {
        let mut link = head;
        while link != END {
            let i = link as usize;
            let gate = &word[i * 17..][..17];
            let layer = if SHORT {
                layers.reserve(gate)
            } else {
                reserve_layer(gate, &mut ends, &mut busy[..n])
            };
            // Each gate past layer zero shares a wire with a gate in
            // the preceding layer: either its precedence constraint
            // was tight or that slot was busy. This chain survives
            // emission in both directions, including later insertions.
            if layer >= limit {
                return None;
            }
            depth = depth.max(layer + 1);
            link = next[i];
            next[i] = slots[layer];
            slots[layer] = i as u16;
        }
    }
    // Emit only once, preserving the original within-layer tie order.
    let mut result = vec![0; word.len()];
    let mut pos = 0;
    for &head in &slots[..depth] {
        let mut link = head;
        while link != END {
            let i = link as usize;
            let dst = if reverse { n - 1 - pos } else { pos };
            result[dst * 17..][..17].copy_from_slice(&word[i * 17..][..17]);
            pos += 1;
            link = next[i];
        }
    }
    Some(result)
}

/// Locate an RZ that can absorb the inverse rotation of a scalar repair.
/// The remaining phase gate must fit within the original depth budget.
/// Each mask describes the output Z string equivalent to Z on this wire.
/// Zero denotes an unknown image, never an identity operator.
#[pyfunction]
pub(super) fn phase_site(word: &[u8], width: usize) -> Option<(usize, usize)> {
    let (_, depths) = wire_depths(word, width)?;
    phase_from_depths(word, &depths[..width]).map(|(index, anchor, _)| (index, anchor))
}

fn wire_depths(word: &[u8], width: usize) -> Option<(usize, [usize; 8])> {
    let mut cx = 0;
    if !(1..=8).contains(&width) || word.len() % 17 != 0 {
        return None;
    }
    let mut depth = [0usize; 8];
    for gate in word.chunks_exact(17) {
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
        if a >= width {
            return None;
        }
        match gate[0] {
            b'C' => {
                let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
                if b >= width || a == b {
                    return None;
                }
                cx += 1;
                depth[a] = depth[a].max(depth[b]) + 1;
                depth[b] = depth[a];
            }
            b'Z' | b'S' | b'X' => depth[a] += 1,
            _ => return None,
        }
    }
    Some((cx, depth))
}

fn phase_from_depths(word: &[u8], depth: &[usize]) -> Option<(usize, usize, usize)> {
    let peak = *depth.iter().max()?;
    let limit = peak.max(depth.iter().min()? + 2);
    let mut masks: [u8; 8] = std::array::from_fn(|i| 1 << i);
    for (index, gate) in word.chunks_exact(17).enumerate().rev() {
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
        match gate[0] {
            b'C' => {
                let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
                masks[b] = if masks[a] != 0 && masks[b] != 0 {
                    masks[a] ^ masks[b]
                } else {
                    0
                };
            }
            b'Z' => {
                if masks[a].is_power_of_two() {
                    let anchor = masks[a].trailing_zeros() as usize;
                    let theta = f64::from_le_bytes(gate[9..].try_into().unwrap());
                    if depth[anchor] < limit && theta.abs() <= std::f64::consts::TAU * 2. {
                        return Some((index, anchor, peak.max(depth[anchor] + 1)));
                    }
                }
            }
            _ => masks[a] = 0,
        }
    }
    None
}

/// Recover complete SWAPs even if disjoint gates separate the three CXs.
/// On each wire the two previous operations must be the same two CXs.
/// Consume matched triples so that a simultaneous flip never overlaps.
fn swap_triples(word: &[u8]) -> Vec<[usize; 3]> {
    let mut tail = [[usize::MAX; 2]; 8];
    let mut triples = Vec::new();
    for (i, gate) in word.chunks_exact(17).enumerate() {
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
        if gate[0] != b'C' {
            tail[a] = [usize::MAX; 2];
            continue;
        }
        let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
        let [first, middle] = tail[a];
        if first != usize::MAX
            && tail[b] == tail[a]
            && word[first * 17..first * 17 + 9] == gate[..9]
            && word[middle * 17 + 1..middle * 17 + 5] == gate[5..9]
            && word[middle * 17 + 5..middle * 17 + 9] == gate[1..5]
        {
            triples.push([first, middle, i]);
            tail[a] = [usize::MAX; 2];
            tail[b] = [usize::MAX; 2];
        } else {
            tail[a] = [middle, i];
            tail[b] = [tail[b][1], i];
        }
    }
    triples
}

fn flip(word: &mut [u8], triples: &[[usize; 3]]) {
    for &i in triples.iter().flatten() {
        let gate = &mut word[i * 17..][..9];
        let (left, right) = gate[1..].split_at_mut(4);
        left.swap_with_slice(right);
    }
}

/// A CX applies X on the target when the control Z eigenvalue is -1.
/// Conjugating through a linear network transports these two Pauli strings
/// independently. A local pulse must commute with both strings. Only erase
/// a pair when the transported operator is exactly the later physical CX.
fn cancel_transported(word: &[u8]) -> Option<Vec<u8>> {
    // The caller has validated both little-endian wire indices with wire_depths
    // and limited width to eight. Only their low bytes can be nonzero.
    let mut start = 0;
    let mut result = None;
    for (i, g) in word.chunks_exact(17).enumerate() {
        if i < start || g[0] != b'C' {
            continue;
        }
        let mut z = 1u8 << g[1];
        let mut x = 1u8 << g[5];
        // Bound search even on long runs of disjoint interactions.
        for (offset, h) in word[(i + 1) * 17..].chunks_exact(17).take(24).enumerate() {
            let a = 1u8 << h[1];
            if h[0] == b'C' {
                let b = 1u8 << h[5];
                if z == a && x == b {
                    let out = result.get_or_insert_with(|| Vec::with_capacity(word.len()));
                    out.extend_from_slice(&word[start * 17..i * 17]);
                    let j = i + 1 + offset;
                    out.extend_from_slice(&word[(i + 1) * 17..j * 17]);
                    start = j + 1;
                    break;
                }
                if z & b != 0 {
                    z ^= a;
                }
                if x & a != 0 {
                    x ^= b;
                }
            } else if (if h[0] == b'Z' { x } else { z }) & a != 0 {
                break;
            }
        }
    }
    if let Some(out) = &mut result {
        out.extend_from_slice(&word[start * 17..]);
    }
    result
}

#[derive(Clone, Copy, PartialEq)]
enum PulsePass {
    Fold,
    Migrate,
}

/// Follow a local rotation through the routed linear network, including
/// partial SWAPs. Intermediate Pauli strings are never materialized.
/// Only combine equal generators, keeping their exact scalar convention.
fn rewrite_pulses<const REVERSE: bool>(word: &[u8], pass: PulsePass) -> Option<Vec<u8>> {
    match pass {
        PulsePass::Fold => scan_pulses::<REVERSE, false>(word),
        PulsePass::Migrate => scan_pulses::<REVERSE, true>(word),
    }
}

fn scan_pulses<const REVERSE: bool, const MIGRATE: bool>(word: &[u8]) -> Option<Vec<u8>> {
    // Address the input in scan order without making a reversed copy.
    // Only accepted matches allocate output. Untouched spans are copied
    // in scan order, then a backward result is restored to time order.
    let n = word.len() / 17;
    let gate = |i: usize| {
        let pos = if REVERSE { n - 1 - i } else { i };
        &word[pos * 17..][..17]
    };
    let copy_span = |out: &mut Vec<u8>, lo: usize, hi: usize| {
        if REVERSE {
            for g in word[(n - hi) * 17..(n - lo) * 17].rchunks_exact(17) {
                out.extend_from_slice(g);
            }
        } else {
            out.extend_from_slice(&word[lo * 17..hi * 17]);
        }
    };
    let mut start = 0;
    let mut result = None;
    for i in 0..n {
        let g = gate(i);
        if i < start || g[0] == b'C' {
            continue;
        }
        let diagonal = g[0] == b'Z';
        let mut mask = 1u8 << g[1];
        for j in i + 1..n.min(i + 25) {
            let h = gate(j);
            let a = 1u8 << h[1];
            if h[0] == b'C' {
                let b = 1u8 << h[5];
                let (source, dest) = if diagonal { (b, a) } else { (a, b) };
                mask ^= dest * u8::from(mask & source != 0);
                if !MIGRATE || !mask.is_power_of_two() || mask == 1u8 << g[1] {
                    continue;
                }
            } else {
                if diagonal != (h[0] == b'Z') && mask & a != 0 {
                    break;
                }
                if MIGRATE || mask != a || g[0] != h[0] {
                    continue;
                }
            }
            let mut merged: [u8; 17] = h.try_into().unwrap();
            let emit = if MIGRATE {
                // The local generator reappeared on a different physical wire.
                merged.copy_from_slice(g);
                merged[1] = mask.trailing_zeros() as u8;
                true
            } else {
                match g[0] {
                    b'X' => false,
                    b'S' => {
                        merged[0] = b'X';
                        true
                    }
                    b'Z' => {
                        let angle =
                            |pulse: &[u8]| f64::from_le_bytes(pulse[9..].try_into().unwrap());
                        let (x, y) = (angle(g), angle(h));
                        let limit = 2. * std::f64::consts::TAU;
                        if !(x.abs() <= limit && y.abs() <= limit && (x + y).abs() <= limit) {
                            break;
                        }
                        merged[9..].copy_from_slice(&(x + y).to_le_bytes());
                        x + y != 0.
                    }
                    _ => unreachable!(),
                }
            };
            let out = result.get_or_insert_with(|| Vec::with_capacity(word.len()));
            copy_span(out, start, i);
            copy_span(out, i + 1, j);
            if MIGRATE {
                out.extend_from_slice(h);
            }
            if emit {
                out.extend_from_slice(&merged);
            }
            start = j + 1;
            break;
        }
    }
    if let Some(out) = &mut result {
        copy_span(out, start, n);
        if REVERSE {
            reverse_gates(out);
        }
    }
    result
}

/// Only the bidirectional device adapter may reverse directed CX edges.
/// Preserve the previous scheduler's winner before evaluating new routes.
#[pyfunction]
pub(super) fn bidirectional_schedule(
    word: &[u8],
    width: usize,
    repair: bool,
) -> PyResult<Option<Vec<u8>>> {
    if !valid_shape(word, width) {
        return Ok(None);
    }
    Ok(scored_schedule(word, width, repair)?.and_then(|(_, result)| result))
}

/// Keep the cost already computed by the last accepted scheduling pass.
/// Internal callers also score words too short for the public rewrite.
pub(super) fn scored_schedule(
    word: &[u8],
    width: usize,
    repair: bool,
) -> PyResult<Option<(Cost, Option<Vec<u8>>)>> {
    if !valid_shape(word, width) {
        return Ok(emitted_cost(word, width, repair).map(|cost| (cost, None)));
    }
    let Some((mut best, mut winner)) = schedule(word, width, repair) else {
        return Ok(None);
    };
    if best.0 < 2 {
        return Ok(Some((best, winner)));
    }
    let base = winner.as_deref().unwrap_or(word);
    let triples = swap_triples(base);
    if !triples.is_empty() {
        let mut trial = base.to_vec();
        // Bound the number of scheduling passes independently of circuit length.
        let single = if triples.len() == 2 { 2 } else { 0 };
        for group in std::iter::once(triples.as_slice()).chain(triples.chunks(1).take(single)) {
            flip(&mut trial, group);
            let short = super::commutative_cancellation::cancel_packed_cx(width, &trial)?;
            let candidate = short.as_deref().unwrap_or(&trial);
            // Cancellation preserves the validated wire range. Even an empty
            // word has a well-defined depth and scalar repair cost.
            if let Some((key, reordered)) = schedule(candidate, width, repair) {
                if key < best && key.1 <= best.1 && key.2 <= best.2 {
                    best = key;
                    winner = Some(reordered.unwrap_or_else(|| candidate.to_vec()));
                }
            }
            flip(&mut trial, group);
        }
    }
    // Revisit newly exposed pairs, keeping the last accepted schedule.
    for _ in 0..3 {
        let Some(short) = cancel_transported(winner.as_deref().unwrap_or(word)) else {
            break;
        };
        let Some((key, reordered)) = schedule(&short, width, repair) else {
            break;
        };
        if key >= best || key.1 > best.1 || key.2 > best.2 {
            break;
        }
        best = key;
        winner = Some(reordered.unwrap_or(short));
    }
    // A fold is valid in reverse order too: CX is self-inverse, and
    // commuting or combining rotations does not depend on scan direction.
    // Reverse the gate order back before checking the emitted scalar tail.
    let mut attempt = |pass: PulsePass, reverse: bool| -> PyResult<bool> {
        let current = winner.as_deref().unwrap_or(word);
        let rewritten = if reverse {
            rewrite_pulses::<true>(current, pass)
        } else {
            rewrite_pulses::<false>(current, pass)
        };
        let Some(mut candidate) = rewritten else {
            return Ok(false);
        };
        if pass == PulsePass::Fold {
            if let Some(short) =
                super::commutative_cancellation::cancel_packed_cx(width, &candidate)?
            {
                candidate = short;
            }
        }
        if let Some((key, reordered)) = schedule(&candidate, width, repair) {
            if key < best && key.1 <= best.1 && key.2 <= best.2 {
                best = key;
                winner = Some(reordered.unwrap_or(candidate));
                return Ok(true);
            }
        }
        Ok(false)
    };
    attempt(PulsePass::Fold, false)?;
    if attempt(PulsePass::Fold, true)? {
        attempt(PulsePass::Fold, false)?;
    }
    if !triples.is_empty() {
        attempt(PulsePass::Migrate, false)?;
        attempt(PulsePass::Migrate, true)?;
    }
    Ok(Some((best, winner)))
}

#[cfg(test)]
mod tests {
    use super::super::device_word::{cost, push};
    use super::*;
    #[test]
    fn short_layers_match_linear_slots_at_word_boundary() {
        let mut seed = 83_u64;
        for width in 2..=8 {
            let mut word = Vec::new();
            for i in 0..160 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let a = (seed >> 32) as usize % width;
                let b = (a + 1 + (seed >> 24) as usize % (width - 1)) % width;
                let tag = [b'C', b'Z', b'S', b'X', b'C'][(seed >> 48) as usize % 5];
                push(&mut word, tag, a, b, 0.25);
                if matches!(i, 15 | 62 | 63 | 64 | 95 | 159) {
                    for reverse in [false, true] {
                        for limit in [0, 1, 7, 23, 63, 64] {
                            assert_eq!(
                                place_by_rank::<true>(&word, reverse, limit),
                                place_by_rank::<false>(&word, reverse, limit)
                            );
                        }
                    }
                }
            }
        }
        let mut layers = ShortLayers::default();
        let mut word = Vec::new();
        push(&mut word, b'C', 0, 1, 0.);
        for i in 0..=64 {
            assert_eq!(layers.reserve(&word), i);
        }
    }

    #[test]
    fn scored_schedule_validates_before_indexing_short_layers() {
        let mut word = Vec::new();
        for _ in 0..3 {
            push(&mut word, b'C', 1, 2, 0.);
        }
        for (index, bad) in [(0, b'?'), (2, 1), (5, 1), (6, 1), (5, 4)] {
            let mut corrupt = word.clone();
            corrupt[index] = bad;
            assert!(scored_schedule(&corrupt, 4, true).unwrap().is_none());
        }
        for repair in [false, true] {
            for n in 0..=3 {
                let input = &word[..17 * n];
                let (score, output) = scored_schedule(input, 4, repair).unwrap().unwrap();
                assert_eq!(
                    Some(score),
                    emitted_cost(output.as_deref().unwrap_or(input), 4, repair)
                );
            }
        }
    }

    #[test]
    fn layer_bound_matches_emitted_depth_in_both_directions() {
        let mut word = Vec::new();
        let edges = [(0, 1), (0, 2), (3, 2), (1, 3), (2, 0)];
        for i in 0..64 {
            let (a, b) = edges[i % edges.len()];
            push(&mut word, b'C', a, b, 0.);
            push(&mut word, if i % 2 == 0 { b'Z' } else { b'S' }, a, 0, 0.25);
            for reverse in [false, true] {
                let full = critical_schedule(&word, reverse);
                let depth = emitted_cost(&full, 4, false).unwrap().1;
                assert!(bounded_schedule(&word, reverse, depth - 1).is_none());
                assert_eq!(bounded_schedule(&word, reverse, depth), Some(full));
            }
        }
    }

    #[test]
    fn critical_path_prioritizes_long_chains_and_keeps_axis_barriers() {
        let mut word = Vec::new();
        push(&mut word, b'C', 0, 1, 0.);
        push(&mut word, b'C', 0, 2, 0.);
        push(&mut word, b'Z', 2, 0, 0.41);
        push(&mut word, b'S', 2, 0, 0.);
        let shorter = critical_path_word(&word, 3, false).unwrap();
        assert_eq!(cost(&shorter, 3).2, 3);
        assert_eq!(&shorter[..17], &word[17..34]);
        let mut barrier = Vec::new();
        push(&mut barrier, b'C', 0, 1, 0.);
        push(&mut barrier, b'Z', 1, 0, 0.27);
        push(&mut barrier, b'C', 0, 1, 0.);
        for reverse in [false, true] {
            assert_eq!(critical_schedule(&barrier, reverse), barrier);
        }
        assert!(critical_path_word(&word, 2, true).is_none());
        assert!(critical_path_word(&word[1..], 3, true).is_none());
    }

    #[test]
    fn flip_requires_three_uninterrupted_crossings_on_both_wires() {
        let mut word = Vec::new();
        push(&mut word, b'C', 0, 1, 0.);
        push(&mut word, b'S', 2, 0, 0.);
        push(&mut word, b'C', 1, 0, 0.);
        push(&mut word, b'C', 0, 1, 0.);
        push(&mut word, b'C', 1, 0, 0.);
        let triples = swap_triples(&word);
        assert_eq!(triples, [[0, 2, 3]]);
        let original = word.clone();
        flip(&mut word, &triples);
        assert_eq!(&word[..9], &original[34..43]);
        assert_eq!(&word[17..34], &original[17..34]);
        flip(&mut word, &triples);
        assert_eq!(word, original);
        word.truncate(4 * 17);
        for q in [0, 1] {
            word[18] = q;
            assert!(swap_triples(&word).is_empty());
        }
    }

    #[test]
    fn opposite_boundary_cx_cancels_after_reorientation() {
        let mut word = Vec::new();
        for (a, b) in [(0, 1), (1, 0), (0, 1), (1, 0)] {
            push(&mut word, b'C', a, b, 0.);
        }
        let result = bidirectional_schedule(&word, 2, false).unwrap().unwrap();
        assert_eq!(result.len(), 2 * 17);
        assert_eq!(&result[..], &word[17..51]);
        assert!(bidirectional_schedule(&word, 1, false).unwrap().is_none());
    }

    #[test]
    fn transported_cx_tracks_both_endpoints_and_stops_at_pulses() {
        for (a, b) in [(0, 1), (1, 0)] {
            let mut word = Vec::new();
            push(&mut word, b'C', a, b, 0.);
            for (u, v) in [(0, 7), (7, 0), (0, 7)] {
                push(&mut word, b'C', u, v, 0.);
            }
            push(
                &mut word,
                b'C',
                if a == 0 { 7 } else { 1 },
                if b == 0 { 7 } else { 1 },
                0.,
            );
            assert_eq!(cancel_transported(&word).unwrap(), &word[17..68]);
            let mut blocked = word[..17].to_vec();
            push(&mut blocked, b'Z', b, 0, 0.125);
            blocked.extend_from_slice(&word[17..]);
            assert!(cancel_transported(&blocked).is_none());
            blocked[17] = b'S';
            blocked[18] = a as u8;
            assert!(cancel_transported(&blocked).is_none());
            assert!(bidirectional_schedule(&word, 7, false).unwrap().is_none());
        }
    }

    #[test]
    fn pulse_rewrite_preserves_phase_and_stops_at_axis_conflicts() {
        for tag in [b'Z', b'S', b'X'] {
            let mut word = Vec::new();
            let angle = if tag == b'Z' {
                std::f64::consts::PI
            } else {
                0.
            };
            push(&mut word, tag, 0, 0, angle);
            for (a, b) in [(0, 7), (7, 0), (0, 7)] {
                push(&mut word, b'C', a, b, 0.);
            }
            let moved = rewrite_pulses::<false>(&word, PulsePass::Migrate).unwrap();
            assert_eq!(moved.len(), word.len());
            assert_eq!(moved.chunks_exact(17).find(|g| g[0] == tag).unwrap()[1], 7);
            push(&mut word, tag, 7, 0, angle);
            let folded = rewrite_pulses::<false>(&word, PulsePass::Fold).unwrap();
            assert_eq!(&folded[..51], &word[17..68]);
            match tag {
                b'X' => assert_eq!(folded.len(), 51),
                b'S' => assert_eq!(folded[51], b'X'),
                _ => assert_eq!(&folded[60..], &std::f64::consts::TAU.to_le_bytes()),
            }
            let mut blocked = word[..17].to_vec();
            push(
                &mut blocked,
                if tag == b'Z' { b'S' } else { b'Z' },
                0,
                0,
                0.5,
            );
            blocked.extend_from_slice(&word[17..]);
            assert!(rewrite_pulses::<false>(&blocked, PulsePass::Fold).is_none());
        }
    }

    #[test]
    fn backward_scan_matches_explicit_reversal() {
        let mut word = Vec::new();
        for i in 0..512 {
            let a = (i / 8) % 7;
            match i % 8 {
                0 | 4 => push(&mut word, b'Z', a, 0, 0.25),
                1 | 3 => push(&mut word, b'C', a, a + 1, 0.),
                2 => push(&mut word, b'C', a + 1, a, 0.),
                _ => push(&mut word, b'S', a + 1, 0, 0.),
            }
            for pass in [PulsePass::Fold, PulsePass::Migrate] {
                let mut reversed = word.clone();
                reverse_gates(&mut reversed);
                let mut expected = rewrite_pulses::<false>(&reversed, pass);
                if let Some(out) = &mut expected {
                    reverse_gates(out);
                }
                assert_eq!(rewrite_pulses::<true>(&word, pass), expected);
            }
        }
    }
}
