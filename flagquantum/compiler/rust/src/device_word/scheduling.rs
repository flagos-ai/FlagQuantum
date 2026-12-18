//! Packed schedule scoring, window rewrites and pulse compaction.
use super::*;

// Compare actual critical paths after lowering and cancellation. A SWAP can
// start with either CX direction on this bidirectional target.
pub(crate) fn cost(word: &[u8], width: usize) -> (usize, usize, usize) {
    let (pairs, depth, _) = layers(word, width).expect("validated device word");
    // A layer on the critical path costs two CXs in this heuristic.
    (2 * depth + pairs, pairs, depth)
}

/// Rank an entire device candidate, including any scalar repair on the
/// least occupied wire. Keep the original iteration order for equal scores.
#[pyfunction]
pub(crate) fn packed_cost(
    word: &[u8],
    width: usize,
    extra: Option<usize>,
) -> PyResult<(usize, usize, usize)> {
    let invalid = || PyValueError::new_err("invalid packed device word");
    if width == 0 || word.len() % 17 != 0 || !matches!(extra, None | Some(0 | 2)) {
        return Err(invalid());
    }
    let (pairs, depth, least) = layers(word, width).ok_or_else(invalid)?;
    Ok(if let Some(extra) = extra {
        (pairs, depth.max(least + extra), word.len() / 17 + extra)
    } else {
        (2 * depth + pairs, pairs, word.len())
    })
}

/// Reserve the first unoccupied layer after all axis conflicts.
/// Both source-order and critical-path scheduling use this rule.
#[inline]
pub(crate) fn reserve_layer<const W: usize>(
    gate: &[u8],
    ends: &mut [[usize; 2]; W],
    busy: &mut [u64],
) -> usize {
    let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
    let axis = usize::from(matches!(gate[0], b'S' | b'X'));
    let mut layer = ends[a][1 - axis];
    let mut mask = 1_u64 << a;
    let b = if gate[0] == b'C' {
        let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
        mask |= 1_u64 << b;
        layer = layer.max(ends[b][0]);
        Some(b)
    } else {
        None
    };
    while busy[layer] & mask != 0 {
        layer += 1;
    }
    busy[layer] |= mask;
    ends[a][axis] = ends[a][axis].max(layer + 1);
    if let Some(b) = b {
        ends[b][1] = ends[b][1].max(layer + 1);
    }
    layer
}

/// Schedule a pulse as soon as all earlier, noncommuting operations finish.
/// On each wire the control and RZ share a Z axis, while targets, X and SX
/// share an X axis. Crossing a same-axis operation is exact even for CXs
/// sharing only one endpoint. A reverse scan schedules from the other end.
pub(crate) fn fill_idle_slots(word: &[u8], reverse: bool) -> Vec<u8> {
    let n = word.len() / 17;
    // The caller admits at most 512 gates. Each gate reserves one
    // layer and belongs to one linked list, so u16 holds every index.
    debug_assert!(n <= 512);
    let mut busy = [0_u64; 512];
    let mut ends = [[0_usize; 2]; 64];
    let mut heads = [u16::MAX; 512];
    let mut next = [0_u16; 512];
    for offset in 0..n {
        let i = if reverse { n - offset - 1 } else { offset };
        let gate = &word[17 * i..17 * (i + 1)];
        let layer = reserve_layer(gate, &mut ends, &mut busy);
        next[i] = heads[layer];
        heads[layer] = i as u16;
    }
    let mut out = Vec::with_capacity(word.len());
    for offset in 0..n {
        let mut i = heads[if reverse { n - offset - 1 } else { offset }];
        while i != u16::MAX {
            let index = i as usize;
            out.extend_from_slice(&word[17 * index..17 * (index + 1)]);
            i = next[index];
        }
    }
    out
}

/// Delay single-wire pulses until the next conflicting CX. On each
/// endpoint only the trailing same-axis run can cross that CX, so the
/// original order of pulses on each wire is preserved.
fn expose_linear_runs(word: &[u8], width: usize, reverse: bool) -> Vec<u8> {
    // Both scheduling entry points cap words at 512 gates and 64 wires.
    // Link pending pulses in input order. Only the prefix through the
    // last conflicting axis needs to be released at each CX.
    const END: u16 = u16::MAX;
    let n = word.len() / 17;
    debug_assert!(width <= 64 && n <= 512);
    let mut head = [END; 64];
    let mut tail = [END; 64];
    let mut last = [[END; 2]; 64];
    let mut next = [END; 512];
    let mut out = Vec::with_capacity(word.len());
    for offset in 0..n {
        let i = if reverse { n - 1 - offset } else { offset };
        let gate = &word[i * 17..][..17];
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
        if gate[0] != b'C' {
            if tail[a] == END {
                head[a] = i as u16;
            } else {
                next[tail[a] as usize] = i as u16;
            }
            tail[a] = i as u16;
            last[a][usize::from(gate[0] != b'Z')] = i as u16;
            continue;
        }
        let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
        for (q, conflict) in [(a, 1), (b, 0)] {
            let stop = last[q][conflict];
            if stop == END {
                continue;
            }
            loop {
                let j = head[q];
                let start = j as usize * 17;
                out.extend_from_slice(&word[start..start + 17]);
                head[q] = next[j as usize];
                if j == stop {
                    break;
                }
            }
            last[q][conflict] = END;
            if head[q] == END {
                tail[q] = END;
                last[q] = [END; 2];
            }
        }
        out.extend_from_slice(gate);
    }
    for &first in &head[..width] {
        let mut j = first;
        while j != END {
            let start = j as usize * 17;
            out.extend_from_slice(&word[start..start + 17]);
            j = next[j as usize];
        }
    }
    if reverse {
        reverse_gates(&mut out);
    }
    out
}

/// Slide local pulses through physical SWAPs. Track pending pulses by
/// physical slot, exchanging the two lists at a complete SWAP. A partial
/// triple or any intervening operation on either endpoint is a barrier.
fn cross_swaps(input: &[u8], width: usize, reverse: bool) -> Option<Vec<u8>> {
    let n = input.len() / 17;
    let at = |i: usize| {
        let pos = if reverse { n - 1 - i } else { i };
        &input[pos * 17..pos * 17 + 17]
    };
    let read = |g: &[u8]| u32::from_le_bytes(g[1..5].try_into().unwrap()) as usize;
    // A pulse can move only across an uninterrupted CX triple. Check
    // before allocating the per-wire queues or copying any input.
    if !(2..n).any(|i| {
        let g = at(i);
        g[0] == b'C'
            && at(i - 1)[0] == b'C'
            && at(i - 2)[..9] == g[..9]
            && at(i - 1)[1..5] == g[5..9]
            && at(i - 1)[5..9] == g[1..5]
    }) {
        return None;
    }
    let mut pending = vec![Vec::<usize>::new(); width];
    let mut out = Vec::with_capacity(input.len());
    let flush = |out: &mut Vec<u8>, q: usize, list: &mut Vec<usize>| {
        for index in list.drain(..) {
            let g = at(index);
            push(
                out,
                g[0],
                q,
                0,
                f64::from_le_bytes(g[9..17].try_into().unwrap()),
            );
        }
    };
    let mut i = 0;
    let mut changed = false;
    while i < n {
        let g = at(i);
        let a = read(g);
        if g[0] != b'C' {
            pending[a].push(i);
            i += 1;
            continue;
        }
        let b = read(&g[4..]);
        if i + 2 < n
            && at(i + 1)[0] == b'C'
            && read(at(i + 1)) == b
            && read(&at(i + 1)[4..]) == a
            && at(i + 2)[..9] == g[..9]
        {
            changed |= !pending[a].is_empty() || !pending[b].is_empty();
            pending.swap(a, b);
            for j in i..i + 3 {
                out.extend_from_slice(at(j));
            }
            i += 3;
        } else {
            flush(&mut out, a, &mut pending[a]);
            flush(&mut out, b, &mut pending[b]);
            out.extend_from_slice(g);
            i += 1;
        }
    }
    if !changed {
        return None;
    }
    for (q, list) in pending.iter_mut().enumerate() {
        flush(&mut out, q, list);
    }
    if reverse {
        reverse_gates(&mut out);
    }
    Some(out)
}

// Rows of the forward binary map identify input Z strings. Rows of the
// inverse transpose identify input X strings, so SX and X use the same
// update with reversed CX direction. No angles are rounded or merged.
#[derive(Clone, Copy)]
struct Frames {
    z: usize,
    x: usize,
}
impl Frames {
    fn new() -> Self {
        Self {
            z: IDENTITY,
            x: IDENTITY,
        }
    }
    fn cx(&mut self, a: usize, b: usize) {
        self.z = apply_cx(self.z, a, b);
        self.x = apply_cx(self.x, b, a);
    }
    fn mask(self, tag: u8, q: usize) -> usize {
        ((if tag == b'Z' { self.z } else { self.x }) >> (4 * q)) & 15
    }
}

// Replay an exact shortest path from linear_table. Each local gate has
// to see its original Pauli string in the input frame. Keep pulse order
// even when the two strings commute. A failed match discards this path.
fn replay_window(
    input: &[u8],
    slots: &[usize],
    mut state: usize,
    pulses: &[(usize, usize)],
    out: &mut Vec<u8>,
) -> bool {
    let table = linear_table(slots.len());
    let mut edges = [0u8; 16];
    let mut count = 0;
    while state != IDENTITY {
        let edge = table[state].1;
        edges[count] = edge;
        count += 1;
        state = apply_cx(state, usize::from(edge / 4), usize::from(edge % 4));
    }
    let mut frame = Frames::new();
    let mut pending = pulses.iter().peekable();
    loop {
        while let Some(&&(index, mask)) = pending.peek() {
            let gate = &input[17 * index..17 * (index + 1)];
            let Some(q) = (0..slots.len()).find(|&q| frame.mask(gate[0], q) == mask) else {
                break;
            };
            push(
                out,
                gate[0],
                slots[q],
                0,
                f64::from_le_bytes(gate[9..17].try_into().unwrap()),
            );
            pending.next();
        }
        if count == 0 {
            return pending.peek().is_none();
        }
        count -= 1;
        let edge = edges[count];
        let (a, b) = (usize::from(edge / 4), usize::from(edge % 4));
        push(out, b'C', slots[a], slots[b], 0.);
        frame.cx(a, b);
    }
}

// A shortest binary circuit need not expose the masks required by the
// local gates. Walk other shortest predecessors backwards from the final
// frames. Consume pulses from the end, placing each as late as possible.
// Unwinding a successful search emits gates in forward order.
struct WindowSearch<'a> {
    input: &'a [u8],
    slots: &'a [usize],
    table: &'static [(u8, u8)],
    remaining: usize,
}

impl WindowSearch<'_> {
    fn visit(
        &mut self,
        budget: u8,
        frame: Frames,
        mut pulses: &[(usize, usize)],
        out: &mut Vec<u8>,
    ) -> bool {
        if self.remaining == 0 {
            return false;
        }
        self.remaining -= 1;
        // Only write gates while unwinding a successful branch. Failed
        // predecessors consume the same visit budget but no output space.
        let pending = pulses;
        while let Some((&(index, mask), rest)) = pulses.split_last() {
            if self.wire(frame, index, mask).is_none() {
                break;
            }
            pulses = rest;
        }
        if frame.z != IDENTITY || !pulses.is_empty() {
            if budget == 0 {
                return false;
            }
            let mut found = None;
            'edges: for q in 1..self.slots.len() {
                for (a, b) in [(q - 1, q), (q, q - 1)] {
                    let mut prev = frame;
                    prev.cx(a, b);
                    if self.table[prev.z].0 >= budget {
                        continue;
                    }
                    if self.visit(budget - 1, prev, pulses, out) {
                        found = Some((a, b));
                        break 'edges;
                    }
                    if self.remaining == 0 {
                        return false;
                    }
                }
            }
            let Some((a, b)) = found else {
                return false;
            };
            push(out, b'C', self.slots[a], self.slots[b], 0.);
        }
        for &(index, mask) in &pending[pulses.len()..] {
            let g = &self.input[17 * index..][..17];
            let q = self.wire(frame, index, mask).unwrap();
            push(
                out,
                g[0],
                self.slots[q],
                0,
                f64::from_le_bytes(g[9..].try_into().unwrap()),
            );
        }
        true
    }

    fn wire(&self, frame: Frames, index: usize, mask: usize) -> Option<usize> {
        let tag = self.input[17 * index];
        (0..self.slots.len()).find(|&q| frame.mask(tag, q) == mask)
    }
}

// A failed bounded walk depends on the relative path, final binary
// transform and ordered Pauli masks. Physical IDs and rotation angles
// affect emitted bytes only. Keep no pulse values or input references.
fn failed_walk_key(
    input: &[u8],
    pulses: &[(usize, usize)],
    span: usize,
    transform: usize,
    detour: bool,
) -> u128 {
    // The leading bit preserves length. Each of at most 15 pulses uses
    // one axis bit and four mask bits. X and SX have the same axis.
    let mut key =
        (1u128 << 20) | ((span as u128) << 17) | (u128::from(detour) << 16) | transform as u128;
    for &(i, mask) in pulses {
        key = (key << 5) | (u128::from(input[17 * i] == b'Z') << 4) | mask as u128;
    }
    key
}

thread_local! {
    static FAILED_WALKS: std::cell::RefCell<[u128; 512]> =
        const { std::cell::RefCell::new([0; 512]) };
}

// Only inspect contiguous windows on a physical path. Always start and
// end at a CX. Shrinking a window does not change either endpoint map.
fn parity_windows(
    input: &[u8],
    path: &[usize],
    alternate: bool,
    missed: &mut bool,
) -> Option<Vec<u8>> {
    let mut rank = [0usize; 8];
    for (i, &q) in path.iter().enumerate() {
        rank[q] = i;
    }
    let n = input.len() / 17;
    let mut out = Vec::new();
    let mut trial = Vec::new();
    let mut start = 0;
    let mut copied = 0;
    while start < n {
        if input[17 * start] != b'C' {
            start += 1;
            continue;
        }
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        let mut frame = Frames::new();
        let mut pulses = [(0usize, 0usize); 16];
        let mut used = 0;
        let mut saved = 0;
        let mut end = start + 1;
        for j in start..n.min(start + 16) {
            let g = &input[17 * j..17 * (j + 1)];
            let a = rank[u32::from_le_bytes(g[1..5].try_into().unwrap()) as usize];
            let b = if g[0] == b'C' {
                rank[u32::from_le_bytes(g[5..9].try_into().unwrap()) as usize]
            } else {
                a
            };
            let left = lo.min(a).min(b);
            hi = hi.max(a).max(b);
            if hi - left >= 4 {
                break;
            }
            if left < lo && j > start {
                let shift = lo - left;
                for m in [&mut frame.z, &mut frame.x] {
                    *m = IDENTITY ^ (((*m ^ IDENTITY) << (5 * shift)) & 0xffff);
                }
                for (_, mask) in &mut pulses[..used] {
                    *mask <<= shift;
                }
            }
            lo = left;
            if g[0] != b'C' {
                pulses[used] = (j, frame.mask(g[0], a - lo));
                used += 1;
                continue;
            }
            frame.cx(a - lo, b - lo);
            let span = hi - lo + 1;
            let len = linear_table(span)[frame.z].0 as usize;
            if len + used + saved >= j - start + 1 {
                continue;
            }
            trial.clear();
            let valid = replay_window(input, &path[lo..=hi], frame.z, &pulses[..used], &mut trial);
            if !valid {
                // Two extra CXs can expose an otherwise unavailable
                // parity. Only try this when there is still a strict saving.
                let detour = len + 2 + used + saved < j - start + 1;
                if !detour && (span < 3 || len < 2) {
                    continue;
                }
                *missed = true;
                if !alternate {
                    continue;
                }
                let key = failed_walk_key(input, &pulses[..used], span, frame.z, detour);
                let bits = (key ^ (key >> 64)) as u64;
                let slot = (bits.wrapping_mul(0x9e3779b97f4a7c15) >> 55) as usize;
                if FAILED_WALKS.with_borrow(|cache| cache[slot] == key) {
                    continue;
                }
                trial.clear();
                let mut search = WindowSearch {
                    input,
                    slots: &path[lo..=hi],
                    table: linear_table(span),
                    remaining: 32,
                };
                if !search.visit(len as u8, frame, &pulses[..used], &mut trial) {
                    trial.clear();
                    search.remaining = 32;
                    if !detour || !search.visit(len as u8 + 2, frame, &pulses[..used], &mut trial) {
                        FAILED_WALKS.with_borrow_mut(|cache| cache[slot] = key);
                        continue;
                    }
                }
            }
            if saved == 0 {
                out.extend_from_slice(&input[17 * copied..17 * start]);
            } else {
                out.truncate(out.len() - 17 * (end - start - saved));
            }
            out.extend_from_slice(&trial);
            end = j + 1;
            copied = end;
            saved = end - start - trial.len() / 17;
        }
        start = end;
    }
    if copied == 0 {
        return None;
    }
    out.extend_from_slice(&input[17 * copied..]);
    Some(out)
}

// Restrict a path to a local linear synthesis problem. Disjoint gates
// commute with the entire projection. A CX crossing its boundary ends
// the projection, even if neither endpoint has a pending pulse.
fn project_path(word: &[u8], slots: &[usize], local: &mut Vec<u8>) -> Option<Vec<u8>> {
    local.clear();
    let mask = slots.iter().fold(0usize, |m, &q| m | (1 << q));
    let mut out = Vec::new();
    let mut copied = 0;
    let mut start = 0;
    let mut count = 0;
    let inside = |gate: &[u8]| {
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap());
        let b = if gate[0] == b'C' {
            u32::from_le_bytes(gate[5..9].try_into().unwrap())
        } else {
            a
        };
        (mask & (1 << a) != 0, mask & (1 << b) != 0)
    };
    for end in (0..=word.len()).step_by(17) {
        if end < word.len() {
            let gate = &word[end..end + 17];
            match inside(gate) {
                (false, false) => continue,
                (true, true) => {
                    count += usize::from(gate[0] == b'C');
                    local.extend_from_slice(gate);
                    continue;
                }
                _ => (),
            }
        }
        if count >= 3 {
            if let Some(short) = parity_windows(local, slots, true, &mut false) {
                out.extend_from_slice(&word[copied..start]);
                for gate in word[start..end].chunks_exact(17) {
                    if !inside(gate).0 {
                        out.extend_from_slice(gate);
                    }
                }
                out.extend_from_slice(&short);
                copied = end;
            }
        }
        start = end + 17;
        local.clear();
        count = 0;
    }
    if copied == 0 {
        return None;
    }
    out.extend_from_slice(&word[copied..]);
    Some(out)
}

/// Recheck the final schedule after placement and scalar-aware retries.
#[pyfunction]
pub(crate) fn compact_path_windows(
    target: &DeviceTopology,
    word: &[u8],
    repair: bool,
) -> PyResult<Option<Vec<u8>>> {
    use crate::final_schedule::{bidirectional_schedule, emitted_cost};
    let width = target.0.graph.len();
    if !(4..=8).contains(&width) || word.len() > 512 * 17 {
        return Ok(None);
    }
    let Some(path) = window_path(&target.0) else {
        return Ok(None);
    };
    let Some(mut best) = emitted_cost(word, width, repair) else {
        return Ok(None);
    };
    if best.0 < 3 {
        return Ok(None);
    }
    let mut winner: Option<Vec<u8>> = None;
    let mut local = Vec::with_capacity(word.len());
    // Try the widest proper subpaths first, then the other window size.
    let (first, second) = if width == 4 { (3, 4) } else { (4, 3) };
    for slots in path.windows(first).chain(path.windows(second)) {
        let current = winner.as_deref().unwrap_or(word);
        let Some(short) = project_path(current, slots, &mut local) else {
            continue;
        };
        let candidate = bidirectional_schedule(&short, width, repair)?.unwrap_or(short);
        if let Some(key) = emitted_cost(&candidate, width, repair) {
            if key < best && key.1 <= best.1 && key.2 <= best.2 {
                best = key;
                winner = Some(candidate);
            }
        }
    }
    Ok(winner)
}

// Extra edges in rings and grids do not invalidate a linear rewrite.
// Use a spanning path for output gates only. Input CXs can connect any
// two slots in the window. Limit the path search to the small targets
// accepted by compact_swaps, and remember unsuccessful searches too.
pub(super) fn window_path(target: &Topology) -> Option<&[usize]> {
    fn extend(graph: &[Vec<usize>], path: &mut Vec<usize>, last: usize, used: u16) -> bool {
        path.push(last);
        let used = used | (1 << last);
        if path.len() == graph.len()
            || graph[last]
                .iter()
                .any(|&q| used & (1 << q) == 0 && extend(graph, path, q, used))
        {
            return true;
        }
        path.pop();
        false
    }
    if let Some(path) = &target.path {
        return Some(path);
    }
    let graph = &target.graph;
    if !(3..=8).contains(&graph.len()) {
        return None;
    }
    target
        .window_path
        .get_or_init(|| {
            let mut path = Vec::with_capacity(graph.len());
            (0..graph.len())
                .any(|q| extend(graph, &mut path, q, 0))
                .then_some(path)
        })
        .as_deref()
}

// A ring has a legal edge across the ends of the chosen path.
// Move the cut to a less used edge so interactions across the original
// cut fit into local windows. Only rotate a verified cycle.
fn rotated_path<'a>(
    path: &[usize],
    graph: &[Vec<usize>],
    word: &[u8],
    scratch: &'a mut [usize; 8],
) -> Option<&'a [usize]> {
    let n = path.len();
    if !graph[path[0]].contains(&path[n - 1]) {
        return None;
    }
    let mut rank = [0usize; 8];
    let mut counts = [0usize; 8];
    for (i, &q) in path.iter().enumerate() {
        rank[q] = i;
    }
    for gate in word.chunks_exact(17).filter(|g| g[0] == b'C') {
        let a = rank[u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize];
        let b = rank[u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize];
        if a.abs_diff(b) == n - 1 {
            counts[0] += 1;
        } else if a.abs_diff(b) == 1 {
            counts[a.max(b)] += 1;
        }
    }
    if counts[0] == 0 {
        return None;
    }
    let cut = (1..n).min_by_key(|&i| (counts[i], i.abs_diff(n / 2)))?;
    scratch[..n].copy_from_slice(path);
    scratch[..n].rotate_left(cut);
    Some(&scratch[..n])
}

/// Run only on the selected word. A direction is accepted only after
/// cancellation, exact linear resynthesis and depth-aware scheduling.
#[pyfunction]
pub(crate) fn compact_swaps(
    target: &DeviceTopology,
    word: &[u8],
    extra: usize,
) -> PyResult<Option<Vec<u8>>> {
    let width = target.0.graph.len();
    if !(3..=8).contains(&width) || word.len() > 512 * 17 || word.len() < 4 * 17 {
        return Ok(None);
    }
    let best = packed_cost(word, width, Some(extra))?;
    if best.0 < 4 {
        return Ok(None);
    }
    for gate in word.chunks_exact(17) {
        if !matches!(gate[0], b'C' | b'Z' | b'S' | b'X') {
            return Ok(None);
        }
        if gate[0] == b'C' {
            let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
            let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
            if !target.0.graph[a].contains(&b) {
                return Ok(None);
            }
        }
    }
    // A path completely determines adjacency and rewrite order on
    // a line. Other graphs may have extra edges on the same path.
    let path = target.0.path.as_deref();
    if path.is_none() || word.len() > 128 * 17 {
        return compress_validated_swaps(target, word, extra, best);
    }
    thread_local! {
        static LINES: std::cell::RefCell<std::collections::VecDeque<ScheduleEntry>> =
            const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
    }
    LINES.with_borrow_mut(|entries| {
        cached_schedule(entries, 16, word, width, path, extra, || {
            compress_validated_swaps(target, word, extra, best)
        })
    })
}

fn compress_validated_swaps(
    target: &DeviceTopology,
    word: &[u8],
    extra: usize,
    mut best: (usize, usize, usize),
) -> PyResult<Option<Vec<u8>>> {
    let width = target.0.graph.len();
    let mut winner = None;
    let mut exposures = [None, None];
    for reverse in [false, true] {
        let exposed = exposures[reverse as usize].insert(expose_linear_runs(word, width, reverse));
        let Some(mut candidate) = cross_swaps(exposed, width, reverse) else {
            continue;
        };
        cancel_cx(&mut candidate, width);
        if let Some(path) = &target.0.path {
            if let Some(short) = linear_windows(&candidate, path) {
                candidate = short;
            }
        }
        if let Some(short) = crate::commutative_cancellation::cancel_packed_cx(width, &candidate)? {
            candidate = short;
        }
        if let Some(short) = compact_schedule(target, &candidate, extra)? {
            candidate = short;
        }
        let score = packed_cost(&candidate, width, Some(extra))?;
        if score < best && score.1 <= best.1 && score.2 <= best.2 {
            best = score;
            winner = Some(candidate);
        }
    }
    if let Some(path) = window_path(&target.0) {
        let mut missed = false;
        let mut rotated = [0; 8];
        let other = rotated_path(path, &target.0.graph, word, &mut rotated);
        // Preserve the incumbent before expanding the search budget.
        for (pass, selected_path) in [Some(path), Some(path), other].into_iter().enumerate() {
            let Some(path) = selected_path else {
                continue;
            };
            if pass == 1 && !missed {
                continue;
            }
            let alternate = pass != 0;
            for reverse in [false, true] {
                let updated;
                let exposed = if let Some(selected) = &winner {
                    updated = expose_linear_runs(selected, width, reverse);
                    &updated
                } else {
                    exposures[reverse as usize].as_ref().unwrap()
                };
                let Some(mut candidate) = parity_windows(exposed, path, alternate, &mut missed)
                else {
                    continue;
                };
                cancel_cx(&mut candidate, width);
                if let Some(short) = compact_schedule(target, &candidate, extra)? {
                    candidate = short;
                }
                let score = packed_cost(&candidate, width, Some(extra))?;
                if score < best && score.1 <= best.1 && score.2 <= best.2 {
                    best = score;
                    winner = Some(candidate);
                }
            }
        }
    }
    // CX resynthesis can bring pulses of the same axis together.
    // Reuse exact SX/X arithmetic and phase-preserving RZ addition.
    if let Some(selected) = &winner {
        let mut candidate = shift_z(&shift_x(selected, width, false), width, false);
        cancel_cx(&mut candidate, width);
        if candidate.len() < selected.len() {
            if let Some(short) = compact_schedule(target, &candidate, extra)? {
                candidate = short;
            }
            let score = packed_cost(&candidate, width, Some(extra))?;
            if score < best && score.1 <= best.1 && score.2 <= best.2 {
                winner = Some(candidate);
            }
        }
    }
    Ok(winner)
}

// Adapted from Qiskit 2.6.2, crates/transpiler/src/passes/two_qubit_peephole.rs.
// (C) Copyright IBM 2024. Licensed under Apache-2.0.
// See tools/reference/native_pipeline/vendor/qiskit/LICENSE.txt.
// Modified for packed physical pulses, disjoint block membership, strict
// CX savings, and a full complex phase witness after translating back to CX.
// Shared by placement variants on the same worker thread. Include every
// packed pulse (including the exact angle bits) and ordered pair. A miss
// in synthesis is also deterministic and worth keeping.
type PairCache = std::collections::HashMap<(usize, [usize; 2], Vec<u8>), Option<(Vec<u8>, f64)>>;

// Device pulses have known determinants. In the magic basis the
// spin-flip trace divided by sqrt(det U) is real for a circuit with
// at most two CXs. For zero or one CX its magnitude is 4 or 0.
// Evaluate the same trace directly in the computational basis.
// A wide guard leaves near-boundary cases to the existing Weyl test.
fn irreducible_pulse_trace(
    u: &crate::unitary_synthesis::Matrix4,
    count: usize,
    negative_det: bool,
) -> bool {
    let mut t = num_complex::Complex64::ZERO;
    for r in 0..2 {
        for c in 0..4 {
            let term = u[r][c] * u[3 - r][3 - c];
            if (r ^ c) == 0 || (r ^ c) == 3 {
                t += term;
            } else {
                t -= term;
            }
        }
    }
    // Only half the trace was accumulated. Each embedded SX and CX
    // has determinant -1, while X and RZ have determinant +1.
    let (real, imag) = if negative_det {
        (t.im, t.re)
    } else {
        (t.re, t.im)
    };
    const GUARD: f64 = 1e-8;
    imag.abs() > GUARD || (count == 2 && real.abs() > GUARD && (real.abs() - 2.).abs() > GUARD)
}

// A third CX on the same uninterrupted pair is necessary for the
// extra search. Ignore spectators, but break the run on either endpoint.
fn has_cx_triple(word: &[u8]) -> bool {
    let mut partner = [usize::MAX; 6];
    let mut count = [0; 6];
    for gate in word.chunks_exact(17).filter(|g| g[0] == b'C') {
        let (a, b) = (gate[1] as usize, gate[5] as usize);
        let n = if partner[a] == b && partner[b] == a {
            count[a] + 1
        } else {
            1
        };
        if n == 3 {
            return true;
        }
        partner[a] = b;
        partner[b] = a;
        count[a] = n;
        count[b] = n;
    }
    false
}

// Each wire has three local layers separated by the same two CXs.
// Propagate X on the control and Z on the target to both outputs.
// The product witness recovers the scalar, including Pauli signs.
type Layers = [LocalRun; 3];

fn frame_layers(
    base: &Layers,
    control: bool,
    mask: u8,
    cache: &mut RunCache,
    scratch: &mut LocalRun,
    framed: &mut Layers,
) {
    for i in 0..3 {
        scratch.clear();
        if i > 0 {
            let after = mask >> (2 * (i - 1));
            if after & 1 != 0 {
                scratch.push((b'X', 0.));
            }
            if after & 2 != 0 {
                scratch.push((b'Z', PI));
            }
        }
        scratch.extend_from_slice(&base[i]);
        if i < 2 {
            let before = mask >> (2 * i);
            if control && before & 1 != 0 {
                scratch.push((b'X', 0.));
            } else if !control && before & 2 != 0 {
                scratch.push((b'Z', PI));
            }
        }
        framed[i].clear();
        framed[i].extend_from_slice(cache.fold_local(scratch));
    }
}

// Fuse shift_x and shift_z on one wire. X quarter turns may cross a
// CX only on its target, and Z rotations only on its control. All
// angles here come from bounded local recipes and inserted Paulis.
fn shift_layers(
    layers: &Layers,
    control: bool,
    reverse: bool,
    cache: &mut RunCache,
    scratch: &mut LocalRun,
    output: &mut Layers,
) {
    let mut x = 0u8;
    let mut z = 0.;
    for step in 0..3 {
        let i = if reverse { 2 - step } else { step };
        let run = &layers[i];
        scratch.clear();
        for j in 0..=run.len() {
            let end = j == run.len();
            let mut angle = 0.;
            if !end {
                let (tag, t) = run[if reverse { run.len() - 1 - j } else { j }];
                if tag != b'Z' {
                    x = (x + if tag == b'S' { 1 } else { 2 }) % 4;
                    continue;
                }
                angle = t;
            }
            if x != 0 && (!end || control || step == 2) {
                if z != 0. {
                    scratch.push((b'Z', z));
                    z = 0.;
                }
                if x & 1 != 0 {
                    scratch.push((b'S', 0.));
                }
                if x & 2 != 0 {
                    scratch.push((b'X', 0.));
                }
                x = 0;
            }
            z += angle;
        }
        if z != 0. && (!control || step == 2) {
            scratch.push((b'Z', z));
            z = 0.;
        }
        if reverse {
            scratch.reverse();
        }
        output[i].clear();
        output[i].extend_from_slice(cache.fold_local(scratch));
    }
}

fn emit_layers(best: &mut Vec<u8>, shifted: &[Layers; 2], a: usize, b: usize) {
    // Match fold_pulses: flush in CX order, then physical order.
    best.clear();
    for i in 0..3 {
        let order = if i == 2 && b < a { [1, 0] } else { [0, 1] };
        for q in order {
            for &(tag, theta) in &shifted[q][i] {
                push(best, tag, [a, b][q], 0, theta);
            }
        }
        if i < 2 {
            push(best, b'C', a, b, 0.);
        }
    }
}

fn search_frames(raw: &[u8], best: &mut Vec<u8>) {
    let cx = raw.chunks_exact(17).find(|g| g[0] == b'C').unwrap();
    let (a, b) = (cx[1] as usize, cx[5] as usize);
    let mut base: [Layers; 2] = Default::default();
    let mut layer = 0;
    for g in raw.chunks_exact(17) {
        if g[0] == b'C' {
            debug_assert_eq!(g, cx);
            layer += 1;
        } else {
            let theta = f64::from_le_bytes(g[9..17].try_into().unwrap());
            base[usize::from(g[1] as usize == b)][layer].push((g[0], theta));
        }
    }
    let mut scratch = Vec::with_capacity(16);
    let mut framed: [Layers; 2] = Default::default();
    let mut shifted: [Layers; 2] = Default::default();
    RUNS.with_borrow_mut(|cache| {
        for mask in 1..16 {
            for q in 0..2 {
                frame_layers(&base[q], q == 0, mask, cache, &mut scratch, &mut framed[q]);
            }
            for reverse in [false, true] {
                for q in 0..2 {
                    shift_layers(
                        &framed[q],
                        q == 0,
                        reverse,
                        cache,
                        &mut scratch,
                        &mut shifted[q],
                    );
                }
                let size = 2 + shifted.iter().flatten().map(Vec::len).sum::<usize>();
                if size * 17 >= best.len() {
                    continue;
                }
                emit_layers(best, &shifted, a, b);
            }
        }
    });
}

fn compact_product(
    matrix: crate::unitary_synthesis::Matrix4,
    pair: [usize; 2],
    width: usize,
    count: usize,
) -> Option<Vec<u8>> {
    let (gates, phase) = crate::unitary_synthesis::synthesize(matrix)?;
    let n = gates
        .iter()
        .filter(|g| g.0 == crate::static_pipeline::CZ)
        .count();
    if n >= count {
        return None;
    }
    let mut best = None;
    for reverse in [false, true] {
        let (ops, _) = lower_product(&gates, phase, pair, reverse)?;
        let (raw, _) = lower_order(
            ops.iter()
                .enumerate()
                .map(|(i, op)| (Some(i), op.1.as_slice())),
            &ops,
        );
        for direction in [false, true] {
            let shifted = shift_z(&shift_x(&raw, width, direction), width, direction);
            let (short, _) = fold_pulses(&shifted, width);
            if best
                .as_ref()
                .is_none_or(|g: &Vec<u8>| short.len() < g.len())
            {
                best = Some(short);
            }
        }
        if n == 2 {
            search_frames(&raw, best.as_mut()?);
        }
    }
    best
}

fn resynthesize_pairs(
    word: &[u8],
    width: usize,
    cache: Option<&mut PairCache>,
) -> Option<(Vec<u8>, f64)> {
    rewrite_pairs(word, width, cache, false)
}

fn rewrite_pairs(
    word: &[u8],
    width: usize,
    mut cache: Option<&mut PairCache>,
    compact: bool,
) -> Option<(Vec<u8>, f64)> {
    use crate::device_pulses::Pulse::{Cx, Rz, Sx, X};
    use crate::static_pipeline::{CZ, RX};
    use crate::two_qubit_blocks::{device_product, pulse_witness};
    use num_complex::Complex64 as C;
    let decode = |g: &[u8]| {
        let q = u32::from_le_bytes(g[1..5].try_into().unwrap()) as usize;
        match g[0] {
            b'C' => Cx(q, u32::from_le_bytes(g[5..9].try_into().unwrap()) as usize),
            b'Z' => Rz(q, f64::from_le_bytes(g[9..17].try_into().unwrap())),
            b'S' => Sx(q),
            b'X' => X(q),
            _ => unreachable!(),
        }
    };
    let factor = |pulse| {
        let (q, local) = match pulse {
            Cx(a, b) => return (vec![a, b], None),
            Rz(q, t) => (q, pulse_matrix(b'Z', t)),
            Sx(q) => {
                let a = C::new(0.5, 0.5);
                (q, (a, a.conj(), a.conj(), a))
            }
            X(q) => (q, (C::ZERO, C::ONE, C::ONE, C::ZERO)),
        };
        (vec![q], Some([[local.0, local.1], [local.2, local.3]]))
    };
    let pulses: Vec<_> = word.chunks_exact(17).map(decode).collect();
    let mut replacements = Vec::new();
    let mut removed = vec![false; pulses.len()];
    let mut phase = 0.;
    for (pair, members) in crate::device_pulses::collect(&pulses, 24) {
        let count = members
            .iter()
            .filter(|&&i| matches!(pulses[i], Cx(..)))
            .count();
        if (compact && count < 3) || count < 2 || (count <= 3 && members.len() == count) {
            continue;
        }
        // Local gates outside an uninterrupted alternating CX run do
        // not change its entangling class. Two opposite CXs require
        // two CXs and a three-CX SWAP requires three.
        if count <= 3 {
            let mut core = members
                .iter()
                .skip_while(|&&i| !matches!(pulses[i], Cx(..)));
            let mut last = None;
            if (0..count).all(|_| match core.next().map(|&i| pulses[i]) {
                Some(Cx(a, _)) if last != Some(a) => {
                    last = Some(a);
                    true
                }
                _ => false,
            }) {
                continue;
            }
        }
        let synthesize = || {
            let matrix = device_product(pair, members.iter().map(|&i| pulses[i]));
            if count <= 3 {
                let negative = members
                    .iter()
                    .filter(|&&i| matches!(pulses[i], Cx(..) | Sx(_)))
                    .count()
                    % 2
                    != 0;
                if irreducible_pulse_trace(&matrix, count, negative)
                    || crate::unitary_synthesis::cannot_reduce_cx(matrix, count)
                {
                    return None;
                }
            }
            let short = if compact {
                compact_product(matrix, pair, width, count)?
            } else {
                let Some((gates, _)) = crate::unitary_synthesis::synthesize(matrix) else {
                    return None;
                };
                if gates.iter().filter(|g| g.0 == CZ).count() >= count {
                    return None;
                }
                // Reuse the device lowering. CZ = H(target) CX H(target).
                // Recover the entire scalar from the final word, including H and SX.
                let mut ops = Vec::new();
                for (tag, q, _, t) in gates {
                    if tag == CZ {
                        ops.push(("h".into(), vec![pair[1]], vec![]));
                        ops.push(("cx".into(), pair.to_vec(), vec![]));
                        ops.push(("h".into(), vec![pair[1]], vec![]));
                    } else {
                        let name = if tag == RX { "rx" } else { "rz" };
                        ops.push((name.into(), vec![pair[q]], vec![t]));
                    }
                }
                let (raw, _) = lower_order(
                    ops.iter()
                        .enumerate()
                        .map(|(i, op)| (Some(i), op.1.as_slice())),
                    &ops,
                );
                let (short, _) = fold_pulses(&raw, width);
                short
            };
            if !compact && short.len() > 17 * members.len() {
                return None;
            }
            let check = short.chunks_exact(17).map(decode).map(factor).collect();
            let Some((scalar, error)) = pulse_witness(matrix, pair, check, false) else {
                return None;
            };
            if error > 1e-13 || (scalar.norm() - 1.).abs() > 1e-13 {
                return None;
            }
            Some((short, scalar.arg()))
        };
        let result = if let Some(table) = cache.as_deref_mut() {
            let mut bytes = Vec::with_capacity(17 * members.len());
            for &i in &members {
                bytes.extend_from_slice(&word[17 * i..17 * i + 17]);
            }
            // Each input and accepted output is at most 24 packed gates.
            if table.len() >= 128 {
                table.clear();
            }
            table
                .entry((width, pair, bytes))
                .or_insert_with(synthesize)
                .clone()
        } else {
            synthesize()
        };
        let Some((short, adjustment)) = result else {
            continue;
        };
        phase += adjustment;
        replacements.push((members[0], short));
        for i in members {
            removed[i] = true;
        }
    }
    if replacements.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(word.len());
    let mut next = replacements.into_iter().peekable();
    for (i, gate) in word.chunks_exact(17).enumerate() {
        if let Some((_, short)) = next.next_if(|entry| entry.0 == i) {
            out.extend_from_slice(&short);
        } else if !removed[i] {
            out.extend_from_slice(gate);
        }
    }
    Some((out, phase))
}

// Adapted from optimize_with_synthesis in tools/reference/native_pipeline/src/pipeline.rs
// for level-two, restored, static RZ/SX/X/CX words. There are no control-flow
// blocks or idle-wire declarations in this representation. All outputs stay
// in basis. A full turn of RZ is a scalar, not an identity in this IR.
#[pyfunction]
pub(crate) fn optimize_level_two(
    target: &DeviceTopology,
    word: &[u8],
    angle: f64,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    let width = target.0.graph.len();
    if width > 8 || word.len() > 512 * 17 || word.is_empty() || !angle.is_finite() {
        return Ok(None);
    }
    let extra = |phase: f64| {
        if phase % std::f64::consts::TAU == 0. {
            0
        } else {
            2
        }
    };
    let mut best = packed_cost(word, width, Some(extra(angle)))?;
    for gate in word.chunks_exact(17) {
        match gate[0] {
            b'C' => {
                let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
                let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
                if a == b || !target.0.graph[a].contains(&b) {
                    return Ok(None);
                }
            }
            b'Z' => {
                let t = f64::from_le_bytes(gate[9..17].try_into().unwrap());
                if !t.is_finite() || t.abs() > 1e4 {
                    return Ok(None);
                }
            }
            b'S' | b'X' => (),
            _ => return Ok(None),
        }
    }
    let mut winner = None;
    // Only pure block synthesis runs inside this borrow. Each route
    // still validates its edges and computes its own schedule and phase.
    thread_local! {
        static PAIRS: std::cell::RefCell<PairCache> = std::cell::RefCell::default();
    }
    let (mut current, adjustment) = PAIRS
        .with_borrow_mut(|cache| resynthesize_pairs(word, width, Some(cache)))
        .unwrap_or_else(|| (word.to_vec(), 0.));
    let mut phase = angle + adjustment;
    let mut point = (best.1, best.2);
    // The cap is a defensive limit on optional work. A round which changes
    // only the placement of pulses may improve depth without changing size.
    for _ in 0..8 {
        let (local, delta) = fold_pulses(&current, width);
        phase += delta;
        current = shift_z(&shift_x(&local, width, false), width, false);
        if let Some(short) = crate::commutative_cancellation::cancel_packed_cx(width, &current)? {
            current = short;
        }
        let repair = extra(phase);
        let score = packed_cost(&current, width, Some(repair))?;
        let next = (score.1, score.2);
        if score.0 <= best.0 && score.2 <= best.2 {
            let scheduled = compact_schedule(target, &current, repair)?;
            let key = match &scheduled {
                Some(short) => packed_cost(short, width, Some(repair))?,
                None => score,
            };
            if key < best && key.1 <= best.1 && key.2 <= best.2 {
                best = key;
                winner = Some((scheduled.unwrap_or_else(|| current.clone()), phase));
            }
        }
        if next == point || current.is_empty() {
            break;
        }
        point = next;
    }
    Ok(winner)
}

// Reverse a physical CX by conjugating both wires with H. In this
// basis RZ(pi/2) SX RZ(pi/2) = exp(-i*pi/4) H, so the four local
// recipes together contribute a minus sign.
fn reverse_cx_basis(word: &[u8], i: usize, width: usize) -> (Vec<u8>, f64) {
    let gate = &word[i * 17..][..17];
    let (a, b) = (gate[1] as usize, gate[5] as usize);
    let mut trial = Vec::with_capacity(word.len() + 12 * 17);
    trial.extend_from_slice(&word[..i * 17]);
    for side in 0..2 {
        if side == 1 {
            push(&mut trial, b'C', b, a, 0.);
        }
        for q in [a, b] {
            push(&mut trial, b'Z', q, 0, FRAC_PI_2);
            push(&mut trial, b'S', q, 0, 0.);
            push(&mut trial, b'Z', q, 0, FRAC_PI_2);
        }
    }
    trial.extend_from_slice(&word[(i + 1) * 17..]);
    let (short, phase) = fold_pulses(&trial, width);
    (short, phase + PI)
}

// Move X through the target of CX and through RZ with a sign change.
// Stop at a control unless the next three CXs form a complete SWAP.
// The caller has validated the packed indices and limited width to six.
// All gates are symmetric, so the same identities hold in reverse.
fn slide_x(word: &[u8], width: usize, reverse: bool) -> Option<Vec<u8>> {
    let mut changed = false;
    let mut out = Vec::with_capacity(word.len());
    let mut pending = [false; 6];
    let flush = |out: &mut Vec<u8>, pending: &mut [bool], q: usize| {
        if std::mem::take(&mut pending[q]) {
            push(out, b'X', q, 0, 0.);
        }
    };
    let n = word.len() / 17;
    let at = |i: usize| {
        let j = if reverse { n - 1 - i } else { i };
        &word[j * 17..][..17]
    };
    let mut i = 0;
    while i < n {
        let gate = at(i);
        i += 1;
        let a = gate[1] as usize;
        if gate[0] == b'C' && pending[a] && i + 1 < n {
            let b = gate[5] as usize;
            let middle = at(i);
            if middle[0] == b'C'
                && middle[1] as usize == b
                && middle[5] as usize == a
                && at(i + 1)[..9] == gate[..9]
            {
                changed = true;
                pending.swap(a, b);
                out.extend_from_slice(gate);
                out.extend_from_slice(middle);
                out.extend_from_slice(at(i + 1));
                i += 2;
                continue;
            }
        }
        match gate[0] {
            b'X' => {
                changed |= pending[a];
                pending[a] ^= true;
                continue;
            }
            b'Z' if pending[a] => {
                changed = true;
                let t = f64::from_le_bytes(gate[9..17].try_into().unwrap());
                push(&mut out, b'Z', a, 0, -t);
                continue;
            }
            // A bare shift past a target is already covered by scheduling.
            // Only rescore if a local run or a SWAP may have changed.
            b'S' => changed |= pending[a],
            b'C' => flush(&mut out, &mut pending, a),
            _ => (),
        }
        out.extend_from_slice(gate);
    }
    for q in 0..width {
        flush(&mut out, &mut pending, q);
    }
    if reverse {
        reverse_gates(&mut out);
    }
    changed.then_some(out)
}

/// Scheduling can join previously separated two-qubit blocks. Try both
/// scan orders on the same incumbent, preserving its physical mapping.
/// RZ, SX, X and CX are symmetric matrices, so reversing their order
/// transposes the product. Transposition leaves the scalar phase intact.
#[pyfunction]
pub(crate) fn resynthesize_schedule(
    target: &DeviceTopology,
    word: &[u8],
    phase: f64,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    use crate::final_schedule::{bidirectional_schedule, emitted_cost, scored_schedule};
    let width = target.0.graph.len();
    if !(4..=6).contains(&width)
        || !(12 * 17..=112 * 17).contains(&word.len())
        || !phase.is_finite()
    {
        return Ok(None);
    }
    let needs_repair = |angle: f64| angle % std::f64::consts::TAU != 0.;
    let Some(mut best) = emitted_cost(word, width, needs_repair(phase)) else {
        return Ok(None);
    };
    if best.0 < 3 {
        return Ok(None);
    }
    let mut winner = None;
    for transpose in [false, true] {
        let mut reversed;
        let input = if transpose {
            reversed = word.to_vec();
            reverse_gates(&mut reversed);
            &reversed[..]
        } else {
            word
        };
        let Some((mut gates, scalar)) = optimize_level_two(target, input, phase)? else {
            continue;
        };
        if !scalar.is_finite() {
            continue;
        }
        if transpose {
            reverse_gates(&mut gates);
        }
        let repair = needs_repair(scalar);
        if let Some(short) = bidirectional_schedule(&gates, width, repair)? {
            gates = short;
        }
        if let Some(short) = compact_path_windows(target, &gates, repair)? {
            gates = short;
        }
        if let Some(key) = emitted_cost(&gates, width, repair) {
            if key < best && key.1 <= best.1 && key.2 <= best.2 {
                best = key;
                winner = Some((gates, scalar));
            }
        }
    }
    let (input, angle) = winner
        .as_ref()
        .map_or((word, phase), |(g, p)| (g.as_slice(), *p));
    // Limit basis trials to CXs with enough surrounding local pulses
    // to absorb the basis changes. Count runs on each wire up to its
    // next interaction, ignoring interleaved gates on other wires.
    // A prior winner can spend up to two saved phase-repair gates.
    let mut neighbors = [0usize; 112 + 2];
    let mut pending = [0usize; 6];
    let mut previous = [None::<usize>; 6];
    for (i, g) in input.chunks_exact(17).enumerate() {
        let a = g[1] as usize;
        if g[0] == b'C' {
            let b = g[5] as usize;
            if !target.0.graph[a].contains(&b) {
                return Ok(None);
            }
            for q in [a, b] {
                neighbors[i] += pending[q];
                pending[q] = 0;
                previous[q] = Some(i);
            }
        } else {
            if g[0] == b'Z' {
                let t = f64::from_le_bytes(g[9..17].try_into().unwrap());
                if !t.is_finite() || t.abs() > 1e4 {
                    return Ok(None);
                }
            }
            pending[a] += 1;
            if let Some(j) = previous[a] {
                neighbors[j] += 1;
            }
        }
    }
    let mut alternative = None;
    for (i, gate) in input.chunks_exact(17).enumerate() {
        if neighbors[i] < 6 || !target.0.graph[gate[5] as usize].contains(&(gate[1] as usize)) {
            continue;
        }
        let (gates, delta) = reverse_cx_basis(input, i, width);
        let scalar = angle + delta;
        if !scalar.is_finite() || gates.len() > 17 * best.2 {
            continue;
        }
        let repair = needs_repair(scalar);
        if let Some((key, scheduled)) = scored_schedule(&gates, width, repair)? {
            if key < best && key.1 <= best.1 && key.2 <= best.2 {
                best = key;
                alternative = Some((scheduled.unwrap_or(gates), scalar));
            }
        }
    }
    // First try moving X without spreading it to both wires. Then allow
    // a full Pauli frame to cross CXs, including exact RZ(+/-pi) pulses.
    // Each pass compares both directions against the same input word.
    let mut selected = alternative.or(winner);
    for frame in [false, true] {
        let (input, angle) = selected
            .as_ref()
            .map_or((word, phase), |(g, p)| (g.as_slice(), *p));
        let active = input.chunks_exact(17).any(|g| {
            g[0] == b'X'
                || (frame
                    && g[0] == b'Z'
                    && f64::from_le_bytes(g[9..17].try_into().unwrap()).abs() == PI)
        });
        if !active {
            continue;
        }
        let mut improved = None;
        for reverse in [false, true] {
            let (shifted, adjust) = if frame {
                let result = propagate_paulis(input, width, reverse);
                if result.0 == input {
                    continue;
                }
                result
            } else if let Some(shifted) = slide_x(input, width, reverse) {
                (shifted, 0.)
            } else {
                continue;
            };
            let (gates, delta) = fold_pulses(&shifted, width);
            let scalar = angle + adjust + delta;
            if !scalar.is_finite() || gates.len() > 17 * best.2 {
                continue;
            }
            let repair = needs_repair(scalar);
            if let Some((key, scheduled)) = scored_schedule(&gates, width, repair)? {
                if key < best && key.1 <= best.1 && key.2 <= best.2 {
                    best = key;
                    improved = Some((scheduled.unwrap_or(gates), scalar));
                }
            }
        }
        selected = improved.or(selected);
    }
    let (input, angle) = selected
        .as_ref()
        .map_or((word, phase), |(g, p)| (g.as_slice(), *p));
    // Bound the number of candidate blocks on dense schedules. Each
    // consumes at least three CXs and may require 16 Pauli frames.
    if !(3..=16).contains(&best.0) || !has_cx_triple(input) {
        return Ok(selected);
    }
    // A longer local decomposition can shrink after merging with its
    // neighbours. Compare the complete scheduled word, including phase.
    let mut product = None;
    for transpose in [false, true] {
        let mut reversed;
        let source = if transpose {
            reversed = input.to_vec();
            reverse_gates(&mut reversed);
            &reversed[..]
        } else {
            input
        };
        let Some((mut gates, delta)) = rewrite_pairs(source, width, None, true) else {
            continue;
        };
        if transpose {
            reverse_gates(&mut gates);
        }
        let (gates, adjust) = fold_pulses(&gates, width);
        let scalar = angle + delta + adjust;
        if !scalar.is_finite() {
            continue;
        }
        if let Some((key, scheduled)) = scored_schedule(&gates, width, needs_repair(scalar))? {
            if key < best && key.1 <= best.1 && key.2 <= best.2 {
                best = key;
                product = Some((scheduled.unwrap_or(gates), scalar));
            }
        }
    }
    Ok(product.or(selected))
}

// Repeated passes see the same packed gates before and after folding.
// Only the ordered linear path influences rewrites after validation.
struct ScheduleEntry {
    width: usize,
    path: Option<Vec<usize>>,
    extra: usize,
    input: Vec<u8>,
    output: Option<Vec<u8>>,
}

/// Compare after route selection, so the original winner remains available.
/// Scalar repair occupies the least busy wire, as in the Python adapter.
#[pyfunction]
pub(crate) fn compact_schedule(
    target: &DeviceTopology,
    word: &[u8],
    extra: usize,
) -> PyResult<Option<Vec<u8>>> {
    let width = target.0.graph.len();
    if width > 64 || word.len() > 512 * 17 || word.len() < 3 * 17 {
        return Ok(None);
    }
    let best = packed_cost(word, width, Some(extra))?;
    for gate in word.chunks_exact(17) {
        if !matches!(gate[0], b'C' | b'X' | b'S' | b'Z') {
            return Err(PyValueError::new_err("invalid schedule opcode"));
        }
        if gate[0] == b'C' {
            let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
            let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
            if !target.0.graph[a].contains(&b) {
                return Err(PyValueError::new_err("invalid schedule edge"));
            }
        }
    }
    let path = target.0.path.as_deref();
    if width > 8 || word.len() > 128 * 17 {
        return schedule_validated(word, width, path, extra, best);
    }
    thread_local! {
        static RECENT: std::cell::RefCell<std::collections::VecDeque<ScheduleEntry>> =
            const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
    }
    RECENT.with_borrow_mut(|entries| {
        cached_schedule(entries, 4, word, width, path, extra, || {
            schedule_validated(word, width, path, extra, best)
        })
    })
}

fn cached_schedule(
    entries: &mut std::collections::VecDeque<ScheduleEntry>,
    limit: usize,
    word: &[u8],
    width: usize,
    path: Option<&[usize]>,
    extra: usize,
    compute: impl FnOnce() -> PyResult<Option<Vec<u8>>>,
) -> PyResult<Option<Vec<u8>>> {
    if let Some(hit) = entries.iter().rev().find(|entry| {
        entry.width == width
            && entry.extra == extra
            && entry.path.as_deref() == path
            && entry.input == word
    }) {
        return Ok(hit.output.clone());
    }
    let output = compute()?;
    if entries.len() == limit {
        entries.pop_front();
    }
    entries.push_back(ScheduleEntry {
        width,
        path: path.map(<[usize]>::to_vec),
        extra,
        input: word.to_vec(),
        output: output.clone(),
    });
    Ok(output)
}

fn schedule_validated(
    word: &[u8],
    width: usize,
    path: Option<&[usize]>,
    extra: usize,
    mut best: (usize, usize, usize),
) -> PyResult<Option<Vec<u8>>> {
    let mut winner = None;
    let mut accept = |candidate: Vec<u8>| -> PyResult<()> {
        let score = packed_cost(&candidate, width, Some(extra))?;
        if score < best && score.1 <= best.1 && score.2 <= best.2 {
            best = score;
            winner = Some(candidate);
        }
        Ok(())
    };
    for reverse in [false, true] {
        let scheduled = fill_idle_slots(word, reverse);
        if let Some(path) = path {
            if let Some(shorter) = linear_windows(&scheduled, path) {
                accept(shorter)?;
            }
        }
        accept(scheduled)?;
    }
    // Preserve the depth already won by slot filling when replacing
    // linear segments. A shorter segment can still have a longer path.
    if let Some(path) = path {
        for reverse in [false, true] {
            let exposed = expose_linear_runs(word, width, reverse);
            let Some(mut candidate) = linear_windows(&exposed, path) else {
                continue;
            };
            cancel_cx(&mut candidate, width);
            accept(fill_idle_slots(&candidate, false))?;
            accept(fill_idle_slots(&candidate, true))?;
        }
    }
    Ok(winner)
}

// The small-device scoring loop only needs the two extreme depths.
pub(crate) fn layers(word: &[u8], width: usize) -> Option<(usize, usize, usize)> {
    let mut local = [0usize; 8];
    let mut large;
    let layers = if width <= local.len() {
        &mut local[..width]
    } else {
        large = vec![0usize; width];
        &mut large[..]
    };
    let mut pairs = 0;
    for gate in word.chunks_exact(17) {
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
        if gate[0] == b'C' {
            let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
            layers[a] = (*layers.get(a)?).max(*layers.get(b)?) + 1;
            layers[b] = layers[a];
            pairs += 1;
        } else {
            *layers.get_mut(a)? += 1;
        }
    }
    Some((
        pairs,
        layers.iter().copied().max().unwrap_or(0),
        layers.iter().copied().min().unwrap_or(0),
    ))
}

#[cfg(test)]
mod tests;
