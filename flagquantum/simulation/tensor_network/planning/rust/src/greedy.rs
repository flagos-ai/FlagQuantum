//! Ordered greedy contractions after Python has simplified the network.
//! The scoring and tie rules follow cotengra 0.8.3 path_basic.py
//! (Copyright 2018-2025 Johnnie Gray and contributors, Apache-2.0).
use std::cmp::Ordering;
use std::collections::BinaryHeap;

type Legs = Vec<(usize, usize)>;
type Path = Vec<(usize, usize)>;

struct Node {
    legs: Legs,
    size: u128,
}

impl Node {
    fn new(legs: Legs, dims: &[u128]) -> Option<Self> {
        let mut size = 1_u128;
        for &(ix, _) in &legs {
            size = size.checked_mul(*dims.get(ix)?)?;
        }
        Some(Self { legs, size })
    }
}

struct Candidate {
    score: f64,
    order: usize,
    left: usize,
    right: usize,
    parent: Node,
}

// BinaryHeap pops the largest item. Reverse both keys so the first
// proposal with the lowest score wins, including on symmetric networks.
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then(other.order.cmp(&self.order))
    }
}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}

struct Search {
    dims: Vec<u128>,
    counts: Vec<usize>,
    nodes: Vec<Option<Node>>,
    queue: BinaryHeap<Candidate>,
    order: usize,
}

impl Search {
    fn propose(&mut self, left: usize, right: usize) -> Option<()> {
        let a = self.nodes[left].as_ref()?;
        let b = self.nodes[right].as_ref()?;
        let mut legs = Vec::with_capacity(a.legs.len() + b.legs.len());
        let (mut i, mut j) = (0, 0);
        while i < a.legs.len() && j < b.legs.len() {
            let (x, nx) = a.legs[i];
            let (y, ny) = b.legs[j];
            match x.cmp(&y) {
                Ordering::Less => {
                    legs.push((x, nx));
                    i += 1;
                }
                Ordering::Greater => {
                    legs.push((y, ny));
                    j += 1;
                }
                Ordering::Equal => {
                    let n = nx.checked_add(ny)?;
                    if n != self.counts[x] {
                        legs.push((x, n));
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        legs.extend_from_slice(&a.legs[i..]);
        legs.extend_from_slice(&b.legs[j..]);
        let parent = Node::new(legs, &self.dims)?;
        let score = parent.size as f64 - a.size.checked_add(b.size)? as f64;
        self.queue.push(Candidate {
            score,
            order: self.order,
            left,
            right,
            parent,
        });
        self.order += 1;
        Some(())
    }
}

pub fn search(
    terms: Vec<Option<Legs>>,
    dims: Vec<u128>,
    counts: Vec<usize>,
    edge_order: Vec<usize>,
    limit: usize,
) -> Option<Path> {
    if dims.len() != counts.len() {
        return None;
    }
    let mut edges = vec![Vec::new(); dims.len()];
    let mut nodes = Vec::with_capacity(terms.len());
    let mut active = 0;
    for (id, term) in terms.into_iter().enumerate() {
        if let Some(legs) = term {
            if legs.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
                return None;
            }
            for &(ix, _) in &legs {
                edges.get_mut(ix)?.push(id);
            }
            nodes.push(Some(Node::new(legs, &dims)?));
            active += 1;
        } else {
            nodes.push(None);
        }
    }
    let mut state = Search {
        dims,
        counts,
        nodes,
        queue: BinaryHeap::new(),
        order: 0,
    };
    for ix in edge_order {
        let edge = edges.get(ix)?;
        if limit != 0 && edge.len() > limit {
            continue;
        }
        for (pos, &left) in edge.iter().enumerate() {
            for &right in &edge[pos + 1..] {
                state.propose(left, right)?;
            }
        }
    }
    let mut path = Vec::new();
    while active > 1 {
        // Disconnected components retain Python's final size ordering.
        let Candidate {
            left,
            right,
            parent,
            ..
        } = state.queue.pop()?;
        if state.nodes[left].is_none() || state.nodes[right].is_none() {
            continue;
        }
        for id in [left, right] {
            for (ix, _) in state.nodes[id].take()?.legs {
                edges[ix].retain(|&other| other != id);
            }
        }
        let id = state.nodes.len();
        state.nodes.push(Some(parent));
        for i in 0..state.nodes[id].as_ref()?.legs.len() {
            let ix = state.nodes[id].as_ref()?.legs[i].0;
            let edge = &mut edges[ix];
            if limit == 0 || edge.len() < limit {
                for &neighbor in edge.iter() {
                    state.propose(id, neighbor)?;
                }
            }
            edge.push(id);
        }
        if state.queue.len() >= 16384 {
            state
                .queue
                .retain(|c| state.nodes[c.left].is_some() && state.nodes[c.right].is_some());
        }
        path.push((left, right));
        active -= 1;
    }
    Some(path)
}
