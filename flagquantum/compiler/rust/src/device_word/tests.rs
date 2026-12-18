use super::*;

#[test]
fn nested_routes_run_each_job_once_in_order() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let count = AtomicUsize::new(0);
    let run = |i| {
        count.fetch_add(1, Ordering::Relaxed);
        i
    };
    let result = overlap(
        || overlap(|| run(0), || run(1)),
        || overlap(|| run(2), || overlap(|| run(3), || run(4))),
    );
    assert_eq!(result, ((0, 1), (2, (3, 4))));
    assert_eq!(count.load(Ordering::Relaxed), 5);
}

#[test]
fn refinement_rechecks_depth_and_short_path_budget() {
    let ops = vec![("cz".to_owned(), vec![0, 1], vec![]); 6];
    assert!(refinement_window(&ops, false, (10, 16, 32)));
    assert!(!refinement_window(&ops, false, (10, 15, 32)));
    assert!(!refinement_window(&ops, true, (12, 24, 32)));
    assert!(refinement_window(&ops, true, (13, 26, 32)));
    assert!(!refinement_window(&ops, false, (16, 32, 48)));
}

#[test]
fn relabel_only_repeated_opening_pairs() {
    let ring = prepare_topology(4, vec![(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
    let path = prepare_topology(4, vec![(0, 1), (1, 2), (2, 3)]).unwrap();
    let cx = |a, b| ("cx".to_owned(), vec![a, b], vec![]);
    let mut ops = vec![cx(0, 2), cx(2, 0), cx(1, 3), cx(0, 3)];
    let bound = (12, 26, 45);
    assert_eq!(relabel_trial(&ring.0, &ops, bound), Some([1, 2, 0, 3]));
    assert_eq!(relabel_trial(&path.0, &ops, bound), Some([1, 0, 2, 3]));
    ops.push(cx(2, 1));
    assert_eq!(relabel_trial(&ring.0, &ops, bound), Some([0, 3, 1, 2]));
    ops[1] = cx(2, 1);
    assert!(relabel_trial(&ring.0, &ops, bound).is_none());
    assert!(relabel_trial(&path.0, &ops, bound).is_none());
    ops[0] = cx(1, 2);
    assert!(relabel_trial(&ring.0, &ops, bound).is_none());
}

#[test]
fn repeated_pair_reversal_preserves_local_pulses() {
    let mut gates = Vec::new();
    push(&mut gates, b'C', 3, 0, 0.);
    push(&mut gates, b'Z', 0, 0, -0.25);
    assert!(change_repeated_pair(&gates, false).is_none());
    push(&mut gates, b'C', 3, 0, 0.);
    for line in [true, false] {
        let ops = change_repeated_pair(&gates, line).unwrap();
        let pos = if line { 0 } else { 2 };
        assert_eq!(ops.len(), 7);
        assert_eq!(ops[pos + 2], ("cx".to_owned(), vec![0, 3], vec![]));
        assert_eq!(ops[pos..pos + 2], ops[pos + 3..pos + 5]);
        assert_eq!(
            ops[if line { 5 } else { 1 }],
            ("rz".into(), vec![0], vec![-0.25])
        );
    }
    assert!(!dominates((8, 17, 30), (10, 15, 30)));
    assert!(!dominates((8, 15, 31), (10, 15, 30)));
    assert!(dominates((8, 15, 30), (10, 15, 30)));
}

#[test]
fn directed_transpose_compensates_both_wires_and_phase() {
    let cx = |a, b| ("cx".to_owned(), vec![a, b], vec![]);
    let h = |q| ("h".to_owned(), vec![q], vec![]);
    let ops = vec![
        ("phase".into(), vec![0], vec![0.5]),
        cx(0, 2),
        ("y".into(), vec![1], vec![]),
        cx(2, 1),
    ];
    let (word, phase) = transpose_interactions(ops, false, true).unwrap();
    assert_eq!(phase, PI + 0.25);
    assert_eq!(
        word,
        vec![
            cx(2, 1),
            ("y".into(), vec![1], vec![]),
            h(0),
            h(2),
            cx(2, 0),
            h(0),
            h(2),
            ("rz".into(), vec![0], vec![0.5]),
        ]
    );
}

#[test]
fn transposed_chain_and_cycle_keep_rotation_angles() {
    let ops: Vec<Operand> = (0..5)
        .map(|i| ("ryy".into(), vec![i, i + 1], vec![i as f64]))
        .collect();
    for (line, flipped) in [(true, vec![0, 1, 2, 4]), (false, vec![2, 4])] {
        let (word, sign) = transpose_interactions(ops.clone(), line, false).unwrap();
        assert_eq!(sign, 0.);
        for (i, (_, w, p)) in word.iter().enumerate() {
            let j = 4 - i;
            assert_eq!(w[0], j + usize::from(flipped.contains(&i)));
            assert_eq!(p, &ops[j].2);
        }
    }
    assert!(
        transpose_interactions(vec![("cy".into(), vec![0, 1], vec![])], false, false).is_none()
    );
}

#[test]
fn path_windows_decline_invalid_wires_and_missing_paths() {
    let line = prepare_topology(4, vec![(0, 1), (1, 2), (2, 3)]).unwrap();
    let star = prepare_topology(4, vec![(0, 1), (0, 2), (0, 3)]).unwrap();
    let mut word = Vec::new();
    for _ in 0..3 {
        push(&mut word, b'C', 0, 1, 0.);
    }
    assert!(compact_path_windows(&star, &word, false).unwrap().is_none());
    for repair in [true, false] {
        assert_eq!(
            compact_path_windows(&line, &word, repair)
                .unwrap()
                .unwrap()
                .len(),
            17
        );
    }
    push(&mut word, b'X', 4, 0, 0.);
    assert!(compact_path_windows(&line, &word, true).unwrap().is_none());
}

#[test]
fn transpose_budget_counts_both_endpoints_and_phase_tail() {
    // 96 occupied slots out of 144 leave exactly one third idle.
    assert!(transpose_budget(4, (32, 36, 64)));
    assert!(!transpose_budget(4, (32, 36, 65)));
    assert!(!transpose_budget(4, (33, 36, 64)));
    assert!(transpose_budget(4, (31, 36, 66)));
    assert!(transpose_budget(4, (33, 37, 64)));
    assert!(!transpose_budget(4, (0, 0, 0)));
}

#[test]
fn transpose_preserves_scalar_sign_and_reverses_euler_order() {
    let mut ops = vec![
        ("y".into(), vec![0], vec![]),
        ("ry".into(), vec![1], vec![0.25]),
        ("cx".into(), vec![0, 1], vec![]),
        ("u3".into(), vec![0], vec![0.2, 0.3, 0.4]),
    ];
    let original = ops.clone();
    assert_eq!(transpose_operands(&mut ops), Some(PI));
    assert_eq!(ops[0].2, vec![-0.2, 0.4, 0.3]);
    assert_eq!(ops[1].1, vec![0, 1]);
    assert_eq!(ops[2].2, vec![-0.25]);
    assert_eq!(transpose_operands(&mut ops), Some(PI));
    assert_eq!(ops, original);
    ops.push(("unitary".into(), vec![0], vec![]));
    assert!(transpose_operands(&mut ops).is_none());
}

#[test]
fn suffix_costs_wrap_across_separate_linear_runs() {
    let mut word = Vec::new();
    let mut expected = Vec::new();
    for i in 0..40 {
        for (a, b) in [(0, 1), (1, 2), (2, 3), (2, 3), (1, 2)] {
            push(&mut word, b'C', a, b, 0.);
        }
        push(&mut word, b'Z', 2, 0, i as f64);
        push(&mut expected, b'C', 0, 1, 0.);
        push(&mut expected, b'Z', 2, 0, i as f64);
    }
    assert_eq!(linear_windows(&word, &[0, 1, 2, 3]), Some(expected.clone()));
    assert!(linear_windows(&expected, &[0, 1, 2, 3]).is_none());
}

#[test]
fn reverse_meetings_restore_relabelled_paths_and_preserve_gate_order() {
    let path = [3, 1, 5, 2, 0, 4];
    let ops = vec![
        ("cx".into(), vec![3, 4], vec![]),
        ("rz".into(), vec![5], vec![0.25]),
        ("cx".into(), vec![1, 0], vec![]),
        ("cx".into(), vec![4, 2], vec![]),
        ("cx".into(), vec![5, 3], vec![]),
    ];
    let routes = meeting_routes(&path, &ops).unwrap();
    assert_eq!(routes.len(), 3);
    assert_eq!(routes, meeting_routes(&path, &ops).unwrap());
    for events in routes {
        let mut layout = super::super::static_pipeline::Layout::identity(path.len());
        let mut seen = 0;
        for (index, w) in events {
            if w.len() == 2 {
                assert!(path.windows(2).any(|p| p == w || p == [w[1], w[0]]));
            }
            if let Some(i) = index {
                assert_eq!(i, seen);
                assert_eq!(
                    w,
                    ops[i]
                        .1
                        .iter()
                        .map(|&q| layout.physical[q])
                        .collect::<Vec<_>>()
                );
                seen += 1;
            } else {
                layout.swap((w[0], w[1]));
            }
        }
        assert_eq!(seen, ops.len());
        assert_eq!(layout.physical, (0..path.len()).collect::<Vec<_>>());
    }
    assert!(meeting_routes(&path, &vec![ops[0].clone(); 33]).is_none());
    assert!(meeting_routes(&path, &ops[1..2]).is_none());
}

#[test]
fn run_cache_keeps_angle_bits_and_phase() {
    let mut cache = RunCache::default();
    for theta in [2. * PI, -2. * PI, 0., -0., 0.45, 0.45] {
        let run = [(b'Z', theta), (b'S', 0.), (b'S', 0.)];
        let first = cache.reduction(&run).cloned();
        assert_eq!(first, cache.reduction(&run).cloned());
        assert_eq!(first, RunCache::default().reduction(&run).cloned());
    }
}

#[test]
fn reused_events_restore_sabre_operand_order() {
    let mut events = vec![
        (None, vec![1, 2]),
        (Some(0), vec![1, 2]),
        (None, vec![3, 2]),
    ];
    reset_swap_order(&mut events, &[(1, 2), (2, 3)]);
    assert_eq!(
        events,
        vec![
            (None, vec![2, 1]),
            (Some(0), vec![1, 2]),
            (None, vec![3, 2])
        ]
    );
}

#[test]
fn pauli_frame_cancels_across_both_cx_endpoints() {
    for reverse in [false, true] {
        for (tag, q, theta) in [(b'X', 0, 0.), (b'Z', 1, PI), (b'Z', 1, -PI)] {
            let mut word = Vec::new();
            push(&mut word, tag, q, 0, theta);
            push(&mut word, b'C', 0, 1, 0.);
            push(&mut word, tag, 0, 0, theta);
            push(&mut word, tag, 1, 0, theta);
            if reverse {
                reverse_gates(&mut word);
            }
            let mut expected = Vec::new();
            push(&mut expected, b'C', 0, 1, 0.);
            let (out, phase) = propagate_paulis(&word, 4, reverse);
            assert_eq!(out, expected);
            assert!((phase + 1.5 * theta).sin().abs() < 1e-14);
            assert!((phase + 1.5 * theta).cos() > 0.);
        }
    }
}

#[test]
fn reflection_trials_preserve_order_and_failures() {
    for n in 0..=5 {
        let run = |i: usize| if i == 2 { Err(i) } else { Ok(n - i) };
        let serial = ordered_routes((0..n).collect(), false, run);
        assert_eq!(ordered_routes((0..n).collect(), true, run), serial);
    }
}

#[test]
fn resynthesis_variants_leave_directed_gates_in_place() {
    for (line, complete, directed, expected) in [
        (true, false, 1, vec![2, 3, 4]),
        (false, true, 2, vec![4, 5]),
        (false, true, 0, vec![0, 1, 2, 3, 4, 5]),
        (false, false, 0, vec![1, 3, 5]),
        (false, false, 6, vec![0, 5]),
        (false, false, 2, vec![3, 4, 5]),
    ] {
        let mut ops = Vec::new();
        for i in 0..6 {
            let name = ["cz", "rxx", "ryy"][i % 3];
            let params = if name == "cz" { vec![] } else { vec![0.25] };
            ops.push((name.to_owned(), vec![1, 2], params));
            if i < directed {
                ops.push(("cx".to_owned(), vec![2, 3], vec![]));
            }
        }
        let original = ops.clone();
        assert!(orient_for_synthesis(&mut ops, line, complete));
        let mut index = 0;
        for (gate, before) in ops.iter().zip(&original) {
            if gate.0 == "cx" {
                assert_eq!(gate, before);
            } else {
                assert_eq!(gate.1[0] == 2, expected.contains(&index));
                index += 1;
            }
        }
        assert!(orient_for_synthesis(&mut ops, line, complete));
        assert_eq!(ops, original);
    }
}

#[test]
fn subset_orientation_preserves_directed_gates_and_parameters() {
    for (line, directed, reversed) in [
        (true, 1, vec![0, 2, 4]),
        (false, 6, vec![0, 5]),
        (false, 1, vec![2, 3, 5]),
    ] {
        let mut ops = Vec::new();
        for i in 0..6 {
            if i < directed {
                ops.push(("cx".into(), vec![0, 1], vec![]));
            }
            let gate = ["cz", "rxx", "ryy"][i % 3];
            let params = if gate == "cz" { vec![] } else { vec![i as f64] };
            ops.push((gate.into(), vec![1, 2], params));
        }
        let original = ops.clone();
        assert!(orient_subset(&mut ops, line));
        let mut index = 0;
        for ((name, wires, params), before) in ops.iter().zip(&original) {
            assert_eq!(name, &before.0);
            assert_eq!(params, &before.2);
            if name == "cx" {
                assert_eq!(wires, &before.1);
            } else {
                assert_eq!(wires[0] == 2, reversed.contains(&index));
                index += 1;
            }
        }
        assert!(orient_subset(&mut ops, line));
        assert_eq!(ops, original);
        let end = ops.len() - 1;
        assert!(!orient_subset(&mut ops[..end], line));
        assert_eq!(ops, original);
    }
}

#[test]
fn reflected_interactions_preserve_directed_gates_and_rotation_angles() {
    let mut ops = vec![
        ("cx".into(), vec![0, 1], vec![]),
        ("cz".into(), vec![0, 2], vec![]),
        ("rxx".into(), vec![2, 3], vec![0.4]),
        ("ryy".into(), vec![1, 0], vec![-0.7]),
        ("phase".into(), vec![2], vec![0.2]),
    ];
    let original = ops.clone();
    assert_eq!(reversal_sites(&ops, 9, 4), [1, 3]);
    assert!(reversal_sites(&ops, 8, 4).is_empty());
    assert!(reversal_sites(&ops[..2], 20, 4).is_empty());
    let mut inner = ops.clone();
    inner.swap(1, 2);
    assert_eq!(reversal_sites(&inner, 9, 4), [1, 3, 2]);
    inner[2].0 = "ryy".into();
    assert_eq!(reversal_sites(&inner, 10, 4), [1, 3, 2]);
    let dense = vec![ops[2].clone(); 5];
    assert!(reversal_sites(&dense, 20, 6).is_empty());
    assert_eq!(reversal_sites(&dense, 20, 4), [0, 4, 2]);
    assert!(reversal_sites(&vec![ops[2].clone(); 7], 20, 4).is_empty());
    assert!(reflect_interactions(&mut ops, 10, 4));
    assert_eq!(ops[0], original[0]);
    assert_eq!(ops[4], original[4]);
    for i in 1..4 {
        assert_eq!(ops[i].1, [original[i].1[1], original[i].1[0]]);
        assert_eq!(ops[i].2, original[i].2);
    }
    assert!(reflect_interactions(&mut ops, 10, 4));
    assert_eq!(ops, original);
    assert!(!reflect_interactions(&mut ops, 9, 4));
    assert!(!reflect_interactions(&mut ops[..2], 20, 4));
}

#[test]
fn reflected_spans_match_fresh_expansion() {
    let input = vec![
        ("cz".into(), vec![1, 2], vec![]),
        ("cx".into(), vec![0, 1], vec![]),
        ("ryy".into(), vec![2, 0], vec![-0.39]),
        ("rxx".into(), vec![1, 0], vec![0.43]),
    ];
    let mut spans = Vec::new();
    let (mut expanded, _) =
        expand_tracked(input.clone(), None, |span, _| spans.push(span)).unwrap();
    let mut wires = checked_wires(3, &expanded).unwrap().unwrap();
    for (span, index) in spans.iter().zip([0, 2, 3]) {
        let mut fresh = input.clone();
        fresh[index].1.swap(0, 1);
        span.apply(&mut expanded, &mut wires);
        assert_eq!(expanded, expand_products(fresh, None).unwrap().0);
        assert_eq!(wires, checked_wires(3, &expanded).unwrap().unwrap());
        span.apply(&mut expanded, &mut wires);
    }
    assert_eq!(expanded, expand_products(input, None).unwrap().0);
}

#[test]
fn embedding_reuse_checks_pair_sequence() {
    let cx = ("cx".into(), vec![0, 2], vec![]);
    let h = ("h".into(), vec![2], vec![]);
    let original = [cx.clone(), h, cx.clone()];
    assert!(same_interactions(&original, &[cx.clone(), cx.clone()]));
    assert!(!same_interactions(&original, &[cx.clone()]));
    assert!(!same_interactions(
        &original,
        &[cx, ("cx".into(), vec![1, 2], vec![])]
    ));
}

#[test]
fn layout_reduction_keeps_scalar_and_commutes_controls() {
    let cx = ("cx".to_string(), vec![0, 1], vec![]);
    let rz = ("rz".to_string(), vec![0], vec![PI]);
    let ops = [cx.clone(), rz.clone(), cx, rz];
    let reduced = simplify_before_layout(2, &ops).unwrap();
    assert_eq!(reduced, vec![("rz".to_string(), vec![0], vec![2. * PI])]);
}

#[test]
fn layout_reduction_respects_target_barriers_and_zero_rotations() {
    let cx = ("cx".to_string(), vec![0, 1], vec![]);
    let barrier = ("rz".to_string(), vec![1], vec![0.3]);
    let ops = [cx.clone(), barrier, cx];
    assert!(simplify_before_layout(2, &ops).is_none());
    let mut extended = ops.to_vec();
    extended.push(("rx".to_string(), vec![1], vec![0.]));
    assert_eq!(simplify_before_layout(2, &extended).unwrap(), ops);
}

#[test]
fn packed_pairing_keeps_the_last_odd_member_and_axis_boundaries() {
    for width in [3, 9] {
        let mut word = Vec::new();
        for (tag, a, b) in [
            (b'C', 0, 1),
            (b'Z', 0, 0),
            (b'C', 0, 1),
            (b'C', 0, 1),
            (b'Z', 1, 0),
            (b'C', 0, 1),
        ] {
            push(&mut word, tag, a, b, 0.4);
        }
        let kept = super::super::commutative_cancellation::cancel_packed_cx(width, &word)
            .unwrap()
            .unwrap();
        assert_eq!(kept, [&word[17..34], &word[51..]].concat());
    }
}

#[test]
fn embedding_reuse_tracks_device_edges_and_ignores_direction() {
    let path = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
    let star = vec![vec![1, 2, 3], vec![0], vec![0], vec![0]];
    let wires = [vec![0, 2], vec![2, 1], vec![1, 3]];
    let reversed = [vec![3, 1], vec![1, 2], vec![2, 0], vec![2, 0]];
    let distances = super::super::static_pipeline::distances;
    let layout = embedded_layout(&path, &wires, &distances(&path)).unwrap();
    assert!(embedded_layout(&star, &wires, &distances(&star)).is_none());
    let repeated = embedded_layout(&path, &reversed, &distances(&path)).unwrap();
    assert_eq!(layout.physical, repeated.physical);
    assert_eq!(layout.logical, repeated.logical);
    assert!(embedded_layout(&star, &reversed, &distances(&star)).is_none());
}

#[test]
fn embedding_preserves_both_permutations_and_free_wires() {
    let graph = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
    let distance = super::super::static_pipeline::distances(&graph);
    let wires = [vec![0, 2], vec![2, 1], vec![0, 2], vec![3]];
    let layout = embedded_layout(&graph, &wires, &distance).unwrap();
    for q in 0..4 {
        assert_eq!(layout.logical[layout.physical[q]], q);
    }
    for pair in &wires[..3] {
        assert!(graph[layout.physical[pair[0]]].contains(&layout.physical[pair[1]]));
    }
    assert_eq!(
        (0..4)
            .map(|q| distance[q][layout.physical[q]])
            .sum::<usize>(),
        2
    );
}

#[test]
fn embedding_rejects_a_triangle_even_with_sufficient_edges() {
    let graph = vec![vec![1, 3], vec![0, 2], vec![1, 3], vec![0, 2]];
    let distance = super::super::static_pipeline::distances(&graph);
    let triangle = [vec![0, 1], vec![1, 2], vec![2, 0]];
    assert!(embedded_layout(&graph, &triangle, &distance).is_none());
}

#[test]
fn post_route_commutation_exposes_the_next_local_run() {
    let target = prepare_topology(3, vec![(0, 1), (1, 2)]).unwrap();
    let mut word = Vec::new();
    push(&mut word, b'S', 0, 0, 0.);
    push(&mut word, b'C', 0, 1, 0.);
    push(&mut word, b'C', 0, 1, 0.);
    push(&mut word, b'S', 0, 0, 0.);
    let (short, phase) = optimize_level_two(&target, &word, 0.).unwrap().unwrap();
    assert_eq!(short.len(), 17);
    assert_eq!(short[0], b'X');
    assert_eq!(phase, 0.);
}

#[test]
fn post_route_declines_out_of_basis_and_illegal_edges() {
    let target = prepare_topology(3, vec![(0, 1), (1, 2)]).unwrap();
    for tag in [b'C', b'H'] {
        let mut word = Vec::new();
        push(&mut word, tag, 0, 2, 0.);
        assert!(optimize_level_two(&target, &word, 0.).unwrap().is_none());
    }
}

#[test]
fn route_identity_preserves_swap_direction_position_and_source_order() {
    let gate = (Some(0), vec![0]);
    let other = (Some(1), vec![0]);
    let swap = (None, vec![0, 1]);
    let key = route_key(&[gate.clone(), swap.clone(), other.clone()]);
    assert_ne!(key, route_key(&[other.clone(), swap.clone(), gate.clone()]));
    assert_ne!(key, route_key(&[swap, gate.clone(), other.clone()]));
    assert_ne!(key, route_key(&[gate, (None, vec![1, 0]), other]));
}

#[test]
fn reverse_preserves_complete_records() {
    for len in 0..=9 {
        let mut word = Vec::new();
        for i in 0..len {
            push(&mut word, b'Z', i, 0, -(i as f64) / 7.);
        }
        let original = word.clone();
        reverse_gates(&mut word);
        assert!(word.chunks_exact(17).eq(original.chunks_exact(17).rev()));
        reverse_gates(&mut word);
        assert_eq!(word, original);
    }
}

#[test]
fn folding_full_rotation_keeps_minus_identity() {
    let mut word = Vec::new();
    push(&mut word, b'Z', 0, 0, 2. * PI);
    let (compact, phase) = fold_pulses(&word, 1);
    assert!(compact.is_empty());
    assert!((phase.cos() + 1.).abs() < 1e-14);
}

#[test]
fn quarter_turns_cross_only_cx_targets() {
    for (wire, expected) in [(0, 3), (1, 2)] {
        let mut word = Vec::new();
        push(&mut word, b'S', wire, 0, 0.);
        push(&mut word, b'C', 0, 1, 0.);
        push(&mut word, b'S', wire, 0, 0.);
        for reverse in [false, true] {
            let moved = shift_x(&word, 2, reverse);
            assert_eq!(moved.len(), expected * 17);
            if wire == 1 {
                assert_eq!(moved[if reverse { 0 } else { 17 }], b'X');
            }
        }
    }
}

#[test]
fn short_and_large_scratch_paths_preserve_cancellations() {
    for width in [8, 9] {
        for n in [124, 126, 128] {
            let mut word = Vec::new();
            for _ in 0..n / 2 {
                push(&mut word, b'C', 0, width - 1, 0.);
                push(&mut word, b'C', 0, width - 1, 0.);
            }
            for reverse in [false, true] {
                assert_eq!(shift_x(&word, width, reverse), word);
                assert_eq!(propagate_paulis(&word, width, reverse), (word.clone(), 0.));
            }
            push(&mut word, b'X', width - 1, 0, 0.);
            let expected = word[n * 17..].to_vec();
            cancel_cx(&mut word, width);
            assert_eq!(word, expected);
        }
    }
}

#[test]
fn cancellation_respects_pulses_and_cx_direction() {
    let mut word = Vec::new();
    for (a, b) in [(0, 1), (1, 2), (1, 2), (0, 1)] {
        push(&mut word, b'C', a, b, 0.0);
    }
    cancel_cx(&mut word, 3);
    assert!(word.is_empty());
    for (tag, a, b) in [(b'C', 0, 1), (b'S', 1, 0), (b'C', 0, 1), (b'C', 1, 0)] {
        push(&mut word, tag, a, b, 0.0);
    }
    let expected = word.clone();
    cancel_cx(&mut word, 3);
    assert_eq!(word, expected);
}

#[test]
fn shortest_linear_words_reach_identity_on_the_declared_path() {
    for (width, expected) in [(3, 168), (4, 20160)] {
        let table = linear_table(width);
        let mut count = 0;
        for (state, &(distance, edge)) in table.iter().enumerate() {
            if distance == u8::MAX {
                continue;
            }
            count += 1;
            if distance == 0 {
                assert_eq!(state, IDENTITY);
                continue;
            }
            let (a, b) = (edge as usize / 4, edge as usize % 4);
            assert!(a < width && b < width && a.abs_diff(b) == 1);
            assert_eq!(table[apply_cx(state, a, b)].0, distance - 1);
        }
        assert_eq!(count, expected);
    }
}

#[test]
fn rebasing_preserves_reversed_edges_and_pulse_boundaries() {
    let path = [2, 0, 3, 1];
    let mut word = Vec::new();
    for (a, b) in [(1, 3), (3, 0), (0, 2), (0, 2), (3, 0)] {
        push(&mut word, b'C', a, b, 0.);
    }
    push(&mut word, b'S', 1, 0, 0.);
    push(&mut word, b'C', 1, 3, 0.);
    let mut expected = Vec::new();
    push(&mut expected, b'C', 1, 3, 0.);
    push(&mut expected, b'S', 1, 0, 0.);
    push(&mut expected, b'C', 1, 3, 0.);
    assert_eq!(linear_windows(&word, &path), Some(expected));
}

#[test]
fn final_resynthesis_validates_before_transposing() {
    let line = prepare_topology(4, vec![(0, 1), (1, 2), (2, 3)]).unwrap();
    let mut word = Vec::new();
    for _ in 0..6 {
        push(&mut word, b'C', 0, 1, 0.);
        push(&mut word, b'C', 0, 1, 0.);
    }
    assert!(resynthesize_schedule(&line, &word[1..], 0.)
        .unwrap()
        .is_none());
    assert!(resynthesize_schedule(&line, &word, f64::NAN)
        .unwrap()
        .is_none());
    let (short, angle) = resynthesize_schedule(&line, &word, 0.25).unwrap().unwrap();
    assert!(short.is_empty());
    assert_eq!(angle, 0.25);
    word[5] = 3;
    assert!(resynthesize_schedule(&line, &word, 0.).unwrap().is_none());
    word[5] = 4;
    assert!(resynthesize_schedule(&line, &word, 0.).unwrap().is_none());
    word[0] = b'?';
    assert!(resynthesize_schedule(&line, &word, 0.).unwrap().is_none());
}
